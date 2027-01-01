# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Rewrites the HF lm_head / loss_function triplet to the fused loss; the LOSS_MAPPING sweep is the backstop."""

from __future__ import annotations

__all__ = [
    "rewrite_forward_source",
    "rewrite_forward_source_spliced",
    "rewrite_count_aware_ce_spliced",
    "TripletCapture",
    "inline_softcap_modules",
    "restore_softcap_modules",
]

import ast
import textwrap
from dataclasses import dataclass, field


@dataclass
class TripletCapture:
    head_attr: str            # e.g. "lm_head"
    hidden_expr: ast.AST
    logits_rhs_src: str       # ast.unparse of the original `logits = ...` RHS
    logits_name: str
    loss_name: str
    vocab_expr: ast.AST | None
    kwargs_name: str | None
    extra_loss_kws: list      # [(name, ast.AST), ...] explicit kwargs beyond vocab_size
    lm_head_assign_idx: int
    if_block_idx: int
    loss_init_idx: int | None
    # [(name, ast.AST)] post-head scaling, for the fused call only.
    scale_kws: list = field(default_factory = list)
    pre_stmts: list = field(default_factory = list)
    post_stmts: list = field(default_factory = list)
    softcap_idx: int | None = None
    softcap_stmt: ast.stmt | None = None
    softcap_expr: ast.AST | None = None
    # Compiler fallback only (extended=True); defaults keep the hook's output unchanged.
    labels_src: str = "labels"
    # Captured loss-call form, replayed on the custom-loss path.
    logits_kw: bool = False
    labels_kw: bool = False
    loss_pos_tail: list = field(default_factory = list)
    guarded_scale_idx: int | None = None
    guarded_scale_stmt: ast.stmt | None = None
    guarded_scale_expr: ast.AST | None = None
    legacy_body: list = field(default_factory = list)
    # Position-aligned targets (seq2seq): unshifted CE block, or an explicit `shift_labels` target.
    aligned: bool = False
    aligned_target: bool = False
    fused_pre: list = field(default_factory = list)
    logits_bias_src: str | None = None
    bias_idx: int | None = None
    bias_stmt: ast.stmt | None = None
    add_kwargs: bool = False
    count_injected: bool = False
    shift_src: str | None = None  # the caller's shifted targets, which the stock loss call drops


def _is_self_attr_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def _contains_self_attr_call(node: ast.AST) -> bool:
    return any(_is_self_attr_call(n) for n in ast.walk(node))


# Wrappers the fused kernel makes redundant (it casts + accumulates in fp32 itself).
_TRANSPARENT_METHODS = frozenset(("float", "contiguous", "to"))


def _unwrap_logits_rhs(value: ast.AST):
    """Returns (head call, scale_kws), or None for unknown wrappers: peeling them blindly would drop a scale."""
    scale_kws: list = []
    node = value
    while True:
        if _is_self_attr_call(node):
            return node, scale_kws
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _TRANSPARENT_METHODS
        ):
            node = node.func.value
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            left_has, right_has = (
                _contains_self_attr_call(node.left),
                _contains_self_attr_call(node.right),
            )
            if left_has and not right_has:
                kw = "logit_scale_multiply" if isinstance(node.op, ast.Mult) else "logit_scale_divide"
                scale, node = node.right, node.left
            elif right_has and not left_has and isinstance(node.op, ast.Mult):
                # `scale / head` is not a scaling.
                kw, scale, node = "logit_scale_multiply", node.left, node.right
            else:
                return None
            # A repeat would emit a duplicate keyword argument.
            if any(name == kw for name, _ in scale_kws):
                return None
            scale_kws.append((kw, scale))
            continue
        return None


def _find_loss_function_call(if_block: ast.If) -> ast.Call | None:
    # Direct body statements only: the rewrite would drop ifs nested in the labels branch.
    for stmt in if_block.body:
        if isinstance(stmt, ast.Assign):
            v = stmt.value
            if (
                isinstance(v, ast.Call)
                and isinstance(v.func, ast.Attribute)
                and isinstance(v.func.value, ast.Name)
                and v.func.value.id == "self"
                and v.func.attr == "loss_function"
            ):
                return v
    return None


def _is_loss_function_assign(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id == "self"
        and stmt.value.func.attr == "loss_function"
    )


def _is_cast(stmt: ast.stmt, names) -> bool:
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in names):
        return False
    v = stmt.value
    return (
        isinstance(v, ast.Call)
        and isinstance(v.func, ast.Attribute)
        and v.func.attr in _TRANSPARENT_METHODS
        and isinstance(v.func.value, ast.Name)
        and v.func.value.id == stmt.targets[0].id
    )


_TANH_SPELLINGS = frozenset(("torch.tanh", "nn.functional.tanh", "torch.nn.functional.tanh", "F.tanh"))


def _softcap_cap(stmt: ast.stmt, logits_name: str):
    """The `cap` of `logits = tanh(logits / cap) * cap`, else None."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == logits_name):
        return None
    v = stmt.value
    if not (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult)
            and isinstance(v.left, ast.Call) and len(v.left.args) == 1 and not v.left.keywords
            and ast.unparse(v.left.func) in _TANH_SPELLINGS):
        return None
    inner = v.left.args[0]
    if not (isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Div)
            and isinstance(inner.left, ast.Name) and inner.left.id == logits_name):
        return None
    cap = inner.right
    if ast.dump(cap) != ast.dump(v.right):
        return None
    if any(isinstance(n, ast.Name) and n.id == logits_name for n in ast.walk(cap)):
        return None
    return cap


def _guarded_scale(stmt: ast.stmt, logits_name: str):
    """The `X` of `if X is not None: logits = logits * X` (CohereCompass), else None."""
    if not (isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1):
        return None
    t = stmt.test
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None):
        return None
    a = stmt.body[0]
    if not (isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)
            and a.targets[0].id == logits_name and isinstance(a.value, ast.BinOp)
            and isinstance(a.value.op, ast.Mult) and isinstance(a.value.left, ast.Name)
            and a.value.left.id == logits_name and ast.dump(a.value.right) == ast.dump(t.left)):
        return None
    if any(isinstance(n, ast.Name) and n.id == logits_name for n in ast.walk(t.left)):
        return None
    return t.left


_LEGACY_CE_BODY = (
    "shift_logits = {logits}[..., :-1, :].contiguous()",
    "shift_labels = labels[..., 1:].contiguous()",
    "loss_fct = CrossEntropyLoss()",
    "loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))",
)


def _legacy_ce_logits(if_block: ast.If) -> str | None:
    """Logits name of the exact legacy shifted `CrossEntropyLoss()` block (Mamba, Clvp), else None."""
    body = [ast.unparse(s) for s in if_block.body]
    if body and body[0].startswith("labels = labels.to(") and _is_cast(if_block.body[0], ("labels",)):
        body = body[1:]
    if len(body) != len(_LEGACY_CE_BODY) or if_block.orelse:
        return None
    first = if_block.body[len(if_block.body) - len(body)]
    if not (isinstance(first, ast.Assign) and isinstance(first.value, ast.Call)
            and isinstance(first.value.func, ast.Attribute)
            and isinstance(first.value.func.value, ast.Subscript)
            and isinstance(first.value.func.value.value, ast.Name)):
        return None
    logits = first.value.func.value.value.id
    if body != [line.format(logits = logits) for line in _LEGACY_CE_BODY]:
        return None
    return logits


_CE_CTORS = frozenset(("CrossEntropyLoss", "nn.CrossEntropyLoss", "torch.nn.CrossEntropyLoss"))


def _flat_name(node: ast.AST, n_args: int) -> str | None:
    """`X` of `X.view(-1[, V])` / `X.reshape(-1[, V])`, else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("view", "reshape") and isinstance(node.func.value, ast.Name)
            and len(node.args) == n_args and not node.keywords
            and ast.unparse(node.args[0]) == "-1"):
        return None
    return node.func.value.id


def _aligned_ce(if_block: ast.If):
    """(loss, logits) of an exact unshifted `CrossEntropyLoss()` block (Bart, T5, Whisper), else None."""
    if if_block.orelse:
        return None
    rest = [s for s in if_block.body if not _is_cast(s, ("labels",))]
    if len(rest) != 2:
        return None
    ctor, call = rest
    if not (isinstance(ctor, ast.Assign) and len(ctor.targets) == 1 and isinstance(ctor.targets[0], ast.Name)
            and isinstance(ctor.value, ast.Call) and ast.unparse(ctor.value.func) in _CE_CTORS
            and not ctor.value.args
            and all(k.arg == "ignore_index" and ast.unparse(k.value) == "-100" for k in ctor.value.keywords)):
        return None
    fct = ctor.targets[0].id
    if not (isinstance(call, ast.Assign) and len(call.targets) == 1 and isinstance(call.targets[0], ast.Name)
            and isinstance(call.value, ast.Call) and isinstance(call.value.func, ast.Name)
            and call.value.func.id == fct and len(call.value.args) == 2 and not call.value.keywords):
        return None
    logits = _flat_name(call.value.args[0], 2)
    loss = call.targets[0].id
    if logits is None or _flat_name(call.value.args[1], 1) != "labels" or loss in (fct, "labels", logits):
        return None
    return loss, logits


def _final_bias(node: ast.AST) -> str | None:
    """`self.final_logits_bias` of `self.final_logits_bias[.to(<x>.device)]`, else None."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to"
            and len(node.args) == 1 and not node.keywords
            and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "device"):
        node = node.func.value
    if (isinstance(node, ast.Attribute) and node.attr == "final_logits_bias"
            and isinstance(node.value, ast.Name) and node.value.id == "self"):
        return ast.unparse(node)
    return None


def _is_shift_labels_pop(stmt: ast.stmt, kwargs_name) -> bool:
    """`shift_labels = <kwargs>.pop("shift_labels", labels)` (CohereAsr, Canary)."""
    return (kwargs_name is not None
            and ast.unparse(stmt) == f"shift_labels = {kwargs_name}.pop('shift_labels', labels)")


def _capture(fn: ast.FunctionDef | ast.AsyncFunctionDef, extended: bool = False) -> TripletCapture | None:
    """`extended` (compiler fallback) adds logit scale, explicit `shift_labels=` and legacy CE shapes."""
    body = fn.body

    if_idx = None
    if_node = None
    for i, stmt in enumerate(body):
        if not isinstance(stmt, ast.If):
            continue
        t = stmt.test
        if not (isinstance(t, ast.Compare)
                and isinstance(t.left, ast.Name) and t.left.id == "labels"
                and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
                and isinstance(t.comparators[0], ast.Constant)
                and t.comparators[0].value is None):
            continue
        if _find_loss_function_call(stmt) is None and not (
            extended and (_legacy_ce_logits(stmt) or _aligned_ce(stmt))
        ):
            continue
        if_idx = i
        if_node = stmt
        break
    if if_node is None:
        return None

    # Reject extra label-branch statements (CSM's auxiliary loss): the rewrite would drop them.
    if if_node.orelse:
        return None
    legacy_logits = aligned = None
    fused_pre: list = []
    aligned_target = False
    add_kwargs = False
    count_injected, shift_src = False, None
    if extended and _find_loss_function_call(if_node) is None:
        legacy_logits = _legacy_ce_logits(if_node)
        if legacy_logits is None:
            aligned = _aligned_ce(if_node)
    if legacy_logits is not None or aligned is not None:
        # Stock reduces by mean over non-ignored tokens and ignores num_items_in_batch.
        loss_name, logits_name = aligned or ("loss", legacy_logits)
        labels_src = "labels"
        pre_stmts, post_stmts, extra_loss_kws = [], [], []
        vocab_expr, kwargs_name = None, None
        legacy_body = list(if_node.body)
        aligned_target = aligned is not None
        logits_kw = labels_kw = False
        loss_pos_tail = []
        kwargs_name = fn.args.kwarg.arg if fn.args.kwarg is not None else "kwargs"
        add_kwargs = fn.args.kwarg is None
    else:
        legacy_body = []
        loss_positions = [k for k, s in enumerate(if_node.body) if _is_loss_function_assign(s)]
        if len(loss_positions) != 1:
            return None
        loss_k = loss_positions[0]
        loss_assign = if_node.body[loss_k]
        loss_call = loss_assign.value
        loss_name = loss_assign.targets[0].id

        logits_name = None
        if loss_call.args:
            a0 = loss_call.args[0]
            if isinstance(a0, ast.Name):
                logits_name = a0.id
        if logits_name is None:
            for kw in loss_call.keywords:
                if kw.arg == "logits" and isinstance(kw.value, ast.Name):
                    logits_name = kw.value.id
                    break
        if logits_name is None:
            return None
        # transformers 4.x casts around the call; anything else would be dropped by the rewrite.
        pre_stmts = if_node.body[:loss_k]
        post_stmts = if_node.body[loss_k + 1:]
        kw_unpack = next((k.value.id for k in loss_call.keywords
                          if k.arg is None and isinstance(k.value, ast.Name)), None)
        if extended:
            fused_pre = [s for s in pre_stmts if _is_shift_labels_pop(s, kw_unpack)]
            if fused_pre and not (
                len(fused_pre) == 1
                and any(k.arg == "shift_labels" and ast.unparse(k.value) == "shift_labels"
                        for k in loss_call.keywords)
            ):
                return None
        if not all(_is_cast(s, ("labels", logits_name)) or s in fused_pre for s in pre_stmts):
            return None
        if not all(_is_cast(s, (loss_name, logits_name)) for s in post_stmts):
            return None

        # Plain `labels` only: aliases (CSM `labels=backbone_labels`) need bespoke handling.
        labels_arg = None
        labels_src = "labels"
        if len(loss_call.args) >= 2:
            if isinstance(loss_call.args[1], ast.Name):
                labels_arg = loss_call.args[1].id
        for kw in loss_call.keywords:
            if kw.arg == "labels":
                if isinstance(kw.value, ast.Name):
                    labels_arg = kw.value.id
                elif (extended and isinstance(kw.value, ast.Constant) and kw.value.value is None
                      and any(k.arg == "shift_labels" for k in loss_call.keywords)):
                    # PPFormulaNet: aligned targets go in `shift_labels`; the adapter takes them as is.
                    labels_arg, labels_src = "labels", "None"
                    aligned_target = True
                else:
                    return None
        if labels_arg != "labels":
            return None
        aligned_target = aligned_target or bool(fused_pre)
        logits_kw = not loss_call.args
        labels_kw = len(loss_call.args) < 2
        loss_pos_tail = [ast.unparse(a) for a in loss_call.args[2:]]

        vocab_expr = None
        for kw in loss_call.keywords:
            if kw.arg == "vocab_size":
                vocab_expr = kw.value
                break
        if vocab_expr is None and len(loss_call.args) >= 3:
            vocab_expr = loss_call.args[2]

        kwargs_name = None
        extra_loss_kws: list = []
        for kw in loss_call.keywords:
            if kw.arg is None:
                if isinstance(kw.value, ast.Name):
                    kwargs_name = kw.value.id
                continue
            if kw.arg in ("logits", "labels", "vocab_size"):
                continue
            extra_loss_kws.append((kw.arg, kw.value))
        if (fn.args.kwarg is not None and len(loss_call.args) < 4
                and not any(kw.arg is None for kw in loss_call.keywords)
                and all(name != "num_items_in_batch" for name, _ in extra_loss_kws)):
            extra_loss_kws.append((
                "num_items_in_batch",
                ast.parse(_count_expr(fn.args.kwarg.arg), mode = "eval").body,
            ))
            count_injected = True
            if all(name != "shift_labels" for name, _ in extra_loss_kws):
                shift_src = f"{fn.args.kwarg.arg}.get('shift_labels', None)"

    head_attr = None
    hidden_expr = None
    logits_rhs_src = None
    lm_head_assign_idx = None
    scale_kws: list = []
    skipped_softcap = False
    bias_src = bias_idx = None
    for j in range(if_idx - 1, -1, -1):
        stmt = body[j]
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        tgt = stmt.targets[0]
        if not (isinstance(tgt, ast.Name) and tgt.id == logits_name):
            continue
        if not skipped_softcap and _softcap_cap(stmt, logits_name) is not None:
            skipped_softcap = True
            continue
        v = stmt.value
        if extended and bias_src is None and isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add):
            # `logits = logits + self.final_logits_bias[.to(...)]` (Bart): keep looking for the head.
            if isinstance(v.left, ast.Name) and v.left.id == logits_name and _final_bias(v.right):
                bias_src, bias_idx = _final_bias(v.right), j
                continue
            # `logits = self.lm_head(x) + self.final_logits_bias` (MBart, Marian).
            if _is_self_attr_call(v.left) and _final_bias(v.right):
                bias_src = _final_bias(v.right)
                v = v.left
        unwrapped = _unwrap_logits_rhs(v)
        if unwrapped is None:
            # Non-lm_head reassign (Cohere's `logits * self.logit_scale`) or unreproducible wrapper.
            return None
        inner, scale_kws = unwrapped
        head_attr = inner.func.attr
        if not inner.args:
            return None
        hidden_expr = inner.args[0]
        logits_rhs_src = ast.unparse(stmt.value)
        lm_head_assign_idx = j
        break
    if head_attr is None or hidden_expr is None or lm_head_assign_idx is None:
        return None

    loss_init_idx = None
    for j in range(lm_head_assign_idx + 1, if_idx):
        stmt = body[j]
        if (isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == loss_name
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is None):
            loss_init_idx = j
            break

    # Bail if a stmt before the labels-if touches logits (it would see EMPTY_LOGITS), except one tanh softcap.
    softcap_idx = None
    softcap_expr = None
    guarded_idx = None
    guarded_expr = None
    for j in range(lm_head_assign_idx + 1, if_idx):
        if j in (loss_init_idx, bias_idx):
            continue
        if softcap_idx is None:
            softcap_expr = _softcap_cap(body[j], logits_name)
            if softcap_expr is not None:
                softcap_idx = j
                continue
            # Kernel order is multiply, divide, softcap: only a scale ahead of any softcap.
            if extended and guarded_idx is None:
                guarded_expr = _guarded_scale(body[j], logits_name)
                if guarded_expr is not None:
                    if any(name == "logit_scale_multiply" for name, _ in scale_kws + extra_loss_kws):
                        return None
                    guarded_idx = j
                    continue
        for n in ast.walk(body[j]):
            if isinstance(n, ast.Name) and n.id == logits_name:
                return None

    # The bias is added straight after the head: only on the aligned CE path, with nothing else applied.
    if bias_src is not None and not (
        aligned is not None and not scale_kws and softcap_idx is None and guarded_idx is None
    ):
        return None

    return TripletCapture(
        head_attr=head_attr,
        hidden_expr=hidden_expr,
        logits_rhs_src=logits_rhs_src,
        logits_name=logits_name,
        loss_name=loss_name,
        vocab_expr=vocab_expr,
        kwargs_name=kwargs_name,
        extra_loss_kws=extra_loss_kws,
        scale_kws=scale_kws,
        lm_head_assign_idx=lm_head_assign_idx,
        if_block_idx=if_idx,
        loss_init_idx=loss_init_idx,
        pre_stmts=pre_stmts,
        post_stmts=post_stmts,
        softcap_idx=softcap_idx,
        softcap_stmt=body[softcap_idx] if softcap_idx is not None else None,
        softcap_expr=softcap_expr,
        labels_src=labels_src,
        logits_kw=logits_kw,
        labels_kw=labels_kw,
        loss_pos_tail=loss_pos_tail,
        guarded_scale_idx=guarded_idx,
        guarded_scale_stmt=body[guarded_idx] if guarded_idx is not None else None,
        guarded_scale_expr=guarded_expr,
        legacy_body=legacy_body,
        aligned=aligned is not None,
        aligned_target=aligned_target,
        fused_pre=fused_pre,
        logits_bias_src=bias_src,
        bias_idx=bias_idx,
        bias_stmt=body[bias_idx] if bias_idx is not None else None,
        add_kwargs=add_kwargs,
        count_injected=count_injected,
        shift_src=shift_src,
    )



_FUNCTIONAL_CE = frozenset((
    "F.cross_entropy", "nn.functional.cross_entropy", "torch.nn.functional.cross_entropy",
    "functional.cross_entropy",
))


def _count_expr(kwargs_name: str) -> str:
    """`num_items_in_batch`, else `n_items`; `is not None` keeps a tensor count off the host."""
    return (
        f"({kwargs_name}.get('num_items_in_batch', None) "
        f"if {kwargs_name}.get('num_items_in_batch', None) is not None "
        f"else {kwargs_name}.get('n_items', None))"
    )


def _count_call(loss: str, args: list, kwargs_name: str) -> str:
    return (
        f"{loss} = unsloth_count_aware_cross_entropy({', '.join(ast.unparse(a) for a in args)}, "
        f"n_items={_count_expr(kwargs_name)}, shift=False)"
    )


def _count_aware_legacy_ce(body: list, kwargs_name: str, loss: str) -> list[str]:
    """Legacy CE block as sum / num_items_in_batch when a count is passed, else the mean."""
    fct = None
    out = []
    for stmt in body:
        if (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) in _CE_CTORS):
            fct = ast.unparse(stmt.targets[0])
            continue
        if (fct is not None and isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) == fct):
            out.append(_count_call(ast.unparse(stmt.targets[0]), stmt.value.args, kwargs_name))
            continue
        out.append(ast.unparse(stmt))
    return out


def _build_replacement(cap: TripletCapture) -> list[ast.stmt]:
    head_attr = cap.head_attr
    logits = cap.logits_name
    loss = cap.loss_name
    vocab = ast.unparse(cap.vocab_expr) if cap.vocab_expr is not None else "None"
    # The fused call never binds the logits, so a vocab_size read from them becomes None; the kernel ignores it.
    fused_vocab = "None" if any(
        isinstance(n, ast.Name) and n.id == logits for n in ast.walk(cap.vocab_expr or ast.Constant(None))
    ) else vocab
    extra = "".join(
        f", {name}={ast.unparse(value)}" for name, value in cap.extra_loss_kws
    )
    lf_args = (f"logits={logits}" if cap.logits_kw else logits) + ", " + (
        f"labels={cap.labels_src}" if cap.labels_kw else cap.labels_src
    ) + "".join(f", {a}" for a in cap.loss_pos_tail)
    if not cap.loss_pos_tail and cap.vocab_expr is not None:
        lf_args += f", vocab_size={vocab}"
    lf_extra = extra
    if cap.count_injected:
        lf_extra = "".join(
            (f", **unsloth_loss_count_kwargs(self.loss_function, {ast.unparse(value)}, {cap.shift_src})"
             if name == "num_items_in_batch" else f", {name}={ast.unparse(value)}")
            for name, value in cap.extra_loss_kws
        )
    if cap.shift_src is not None:
        extra += f", shift_labels={cap.shift_src}"
    # Fused call only (other branches re-evaluate the RHS); an explicit same-name kwarg wins.
    already = {name for name, _ in cap.extra_loss_kws}
    scale_extra = "".join(
        f", {name}={ast.unparse(value)}"
        for name, value in cap.scale_kws
        if name not in already
    )
    kwargs_unpack = f", **{cap.kwargs_name}" if cap.kwargs_name else ""
    # fp16: the kernel computes grads in the forward, so it needs the trainer's GradScaler.
    scaler_kw = ", accelerator_scaler=getattr(self, 'accelerator_scaler', None)"
    hidden_src = ast.unparse(cap.hidden_expr)
    logits_rhs = cap.logits_rhs_src or f"self.{head_attr}({hidden_src})"

    # A live PEFT adapter on the head is handled inside unsloth_fused_lm_head_loss, not here.
    if cap.guarded_scale_expr is not None and "logit_scale_multiply" not in already:
        scale_extra += f", logit_scale_multiply={ast.unparse(cap.guarded_scale_expr)}"
    if cap.softcap_expr is not None and "logit_softcapping" not in already:
        scale_extra += f", logit_softcapping={ast.unparse(cap.softcap_expr)}"
    if not (cap.pre_stmts or cap.post_stmts or cap.softcap_expr is not None
            or cap.guarded_scale_expr is not None or cap.legacy_body or cap.labels_src != "labels"
            or cap.logits_bias_src is not None):
        template = textwrap.dedent(f"""
            if labels is not None:
                if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' or not (_fuses_model(self) and _can_fuse_loss(self.loss_function)):
                    {logits} = {logits_rhs}
                    {loss} = self.loss_function({lf_args}{lf_extra}{kwargs_unpack})
                else:
                    {loss} = unsloth_fused_lm_head_loss(
                        {hidden_src}, self.{head_attr}, labels,
                        vocab_size={fused_vocab}{extra}{scale_extra}{scaler_kw}{kwargs_unpack},
                    )
                    {logits} = EMPTY_LOGITS
            else:
                {logits} = {logits_rhs}
                {loss} = None
        """).strip()
        return ast.parse(template).body

    # Fused branch keeps only loss casts: the kernel moves labels and accumulates in fp32 itself.
    softcap = [
        ast.unparse(s) for s in (cap.bias_stmt, cap.guarded_scale_stmt, cap.softcap_stmt) if s is not None
    ]
    pre = [ast.unparse(s) for s in cap.pre_stmts]
    post = [ast.unparse(s) for s in cap.post_stmts]
    loss_casts = [ast.unparse(s) for s in cap.post_stmts if s.targets[0].id == loss]
    if cap.legacy_body:
        legacy = [ast.unparse(s) for s in cap.legacy_body]
        if cap.kwargs_name:
            legacy = _count_aware_legacy_ce(cap.legacy_body, cap.kwargs_name, loss)
            if not cap.aligned:  # targets the caller shifted, such as context parallelism's
                shifted = f"{cap.kwargs_name}.get('shift_labels', None)"
                own = textwrap.indent("\n".join(legacy), "    ")
                legacy = [
                    f"if {shifted} is not None:\n    {loss} = unsloth_count_aware_cross_entropy({logits}, {shifted}, "
                    f"n_items={_count_expr(cap.kwargs_name)}, shift=False)\nelse:\n{own}"
                ]
        unfused = [f"{logits} = {logits_rhs}", *softcap, *legacy]
        aligned_kw = ", shift_labels=False" if cap.aligned else ""
        if cap.logits_bias_src is not None:
            aligned_kw += f", logits_bias={cap.logits_bias_src}"
        fused_call = (
            f"{loss} = unsloth_fused_lm_head_loss({hidden_src}, self.{head_attr}, labels{aligned_kw}{scale_extra}{scaler_kw}{kwargs_unpack})"
        )
        if cap.kwargs_name and cap.aligned:
            # These targets are aligned already: a caller's `shift_labels` must not replace them.
            fused_call = f"{cap.kwargs_name}.pop('shift_labels', None)\n" + fused_call
    else:
        unfused = [
            f"{logits} = {logits_rhs}", *softcap, *pre,
            f"{loss} = self.loss_function({lf_args}{lf_extra}{kwargs_unpack})",
            *post,
        ]
        fused_call = (
            f"{loss} = unsloth_fused_lm_head_loss({hidden_src}, self.{head_attr}, labels, "
            f"vocab_size={fused_vocab}{extra}{scale_extra}{scaler_kw}{kwargs_unpack})"
        )
    fused = [*(ast.unparse(s) for s in cap.fused_pre), fused_call, *loss_casts, f"{logits} = EMPTY_LOGITS"]
    def ind(lines, n):
        return "\n".join(textwrap.indent(x, " " * n) for x in lines)

    # The kernel reads a zero multiplier as "no scale": a guarded zero scale takes the exact path.
    zero_scale = ""
    if cap.guarded_scale_expr is not None:
        scale_src = ast.unparse(cap.guarded_scale_expr)
        zero_scale = f" or ({scale_src} is not None and {scale_src} == 0)"
    # The kernel computes no gradient for the extra bias: a trainable one takes the exact path.
    if cap.logits_bias_src is not None:
        zero_scale += f" or {cap.logits_bias_src}.requires_grad"
    # Only a nonzero number cap fuses: a tensor cap would lose its gradient, and the kernel reads 0 as no cap.
    if cap.softcap_expr is not None:
        cap_src = ast.unparse(cap.softcap_expr)
        zero_scale += f" or not (isinstance({cap_src}, (int, float)) and {cap_src} != 0)"
    # Legacy CE blocks never call self.loss_function.
    custom_loss = "" if cap.legacy_body else " or not _can_fuse_loss(self.loss_function)"
    template = (
        "if labels is not None:\n"
        f"    if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' or not _fuses_model(self){custom_loss}{zero_scale}:\n"
        f"{ind(unfused, 8)}\n"
        f"    else:\n{ind(fused, 8)}\n"
        f"else:\n{ind([f'{logits} = {logits_rhs}', *softcap, f'{loss} = None'], 4)}"
    )
    return ast.parse(template).body


def _returns_hidden_states(cap: TripletCapture) -> bool:
    """Whether the head's input alone gives the logits, bar Inkling 2's softcap, which the RL losses apply themselves."""
    return (
        cap.head_attr == "lm_head" and not (cap.aligned or cap.aligned_target or cap.scale_kws)
        and cap.logits_bias_src is None and cap.guarded_scale_expr is None
        and all(name != "shift_labels" for name, _ in cap.extra_loss_kws)
        and (cap.softcap_expr is None or ast.unparse(cap.softcap_expr).startswith("self.logit_softcap."))
    )


def _plan(source: str, extended: bool, hidden_states: bool = False):
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    fn = tree.body[0]
    cap = _capture(fn, extended = extended)
    if cap is None:
        return None
    delete_indices = {cap.lm_head_assign_idx, cap.if_block_idx}
    if cap.loss_init_idx is not None:
        delete_indices.add(cap.loss_init_idx)
    # A softcap may read names bound after the head (`cap = self.config...`): insert at the if.
    insert_at = min(delete_indices)
    for idx in (cap.softcap_idx, cap.guarded_scale_idx, cap.bias_idx):
        if idx is not None:
            delete_indices.add(idx)
            insert_at = cap.if_block_idx
    block = _build_replacement(cap)
    if hidden_states and _returns_hidden_states(cap):
        ask = ast.parse(
            "if os.environ.get('UNSLOTH_RETURN_HIDDEN_STATES', '0') == '1':\n"
            f"    {cap.logits_name} = {ast.unparse(cap.hidden_expr)}\n    {cap.loss_name} = None\nelse:\n    pass"
        ).body
        ask[0].orelse = block
        block = ask
    return tree, fn, cap, block, delete_indices, insert_at


def rewrite_forward_source(source: str, hidden_states: bool = False) -> tuple[str | None, TripletCapture | None]:
    plan = _plan(source, extended = False, hidden_states = hidden_states)
    if plan is None:
        return (None, None)
    tree, fn, cap, new_block, delete_indices, insert_at = plan
    body = fn.body
    new_body = []
    for i, stmt in enumerate(body):
        if i == insert_at:
            new_body.extend(new_block)
        if i in delete_indices:
            continue
        new_body.append(stmt)
    fn.body = new_body
    # @can_return_tuple carries return_dict=False semantics and must survive; strip only docstring decorators.
    _DROP_DECORATORS = {
        "auto_docstring",
        "add_start_docstrings",
        "add_start_docstrings_to_model_forward",
        "add_end_docstrings",
        "replace_return_docstrings",
    }
    fn.decorator_list = [
        d for d in fn.decorator_list if _decorator_name(d) not in _DROP_DECORATORS
    ]
    ast.fix_missing_locations(tree)
    return (ast.unparse(tree), cap)


def rewrite_forward_source_spliced(source: str, hidden_states: bool = False) -> tuple[str | None, TripletCapture | None]:
    """Extended rewrite spliced by line span, so text `create_standalone_class` regex-parses is kept."""
    plan = _plan(source, extended = True, hidden_states = hidden_states)
    if plan is None:
        return (None, None)
    tree, fn, cap, new_block, delete_indices, insert_at = plan
    lines = source.splitlines(keepends = True)
    first = next(line for line in lines if line.strip())
    prefix = first[: len(first) - len(first.lstrip())]
    body = fn.body
    indent = prefix + " " * body[insert_at].col_offset
    block = "".join(textwrap.indent(ast.unparse(s), indent) + "\n" for s in new_block)
    drop = set()
    for i in delete_indices:
        drop.update(range(body[i].lineno - 1, body[i].end_lineno))
    out = []
    for k, line in enumerate(lines):
        if k == body[insert_at].lineno - 1:
            out.append(block)
        if k not in drop:
            out.append(line)
    if cap.add_kwargs:
        out = _splice_kwargs(out, fn, len(prefix), "kwargs")
        if out is None:
            return (None, None)
    new_source = "".join(out)
    try:
        ast.parse(textwrap.dedent(new_source))
    except SyntaxError:
        return (None, None)
    return (new_source, cap)


def _splice_kwargs(lines: list, fn, prefix_len: int, name: str) -> list | None:
    args = fn.args
    nodes = [*args.posonlyargs, *args.args, *args.kwonlyargs, *args.defaults,
             *(d for d in args.kw_defaults if d is not None)]
    if args.vararg is not None:
        nodes.append(args.vararg)
    nodes = [n for n in nodes if getattr(n, "end_lineno", None) is not None]
    if not nodes:
        return None
    last = max(nodes, key = lambda n: (n.end_lineno, n.end_col_offset))
    k, col = last.end_lineno - 1, last.end_col_offset + prefix_len
    if k >= len(lines) or k >= fn.body[0].lineno - 1:
        return None
    line = lines[k]
    return lines[:k] + [line[:col] + f", **{name}" + line[col:]] + lines[k + 1:]


def _labels_if(fn):
    for stmt in fn.body:
        if not isinstance(stmt, ast.If):
            continue
        t = stmt.test
        if (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "labels"
                and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot)
                and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None):
            return stmt
    return None


def _slices_labels_forward(node) -> bool:
    for sub in ast.walk(node):
        if not (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == "labels"):
            continue
        parts = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
        if parts and isinstance(parts[-1], ast.Slice) and _is_one(parts[-1].lower) and parts[-1].upper is None:
            return True
    return False


def _is_labels_cast(node) -> bool:
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
            node.func.attr in ("to", "view", "reshape", "contiguous", "long"):
        node = node.func.value
    return isinstance(node, ast.Name) and node.id == "labels"


def _is_one(node) -> bool:
    return isinstance(node, ast.Constant) and node.value == 1


def rewrite_count_aware_ce_spliced(source: str):
    """Returns (new_source, shifted), or (None, None) for weighted, smoothed, non-mean or second CE."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return (None, None)
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (None, None)
    fn = tree.body[0]
    block = _labels_if(fn)
    if block is None or block.orelse:
        return (None, None)
    # Relabelled targets (Moshi's masked_fill, Qwen2-Audio's merge) no longer match the batch count.
    def rebinds_labels(sub):
        if isinstance(sub, ast.Assign):
            if (len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name) and sub.targets[0].id == "labels"
                    and _is_labels_cast(sub.value)):
                return False
            targets = sub.targets
        elif isinstance(sub, (ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            targets = [sub.target]
        else:
            return False
        return any(isinstance(n, ast.Name) and n.id == "labels" for t in targets for n in ast.walk(t))
    if any(rebinds_labels(sub) for sub in ast.walk(fn)):
        return (None, None)

    ctors = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) in _CE_CTORS]
    functional = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and ast.unparse(n.func) in _FUNCTIONAL_CE]
    if len(ctors) + len(functional) != 1:
        return (None, None)
    ctor_stmt = None
    if ctors:
        ctor = ctors[0]
        ctor_stmt = next((s for s in block.body if isinstance(s, ast.Assign) and s.value is ctor), None)
        if (ctor_stmt is None or len(ctor_stmt.targets) != 1 or not isinstance(ctor_stmt.targets[0], ast.Name)
                or ctor.args
                or not all(k.arg == "ignore_index" and ast.unparse(k.value) == "-100" for k in ctor.keywords)):
            return (None, None)
        fct = ctor_stmt.targets[0].id
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == fct]
        uses = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == fct]
        if len(calls) != 1 or len(uses) != 2 or calls[0].keywords:
            return (None, None)
        call = calls[0]
    else:
        call = functional[0]
        if not all(k.arg == "ignore_index" and ast.unparse(k.value) == "-100" for k in call.keywords):
            return (None, None)
    call_stmt = next((s for s in block.body if isinstance(s, ast.Assign) and s.value is call), None)
    if (call_stmt is None or len(call_stmt.targets) != 1 or not isinstance(call_stmt.targets[0], ast.Name)
            or len(call.args) != 2 or any(isinstance(a, ast.Starred) for a in call.args)):
        return (None, None)

    kwargs_name = fn.args.kwarg.arg if fn.args.kwarg is not None else "kwargs"
    lines = source.splitlines(keepends = True)
    first = next(line for line in lines if line.strip())
    prefix = first[: len(first) - len(first.lstrip())]
    indent = prefix + " " * call_stmt.col_offset
    new_call = textwrap.indent(_count_call(call_stmt.targets[0].id, call.args, kwargs_name), indent) + "\n"
    drop = set(range(call_stmt.lineno - 1, call_stmt.end_lineno))
    if ctor_stmt is not None:
        drop.update(range(ctor_stmt.lineno - 1, ctor_stmt.end_lineno))
    out = []
    for k, line in enumerate(lines):
        if k == call_stmt.lineno - 1:
            out.append(new_call)
        if k not in drop:
            out.append(line)
    if fn.args.kwarg is None:
        out = _splice_kwargs(out, fn, len(prefix), kwargs_name)
        if out is None:
            return (None, None)
    new_source = "".join(out)
    try:
        ast.parse(textwrap.dedent(new_source))
    except SyntaxError:
        return (None, None)
    return (new_source, _slices_labels_forward(block))


def _decorator_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    return None


def _softcap_module_cap_attr(module_cls) -> str | None:
    """Returns `C` when forward is exactly `return tanh(x / self.C) * self.C`, else None."""
    import inspect

    try:
        import torch
        if not (isinstance(module_cls, type) and issubclass(module_cls, torch.nn.Module)):
            return None
        if "__call__" in module_cls.__dict__ or getattr(module_cls, "forward", None) is None:
            return None
        src = textwrap.dedent(inspect.getsource(inspect.unwrap(module_cls.forward)))
        fn = ast.parse(src).body[0]
    except Exception:
        return None
    if not isinstance(fn, ast.FunctionDef):
        return None
    args = fn.args
    if (len(args.args) != 2 or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs
            or args.defaults or args.args[0].arg != "self"):
        return None
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
        return None
    x = args.args[1].arg
    cap = _softcap_cap(ast.Assign(targets = [ast.Name(id = x)], value = body[0].value), x)
    if (isinstance(cap, ast.Attribute) and isinstance(cap.value, ast.Name) and cap.value.id == "self"):
        return cap.attr
    return None


def _init_assigned_class(cls, attr):
    """The class that the first matching `__init__` along the MRO builds `self.<attr>` from."""
    import inspect
    import sys

    for klass in getattr(cls, "__mro__", ()):
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and any(ast.unparse(t) == f"self.{attr}" for t in node.targets)):
                continue
            ns = dict(vars(sys.modules.get(klass.__module__, object())))
            try:
                ns.update(inspect.getclosurevars(init).nonlocals)
            except (TypeError, ValueError):
                pass
            obj = None
            func = node.value.func
            if isinstance(func, ast.Subscript):
                # transformers 5.28: ACT2CLS["softcap"](beta = ...)
                table = ns.get(func.value.id) if isinstance(func.value, ast.Name) else None
                name = func.slice.value if isinstance(func.slice, ast.Constant) else None
                return dict.get(table, name) if isinstance(table, dict) and name is not None else None
            for i, part in enumerate(ast.unparse(func).split(".")):
                obj = ns.get(part) if i == 0 else getattr(obj, part, None)
                if obj is None:
                    return None
            return obj
    return None


def inline_softcap_modules(source: str, cls) -> str:
    """Undo with restore_softcap_modules; skipped unless fused CE traces, so the stock forward stays compilable."""
    if cls is None or "self." not in source or not _fused_ce_traceable():
        return source

    def edit(v, name):
        if not (_is_self_attr_call(v) and len(v.args) == 1 and not v.keywords
                and isinstance(v.args[0], ast.Name) and v.args[0].id == name):
            return None
        cap_attr = _softcap_module_cap_attr(_init_assigned_class(cls, v.func.attr))
        if cap_attr is None:
            return None
        cap = f"self.{v.func.attr}.{cap_attr}"
        return f"torch.tanh({name} / {cap}) * {cap}"
    return _edit_single_line_assigns(source, edit)


def restore_softcap_modules(source: str, cls) -> str:
    """Restores the module calls, so the unfused branches run the softcap module's forward and hooks."""
    if cls is None or source is None or "torch.tanh(" not in source:
        return source

    def edit(v, name):
        cap = _softcap_cap(ast.Assign(targets = [ast.Name(id = name)], value = v), name)
        if not (cap is not None and ast.unparse(v.left.func) == "torch.tanh" and isinstance(cap, ast.Attribute)
                and isinstance(cap.value, ast.Attribute) and isinstance(cap.value.value, ast.Name)
                and cap.value.value.id == "self"):
            return None
        if _softcap_module_cap_attr(_init_assigned_class(cls, cap.value.attr)) != cap.attr:
            return None
        return f"self.{cap.value.attr}({name})"
    return _edit_single_line_assigns(source, edit)


def _fused_ce_traceable() -> bool:
    """True when fused CE has no torch.compiler.disable boundary, so it traces into an enclosing compile."""
    try:
        from . import chunked_logprob, cross_entropy_loss as ce
    except Exception:
        return False
    return bool(
        chunked_logprob._FUSED_LINEAR and ce._CHUNKED_CE
        and not (ce.TARGET_GB or ce.N_CHUNKS or ce._FUSED_CE_COMPILE_DISABLED)
    )


def _edit_single_line_assigns(source: str, edit) -> str:
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return source
    lines = source.splitlines(keepends = True)
    first = next((line for line in lines if line.strip()), "")
    indent = len(first) - len(first.lstrip())
    edits = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.lineno == node.end_lineno):
            continue
        v = node.value
        text = edit(v, node.targets[0].id)
        if text is not None:
            edits.append((node.lineno - 1, v.col_offset + indent, v.end_col_offset + indent, text))
    for row, lo, hi, text in sorted(edits, reverse = True):
        line = lines[row]
        lines[row] = line[:lo] + text + line[hi:]
    return "".join(lines)
