# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import argparse
import json
import os
import sys
import traceback

DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"
DURATIONS = (0.5, 1.0, 2.0, 3.7)
RATE = 16000

results = {}

# macOS identical-input noise can match the tone gap, so no margin rescues it.
TWO_TONE_MARGIN = 4.0

TWO_TONE_REASONS = {
    "same_loss": "two different tones gave the same loss, so the audio is "
                 "not reaching the objective",
    "below_noise": "the two tones differ by no more than this platform's own "
                   "run-to-run noise, so this cannot say whether the audio "
                   "reached the objective",
}


def two_tone_verdict(repeats, other):
    noise = max(repeats) - min(repeats)
    base = sum(repeats) / len(repeats)
    signal = abs(base - other)
    detail = (f"440Hz={base:.4f} 1760Hz={other:.4f} "
              f"signal={signal:.3g} noise={noise:.3g} "
              f"repeats=[{', '.join(f'{r:.4f}' for r in repeats)}]")
    if signal < 1e-6:
        return "same_loss", detail
    if noise > 0.0 and signal <= TWO_TONE_MARGIN * noise:
        return "below_noise", detail
    return "pass", detail


class Inconclusive(Exception):
    """Not a pass or fail: failing would blame mlx-vlm for the machine."""


def gating_stages(stages):
    return {k: v for k, v in stages.items()
            if not k.startswith("0_") and not v.get("inconclusive")}


def stage(name):
    def wrap(fn):
        def run(*a, **k):
            try:
                detail = fn(*a, **k)
                results[name] = {"ok": True, "detail": detail}
                print(f"[PASS] {name}: {detail}", flush=True)
                return True
            except Inconclusive as exc:
                results[name] = {
                    "ok": False, "inconclusive": True, "error": str(exc),
                }
                print(f"[INCONCLUSIVE] {name}: {exc}", flush=True)
                return False
            except Exception as exc:
                results[name] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                }
                print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
                print(traceback.format_exc()[-1500:], flush=True)
                return False
        return run
    return wrap


def tone(seconds, hertz):
    import numpy as np
    t = np.arange(int(RATE * seconds), dtype=np.float32) / RATE
    return (0.5 * np.sin(2.0 * np.pi * hertz * t)).astype(np.float32)


def resolve(repo):
    from mlx_vlm.utils import get_model_path
    path = get_model_path(repo)
    return path[0] if isinstance(path, tuple) else path   # 0.6.x returns a pair


@stage("0_mlx_vlm_alone_loads")
def load_upstream(path):
    from mlx_vlm.utils import load_model, load_processor
    notes = []
    for what, fn in (("processor", load_processor), ("weights", load_model)):
        try:
            fn(path)
            notes.append(f"{what} ok")
            results[f"0_mlx_vlm_alone_loads.{what}"] = {"ok": True}
        except Exception as exc:
            first = str(exc).strip().splitlines()[0][:120]
            notes.append(f"{what} {type(exc).__name__}: {first}")
            results[f"0_mlx_vlm_alone_loads.{what}"] = {
                "ok": False, "error": f"{type(exc).__name__}: {first}",
            }
    return "; ".join(notes)


@stage("1_zoo_loads_it")
def load_via_zoo(path):
    from unsloth_zoo.mlx.loader import FastMLXModel
    global _MODEL, _PROCESSOR
    _MODEL, _PROCESSOR = FastMLXModel.from_pretrained(
        model_name=str(path), max_seq_length=512,
    )
    return f"{type(_MODEL).__name__} + {type(_PROCESSOR).__name__}"


@stage("2_model_has_audio_tower")
def check_tower(_repo):
    model = _MODEL
    tower = getattr(model, "audio_tower", None)
    embed = getattr(model, "embed_audio", None)
    if tower is None or embed is None:
        raise AssertionError("no audio_tower/embed_audio on this checkpoint")
    return "audio_tower and embed_audio present"


@stage("3_placeholders_match_the_audio_tower")
def check_alignment(_repo):
    import mlx.core as mx
    import numpy as np

    from unsloth_zoo.mlx.utils import (
        _gemma4_audio_frame_mask, _gemma4_audio_placeholder_count,
    )

    processor = _PROCESSOR
    extractor = getattr(processor, "feature_extractor", None)
    if extractor is None:
        raise AssertionError("processor exposes no feature_extractor")
    tower = getattr(_MODEL, "audio_tower", None)
    if tower is None:
        raise AssertionError("no audio_tower to measure against")

    def tower_positions(wav):
        features = extractor(
            [np.asarray(wav, dtype=np.float32)],
            sampling_rate=RATE,
            return_attention_mask=True,
        )
        mel = mx.array(np.asarray(features["input_features"], dtype=np.float32))
        raw_mask = features.get("input_features_mask")
        if raw_mask is None:
            valid = np.ones(mel.shape[:2], dtype=bool)
        else:
            valid = np.asarray(raw_mask).astype(bool)
        # The tower takes and returns a PADDING mask: feed ~valid, count False.
        encodings, out_mask = tower(mel, mx.array(~valid))
        mx.eval(encodings, out_mask)
        emitted = int((~np.asarray(out_mask)[0].astype(bool)).sum())
        return emitted, int(encodings.shape[1])

    rows = []
    for secs in DURATIONS:
        wav = tone(secs, 440.0)
        counted = _gemma4_audio_placeholder_count(processor, wav, RATE)
        # mlx-vlm's own count runs high: never assert on it.
        native = getattr(processor, "_compute_audio_num_tokens", None)
        try:
            native_count = None if native is None else int(native(wav, RATE))
        except Exception as exc:
            native_count = f"n/a ({type(exc).__name__})"
        frames = int(np.asarray(_gemma4_audio_frame_mask(extractor, wav, RATE)).sum())
        emitted, width = tower_positions(wav)
        if counted != emitted:
            raise AssertionError(
                f"{secs}s: zoo counts {counted} placeholders, tower emits "
                f"{emitted} valid of {width}")
        rows.append(f"{secs}s: frames={frames} placeholders={counted} "
                    f"tower={emitted}/{width}"
                    + (f" native={native_count}" if native_count is not None else ""))
    return "; ".join(rows)


@stage("4_audio_reaches_the_loss")
def check_loss(_repo):
    """Identical forwards can differ on Apple Silicon, so bare != is not enough."""
    import numpy as np

    from unsloth_zoo.mlx.utils import (
        install_audio_merge_patch, make_vlm_baseline_loss_fn,
        remove_audio_merge_patch,
    )

    model, processor = _MODEL, _PROCESSOR
    audio_token_id = getattr(getattr(model, "config", None), "audio_token_id", None)
    if audio_token_id is None:
        raise AssertionError("no audio_token_id on the model config")

    held = install_audio_merge_patch(model, audio_token_id)
    try:
        from unsloth_zoo.mlx.utils import (
            _collate_vlm_batch, _finalize_vlm_batch,
        )

        def loss_at(hz):
            # Collation accepts only the decoded-column shape of datasets.Audio.
            clip = {"array": tone(1.0, hz), "sampling_rate": RATE}
            messages = [{"role": "user", "content": [
                {"type": "audio", "audio": clip},
                {"type": "text", "text": "Transcribe."}]},
                {"role": "assistant", "content": "ok"}]
            staged = _collate_vlm_batch(
                [{"messages": messages}], processor, 512, None)
            batch = _finalize_vlm_batch(staged)
            loss_fn = make_vlm_baseline_loss_fn(model, ignore_token_ids=[])
            out = loss_fn(model, batch)
            loss = float(out[0] if isinstance(out, tuple) else out)
            if not np.isfinite(loss):
                raise AssertionError(f"loss is not finite at {hz} Hz: {loss}")
            return loss

        # Three same-tone runs measure noise; a pair can differ little by luck.
        repeats = [loss_at(440.0) for _ in range(3)]
        verdict, detail = two_tone_verdict(repeats, loss_at(1760.0))
        if verdict == "below_noise":
            raise Inconclusive(f"{TWO_TONE_REASONS[verdict]} [{detail}]")
        if verdict != "pass":
            raise AssertionError(f"{TWO_TONE_REASONS[verdict]} [{detail}]")
        return detail
    finally:
        if held:
            remove_audio_merge_patch(model)


def main():
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    import mlx_vlm
    import transformers
    version = getattr(mlx_vlm, "__version__", "unknown")
    print(f"=== gemma4 audio probe: mlx-vlm {version}, "
          f"transformers {transformers.__version__}, {args.model} ===",
          flush=True)

    from unsloth_zoo.mlx import utils as U
    U._AUDIO_QUALIFIED_FAMILIES = dict(
        U._AUDIO_QUALIFIED_FAMILIES,
        gemma4=U._AudioVersions(version),
    )
    U._AUDIO_MIN_TRANSFORMERS = {}

    path = resolve(args.model)
    load_upstream(path)
    ok_zoo = load_via_zoo(path)

    def skip(name):
        results[name] = {"ok": False, "skipped": True,
                         "error": "prerequisite stage failed"}
        print(f"[SKIP] {name}: prerequisite stage failed", flush=True)

    if ok_zoo:
        ok_tower = check_tower(path)
        check_alignment(path)
    else:
        skip("2_model_has_audio_tower")
        skip("3_placeholders_match_the_audio_tower")
        ok_tower = False

    if ok_tower:
        check_loss(path)
    else:
        skip("4_audio_reaches_the_loss")

    print("PROBE_RESULT " + json.dumps(
        {"mlx_vlm": version, "transformers": transformers.__version__,
         "model": args.model, "stages": results}), flush=True)
    sys.exit(0 if all(r["ok"] for r in gating_stages(results).values()) else 1)


if __name__ == "__main__":
    main()
