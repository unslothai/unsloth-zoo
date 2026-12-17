# Optional Ascend PTO rotary embedding for eager decode

This separate extension computes split-half rotary embeddings for Q and K in
one launch. It reads the supplied cosine and sine values, rounds each product
to BF16 before the addition, and returns fresh Q and K tensors. It does not
update a KV cache or change the attention or sampling implementation.

## Build and test

The tested environment is Linux AArch64, Python 3.11, CANN 8.5.0,
Ascend910_9362, PyTorch 2.6.0, torch-npu 2.6.0.post3, Transformers 4.56.2
and PTO-ISA at `2b190436a3462dbf511f2a96a0c84d98f2f6e46c`. Install the matching
torch and torch-npu packages, setuptools and wheel beforehand. From the
Unsloth Zoo repository root, build and test the extension with

```bash
source /path/to/cann-8.5.0/set_env.sh
export PTO_ISA_ROOT=/path/to/pto-isa
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pip install --no-build-isolation --no-deps ./contrib/ascend-pto-rope
python -m pytest --import-mode=importlib -q contrib/ascend-pto-rope/tests
```

The host and device compilers default to C++17. If your PyTorch headers
require C++20, set `PTO_HOST_CXX_STANDARD=20` in the build environment
before installing. This setting accepts `17` or `20`. BiSheng still compiles
the device kernel with C++17. The supported hardware is unchanged.

CANN sets `ASCEND_HOME_PATH`. If the build uses a separate sysroot, set
`CXX` and `PTO_BUILD_SYSROOT` before installation. The wheel contains both
the host and device libraries. Installing Zoo alone does not build them.

## Use with Unsloth

For a model already using eager inference, set these before importing Unsloth
in a fresh process.

```bash
export UNSLOTH_COMPILE_DISABLE=1
export UNSLOTH_PTO_ROPE=1
```

Load a BF16 Qwen3, Qwen2.5 or Llama-family model with
`FastModel.from_pretrained`, call `model.eval()`, and run `model.generate`
inside `torch.inference_mode()`. The patch applies only to compatible
`apply_rotary_pos_emb` helpers with `unsqueeze_dim=1` and no explicit
position IDs. It leaves multi-token prefill, training, and unsupported
calls on the original function. The default is off. Unset `UNSLOTH_PTO_ROPE`
and start a fresh process to disable it.

For Transformers builds that wrap RoPE with `kernels`, the patch targets
only the recognized Python fallback. A kernel selected for an individual
attention layer still takes precedence. Unknown wrappers are left intact.

## Tensor contract

Under disabled gradient recording, `unsloth_pto_rope.try_rope(q, k, cos, sin)`
returns a pair of tensors for the supported case and `None` for an unsupported
tensor configuration. Use plain, contiguous BF16 tensors on the same supported
NPU in ND or NCHW format, with zero storage offset and 32-byte alignment.

| Tensor | Shape |
| --- | --- |
| Query | `[B, H, 1, D]` |
| Key | `[B, K, 1, D]` |
| Cosine and sine | Both `[B, 1, D]` or both `[1, 1, D]` |

The batch size is 1 through 4. The head dimension is 64 or 128.
The query head count is at most 32 and must be a positive multiple of the
key head count. Device submission failures propagate to the caller.
