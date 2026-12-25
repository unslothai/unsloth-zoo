# Ascend PTO RMSNorm

Build this optional backend on Linux AArch64 in the same environment that runs Unsloth.
It provides a forward-only, width-2048 BF16 RMSNorm for frozen Qwen3 inference on
Ascend910_9362. It uses FP32 accumulation and rounds the normalized activations
to BF16 before multiplying by the BF16 weights. The reduction order for two
or three rows (the product of all leading dimensions) matches the distinct
FP32 mean used by eager RMSNorm on the tested stack.

The source build uses the CANN 8.5.0 toolkit, BiSheng targeting dav-c220-vec,
PyTorch 2.6.0, torch-npu 2.6.0.post3, CPython 3.11 and the PTO-ISA headers from
revision `2b190436a3462dbf511f2a96a0c84d98f2f6e46c`.
Install the matching torch and torch-npu packages plus setuptools and wheel first.
From the directory containing this README, build and install with

```bash
source /path/to/cann-8.5.0/set_env.sh
export PTO_ISA_ROOT=/path/to/pto-isa
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pip install --no-build-isolation --no-deps .
```

The host and device compilers default to C++17. If your PyTorch headers
require C++20, set `PTO_HOST_CXX_STANDARD=20` in the build environment
before installing. This setting accepts `17` or `20`. BiSheng still compiles
the device kernel with C++17. The supported hardware is unchanged.

The compiler uses `ASCEND_HOME_PATH` set by CANN. Systems with a separate build
sysroot may set `CXX` and `PTO_BUILD_SYSROOT`. Both runtime libraries ship in
the same platform wheel.

The callable `unsloth_pto_rmsnorm.rms_norm(x, weight, eps)` returns a fresh tensor
for the supported operator and `None` when a caller should use its native path.
Inputs must be contiguous BF16 tensors on the same NPU, in ND or NCHW storage,
zero storage offset and 32-byte alignment. The last dimension is 2048, with
1 through 98,304 rows, a frozen 2048-element weight, and positive epsilon up to
0.001. Call with gradient recording disabled. Device submission failures propagate.

For Qwen3 inference already running in eager mode, set both variables before
importing Unsloth:

```bash
export UNSLOTH_COMPILE_DISABLE=1
export UNSLOTH_PTO_RMSNORM=1
```

Load the frozen model with `FastModel.from_pretrained`, use `model.eval()`, and
make the inference call inside `torch.inference_mode()`. The optional operator
overrides eligible RMSNorm calls. Compiled inference uses the original forward
because the compiler can fuse the BF16 rounding with the weight multiplication.

To exercise the installed wheel on the supported device, run
`python -m pytest --import-mode=importlib -q contrib/ascend-pto-rmsnorm/tests`
from the Zoo repository root.
