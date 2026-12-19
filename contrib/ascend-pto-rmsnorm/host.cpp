#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <cstring>

extern "C" int launch_rmsnorm(void*, void*, void*, void*, uint32_t, float);

namespace {
bool supported(const at::Tensor& t) {
    if (t.layout() != at::kStrided || t.scalar_type() != at::kBFloat16 ||
        !t.is_contiguous() || !t.has_storage() || t.storage_offset() != 0 ||
        t.is_neg() || t.is_conj() ||
        t.storage().nbytes() < static_cast<size_t>(t.numel()) * sizeof(uint16_t))
        return false;
    const auto format = at_npu::native::get_npu_format(t);
    return (format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW) &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0;
}

std::optional<at::Tensor> rms_norm(const at::Tensor& x, const at::Tensor& weight, double eps) {
    if (x.device().type() != c10::DeviceType::PrivateUse1 || x.device() != weight.device() ||
        x.dim() == 0 || x.size(-1) != 2048 || weight.sizes() != at::IntArrayRef({2048}) ||
        x.numel() == 0 || x.numel() / 2048 > 98304 || weight.requires_grad() ||
        at::GradMode::is_enabled() || !(static_cast<float>(eps) > 0 && eps <= 0.001))
        return std::nullopt;
    // no_grad allows forward AD. Delegate dual inputs to the original operation.
    if (!c10::InferenceMode::is_enabled() &&
        (torch::autograd::isFwGradDefined(x) || torch::autograd::isFwGradDefined(weight)))
        return std::nullopt;
    c10::DeviceGuard guard(x.device());
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::strcmp(soc, "Ascend910_9362") != 0 ||
        !supported(x) || !supported(weight))
        return std::nullopt;

    const auto stream = c10_npu::getCurrentNPUStream(x.device().index());
    if (stream.isSyncLaunchStream()) return std::nullopt;
    auto handle = stream.stream(false);
    if (handle == nullptr) return std::nullopt;
    auto out = at::empty_like(x);
    if (!supported(out)) return std::nullopt;
    // Register cross-stream use on the caller. The queue callback must not
    // wait for the caching allocator while the caller waits for queue space.
    x.record_stream(stream.unwrap());
    weight.record_stream(stream.unwrap());
    // Retain the tensors until submission on the consumer stream.
    at_npu::native::OpCommand::RunOpApi("UnslothPTORMSNorm", [=]() {
        return launch_rmsnorm(handle, x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                              static_cast<uint32_t>(x.numel() / 2048), static_cast<float>(eps));
    });
    return out;
}
}  // namespace

TORCH_LIBRARY(unsloth_pto_rmsnorm, m) {
    m.def("forward(Tensor x, Tensor weight, float eps) -> Tensor?");
}
TORCH_LIBRARY_IMPL(unsloth_pto_rmsnorm, PrivateUse1, m) {
    m.impl("forward", &rms_norm);
}
