#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include <cstring>

extern "C" int launch_rope(void*, void*, void*, void*, void*, void*, void*, uint32_t,
                           uint32_t, uint32_t, uint32_t, uint32_t);

namespace {
using at::Tensor;
bool supported(const Tensor& t) {
    if (t.scalar_type() != at::kBFloat16 || t.layout() != at::kStrided ||
        !t.is_contiguous() || !t.has_storage() || t.storage_offset() != 0 ||
        t.is_neg() || t.is_conj() ||
        t.storage().nbytes() < static_cast<size_t>(t.numel()) * sizeof(uint16_t))
        return false;
    const auto fmt = at_npu::native::get_npu_format(t);
    return (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW) &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 32 == 0;
}

std::vector<Tensor> apply_rope(const Tensor& q, const Tensor& k, const Tensor& cos,
                               const Tensor& sin) {
    if (q.device().type() != c10::DeviceType::PrivateUse1 || k.device() != q.device() ||
        cos.device() != q.device() || sin.device() != q.device() || at::GradMode::is_enabled() ||
        q.dim() != 4 || k.dim() != 4 || cos.dim() != 3 || sin.sizes() != cos.sizes())
        return {};
    const auto batch = q.size(0), heads = q.size(1), kv_heads = k.size(1), dim = q.size(3);
    if (batch < 1 || batch > 4 || heads < 1 || heads > 32 || kv_heads < 1 || kv_heads > heads ||
        heads % kv_heads != 0 || (dim != 64 && dim != 128) || q.size(2) != 1 ||
        k.sizes() != at::IntArrayRef({batch, kv_heads, 1, dim}) ||
        (cos.size(0) != batch && cos.size(0) != 1) || cos.size(1) != 1 || cos.size(2) != dim)
        return {};

    // no_grad allows forward AD. Delegate dual inputs to the original operation.
    if (!c10::InferenceMode::is_enabled() &&
        (torch::autograd::isFwGradDefined(q) || torch::autograd::isFwGradDefined(k) ||
         torch::autograd::isFwGradDefined(cos) || torch::autograd::isFwGradDefined(sin)))
        return {};
    c10::DeviceGuard guard(q.device());
    const char* soc = aclrtGetSocName();
    if (!soc || std::strcmp(soc, "Ascend910_9362") != 0 ||
        !supported(q) || !supported(k) || !supported(cos) || !supported(sin))
        return {};
    const auto stream = c10_npu::getCurrentNPUStream(q.device().index());
    if (stream.isSyncLaunchStream()) return {};
    auto handle = stream.stream(false);
    if (!handle) return {};
    auto out_q = at::empty_like(q), out_k = at::empty_like(k);
    if (!supported(out_q) || !supported(out_k)) return {};

    // Register the consumer before queueing, and retain tensors through submission.
    for (const Tensor* t : {&q, &k, &cos, &sin}) t->record_stream(stream.unwrap());
    at_npu::native::OpCommand::RunOpApi("UnslothPTORoPE", [=]() {
        return launch_rope(handle, q.data_ptr(), k.data_ptr(), cos.data_ptr(), sin.data_ptr(),
                           out_q.data_ptr(), out_k.data_ptr(), batch, heads, kv_heads,
                           dim, cos.size(0));
    });
    return {out_q, out_k};
}
}  // namespace

TORCH_LIBRARY(unsloth_pto_rope, m) {
    m.def("forward(Tensor q, Tensor k, Tensor cos, Tensor sin) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(unsloth_pto_rope, PrivateUse1, m) {
    m.impl("forward", &apply_rope);
}
