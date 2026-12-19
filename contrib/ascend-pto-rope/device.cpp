// Fused query/key rotary embedding for a single BF16 decode position.
#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include <algorithm>
#include <cstdint>

namespace {
using namespace pto;
using BF16 = bfloat16_t;

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__)
template <unsigned D>
AICORE inline void rotate(__gm__ BF16* x, __gm__ BF16* cos, __gm__ BF16* sin,
                          __gm__ BF16* output) {
    using BF = Tile<TileType::Vec, BF16, 1, D, BLayout::RowMajor, 1, D>;
    using FP = Tile<TileType::Vec, float, 1, D, BLayout::RowMajor, 1, D>;
    using Half = Tile<TileType::Vec, float, 1, D / 2, BLayout::RowMajor, 1, D / 2>;
    using Global = GlobalTensor<BF16, Shape<1, 1, 1, 1, D>, Stride<D, D, D, D, 1>>;
    constexpr unsigned b = D * sizeof(BF16), f = D * sizeof(float);
    BF bx, bc, bs, first, second;
    FP fx, fc, fs, rotated, a, r;
    Half left, right, neg_right, copy_left;
    TASSIGN(bx, 0);
    TASSIGN(bc, b);
    TASSIGN(bs, 2 * b);
    TASSIGN(first, 3 * b);
    TASSIGN(second, 4 * b);
    TASSIGN(fx, 5 * b);
    TASSIGN(fc, 5 * b + f);
    TASSIGN(fs, 5 * b + 2 * f);
    TASSIGN(rotated, 5 * b + 3 * f);
    TASSIGN(a, 5 * b + 4 * f);
    TASSIGN(r, 5 * b + 5 * f);
    TASSIGN(left, 5 * b);
    TASSIGN(right, 5 * b + f / 2);
    TASSIGN(neg_right, 5 * b + 3 * f);
    TASSIGN(copy_left, 5 * b + 3 * f + f / 2);
    Global input(x), cosine(cos), sine(sin), result(output);
    TLOAD(bx, input);
    TLOAD(bc, cosine);
    TLOAD(bs, sine);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(fx, bx, RoundMode::CAST_NONE);
    TCVT(fc, bc, RoundMode::CAST_NONE);
    TCVT(fs, bs, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);

    // Match rotate_half(x) = cat((-x[..., D/2:], x[..., :D/2])).
    TMULS(neg_right, right, -1.0f);
    TMULS(copy_left, left, 1.0f);
    TMUL(a, fx, fc);
    pipe_barrier(PIPE_V);
    TMUL(r, rotated, fs);
    pipe_barrier(PIPE_V);

    // Eager BF16 rounds each product before adding the two terms.
    TCVT(first, a, RoundMode::CAST_RINT);
    TCVT(second, r, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(a, first, RoundMode::CAST_NONE);
    TCVT(r, second, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TADD(a, a, r);
    pipe_barrier(PIPE_V);
    TCVT(first, a, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(result, first);
    pipe_barrier(PIPE_ALL);
}
#endif

template <unsigned D>
__global__ AICORE void rope_kernel(__gm__ BF16* q, __gm__ BF16* k, __gm__ BF16* cos,
                                   __gm__ BF16* sin, __gm__ BF16* out_q, __gm__ BF16* out_k,
                                   uint32_t batch, uint32_t heads, uint32_t kv_heads,
                                   uint32_t angle_batch, uint32_t blocks) {
#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__)
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    const uint32_t queries = batch * heads;
    for (uint32_t row = get_block_idx(); row < queries + batch * kv_heads; row += blocks) {
        const bool key = row >= queries;
        const uint32_t index = key ? row - queries : row;
        const uint32_t example = angle_batch == 1 ? 0 : index / (key ? kv_heads : heads);
        rotate<D>((key ? k : q) + index * D, cos + example * D, sin + example * D,
                  (key ? out_k : out_q) + index * D);
    }
#endif
}
}  // namespace

extern "C" int launch_rope(void* stream, void* q, void* k, void* cos, void* sin,
                           void* out_q, void* out_k, uint32_t batch, uint32_t heads,
                           uint32_t kv_heads, uint32_t dim, uint32_t angle_batch) {
    const uint32_t blocks = std::min(40u, batch * (heads + kv_heads));
    if (dim == 128) {
        rope_kernel<128><<<blocks, nullptr, stream>>>(
            (BF16*)q, (BF16*)k, (BF16*)cos, (BF16*)sin, (BF16*)out_q, (BF16*)out_k,
            batch, heads, kv_heads, angle_batch, blocks);
    } else {
        rope_kernel<64><<<blocks, nullptr, stream>>>(
            (BF16*)q, (BF16*)k, (BF16*)cos, (BF16*)sin, (BF16*)out_q, (BF16*)out_k,
            batch, heads, kv_heads, angle_batch, blocks);
    }
    return rtPeekAtLastError(RT_THREAD_LEVEL);
}
