#include <pto/pto-inst.hpp>
#include "runtime/rt.h"
#include <algorithm>
#include <cstdint>

namespace {
using namespace pto;
constexpr uint32_t width = 2048;

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__)
template <unsigned int N>
AICORE inline void fold_square(unsigned int offset) {
    if constexpr (N > 64) {
        using Half = Tile<TileType::Vec, float, 1, N / 2, BLayout::RowMajor, 1, N / 2>;
        Half left, right;
        TASSIGN(left, offset);
        TASSIGN(right, offset + (N / 2) * sizeof(float));
        TADD(left, left, right);
        pipe_barrier(PIPE_V);
        fold_square<N / 2>(offset);
    }
}

// On the tested A3 stack, eager mean reduces two- and three-row inputs
// in 56-column groups. Fold partials 32..36 into 0..4, then sum even
// partials and odd partials separately before the final addition.
template <unsigned Offset, unsigned Limit, class Output>
AICORE inline void sum_short_rows(Output& sum) {
    constexpr unsigned groups = 40;  // 37 partials padded to a full 32-byte block.
    constexpr unsigned cols = 56;
    constexpr unsigned bytes = groups * cols * sizeof(float);
    constexpr unsigned partials = Offset + 2 * bytes;
    constexpr unsigned pad = groups * cols - width;
    // The normalized output tile is unused until after the reduction.
    static_assert(partials + groups * sizeof(float) <= Limit);
    using Chunks = Tile<TileType::Vec, float, groups, cols, BLayout::RowMajor, groups, cols>;
    using Sums = Tile<TileType::Vec, float, groups, 1, BLayout::ColMajor, groups, 1>;
    using Pad = Tile<TileType::Vec, float, 1, pad, BLayout::RowMajor, 1, pad>;
    using Block = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8>;
    using Half = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, 32>;
    Pad zero;
    Chunks chunks, scratch;
    Sums sums;
    Block head, tail;
    Half folded, even, odd, work;
    TASSIGN(zero, Offset + width * sizeof(float));
    TEXPANDS(zero, 0.0f);
    pipe_barrier(PIPE_V);
    TASSIGN(chunks, Offset);
    TASSIGN(scratch, Offset + bytes);
    TASSIGN(sums, partials);
    TROWSUM(sums, chunks, scratch);
    pipe_barrier(PIPE_V);
    TASSIGN(head, partials);
    TASSIGN(tail, partials + 32 * sizeof(float));
    TADD(head, head, tail);
    pipe_barrier(PIPE_V);
    TASSIGN(folded, partials);
    // Each alternating mask selects 16 elements. Store them consecutively.
    TASSIGN(even, Offset);
    TASSIGN(odd, Offset + 16 * sizeof(float));
    TASSIGN(work, Offset + bytes);
    TGATHER<Half, Half, MaskPattern::P0101>(even, folded);
    pipe_barrier(PIPE_V);
    TGATHER<Half, Half, MaskPattern::P1010>(odd, folded);
    pipe_barrier(PIPE_V);
    TROWSUM(sum, even, work);
}

AICORE inline void norm_row(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                            __gm__ bfloat16_t* out, float epsilon, uint32_t rows) {
    using BF = Tile<TileType::Vec, bfloat16_t, 1, width, BLayout::RowMajor, 1, width>;
    using FP = Tile<TileType::Vec, float, 1, width, BLayout::RowMajor, 1, width>;
    using Row = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
    using Col = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, 1, 1>;
    using Global = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, width>,
                                Stride<width, width, width, width, 1>>;
    constexpr unsigned bf = width * sizeof(bfloat16_t);
    constexpr unsigned fp = width * sizeof(float);
    constexpr unsigned scalars = 3 * bf + 5 * fp;
    BF bx, bw, result;
    FP fx, fw, square, normalized;
    Row sum, inverse, one;
    Col sum_column, inverse_column;
    TASSIGN(bx, 0);
    TASSIGN(bw, bf);
    TASSIGN(result, 2 * bf);
    TASSIGN(fx, 3 * bf);
    TASSIGN(fw, 3 * bf + fp);
    TASSIGN(square, 3 * bf + 2 * fp);
    TASSIGN(normalized, 3 * bf + 4 * fp);
    TASSIGN(sum, scalars);
    TASSIGN(sum_column, scalars);
    TASSIGN(inverse, scalars + 32);
    TASSIGN(inverse_column, scalars + 32);
    TASSIGN(one, scalars + 64);

    Global input(x), weights(weight), output(out);
    TLOAD(bx, input);
    TLOAD(bw, weights);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(fx, bx, RoundMode::CAST_NONE);
    TCVT(fw, bw, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TMUL(square, fx, fx);
    pipe_barrier(PIPE_V);
    // Match the reduction order of eager BF16 RMSNorm for width 2048.
    // Different FP32 association can move a result across a BF16 midpoint.
    TMULS(square, square, 1.0f / width);
    pipe_barrier(PIPE_V);
    constexpr unsigned square_offset = 3 * bf + 2 * fp;
    if (rows == 2 || rows == 3) {
        sum_short_rows<square_offset, scalars>(sum_column);
    } else {
        fold_square<width>(square_offset);
        using Lanes = Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 64>;
        Lanes lanes, tmp;
        TASSIGN(lanes, square_offset);
        TASSIGN(tmp, square_offset + fp);
        TROWSUM(sum_column, lanes, tmp);
    }
    pipe_barrier(PIPE_V);
    TADDS(sum, sum, epsilon);
    pipe_barrier(PIPE_V);
    TSQRT(sum, sum);
    pipe_barrier(PIPE_V);
    TEXPANDS(one, 1.0f);
    pipe_barrier(PIPE_V);
    TDIV(inverse, one, sum);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(normalized, fx, inverse_column);
    pipe_barrier(PIPE_V);
    // Qwen3 converts the normalized activations to BF16 before weighting them.
    TCVT(result, normalized, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(normalized, result, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TMUL(normalized, normalized, fw);
    pipe_barrier(PIPE_V);
    TCVT(result, normalized, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(output, result);
    pipe_barrier(PIPE_ALL);
}
#endif

__global__ AICORE void rmsnorm(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight,
                               __gm__ bfloat16_t* out, uint32_t rows, uint32_t blocks,
                               float epsilon) {
#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__)
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(uint64_t(-1), uint64_t(-1));
    for (uint32_t row = get_block_idx(); row < rows; row += blocks) {
        const uint64_t offset = uint64_t(row) * width;
        norm_row(x + offset, weight, out + offset, epsilon, rows);
    }
#endif
}
}  // namespace

extern "C" int launch_rmsnorm(void* stream, void* x, void* weight, void* out,
                              uint32_t rows, float epsilon) {
    const uint32_t blocks = std::min(rows, 40u);
    rmsnorm<<<blocks, nullptr, stream>>>(static_cast<bfloat16_t*>(x),
                                        static_cast<bfloat16_t*>(weight),
                                        static_cast<bfloat16_t*>(out), rows, blocks, epsilon);
    return rtPeekAtLastError(RT_THREAD_LEVEL);
}
