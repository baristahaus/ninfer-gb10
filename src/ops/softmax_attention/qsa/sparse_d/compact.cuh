#pragma once

#include "ops/softmax_attention/qsa/sparse_d/cache.cuh"
#include "ops/softmax_attention/kernels/softmax.cuh"

namespace ninfer::ops::detail::qsa::split_d {

// QK is K*Q^T and PV is V^T*P. The eight MMA columns are query heads.
template <class Geometry>
struct SparseGqaCompactHeads {
    static constexpr int columns = 8;
    static constexpr int packets = (Geometry::ratio + columns - 1) / columns;
    static_assert(Geometry::ratio % packets == 0);
    static constexpr int heads_per_packet = Geometry::ratio / packets;

    template <int Warps>
    static constexpr int queries = Warps / packets;
};

__device__ __forceinline__ float sparse_gqa_key_max(float x) {
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, delta));
    return x;
}

__device__ __forceinline__ float sparse_gqa_key_sum(float x) {
#pragma unroll
    for (int delta = 4; delta <= 16; delta *= 2) x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

template <int Tiles>
__device__ __forceinline__ void
compact_probabilities(float (&score)[Tiles][4], OnlineSoftmaxRow (&state)[2], float (&alpha)[2],
                      unsigned (&pf)[Tiles][2], int key_begin, int position) {
    constexpr float scale = kLog2E / 16;
    const int lane = threadIdx.x % 32, gid = lane / 4, lid = lane % 4;
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ordinal = key_begin + n * 16 + gid + (j / 2) * 8;
            if (ordinal > position) score[n][j] = -CUDART_INF_F;
            maximum[j % 2] = fmaxf(maximum[j % 2], score[n][j]);
        }
    }
    alpha[0] = state[0].update(sparse_gqa_key_max(maximum[0]), scale);
    alpha[1] = state[1].update(sparse_gqa_key_max(maximum[1]), scale);
    float tile_sum[2]{};
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
        float p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = state[j % 2].probability(score[n][j], scale);
            tile_sum[j % 2] += p[j];
        }
        const unsigned packed[2] = {pack_f16x2(p[0], p[1]), pack_f16x2(p[2], p[3])};
        const int source         = lid * 8 + gid / 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned lo = __shfl_sync(0xffffffffu, packed[j], source);
            const unsigned hi = __shfl_sync(0xffffffffu, packed[j], source + 4);
            pf[n][j]          = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
        }
    }
    state[0].accumulate(alpha[0], tile_sum[0]);
    state[1].accumulate(alpha[1], tile_sum[1]);
}

} // namespace ninfer::ops::detail::qsa::split_d
