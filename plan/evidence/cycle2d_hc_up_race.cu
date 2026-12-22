// Cycle-2 Stage D — the HC up edge's DEDICATED acquire stress (the Stage B residual: the up's
// one-thread __threadfence() is priced at 0.31 us/block = +0.7 % decode and was not shipped
// because the Stage B stress was not dedicated to this edge).
//
// The edge: the HC stream down kernel (512 CTAs) publishes the up's partials; the up kernel
// (256 CTAs) is its programmatic dependent. The up stages its FP8 weights (the x-independent
// preamble) BEFORE the acquire, so by the time its CTAs reach cudaGridDependencySynchronize()
// the producer has usually completed - the case where griddepcontrol.wait returns without an
// acquire, which is exactly why the tree's pdl.cuh carries the explicit gpu-scope fence.
//
// This harness is adversarial in four ways the Stage B one was not:
//   1. the spin sweep is centred on the up's own preamble window (250..8000 cycles), so the
//      producer finishes just before, at, and just after the consumer's wait;
//   2. a 256-CTA producer writes the partials (the real edge's shape), not one block;
//   3. 900 runs per form (the brief requires >= 240);
//   4. a sensitivity control: the same kernel with the acquire hoisted ahead of the weight
//      staging, so the consumer reads the producer's partials immediately after the wait. If
//      that form races, the fence is what saves the shipped form and removing it is unsafe in
//      principle, however quiet the shipped timing is.
//
// Build four binaries against the same source with -DHC_STREAM_HEADER=<header>:
//   shipped       the tree header (acquire after the staging, with the fence)
//   nofence       the tree header with `if (tid == 0) __threadfence();` removed
//   nostage-fence the control: acquire (with fence) hoisted before the staging
//   nostage-nofence the control: acquire (no fence) hoisted before the staging
//
// Usage: cycle2d_hc_up_race <label> [spins] [reps]
#include "core/device.h"
#include "core/tensor.h"
#include "ops/launcher/hyperconnection_math.cuh"

#ifndef HC_STREAM_HEADER
#error "define HC_STREAM_HEADER to the fp8_hc_stream.cuh to test"
#endif
#include HC_STREAM_HEADER

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace ninfer;
using Hc = ops::detail::hyperconnection::Hc2048;
using HcBf = __nv_bfloat16;

constexpr int kHidden = Hc::kHidden, kRank = Hc::kRank, kHyper = Hc::kHyper,
              kStreams = Hc::kStreams;
constexpr int kStride = kRank + 4, kFloats = kStreams * kStride;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define OK(expr) check((expr), #expr)

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float pattern(std::uint32_t key, float magnitude) {
    return static_cast<float>(static_cast<std::int32_t>(mix(key) % 2001U) - 1000) *
           (magnitude / 1000.0F);
}

std::uint16_t bf16_bits(float value) {
    __nv_bfloat16 b = __float2bfloat16_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    OK(cudaMalloc(&device, host.size() * sizeof(T)));
    OK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

// Producer: every CTA triggers the dependent at entry, spins, then writes its slice of the
// partials. With Blocks == 1 the whole array is written by one block (the Stage B shape); with
// Blocks == 256 each block writes 16 floats, which is the real down kernel's fan-out.
template <int Blocks>
__global__ void write_partials_kernel(const float* src, float* dst, int spin) {
    if (threadIdx.x == 0) ninfer::pdl::trigger_dependents();
    const long long start = clock64();
    while (clock64() - start < spin) {}
    const int chunk = (kFloats + Blocks - 1) / Blocks;
    const int begin = blockIdx.x * chunk;
    const int end   = min(kFloats, begin + chunk);
    for (int i = begin + static_cast<int>(threadIdx.x); i < end;
         i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

struct Fp8Object {
    std::uint8_t* payload = nullptr;
    std::size_t scale_off = 0;
};

Fp8Object make_fp8(int rows, int k, std::uint32_t seed, float span) {
    const std::size_t code_bytes = static_cast<std::size_t>(rows) * k;
    const std::size_t scale_off  = (code_bytes + 255U) / 256U * 256U;
    std::vector<std::uint8_t> payload(scale_off + static_cast<std::size_t>(rows) * 2, 0);
    for (int row = 0; row < rows; ++row) {
        const std::uint16_t scale_bits = bf16_bits(std::ldexp(1.0F, -5 + (row % 4)));
        std::memcpy(payload.data() + scale_off + static_cast<std::size_t>(row) * 2, &scale_bits,
                    2);
        for (int column = 0; column < k; ++column) {
            std::uint32_t state = mix(seed + static_cast<std::uint32_t>(row) * 131U +
                                      static_cast<std::uint32_t>(column));
            const float decade = static_cast<float>((state >> 4) & 0xffU) * (1.0F / 255.0F);
            float value        = span * std::pow(10.0F, -4.0F * decade);
            if (state & 1U) value = -value;
            payload[static_cast<std::size_t>(row) * k + column] = __nv_fp8_e4m3(value).__x;
        }
    }
    Fp8Object object;
    object.payload   = upload(payload);
    object.scale_off = scale_off;
    return object;
}

} // namespace

int main(int argc, char** argv) {
    const char* label = argc > 1 ? argv[1] : "shipped";
    int device        = 0;
    OK(cudaGetDevice(&device));

    std::vector<float> partials(kFloats);
    for (int i = 0; i < kFloats; ++i) partials[i] = pattern(11U + i, 0.5F);
    std::vector<std::uint16_t> down_scale_bits(kRank), up_scale_bits(kHyper), normalized_bits(kHyper),
        staged_bits(kHyper);
    for (int i = 0; i < kRank; ++i) down_scale_bits[i] = bf16_bits(std::ldexp(1.0F, -(i % 5)));
    for (int i = 0; i < kHyper; ++i) {
        up_scale_bits[i]   = bf16_bits(std::ldexp(1.0F, -(i % 6)));
        normalized_bits[i] = bf16_bits(pattern(101U + i, 1.0F));
        staged_bits[i]     = bf16_bits(pattern(211U + i, 0.75F));
    }
    const Fp8Object up = make_fp8(kHyper, kRank, 23U, 1.2F);

    float* d_partials_src = upload(partials);
    float* d_partials     = nullptr;
    OK(cudaMalloc(&d_partials, sizeof(float) * kFloats));
    auto* d_down_scales = upload(down_scale_bits);
    auto* d_up_scales   = upload(up_scale_bits);
    auto* d_normalized  = upload(normalized_bits);
    auto* d_staged      = upload(staged_bits);
    HcBf* d_block_input = nullptr;
    HcBf* d_next        = nullptr;
    HcBf* d_state       = nullptr;
    OK(cudaMalloc(&d_block_input, sizeof(HcBf) * kHidden));
    OK(cudaMalloc(&d_next, sizeof(HcBf) * kStreams));
    OK(cudaMalloc(&d_state, sizeof(HcBf) * kHyper));

    cudaStream_t stream = nullptr;
    OK(cudaStreamCreate(&stream));

    // Fence = the acquire form under test: true is the Stage B form, false the bare wait.
    const auto launch_up = [&]<bool Fence>(bool pdl) {
        if (pdl) {
            OK(pdl::launch_dependent(
                {dim3(256), dim3(256), 0, stream},
                ops::detail::flash_next::hc_up_stream_mma_kernel<Hc, true, Fence>, d_partials,
                reinterpret_cast<const HcBf*>(d_down_scales), up.payload,
                reinterpret_cast<const HcBf*>(up.payload + up.scale_off),
                reinterpret_cast<const HcBf*>(d_normalized), d_block_input, d_next,
                reinterpret_cast<const HcBf*>(d_staged), d_state));
        } else {
            ops::detail::flash_next::hc_up_stream_mma_kernel<Hc, true, Fence>
                <<<256, 256, 0, stream>>>(d_partials,
                                          reinterpret_cast<const HcBf*>(d_down_scales), up.payload,
                                          reinterpret_cast<const HcBf*>(up.payload + up.scale_off),
                                          reinterpret_cast<const HcBf*>(d_normalized),
                                          d_block_input, d_next,
                                          reinterpret_cast<const HcBf*>(d_staged), d_state);
            OK(cudaGetLastError());
        }
    };

    std::vector<std::uint16_t> ref_block(kHidden), ref_next(kStreams), ref_state(kHyper);
    write_partials_kernel<1><<<1, 256, 0, stream>>>(d_partials_src, d_partials, 0);
    OK(cudaStreamSynchronize(stream));
    launch_up.template operator()<true>(false);
    OK(cudaStreamSynchronize(stream));
    OK(cudaMemcpy(ref_block.data(), d_block_input, sizeof(HcBf) * kHidden,
                  cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(ref_next.data(), d_next, sizeof(HcBf) * kStreams, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(ref_state.data(), d_state, sizeof(HcBf) * kHyper, cudaMemcpyDeviceToHost));

    const int reps = argc > 3 ? std::atoi(argv[3]) : 60;
    const bool fence = argc > 2 ? std::atoi(argv[2]) != 0 : true;
    const int spins[] = {0,     250,   500,   1000,  1500,  2000,  2500, 3000,
                         3500,  4000,  5000,  6000,  8000,  12000, 24000};
    int mismatches = 0, runs = 0;
    for (const int blocks : {1, 256}) {
        for (const int spin : spins) {
            for (int rep = 0; rep < reps; ++rep) {
                OK(cudaMemsetAsync(d_partials, 0, sizeof(float) * kFloats, stream));
                if (blocks == 1)
                    write_partials_kernel<1><<<1, 256, 0, stream>>>(d_partials_src, d_partials,
                                                                   spin);
                else
                    write_partials_kernel<256>
                        <<<256, 64, 0, stream>>>(d_partials_src, d_partials, spin);
                if (fence) launch_up.template operator()<true>(true);
                else launch_up.template operator()<false>(true);
                OK(cudaStreamSynchronize(stream));
                std::vector<std::uint16_t> block(kHidden), next(kStreams), state(kHyper);
                OK(cudaMemcpy(block.data(), d_block_input, sizeof(HcBf) * kHidden,
                              cudaMemcpyDeviceToHost));
                OK(cudaMemcpy(next.data(), d_next, sizeof(HcBf) * kStreams,
                              cudaMemcpyDeviceToHost));
                OK(cudaMemcpy(state.data(), d_state, sizeof(HcBf) * kHyper,
                              cudaMemcpyDeviceToHost));
                ++runs;
                if (block != ref_block || next != ref_next || state != ref_state) {
                    ++mismatches;
                    if (mismatches <= 5) {
                        std::printf("mismatch producer_blocks=%d spin=%d rep=%d\n", blocks, spin,
                                    rep);
                    }
                }
            }
        }
    }
    std::printf("form=%s fence=%d up-edge acquire stress: %d runs, %d mismatches\n", label,
                fence ? 1 : 0, runs, mismatches);
    return mismatches == 0 ? 0 : 1;
}
