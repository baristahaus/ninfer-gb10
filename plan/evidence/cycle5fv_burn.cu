// The cycle-5fv heat-soak burn: saturates DRAM bandwidth + SMs so the DVFS/thermal state
// moves; used to exercise the fence stress under a hot, power-throttled clock regime
// (clock locking needs root on this box). Usage: c5fv_burn <seconds>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__global__ void burn_kernel(const std::uint32_t* __restrict__ src, std::size_t words,
                            std::uint32_t* __restrict__ sink, long long deadline) {
    std::uint32_t acc = 0;
    const long long start = clock64();
    while (clock64() - start < deadline) {
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
             i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
            acc = acc * 1664525U + src[i];
        }
    }
    if (acc == 0xdeadbeefU) *sink = acc;
}

int main(int argc, char** argv) {
    int seconds = argc > 1 ? std::atoi(argv[1]) : 240;
    std::size_t words = static_cast<std::size_t>(1024) * 1024 * 1024 / 4; // 1 GiB
    std::uint32_t* src = nullptr;
    std::uint32_t* sink = nullptr;
    cudaMalloc(&src, words * 4);
    cudaMalloc(&sink, 4);
    cudaMemset(src, 0x5a, words * 4);
    // ~1.4e6 cycles at 2.5 GHz ≈ 0.6 ms per deadline slice; kernel exits when the sum of
    // slices exceeds the budget. Run one persistent kernel per ~1 s, `seconds` times.
    for (int i = 0; i < seconds; ++i) {
        burn_kernel<<<170 * 8, 256>>>(src, words, sink, 1400000LL * 1600LL);
        cudaDeviceSynchronize();
        if (i % 20 == 0) std::fprintf(stderr, "burn %d/%d\n", i, seconds);
    }
    std::printf("BURN_DONE\n");
    return 0;
}
