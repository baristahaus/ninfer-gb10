// Cycle-5 fence verification — the HC up edge's PERTURBED acquire stress
// (plan/briefs/cycle5-fence-verify.md; the hypothesis is the 1214 review's finding #4:
// the bare cudaGridDependencySynchronize is unsafe on the completed-producer fast path).
//
// Upgrades over plan/evidence/cycle2d_hc_up_race.cu (the 7200-run same-timing stress):
//   1. The producer now writes ALL THREE producer-owned arrays the real down kernel
//      publishes and the up kernel reads after the wait (partials, normalized, staged),
//      each memset-wiped before every run — a stale read lands as zeros and is bitwise
//      visible in block_input / next_injection / state.
//   2. A tiny 1x32 producer shape (the October D2->D3a race's shape) joins 1x256 and
//      the real 256x64 fan-out.
//   3. A host-side consumer-launch delay sweep (0..200 us): the consumer's CTAs are
//      dispatched AFTER the producer completed — the completed-producer fast path the
//      original harness never forced.
//   4. A concurrent second-stream L2-eviction stream (the anomaly study's method,
//      plan/briefs/moe-inmodel-anomaly.md) — evicts the race buffers from L2 and drives
//      the DVFS clock down while the pair runs. Also the clock-variation arm: lockable
//      clocks need root on this box (nvidia-smi -lgc is permission-denied), so the
//      throttle variation is cold/hot arms + under-load DVFS + sampled clocks.
//   5. Graph / eager / mix launch modes (the real edge is graph-captured), and the
//      runner runs CUDA_LAUNCH_BLOCKING=1 arms — every launch completes before the next
//      is issued, the pure fast path in every run.
//   6. A nowait positive control (a pdl-dependent reader with NO wait) proving the
//      harness's detection power on this GPU/driver; and a wait control.
//
// Build (sm_120a, this box):
//   /opt/cuda/bin/nvcc -O3 -std=c++20 -gencode arch=compute_120a,code=sm_120a \
//     -I<tree>/include -I<tree>/src \
//     -DHC_STREAM_HEADER='"<tree>/src/ops/linear/projection/fp8/fp8_hc_stream.cuh"' \
//     -o /tmp/c5fv_stress cycle5fv_hc_up_stress.cu
//
// usage: cycle5fv_hc_up_stress <form> <reps-per-cell> [mode] [delay_us]
//   form: bare | fence | nowait | waitctl     (the up kernel's Fence template, or the reader controls)
//   mode: eager | graph | mix                 (default eager; delay applies to eager/mix)
//   env FV_EVICT_MB=<mb>        concurrent evictor traffic on a second stream (default off)
//   env FV_EVICT_PASSES=<n>     evictor launches per run (default 2)
//   env FV_SHAPES=1,256,tiny    producer shapes (default all)
//   env FV_SPINS=a,b,...        producer spin cycles (default the c2d-centred sweep)
// Prints one line per mismatch and a final RESULT line; exit 1 on any mismatch.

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

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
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

// The producer: triggers the dependent at entry, spins, then writes its slices of ALL
// producer-owned arrays (partials, normalized, staged) — the real down kernel's publish set.
// With Blocks == 1 the arrays are written by one 256-thread block (the Stage B shape); with
// Blocks == 256 each block writes kFloats/256 floats (the real 512-CTA fan-out's shape);
// with Blocks == 0 a single 32-thread block writes everything (the October D2 shape: the
// shortest possible producer, maximal completed-before-the-wait probability).
template <int Blocks>
__global__ void write_publish_kernel(const float* partials_src, const HcBf* normalized_src,
                                     const HcBf* staged_src, float* partials, HcBf* normalized,
                                     HcBf* staged, int spin) {
    if (threadIdx.x == 0) ninfer::pdl::trigger_dependents();
    const long long start = clock64();
    while (clock64() - start < spin) {}
    if constexpr (Blocks == 0) {
        if (threadIdx.x < 32) {
            for (int i = threadIdx.x; i < kFloats; i += 32) partials[i] = partials_src[i];
            for (int i = threadIdx.x; i < kHyper; i += 32) normalized[i] = normalized_src[i];
            for (int i = threadIdx.x; i < kHyper; i += 32) staged[i] = staged_src[i];
        }
    } else {
        constexpr int kChunks = (Blocks == 1) ? 1 : Blocks;
        constexpr int kChunkF = (kFloats + kChunks - 1) / kChunks;
        constexpr int kChunkH = (kHyper + kChunks - 1) / kChunks;
        const int beginF = blockIdx.x * kChunkF;
        const int endF   = min(kFloats, beginF + kChunkF);
        for (int i = beginF + static_cast<int>(threadIdx.x); i < endF;
             i += static_cast<int>(blockDim.x)) {
            partials[i] = partials_src[i];
        }
        const int beginH = blockIdx.x * kChunkH;
        const int endH   = min(kHyper, beginH + kChunkH);
        for (int i = beginH + static_cast<int>(threadIdx.x); i < endH;
             i += static_cast<int>(blockDim.x)) {
            normalized[i] = normalized_src[i];
            staged[i]     = staged_src[i];
        }
    }
}

// The positive controls: a pdl-dependent reader that reduces all three published arrays into
// one checksum word. waitctl waits first; nowait reads immediately (the missing-acquire
// detection canary — the stage-4 parent-tree control's role).
__global__ void reader_kernel(const float* partials, const HcBf* normalized, const HcBf* staged,
                              bool do_wait, unsigned long long* out) {
    if (do_wait) cudaGridDependencySynchronize();
    unsigned long long acc = 2166136261ULL;
    for (int i = 0; i < kFloats; ++i) {
        acc = acc * 1099511628211ULL + __float_as_uint(partials[i]);
    }
    for (int i = 0; i < kHyper; ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, &normalized[i], 2);
        acc = acc * 1099511628211ULL + bits;
        std::memcpy(&bits, &staged[i], 2);
        acc = acc * 1099511628211ULL + bits;
    }
    *out = acc;
}

// The L2-eviction stream (the anomaly study's cadence): streams a large buffer through the
// L2, evicting the race buffers, and drives the DVFS clock down while the pair runs.
__global__ void evict_kernel(const std::uint32_t* src, std::size_t words, std::uint32_t* sink) {
    std::uint32_t acc = 0;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        acc ^= src[i];
    }
    if (acc == 0xdeadbeefU) *sink = acc; // never true for the uploaded pattern; defeats DCE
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

struct Outputs {
    std::vector<std::uint16_t> block;
    std::vector<std::uint16_t> next;
    std::vector<std::uint16_t> state;
    bool operator==(const Outputs& other) const {
        return block == other.block && next == other.next && state == other.state;
    }
};

void copy_outputs(const HcBf* d_block, const HcBf* d_next, const HcBf* d_state, Outputs& out) {
    out.block.resize(kHidden);
    out.next.resize(kStreams);
    out.state.resize(kHyper);
    OK(cudaMemcpy(out.block.data(), d_block, sizeof(HcBf) * kHidden, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(out.next.data(), d_next, sizeof(HcBf) * kStreams, cudaMemcpyDeviceToHost));
    OK(cudaMemcpy(out.state.data(), d_state, sizeof(HcBf) * kHyper, cudaMemcpyDeviceToHost));
}

} // namespace

int main(int argc, char** argv) {
    const std::string form = argc > 1 ? argv[1] : "bare";
    const int reps         = argc > 2 ? std::atoi(argv[2]) : 60;
    const std::string mode = argc > 3 ? argv[3] : "eager";
    const int delay_us     = argc > 4 ? std::atoi(argv[4]) : 0;
    const bool evict       = std::getenv("FV_EVICT_MB") != nullptr;
    const int evict_mb     = evict ? std::atoi(std::getenv("FV_EVICT_MB")) : 0;
    const int evict_passes = std::getenv("FV_EVICT_PASSES") ? std::atoi(std::getenv("FV_EVICT_PASSES")) : 2;

    std::vector<int> shapes;
    if (const char* s = std::getenv("FV_SHAPES")) {
        std::string token;
        for (char c : std::string(s) + ",") {
            if (c == ',') {
                if (token == "1") shapes.push_back(1);
                if (token == "256") shapes.push_back(256);
                if (token == "tiny") shapes.push_back(0);
                token.clear();
            } else {
                token += c;
            }
        }
    } else {
        shapes = {1, 256, 0};
    }
    std::vector<int> spins;
    if (const char* s = std::getenv("FV_SPINS")) {
        std::string token;
        for (char c : std::string(s) + ",") {
            if (c == ',') {
                if (!token.empty()) spins.push_back(std::atoi(token.c_str()));
                token.clear();
            } else {
                token += c;
            }
        }
    } else {
        spins = {0, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000, 12000, 24000};
    }

    int device = 0;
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

    float* d_partials_src   = upload(partials);
    HcBf* d_normalized_src  = reinterpret_cast<HcBf*>(upload(normalized_bits));
    HcBf* d_staged_src      = reinterpret_cast<HcBf*>(upload(staged_bits));
    float* d_partials       = nullptr;
    HcBf* d_normalized      = nullptr;
    HcBf* d_staged          = nullptr;
    OK(cudaMalloc(&d_partials, sizeof(float) * kFloats));
    OK(cudaMalloc(&d_normalized, sizeof(HcBf) * kHyper));
    OK(cudaMalloc(&d_staged, sizeof(HcBf) * kHyper));
    auto* d_down_scales = upload(down_scale_bits);
    auto* d_up_scales   = upload(up_scale_bits);
    HcBf* d_block_input = nullptr;
    HcBf* d_next        = nullptr;
    HcBf* d_state       = nullptr;
    OK(cudaMalloc(&d_block_input, sizeof(HcBf) * kHidden));
    OK(cudaMalloc(&d_next, sizeof(HcBf) * kStreams));
    OK(cudaMalloc(&d_state, sizeof(HcBf) * kHyper));
    unsigned long long* d_reader = nullptr;
    OK(cudaMalloc(&d_reader, sizeof(unsigned long long)));

    // The concurrent evictor's buffer.
    std::uint32_t* d_evict_src = nullptr;
    std::uint32_t* d_evict_sink = nullptr;
    std::size_t evict_words = 0;
    if (evict) {
        evict_words = static_cast<std::size_t>(evict_mb) * 1024U * 1024U / 4U;
        std::vector<std::uint32_t> host_evict(evict_words);
        for (std::size_t i = 0; i < evict_words; ++i) host_evict[i] = mix(7919U + i);
        d_evict_src = upload(host_evict);
        OK(cudaMalloc(&d_evict_sink, 4));
    }

    cudaStream_t stream = nullptr;
    cudaStream_t evict_stream = nullptr;
    OK(cudaStreamCreate(&stream));
    if (evict) OK(cudaStreamCreate(&evict_stream));

    // Fence = the acquire form under test; the reader controls use the dedicated kernels.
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
    const auto launch_reader = [&](bool do_wait, bool pdl) {
        if (pdl) {
            OK(pdl::launch_dependent({dim3(1), dim3(32), 0, stream}, reader_kernel, d_partials,
                                     d_normalized, d_staged, do_wait, d_reader));
        } else {
            reader_kernel<<<1, 32, 0, stream>>>(d_partials, d_normalized, d_staged, do_wait,
                                                d_reader);
            OK(cudaGetLastError());
        }
    };
    const auto launch_producer = [&](int blocks, int spin) {
        if (blocks == 1)
            write_publish_kernel<1><<<1, 256, 0, stream>>>(d_partials_src, d_normalized_src,
                                                           d_staged_src, d_partials, d_normalized,
                                                           d_staged, spin);
        else if (blocks == 256)
            write_publish_kernel<256><<<256, 64, 0, stream>>>(d_partials_src, d_normalized_src,
                                                              d_staged_src, d_partials,
                                                              d_normalized, d_staged, spin);
        else
            write_publish_kernel<0><<<1, 32, 0, stream>>>(d_partials_src, d_normalized_src,
                                                          d_staged_src, d_partials, d_normalized,
                                                          d_staged, spin);
        OK(cudaGetLastError());
    };
    const auto wipe = [&] {
        OK(cudaMemsetAsync(d_partials, 0, sizeof(float) * kFloats, stream));
        OK(cudaMemsetAsync(d_normalized, 0, sizeof(HcBf) * kHyper, stream));
        OK(cudaMemsetAsync(d_staged, 0, sizeof(HcBf) * kHyper, stream));
    };
    const auto fire_evictor = [&] {
        if (!evict) return;
        for (int p = 0; p < evict_passes; ++p)
            evict_kernel<<<8 * 170, 256, 0, evict_stream>>>(d_evict_src, evict_words,
                                                            d_evict_sink);
    };

    // The reference: a fully synchronized producer plus a plain (non-PDL) launch.
    if (form == "nowait" || form == "waitctl") {
        wipe();
        launch_producer(1, 0);
        OK(cudaStreamSynchronize(stream));
        launch_reader(true, false);
        OK(cudaStreamSynchronize(stream));
        unsigned long long host_ref = 0;
        OK(cudaMemcpy(&host_ref, d_reader, sizeof(host_ref), cudaMemcpyDeviceToHost));
        long long reader_runs = 0, reader_mismatches = 0;
        for (int blocks : shapes) {
            for (int spin : spins) {
                for (int rep = 0; rep < reps; ++rep) {
                    wipe();
                    launch_producer(blocks, spin);
                    fire_evictor();
                    if (delay_us > 0)
                        std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                    launch_reader(form == "waitctl", true);
                    OK(cudaStreamSynchronize(stream));
                    if (evict) OK(cudaStreamSynchronize(evict_stream));
                    unsigned long long got = 0;
                    OK(cudaMemcpy(&got, d_reader, sizeof(got), cudaMemcpyDeviceToHost));
                    ++reader_runs;
                    if (got != host_ref) {
                        ++reader_mismatches;
                        if (reader_mismatches <= 5)
                            std::printf(
                                "MISMATCH form=%s blocks=%d spin=%d rep=%d got=%llx ref=%llx\n",
                                form.c_str(), blocks, spin, rep,
                                static_cast<unsigned long long>(got),
                                static_cast<unsigned long long>(host_ref));
                    }
                }
            }
        }
        std::printf("RESULT form=%s mode=eager delay=%d evict=%d runs=%lld mismatches=%lld\n",
                    form.c_str(), delay_us, evict ? evict_mb : 0, reader_runs, reader_mismatches);
        return reader_mismatches == 0 ? 0 : 1;
    }
    Outputs ref;

    const bool fence = form == "fence";
    launch_producer(1, 0);
    OK(cudaStreamSynchronize(stream));
    launch_up.template operator()<true>(false);
    OK(cudaStreamSynchronize(stream));
    copy_outputs(d_block_input, d_next, d_state, ref);

    // Graph capture per (shape, spin) cell: memset + producer + consumer as one graph.
    // The reader controls don't take part in graph/mix modes.
    cudaGraphExec_t graph_exec = nullptr;
    int graph_shape = -1, graph_spin = -1;
    const auto ensure_graph = [&](int blocks, int spin) {
        if (graph_exec && graph_shape == blocks && graph_spin == spin) return;
        if (graph_exec) {
            OK(cudaGraphExecDestroy(graph_exec));
            graph_exec = nullptr;
        }
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        wipe();
        launch_producer(blocks, spin);
        if (fence) launch_up.template operator()<true>(true);
        else launch_up.template operator()<false>(true);
        cudaGraph_t graph = nullptr;
        OK(cudaStreamEndCapture(stream, &graph));
        OK(cudaGraphInstantiate(&graph_exec, graph, 0));
        OK(cudaGraphDestroy(graph));
        graph_shape = blocks;
        graph_spin  = spin;
    };

    long long runs = 0, mismatches = 0;
    const auto one_run = [&](int blocks, int spin, bool use_graph, int rep) {
        if (use_graph) {
            ensure_graph(blocks, spin);
            OK(cudaGraphLaunch(graph_exec, stream));
        } else {
            wipe();
            launch_producer(blocks, spin);
            fire_evictor();
            if (delay_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            if (fence) launch_up.template operator()<true>(true);
            else launch_up.template operator()<false>(true);
        }
        OK(cudaStreamSynchronize(stream));
        if (evict) OK(cudaStreamSynchronize(evict_stream));
        Outputs got;
        copy_outputs(d_block_input, d_next, d_state, got);
        ++runs;
        if (!(got == ref)) {
            ++mismatches;
            if (mismatches <= 5)
                std::printf("MISMATCH form=%s mode=%s blocks=%d spin=%d delay=%d evict=%d rep=%d\n",
                            form.c_str(), mode.c_str(), blocks, spin, delay_us,
                            evict ? evict_mb : 0, rep);
        }
    };

    for (const int blocks : shapes) {
        for (const int spin : spins) {
            for (int rep = 0; rep < reps; ++rep) {
                const bool use_graph = mode == "graph" || (mode == "mix" && rep % 2 == 0);
                one_run(blocks, spin, use_graph, rep);
            }
        }
    }
    if (graph_exec) OK(cudaGraphExecDestroy(graph_exec));
    std::printf("RESULT form=%s mode=%s delay=%d evict=%d runs=%lld mismatches=%lld\n",
                form.c_str(), mode.c_str(), delay_us, evict ? evict_mb : 0, runs, mismatches);
    return mismatches == 0 ? 0 : 1;
}
