#pragma once
// TEMPORARY cycle-4 Stage-0 probe (unmerged, never shipped). At the drafter tap point it
// dumps, for every completed layer and every token, the residual-mean tensor (the tap our
// tree feeds today) and the hc_mix output (the official's tap). Activated by
// NINFER_TAP_PROBE_DIR=<dir>; inert otherwise. Run with --no-cuda-graph.
//
// File format per round: int32 magic, int32 offset, int32 tokens, int32 layers, then for
// k in [0, layers): mean[k] (tokens*hidden BF16), mix[k] (tokens*hidden BF16).

#include "core/tensor.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ninfer::models::qwen3_8_flash_next::detail::NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS::schedule::tap_probe {

struct State {
    bool initialized = false;
    bool enabled     = false;
    std::string dir;
    int max_tokens = 512;
    int hidden     = 0;
    int layers     = 0;
    int round_offset = -1;
    int round_tokens = 0;
    int seq          = 0;
    std::vector<__nv_bfloat16> buf;
    std::FILE* meta = nullptr;
};

inline State& state() {
    static State s;
    return s;
}

inline void init(int hidden, int layers) {
    State& s = state();
    if (s.initialized) { return; }
    s.initialized = true;
    const char* dir = std::getenv("NINFER_TAP_PROBE_DIR");
    if (dir == nullptr || *dir == '\0') { return; }
    s.enabled = true;
    s.dir     = dir;
    s.hidden  = hidden;
    s.layers  = layers;
    s.buf.assign(static_cast<std::size_t>(layers) * 2 * s.max_tokens * hidden, __nv_bfloat16{});
    const std::string meta_path = s.dir + "/meta.txt";
    s.meta                      = std::fopen(meta_path.c_str(), "w");
    if (s.meta == nullptr) {
        std::fprintf(stderr, "tap_probe: cannot open %s\n", meta_path.c_str());
        s.enabled = false;
    } else {
        std::fprintf(stderr, "tap_probe: enabled dir=%s hidden=%d layers=%d\n", dir, hidden,
                     layers);
    }
}

inline void begin_round(const Tensor& positions, cudaStream_t stream) {
    State& s = state();
    if (!s.enabled) { return; }
    std::int32_t first = -1;
    cudaMemcpyAsync(&first, positions.data, sizeof(first), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    s.round_offset = first;
    s.round_tokens = positions.ne[0];
}

inline void capture(int layer_index, const Tensor& mean, const Tensor& mix, cudaStream_t stream) {
    State& s = state();
    if (!s.enabled || layer_index < 0 || layer_index >= s.layers) { return; }
    const int tokens = mean.ne[1];
    const int hidden = s.hidden;
    if (tokens != s.round_tokens || tokens > s.max_tokens) { return; }
    const std::size_t row = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    for (int t = 0; t < tokens; ++t) {
        auto* dst_mean = s.buf.data() +
                         (static_cast<std::size_t>(layer_index) * 2 * s.max_tokens + t) * hidden;
        auto* dst_mix = s.buf.data() +
                        ((static_cast<std::size_t>(layer_index) * 2 + 1) * s.max_tokens + t) *
                            hidden;
        cudaMemcpyAsync(dst_mean, static_cast<const char*>(mean.data) + t * mean.nb[1], row,
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(dst_mix, static_cast<const char*>(mix.data) + t * mix.nb[1], row,
                        cudaMemcpyDeviceToHost, stream);
    }
}

inline void end_round() {
    State& s = state();
    if (!s.enabled || s.round_offset < 0) { return; }
    cudaDeviceSynchronize();
    const std::string path = s.dir + "/round" + std::to_string(s.seq) + ".bin";
    std::FILE* f           = std::fopen(path.c_str(), "wb");
    if (f != nullptr) {
        const std::int32_t hdr[4] = {0x54415031, s.round_offset, s.round_tokens, s.layers};
        std::fwrite(hdr, sizeof(hdr), 1, f);
        for (int k = 0; k < s.layers; ++k) {
            for (int tap = 0; tap < 2; ++tap) {
                const auto* src = s.buf.data() +
                                  (static_cast<std::size_t>(k) * 2 + tap) * s.max_tokens * s.hidden;
                std::fwrite(src, sizeof(__nv_bfloat16),
                            static_cast<std::size_t>(s.round_tokens) * s.hidden, f);
            }
        }
        std::fclose(f);
    }
    if (s.meta != nullptr) {
        std::fprintf(s.meta, "%d %d %d\n", s.seq, s.round_offset, s.round_tokens);
        std::fflush(s.meta);
    }
    ++s.seq;
    s.round_offset = -1;
    s.round_tokens = 0;
}

} // namespace ninfer::models::qwen3_8_flash_next::detail::NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS::schedule::tap_probe
