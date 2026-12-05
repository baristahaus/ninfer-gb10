#pragma once
#include "core/weight.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

class Bf16GemmContext;

struct FlashNextPleWeights {
    Weight key_projection;
    Weight value_projection;
    Tensor key_norm;
    Tensor query_norm;
    Tensor convolution_norm;
    Tensor convolution;
    Tensor embedding_scale;
};

[[nodiscard]] std::size_t flash_next_ple_workspace_capacity_bytes(std::int32_t tokens,
                                                                  std::int32_t hidden);

// Exact Flash-Next-family PLE transform, instantiated for the two supported table
// geometries and dispatched on the hyper-state width: the Qwen3.8 Flash-Next 125B
// geometry (16 selected 160-element rows flattened to [2560,T], hyper [10240,*]) and the
// Qwen4-35B geometry (16 selected 128-element rows flattened to [2048,T], hyper
// [8192,*]). The table itself remains file-backed; `gathered` carries the package's
// staged row representation: FP8_E4M3FN codes dequantized here with
// `weights.embedding_scale` (FP8/NVFP4 tables), or final BF16 words already decoded
// through the NF4 disk table's per-shard LUT, in which case `weights.embedding_scale`
// is null. The convolution history is BF16 [4*hidden,9], oldest to newest: the transform
// reads `source_state` and writes the history after the last token to `destination_state`.
// The two may be the same tensor (in-place continuation); distinct tensors must not
// overlap, and `source_state` is then left unchanged (a StateImage fork continuing from
// a checkpoint).
void flash_next_ple(const Tensor& hyper, const Tensor& gathered, const FlashNextPleWeights& weights,
                    const Tensor& source_state, Tensor& destination_state, Tensor& destination,
                    MemoryArena& workspace, cudaStream_t stream,
                    Bf16GemmContext* bf16_gemm = nullptr);

// Exact-B selected-slot transition. Inputs and output are flattened [rows,W,B]; state is
// [4*hidden,9,Slots]. Each row reads source_slots[b] and publishes its final valid state to
// destination_slots[b].
void flash_next_ple_batch_update(const Tensor& hyper, const Tensor& gathered,
                                 const FlashNextPleWeights& weights, Tensor& states,
                                 const Tensor& valid_columns, const Tensor& source_slots,
                                 const Tensor& destination_slots, std::int32_t width,
                                 std::int32_t batch, Tensor& destination, MemoryArena& workspace,
                                 cudaStream_t stream, Bf16GemmContext* bf16_gemm = nullptr);

void flash_next_ple_replay_record(const Tensor& hyper, const Tensor& gathered,
                                  const FlashNextPleWeights& weights, const Tensor& states,
                                  const Tensor& valid_columns, const Tensor& source_slots,
                                  std::int32_t width, std::int32_t batch, Tensor& records,
                                  Tensor& destination, MemoryArena& workspace, cudaStream_t stream,
                                  Bf16GemmContext* bf16_gemm = nullptr);

struct FlashNextPleFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
};

void flash_next_ple_replay_fold(const Tensor& records, Tensor& states,
                                std::span<const FlashNextPleFoldRow> rows, cudaStream_t stream);

// The same fold with row descriptors read from device memory when the work runs (CUDA Graph
// nodes whose rows change per replay): device_rows is I32 with four words per row b in
// [0,row_count), {source_state_slot, destination_state_slot, commit_columns, 0}, the layout of
// ops::kGdnReplayFoldDeviceRowWords. A zero commit_columns row is a no-op.
void flash_next_ple_replay_fold_device(const Tensor& records, Tensor& states,
                                       const Tensor& device_rows, std::int32_t row_count,
                                       cudaStream_t stream);

} // namespace ninfer::ops
