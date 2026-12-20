#pragma once
#include "core/weight.h"
#include "ops/linear/common/shape_table.h"
#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void validate_swiglu_geometry(QType type, int rows, int k);

using LinearSwiGluLaunch   = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);
using LinearSwiGluSelector = LinearSwiGluLaunch (*)(int);
[[nodiscard]] std::span<const LinearShapeRow<LinearSwiGluSelector>> q8_swiglu_shape_rows();
LinearSwiGluLaunch select_q8_linear_swiglu(int rows, int k, int tokens);
std::size_t q4_linear_swiglu_capacity_workspace_bytes(int rows, int k, int first, int last);
void q4_linear_swiglu_dispatch(const Tensor&, const Weight&, Tensor&, MemoryArena&,
                               CudaExecutionView);
void fp8_linear_swiglu_flash_next_launch(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_bf16_swiglu_n1280_k2560(const Tensor&, const Weight&, Tensor&, float limit,
                                    bool clamped, cudaStream_t);
void launch_bf16_swiglu_n7680_k2560(const Tensor&, const Weight&, Tensor&, float limit,
                                    bool clamped, cudaStream_t);
void launch_bf16_swiglu_n2048_k4096(const Tensor&, const Weight&, Tensor&, float limit,
                                    bool clamped, cudaStream_t);
} // namespace ninfer::ops::detail
