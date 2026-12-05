#pragma once

#include "ops/gated_residual/mix/bf16/workspace.h"
#include "ops/gated_residual/mix/bf16/select.h"

namespace ninfer::ops::detail::hc::mix::bf16 {
// One entry point per instantiated geometry; select.cpp keys them by Shape.
void launch_h2560(Kind kind, Operands operands, Plan plan, Scratch scratch,
                  CudaExecutionView execution);
void launch_h2048(Kind kind, Operands operands, Plan plan, Scratch scratch,
                  CudaExecutionView execution);
} // namespace ninfer::ops::detail::hc::mix::bf16
