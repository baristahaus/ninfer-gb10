#include "ops/linear/projection/q8/shapes.h"

namespace ninfer::ops::detail {

// The DFlash2 draft's fused query/key/value parent: 2048 query rows, 256 key and 256 value rows.
Q8Launch select_q8_n2560_k2048(std::int32_t tokens) {
    if (tokens <= 13) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 128) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_mma_r64_t128;
}

} // namespace ninfer::ops::detail
