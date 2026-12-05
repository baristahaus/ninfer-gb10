#include "ops/linear/kernels/fp8/fp8_geometry.h"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/projection/fp8/fp8_dense_route.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

// Flash-Next output head at the 2048 hidden width: the 35B-class package's vocabulary
// projection. Same route and schedule family as the 2560 head, one input-row extent narrower.

namespace ninfer::ops::detail {
namespace {
using Route = fp8_dense::Fp8FlashNextVocabularyRoute<
    2048, Fp8A16GemvSchedule<8, 2, 16, 4, Fp8CodeCache::Streaming, 1, 2>>;

bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8N248320K2048{248320, 2048, Route::launch, nullptr, uses_a8};
} // namespace ninfer::ops::detail
