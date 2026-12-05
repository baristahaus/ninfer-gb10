#pragma once

// The Flash-Next family serves through its own master-generation engine route: the Program is
// called directly (no Executor protocol), and the Engine holds this instance beside the
// Executor-based model instances.
//
// The instance is the same shape for every registered package of the family; the contract is
// selected per artifact geometry at startup (see construct_flash_next). `FlashNextInstance`
// remains the 125B contract name; the 35B contract is `FlashNext35BInstance`.

#include <ninfer/models/qwen3_8_flash_next_125b_a6b/package.h>
#include <ninfer/models/qwen4_35b_a3b/package.h>

#include "artifact/materializer.h"
#include "runtime/contract/resources.h"

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer {
struct EngineOptions;
}

namespace ninfer::flashnext_runtime {

using namespace ninfer::runtime;

inline constexpr std::uint32_t kDiscretePrefillChunk   = 1024;
inline constexpr std::uint32_t kIntegratedPrefillChunk = 4096;

template <class Package>
struct FlashNextInstanceT {
    using ModelContract = Package;
    std::unique_ptr<typename ModelContract::LoadedModel> model;
    typename ModelContract::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<typename ModelContract::Program> program;

    FlashNextInstanceT(std::unique_ptr<typename ModelContract::LoadedModel> source,
                       const EngineOptions& options);
};

// The registered Flash-Next contracts.
using FlashNextInstance = FlashNextInstanceT<models::qwen3_8_flash_next_125b_a6b::Package>;
// The registered Qwen4-35B-A3B contract: same engine route, its own Variant and load plan.
// TODO(binding): the 35B leaf instantiations (HC bf16 h2048, QSA ratio-8, GDN 16/32,
// PLE 128 NF4, MoE i512_e256) land in the qwen4_35b_a3b package; until then its frozen-leaf
// hooks refuse with named errors instead of running 125B-shaped ops.
using FlashNext35BInstance = FlashNextInstanceT<models::qwen4_35b_a3b::Package>;

// True for every registered Flash-Next contract instance; the Engine's per-contract dispatch
// (core construction, description, sampling defaults) keys on this.
template <class T>
inline constexpr bool is_flash_next_instance_v =
    std::is_same_v<T, FlashNextInstance> || std::is_same_v<T, FlashNext35BInstance>;

// One rank's immutable weights: the bindings that rank sees and the device bytes they address.
// Rank 0's live inside the instance's model; the peers are carried on `runtime::ConstructedModel`
// so the mirrors and the sharded forward can take them without re-binding anything.
struct RankWeights {
    FlashNextInstance::ModelContract::LoadPlan plan;
    artifact::MaterializedArtifact backing;
};

} // namespace ninfer::flashnext_runtime
