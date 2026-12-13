#pragma once

#include "ninfer/ops/gated_residual.h"
#include "ops/direct_bf16_weight.h"
#include "core/device.h"

namespace ninfer::test::hc::mix {
inline constexpr int kStreams        = 4;
inline constexpr int kCatalogColumns = 17;
enum class Kind { Block, Final };
enum class Pattern { Dense, Zero, InjectionOnly, RowMapping, Saturation };
const char* name(Kind kind);

// One compact-mix geometry under test: hidden width and HC low-rank width. Every case runs
// against each geometry so a route, kernel or sizing change is checked on both.
struct Geometry {
    int width, rank;

    int total() const { return width * kStreams; }

    int rows(Kind kind) const { return rank + (kind == Kind::Block ? kStreams : 0); }
};

inline constexpr Geometry kHc2560{2560, 320}; // Qwen3.8 Flash-Next 125B-A6B
inline constexpr Geometry kHc2048{2048, 256}; // Qwen4.0 35B-A3B
const char* name(Geometry geometry);

// Token extents where this geometry changes production route, plus their neighbours.
std::vector<int> boundaries(Geometry geometry, Kind kind);

struct Weights {
    Weights(Geometry geometry, Kind kind, Pattern pattern);
    int check() const;
    Geometry geometry;
    Kind kind;
    Pattern pattern;
    direct_bf16_weight::HostWeight host_down, host_up;
    std::vector<float> down_values, up_values;
    GuardedDeviceBuffer device_down, device_up;
    Weight down, up;
};

struct Fixture {
    Fixture(Weights& weights, int columns);
    void upload(std::span<const float> catalog, cudaStream_t stream);
    void invoke(CudaExecutionView execution);
    int check(const std::string& label) const;
    std::size_t query(int first, int last) const;

    Weights& weights;
    Geometry geometry;
    int columns;
    std::size_t capacity;
    std::vector<std::uint16_t> input_words;
    GuardedDeviceBuffer input, output, injection, scratch;
    MemoryArena workspace;
    Tensor z, x, j;
};

std::vector<float> input_catalog(Geometry geometry, Pattern pattern, int phase = 0);

struct Column {
    std::vector<double> output, injection;
};

Column reference_column(const Weights& weights, std::span<const float> input);
std::vector<Column> reference(const Weights& weights, std::span<const float> catalog);
int verify(const Fixture& fixture, std::span<const Column> reference, const std::string& label);
int validate(Weights& weights, std::span<const Column> reference, CudaExecutionView execution);
} // namespace ninfer::test::hc::mix
