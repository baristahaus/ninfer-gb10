#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/linear/kernels/fp8/fp8_geometry.h"
#include <cstddef>
#include <cuda_bf16.h>

namespace ninfer::ops::detail {
enum class Fp8CodeCache : std::uint8_t {
    Default,
    Streaming,
};

enum class Fp8SimtActivationAccess : std::uint8_t {
    TokenPacked,
    SharedPhase,
};

enum class Fp8SimtBlockOrder : std::uint8_t {
    RowsContiguous,
    TokenTilesContiguous,
};

template <int WarpsPerCta, int RowsPerWarp, int ValuesPerLane, int AccumulatorChains,
          Fp8CodeCache CodeCache, int PhaseUnroll, int MinBlocksPerSm>
struct Fp8A16GemvSchedule {
    static constexpr int kStaticK     = 0;
    static constexpr int kBlockTokens = 1;
    static_assert(WarpsPerCta > 0 && WarpsPerCta <= 32);
    static_assert(RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16 || ValuesPerLane == 32);
    static_assert(AccumulatorChains > 0 && (AccumulatorChains & (AccumulatorChains - 1)) == 0);
    static_assert(AccumulatorChains <= ValuesPerLane);
    static_assert(PhaseUnroll == 1 || PhaseUnroll == 2 || PhaseUnroll == 4);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kWarpsPerCta       = WarpsPerCta;
    static constexpr int kRowsPerWarp       = RowsPerWarp;
    static constexpr int kValuesPerLane     = ValuesPerLane;
    static constexpr int kAccumulatorChains = AccumulatorChains;
    static constexpr auto kCodeCache        = CodeCache;
    static constexpr int kPhaseUnroll       = PhaseUnroll;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr int kThreads           = WarpsPerCta * 32;
    static constexpr int kBlockRows         = WarpsPerCta * RowsPerWarp;
};

template <int WarpsPerCta, int RowsPerWarp, int ValuesPerLane, int TokenTile, int AccumulatorChains,
          Fp8SimtActivationAccess ActivationAccess, Fp8CodeCache CodeCache, int PhaseUnroll,
          Fp8SimtBlockOrder BlockOrder, int MinBlocksPerSm>
struct Fp8A16SimtSchedule {
    static constexpr int kStaticK       = 0;
    static constexpr int kTokenCapacity = 0;
    static constexpr bool kExactTokens  = false;
    static constexpr int kBlockTokens   = TokenTile;
    static_assert(WarpsPerCta > 0 && WarpsPerCta <= 32);
    static_assert(RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16 || ValuesPerLane == 32);
    static_assert(TokenTile > 0);
    static_assert(AccumulatorChains > 0 && (AccumulatorChains & (AccumulatorChains - 1)) == 0);
    static_assert(AccumulatorChains <= ValuesPerLane);
    static_assert(PhaseUnroll == 1 || PhaseUnroll == 2 || PhaseUnroll == 4);
    static_assert(MinBlocksPerSm > 0);

    static constexpr int kWarpsPerCta       = WarpsPerCta;
    static constexpr int kRowsPerWarp       = RowsPerWarp;
    static constexpr int kValuesPerLane     = ValuesPerLane;
    static constexpr int kAccumulatorChains = AccumulatorChains;
    static constexpr auto kActivationAccess = ActivationAccess;
    static constexpr auto kCodeCache        = CodeCache;
    static constexpr int kPhaseUnroll       = PhaseUnroll;
    static constexpr auto kBlockOrder       = BlockOrder;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr int kThreads           = WarpsPerCta * 32;
    static constexpr int kBlockRows         = WarpsPerCta * RowsPerWarp;
};

enum class Fp8MmaFragmentPipeline : std::uint8_t {
    Serial,
    PingPong,
};

enum class Fp8MmaRaster : std::uint8_t {
    RowFast,
    TokenFast,
    Grouped,
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens,
          int ActivationStages, int MinBlocksPerSm, Cache WeightCache = Cache::cg,
          Cache ActivationCache                   = Cache::cg,
          Fp8MmaFragmentPipeline FragmentPipeline = Fp8MmaFragmentPipeline::PingPong>
struct Fp8A16MmaSchedule {
    static constexpr int kStaticK           = 0;
    static constexpr auto kFragmentPipeline = FragmentPipeline;
    static constexpr int kBlockRows         = BlockRows;
    static constexpr int kBlockTokens       = BlockTokens;
    static constexpr int kBlockK            = BlockK;
    static constexpr int kWarpRows          = WarpRows;
    static constexpr int kWarpTokens        = WarpTokens;
    static constexpr int kActivationStages  = ActivationStages;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr Cache kWeightCache     = WeightCache;
    static constexpr Cache kActivationCache = ActivationCache;

    static constexpr int kWarpsRows   = kBlockRows / kWarpRows;
    static constexpr int kWarpsTokens = kBlockTokens / kWarpTokens;
    static constexpr int kWarps       = kWarpsRows * kWarpsTokens;
    static constexpr int kThreads     = kWarps * 32;
    static constexpr int kMmaRows     = kWarpRows / 16;
    static constexpr int kMmaTokens   = kWarpTokens / 8;
    static constexpr int kMmaK        = kBlockK / 16;
    static constexpr int kSharedBytes =
        kBlockRows * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kActivationStages * kBlockTokens * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kBlockRows * kBlockK;

    static_assert(kBlockRows > 0 && kBlockTokens > 0 && kBlockK > 0);
    static_assert((kBlockRows % kWarpRows) == 0 && (kBlockTokens % kWarpTokens) == 0);
    static_assert((kWarpRows % 16) == 0 && (kWarpTokens % 8) == 0);
    static_assert(kBlockK == 64 || kBlockK == 128);
    static_assert(kActivationStages == 1 || kActivationStages == 2);
    static_assert(kMinBlocksPerSm > 0);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 99 * 1024);
};

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int MinBlocksPerSm, Cache WeightCache, Cache ActivationCache,
          Fp8MmaFragmentPipeline FragmentPipeline, Fp8MmaRaster Raster, int RasterGroupRows = 1>
struct Fp8A8MmaSchedule {
    static constexpr bool kTmaSwizzle                         = false;
    static constexpr int kStaticK                             = 0;
    static constexpr int kBlockTokens                         = BlockTokens;
    static constexpr int kBlockRows                           = BlockRows;
    static constexpr int kBlockK                              = BlockK;
    static constexpr int kWarpsTokens                         = WarpsTokens;
    static constexpr int kWarpsRows                           = WarpsRows;
    static constexpr int kStages                              = Stages;
    static constexpr int kMinBlocksPerSm                      = MinBlocksPerSm;
    static constexpr Cache kWeightCache                       = WeightCache;
    static constexpr Cache kActivationCache                   = ActivationCache;
    static constexpr Fp8MmaFragmentPipeline kFragmentPipeline = FragmentPipeline;
    static constexpr Fp8MmaRaster kRaster                     = Raster;
    static constexpr int kRasterGroupRows                     = RasterGroupRows;

    static constexpr int kWarps          = kWarpsTokens * kWarpsRows;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kWarpTokens     = kBlockTokens / kWarpsTokens;
    static constexpr int kWarpRows       = kBlockRows / kWarpsRows;
    static constexpr int kMmaTokens      = kWarpTokens / 16;
    static constexpr int kMmaRows        = kWarpRows / 8;
    static constexpr int kMmaK           = kBlockK / 32;
    static constexpr int kSegmentsPerRow = kBlockK / 16;
    static constexpr int kSharedBytes =
        (kStages * (kBlockTokens + kBlockRows) * kBlockK > kBlockTokens * (kBlockRows + 8) * 2
             ? kStages * (kBlockTokens + kBlockRows) * kBlockK
             : kBlockTokens * (kBlockRows + 8) * 2);

    static_assert(kBlockTokens > 0 && kBlockRows > 0 && kBlockK > 0);
    static_assert((kBlockTokens % kWarpsTokens) == 0 && (kBlockRows % kWarpsRows) == 0);
    static_assert((kWarpTokens % 16) == 0 && (kWarpRows % 8) == 0);
    static_assert((kBlockK % 32) == 0);
    static_assert((kSegmentsPerRow & (kSegmentsPerRow - 1)) == 0);
    static_assert(kStages >= 2 && kStages <= 8);
    static_assert(kMinBlocksPerSm >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 99 * 1024);
    static_assert(kRaster != Fp8MmaRaster::Grouped || kRasterGroupRows > 0);
};

template <int BlockTokens, int BlockRows, int BlockK, int WarpsTokens, int WarpsRows, int Stages,
          int MinBlocksPerSm, Fp8MmaRaster Raster = Fp8MmaRaster::TokenFast,
          int RasterGroupRows = 1>
struct Fp8A8TmaMmaSchedule
    : Fp8A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages,
                       MinBlocksPerSm, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                       Raster, RasterGroupRows> {
    using Base = Fp8A8MmaSchedule<BlockTokens, BlockRows, BlockK, WarpsTokens, WarpsRows, Stages,
                                  MinBlocksPerSm, Cache::cg, Cache::cg,
                                  Fp8MmaFragmentPipeline::PingPong, Raster, RasterGroupRows>;
    static constexpr bool kTmaSwizzle     = true;
    static constexpr int kProducerThreads = 32;
    static constexpr int kConsumerWarps   = Base::kWarps;
    static constexpr int kThreads         = kProducerThreads + Base::kThreads;
    static constexpr int kStorageBytes    = Base::kSharedBytes;
    static constexpr int kBarrierBytes    = Stages * 2 * sizeof(std::uint64_t);
    static constexpr int kSharedBytes     = kStorageBytes + kBarrierBytes;
    static constexpr int kSplitWaveCtas   = 0;
    static constexpr int kReductionBlocks = 1;
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(BlockTokens <= 256 && BlockRows <= 256);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

// Split only an underfilled final wave. Earlier CTAs keep the full K loop and
// write their final outputs directly. WaveCtas describes the tuned resident grid.
template <class TmaSchedule, int WaveCtas, int MaxParts, int ReductionBlocks>
struct Fp8A8TmaSplitKSchedule : TmaSchedule {
    static constexpr int kSplitWaveCtas   = WaveCtas;
    static constexpr int kMaxParts        = MaxParts;
    static constexpr int kReductionBlocks = ReductionBlocks;
    static constexpr std::size_t kPartialBytes =
        std::size_t(WaveCtas) * TmaSchedule::kBlockTokens * TmaSchedule::kBlockRows * sizeof(float);
    static_assert(WaveCtas > 0 && MaxParts >= 2 && ReductionBlocks > 0);
    static_assert((TmaSchedule::kBlockTokens * TmaSchedule::kBlockRows) % (ReductionBlocks * 2) ==
                  0);
};

enum class Fp8ActivationStage : std::uint8_t { ActiveOnly, PaddedZero };

template <int KWarps, int TileTokens, int MinBlocksPerSm, Cache ActivationCache = Cache::ca,
          Cache WeightCache                  = Cache::cg,
          Fp8ActivationStage ActivationStage = Fp8ActivationStage::ActiveOnly, int Stages = 1>
struct Fp8A16SlicedKMmaSchedule {
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8 || KWarps == 16);
    static_assert(TileTokens > 0 && TileTokens % 8 == 0);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(MinBlocksPerSm > 0);
    static constexpr int kStaticK           = 0;
    static constexpr int kTokenCapacity     = TileTokens;
    static constexpr bool kExactTokens      = false;
    static constexpr int kKWarps            = KWarps;
    static constexpr int kBlockTokens       = TileTokens;
    static constexpr int kMinBlocksPerSm    = MinBlocksPerSm;
    static constexpr auto kActivationCache  = ActivationCache;
    static constexpr auto kWeightCache      = WeightCache;
    static constexpr auto kActivationStage  = ActivationStage;
    static constexpr int kStages            = Stages;
    static constexpr int kThreads           = KWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kBlockK            = KWarps * kTileKPerWarp;
    static constexpr int kBlockRows         = 16;
    static constexpr int kRowsPerLoaderWarp = 16 / KWarps;
    static constexpr int kStagingBytes = Stages * (16 * kBlockK + KWarps * TileTokens * 64 * 2);
    static constexpr int kPartialBytes = KWarps * (TileTokens / 8) * 32 * 4 * 4;
    static constexpr int kSharedBytes =
        kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes;
    static_assert(kSharedBytes <= 99 * 1024);
};

// Shape instances retain measured compile-time K and token extents; the templates also
// accept dynamic dimensions when no specialization is selected.
template <class Schedule, int K, int Capacity = 0, bool ExactTokens = false>
struct Fp8ScheduleInstance : Schedule {
    static_assert(K > 0 && K % 32 == 0);
    static constexpr int kStaticK       = K;
    static constexpr int kTokenCapacity = Capacity;
    static constexpr bool kExactTokens  = ExactTokens;
};

struct Fp8IdentityRows {
    static constexpr bool kPaired          = false;
    static constexpr bool kContiguousPairs = true;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const { return begin + row; }
};

// A row policy over several separately-allocated parents: the parent rows are the concatenation
// of the segments in order, and each row's FP8 code plane and BF16 scale plane come from its own
// segment's pointer. The sliced-K kernel computes every row exactly as it does under
// Fp8IdentityRows; only the address of the row's weight plane changes. Fusing independent
// projections into one launch is therefore bitwise the separate launches, while one grid removes
// the dependent-launch dispatch chain between them.
template <int... SegmentRows>
struct Fp8SegmentedRows {
    static_assert(sizeof...(SegmentRows) > 0 && ((SegmentRows > 0) && ...));
    static constexpr bool kPaired          = false;
    static constexpr bool kContiguousPairs = true;

    const std::uint8_t* codes[sizeof...(SegmentRows)];
    const __nv_bfloat16* scales[sizeof...(SegmentRows)];
    int stride;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const { return begin + row; }

    // The CTA tile is kBlockRows=16 rows and every segment is a multiple of 16, so a whole tile
    // lies in one segment: the segment is selected once per CTA and the rows are a linear
    // offset. This keeps the staging loop's address path identical to the single-parent form.
    template <int Index = 0, int Begin = 0>
    __device__ __forceinline__ const std::uint8_t* code_cta_base(int row0) const {
        constexpr int sizes[]{SegmentRows...};
        constexpr int rows = sizes[Index];
        if constexpr (Index + 1 == sizeof...(SegmentRows)) {
            return codes[Index] + static_cast<std::int64_t>(row0 - Begin) * stride;
        } else {
            if (row0 < Begin + rows)
                return codes[Index] + static_cast<std::int64_t>(row0 - Begin) * stride;
            return code_cta_base<Index + 1, Begin + rows>(row0);
        }
    }

    template <int Index = 0, int Begin = 0>
    __device__ __forceinline__ const __nv_bfloat16* scale_cta_base(int row0) const {
        constexpr int sizes[]{SegmentRows...};
        constexpr int rows = sizes[Index];
        if constexpr (Index + 1 == sizeof...(SegmentRows)) {
            return scales[Index] + (row0 - Begin);
        } else {
            if (row0 < Begin + rows) return scales[Index] + (row0 - Begin);
            return scale_cta_base<Index + 1, Begin + rows>(row0);
        }
    }
};

// A row policy whose sixteen CTA rows are four column positions of four equal row streams:
// local row r is stream r / 4 at position begin / 4 + r % 4, with streams kStreamRows apart in
// the weight. The sliced-K kernel then holds every stream of a position in one warp, and its
// epilogue receives the four streams' outputs together (epilogue.mix_streams).
//
// MOVED HERE from ops/linear/fp8/fp8_schedule.cuh with the fp8 tree merge: the stream-quad
// epilogue is the one thing the flat tree had that this one did not, and it is what the
// HyperConnection up projection's gate mix needs.
template <int StreamRows>
struct Fp8StreamQuadRows {
    static constexpr bool kPaired      = false;
    static constexpr bool kStreamQuads = true;
    static constexpr int kStreamRows   = StreamRows;

    __device__ __forceinline__ int weight_row(int begin, int row, int) const {
        return (row >> 2) * StreamRows + (begin >> 2) + (row & 3);
    }
};

template <class RowPolicy>
inline constexpr bool fp8_stream_quad_rows = requires { requires RowPolicy::kStreamQuads; };

} // namespace ninfer::ops::detail
