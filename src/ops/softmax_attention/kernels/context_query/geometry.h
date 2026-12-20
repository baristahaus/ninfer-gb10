#pragma once

namespace ninfer::ops::detail {

inline constexpr int kContextQueryHeadDim  = 128;
inline constexpr int kContextQueryQHeads   = 32;
inline constexpr int kContextQueryKVHeads  = 8;
inline constexpr int kContextQueryGroup    = 4;
inline constexpr int kContextQueryMaxSplit = 85;

// Causal draft profile: D=128, (Hq,Hkv)=(16,2), group size 8.
inline constexpr int kCausalSlidingWindowQHeads  = 16;
inline constexpr int kCausalSlidingWindowKVHeads = 2;
inline constexpr int kCausalSlidingWindowGroup   = 8;

} // namespace ninfer::ops::detail
