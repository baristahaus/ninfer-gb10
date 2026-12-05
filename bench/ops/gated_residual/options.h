#pragma once
#include "op_measurement.cuh"
#include <limits>

namespace ninfer::bench::hc {
// Mixed geometries: the benchmark measures a mix route at its model's real shape. The norm
// and combine routes are instantiated for the 125B geometry only, so they keep the defaults.
struct Geometry {
    int width, rank;

    bool operator==(const Geometry&) const = default;
};

inline constexpr Geometry kHc2560{2560, 320};  // Qwen3.8 Flash-Next 125B-A6B
inline constexpr Geometry kHc2048{2048, 256};  // Qwen4.0 35B-A3B
inline constexpr int kWidth   = kHc2560.width;
inline constexpr int kStreams = 4;
inline constexpr int kRank    = kHc2560.rank;

enum class Op {
    ExpandNorm,
    GroupedNorm,
    Combine,
    CombineNorm,
    AddNorm,
    CombineThenNorm,
    AddThenNorm,
    BlockMix,
    FinalMix
};

inline const char* name(Op op) {
    switch (op) {
    case Op::ExpandNorm:
        return "expand-norm";
    case Op::GroupedNorm:
        return "grouped-rmsnorm";
    case Op::Combine:
        return "combine";
    case Op::CombineNorm:
        return "combine-norm";
    case Op::AddNorm:
        return "add-norm";
    case Op::CombineThenNorm:
        return "combine-then-norm";
    case Op::AddThenNorm:
        return "add-then-norm";
    case Op::BlockMix:
        return "block-mix";
    case Op::FinalMix:
        return "final-mix";
    }
    throw std::logic_error("invalid HC benchmark Op");
}

inline bool mixes(Op op) { return op == Op::BlockMix || op == Op::FinalMix; }

inline bool combines(Op op) {
    return op == Op::Combine || op == Op::CombineNorm || op == Op::AddNorm ||
           op == Op::CombineThenNorm || op == Op::AddThenNorm;
}

struct Options {
    measurement::Options timing;
    Op op = Op::CombineNorm;
    std::vector<int> tokens{1};
    int batch        = 1;
    bool in_place    = false;
    int condition_us = 200;
    Geometry geometry{kWidth, kRank};
};

inline int columns(int tokens, int batch) {
    const auto result = std::int64_t(tokens) * batch;
    if (result > std::numeric_limits<int>::max())
        throw std::invalid_argument("matrix columns overflow");
    return int(result);
}

inline Options parse(int argc, char** argv) {
    Options o;
    bool have_tokens = false, have_sweep = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout
                << "HC gated residual Op benchmark\n"
                   "  --op expand-norm|grouped-rmsnorm|combine|combine-norm|add-norm\n"
                   "       |combine-then-norm|add-then-norm|block-mix|final-mix\n"
                   "  --alias disjoint|inplace --batch B --condition-us N\n"
                   "  --geometry 2560x320|2048x256 (mix Ops only)\n"
                   "  --tokens T[,T...] or --sweep START:END[:STEP]\n"
                   "streams=4, M=tokens*batch. Staged comparisons time both public Ops.\n"
                   "GPU activity prelude: 200 us by default; 0 disables it. Outside Op timing.\n"
                   "In-place input restoration precedes timing and cold-cache eviction.\n";
            measurement::help();
            std::exit(0);
        }
        const auto value = measurement::take(argc, argv, i);
        if (flag == "--op") {
            bool found = false;
            for (auto op :
                 {Op::ExpandNorm, Op::GroupedNorm, Op::Combine, Op::CombineNorm, Op::AddNorm,
                  Op::CombineThenNorm, Op::AddThenNorm, Op::BlockMix, Op::FinalMix})
                if (value == name(op)) {
                    o.op  = op;
                    found = true;
                }
            if (!found) throw std::invalid_argument("unknown HC Op");
        } else if (flag == "--alias") {
            if (value != "disjoint" && value != "inplace")
                throw std::invalid_argument("alias: disjoint|inplace");
            o.in_place = value == "inplace";
        } else if (flag == "--batch")
            o.batch = measurement::integer(value);
        else if (flag == "--condition-us")
            o.condition_us = measurement::integer(value, 0);
        else if (flag == "--geometry") {
            const auto split = value.find('x');
            if (split == std::string_view::npos)
                throw std::invalid_argument("geometry: WIDTHxRANK");
            o.geometry = Geometry{measurement::integer(value.substr(0, split)),
                                  measurement::integer(value.substr(split + 1))};
        }
        else if (flag == "--tokens") {
            o.tokens    = measurement::integers(value);
            have_tokens = true;
        } else if (flag == "--sweep") {
            o.tokens   = measurement::sweep(value);
            have_sweep = true;
        } else if (!measurement::parse(o.timing, flag, value))
            throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    if (have_tokens && have_sweep)
        throw std::invalid_argument("tokens and sweep are mutually exclusive");
    if (o.in_place && !combines(o.op))
        throw std::invalid_argument("this Op has no in-place residual form");
    if (o.geometry != Geometry{kWidth, kRank} && !mixes(o.op))
        throw std::invalid_argument("this Op is only instantiated for the 2560x320 geometry");
    for (int t : o.tokens) (void)columns(t, o.batch);
    return o;
}
} // namespace ninfer::bench::hc
