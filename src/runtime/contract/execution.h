#pragma once

#include "runtime/contract/request.h"
#include "runtime/contract/timing.h"
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <compare>

namespace ninfer::runtime {

// Borrowed for one synchronous Program call. Engine maps compact rows to request-owned matchers.
class TokenMaskProvider {
public:
    virtual ~TokenMaskProvider()                                           = default;
    [[nodiscard]] virtual bool constrained(std::size_t row) const noexcept = 0;
    // Fills one packed vocabulary mask per position: position 0 extends the committed output and
    // position i extends it by drafts[0..i). Returns dead-end position bits. Even dead/unreachable
    // positions receive a safe nonempty mask; a dead end fails a row only if verification reaches
    // that position.
    [[nodiscard]] virtual std::uint32_t fill(std::size_t row, std::span<const TokenId> drafts,
                                             std::span<std::uint32_t> words) = 0;
    virtual void uploaded(std::size_t row, std::size_t bytes) noexcept       = 0;
};

struct LaneId {
    std::uint32_t value = 0;

    [[nodiscard]] friend constexpr bool operator==(LaneId, LaneId) noexcept  = default;
    [[nodiscard]] friend constexpr auto operator<=>(LaneId, LaneId) noexcept = default;
};

enum class ConsumeStatus : std::uint8_t {
    Consumed,
    InvariantMismatch,
};

enum class CommitDisposition : std::uint8_t {
    Active,
    Finishable,
    CancelledReleased,
    // A constrained row reached a position with no legal token; it commits nothing.
    FailedReleased,
};

struct CommitDecision {
    std::uint32_t accepted_tokens = 0;
    bool terminal                 = false;
    bool cancelled                = false;
    bool failed                   = false;
    // Copied unchanged from the corresponding OutputDecision; still relative to this row's
    // accepted span.
    std::optional<std::uint32_t> prefix_execution_split_after;
};

struct ExecutionComplete {
    ExecutionSample sample;
    std::size_t row_count = 0;
};

struct BeginSummary {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::Root;

    [[nodiscard]] friend constexpr bool operator==(BeginSummary, BeginSummary) noexcept = default;
};

struct RoundBudget {
    std::uint32_t generated_tokens_remaining = 0;
};


// Master-generation round-report contract: token-logprob egress views and the commit
// observation switch the Flash-Next instance and serving adapters consume. Additive.
// The product Engine only needs statistics for rows whose sequence is released by commit.
enum class CommitObservation : std::uint8_t {
    ReleasedRowsOnly,
    AllRows,
};

// Target-model probability reports for one round's published tokens, laid out exactly like the
// token span they describe: element i belongs to token i, and the alternative ranks for token i
// occupy [i*ranks, (i+1)*ranks). Non-owning views into the Program's pinned egress buffer, valid
// only between that round's decode and commit, like the token span itself. Every span is empty when
// the engine was loaded without EngineOptions::token_logprobs.
struct RoundTokenScores {
    std::span<const float> chosen;
    std::span<const std::int32_t> top_ids;
    std::span<const float> top_logprobs;
    std::int32_t ranks = 0;

    [[nodiscard]] bool empty() const noexcept { return chosen.empty(); }
};

struct GeneratedRound {
    std::span<const TokenId> tokens;
    RoundTokenScores scores;
};

struct BatchedGeneratedRound {
    std::span<const TokenId> tokens;
    std::span<const std::int32_t> row_counts;
    std::uint32_t row_stride = 1;
    RoundTokenScores scores;
    ExecutionTiming timing;
};

// Engine-owned grammar mask production for a speculative round whose drafts are only known
// after the round's proposal. `fill` receives the lane, the row's live draft prefix, and the
// lane's packed mask slab (one row of `grammar_mask_stride()` words per verify column); it
// fills the first (drafts+1) columns, zeroes the remaining columns, and returns the dead-position
// bitmap. The Program calls it after the proposal and before the masked accept.
struct GrammarMaskSource {
    void* context                                         = nullptr;
    std::uint32_t (*fill)(void* context, std::uint32_t lane, std::span<const std::int32_t> drafts,
                          std::span<std::uint32_t> words) = nullptr;
};

struct PrefillStepResult {
    BeginSummary summary;
    GeneratedRound round;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    ExecutionTiming timing;
};

} // namespace ninfer::runtime
