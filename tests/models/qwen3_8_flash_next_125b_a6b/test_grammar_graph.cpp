// CUDA-graph address-stability and tier_prefetch interaction test for the Flash-Next
// constrained-decoding path (round-2 acceptance items; design in plan/evidence/q7-grammar-graph.md).
//
// The grammar mask row is a graph-stable device buffer: `install_sampling` binds one persistent
// row per lane into the ingress SamplingConfig (address captured with the graph), and
// `stage_grammar_mask` updates only the row's contents before each sampling round. This test
// runs grammar A → grammar B → unconstrained through one engine with graphs captured — twice,
// so the second sequence replays the already-captured graph. A stale mask pointer or stale
// contents would make the B request sample under A's grammar (wrong key set) or the
// unconstrained request sample under B's (forced JSON); both are asserted impossible.
//
// The tier_prefetch interaction runs the identical sequence with the tier policy disabled
// (NINFER_TIER_POLICY=0, the documented isolation knob): prefetch swaps expert slice contents
// and must not move the mask row or the graph. The CTest suite registers the same binary twice
// (tier on / tier off); the mode is selected with NINFER_TEST_TIER_POLICY before engine start.
//
// Env:
//   NINFER_QWEN38_FLASH_NEXT_WEIGHTS  artifact to load (skips 77 when unset)
//   NINFER_TEST_TIER_POLICY           "0" disables tier_prefetch, "1" (or unset) enables it
//   NINFER_TEST_VRAM_BUDGET_MIB       forwarded to NINFER_VRAM_BUDGET_MIB before engine start
#include "artifact/reader.h"

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

namespace {

constexpr const char* kWeightsEnv = "NINFER_QWEN38_FLASH_NEXT_WEIGHTS";
constexpr const char* kTierModeEnv = "NINFER_TEST_TIER_POLICY";
constexpr const char* kBudgetEnv = "NINFER_TEST_VRAM_BUDGET_MIB";

// Must run before any engine construction: the tier policy latches its env at first use.
void apply_mode_env() {
    if (const char* budget = std::getenv(kBudgetEnv);
        budget != nullptr && *budget != '\0') {
        ::setenv("NINFER_VRAM_BUDGET_MIB", budget, 1);
    }
    if (const char* tier = std::getenv(kTierModeEnv); tier != nullptr && *tier != '\0') {
        ::setenv("NINFER_TIER_POLICY", tier, 1);
    }
}

[[nodiscard]] std::optional<std::string> weights_path() {
    const char* path = std::getenv(kWeightsEnv);
    if (path == nullptr || *path == '\0') { return std::nullopt; }
    return std::string(path);
}

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

ninfer::PromptInput brief_answer_prompt() {
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back({.kind = ninfer::MessagePartKind::Text,
                             .text = "Answer the question in one short sentence."});
    input.messages.push_back(std::move(message));
    return input;
}

ninfer::RequestOptions constrained(const char* schema) {
    ninfer::RequestOptions options;
    options.constraint                 = ninfer::OutputConstraint::json_schema(schema);
    options.execution.sampling.temperature = 0.0F;
    options.execution.requested_output_tokens = 200;
    return options;
}

ninfer::RequestOptions unconstrained() {
    ninfer::RequestOptions options;
    options.execution.sampling.temperature         = 0.0F;
    options.execution.requested_output_tokens = 200;
    return options;
}

[[nodiscard]] nlohmann::json parse_object(const std::string& content,
                                          const std::string& label) {
    require(!content.empty(), label + ": empty content");
    const auto first = content.find_first_not_of(" \t\r\n");
    require(first != std::string::npos && content[first] == '{',
            label + ": content is not a bare JSON object: " + content.substr(0, 80));
    require(content.find_last_not_of(" \t\r\n") == content.size() - 1 &&
                content[content.find_last_not_of(" \t\r\n")] == '}',
            label + ": content is not a bare JSON object: " + content.substr(0, 80));
    nlohmann::json parsed = nlohmann::json::parse(content, nullptr, false);
    require(!parsed.is_discarded() && parsed.is_object(), label + ": content did not parse");
    return parsed;
}

// Grammar A: one string member. Grammar B: one string plus one integer member. A stale mask
// (A's contents or pointer reused for B) makes B emit A's key set or a non-integer; a stale
// mask on the unconstrained request forces B's JSON shape onto plain prose.
constexpr const char* kSchemaA = R"({"type":"object","properties":{"answer":{"type":"string"}},)"
                                 R"("required":["answer"],"additionalProperties":false})";
constexpr const char* kSchemaB = R"({"type":"object","properties":{"code":{"type":"string"},)"
                                 R"("level":{"type":"integer"}},"required":["code","level"],)"
                                 R"("additionalProperties":false})";

void run_sequence(ninfer::Engine& engine, int round) {
    const auto label = [&round](const char* phase) {
        return "round " + std::to_string(round) + " " + phase;
    };

    ninfer::GenerationResult a =
        engine.generate(engine.prepare(brief_answer_prompt()), constrained(kSchemaA));
    require(a.finish_reason != ninfer::FinishReason::Cancelled,
            label("A") + ": request was cancelled");
    const nlohmann::json object_a = parse_object(a.content, label("A"));
    require(object_a.size() == 1 && object_a.contains("answer") &&
                object_a["answer"].is_string(),
            label("A") + ": output does not match grammar A: " + a.content.substr(0, 120));

    ninfer::GenerationResult b =
        engine.generate(engine.prepare(brief_answer_prompt()), constrained(kSchemaB));
    require(b.finish_reason != ninfer::FinishReason::Cancelled,
            label("B") + ": request was cancelled");
    const nlohmann::json object_b = parse_object(b.content, label("B"));
    require(object_b.size() == 2 && object_b.contains("code") && object_b["code"].is_string() &&
                object_b.contains("level") && object_b["level"].is_number_integer(),
            label("B") + ": output does not match grammar B (stale mask?): " +
                b.content.substr(0, 120));

    ninfer::GenerationResult u =
        engine.generate(engine.prepare(brief_answer_prompt()), unconstrained());
    require(u.finish_reason != ninfer::FinishReason::Cancelled,
            label("U") + ": request was cancelled");
    require(!u.content.empty(), label("U") + ": unconstrained content was empty");
    const auto first = u.content.find_first_not_of(" \t\r\n");
    require(first != std::string::npos && u.content[first] != '{',
            label("U") + ": unconstrained output was JSON-shaped (stale grammar B mask?): " +
                u.content.substr(0, 120));
}

} // namespace

int main() {
    const auto artifact = weights_path();
    if (!artifact) {
        std::cerr << "SKIP: " << kWeightsEnv
                  << " is not set; the grammar-graph test did not run. Set it to a Flash-Next "
                     "artifact (the 35B q8 lane artifact works).\n";
        return 77;
    }
    apply_mode_env();
    const bool tier_on = [] {
        const char* tier = std::getenv("NINFER_TIER_POLICY");
        return tier == nullptr || std::string_view{tier} != "0";
    }();
    try {
        ninfer::EngineOptions options;
        options.artifact_path  = *artifact;
        options.max_context    = 8192;
        options.kv_capacity    = ninfer::KvCapacityPolicy::explicit_capacity(8192);
        options.max_concurrency         = 2;
        options.max_pending_requests    = 2;
        options.use_cuda_graph          = true; // the property under test: masks under replay
        options.enable_vision           = false;
        options.grammar_cache_bytes = 256ULL * 1024 * 1024;
        // Grammars A and B, then unconstrained: capture happens on the first decode round and
        // the second round replays the captured graph with two further grammar changes.
        ninfer::Engine engine(std::move(options));
        run_sequence(engine, 1);
        run_sequence(engine, 2);
        std::cout << "OK grammar A->B->unconstrained under graph capture (tier_prefetch "
                  << (tier_on ? "on" : "off") << ")\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "grammar-graph (" << (tier_on ? "tier on" : "tier off")
                  << "): " << error.what() << '\n';
        return 1;
    }
}
