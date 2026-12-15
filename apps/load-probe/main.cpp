// TEMPORARY cycle-4 Stage-1 load probe (unmerged, never shipped): binds, materializes and
// constructs the 35B model view without creating a program or decoding. Usage:
//   load-probe <artifact> <none|dflash2>
#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/placement.h"
#include "artifact/reader.h"
#include "artifact/schema.h"
#include "core/device.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include <ninfer/models/qwen4_35b_a3b/package.h>
#include "ninfer/types.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// The shared draft parser's gate on the component config: build a minimal qwen3_5 text
// directory plus a dflash2 component in the published config's exact member set and require
// `parse_config` to resolve it with dflash2=true. This is the config-parser check the
// package's own geometry gate cannot exercise (the 35B text component is not qwen3_5).
int parse_probe() {
    using Json = ninfer::artifact::Json;
    ninfer::artifact::Directory directory;
    directory.components["text"].config = Json{
        {"architectures", {"Qwen3_5ForCausalLM"}},
        {"model_type", "qwen3_5_text"},
        {"hidden_size", 128},
        {"vocab_size", 272},
        {"num_hidden_layers", 1},
        {"max_position_embeddings", 128},
        {"tie_word_embeddings", true},
        {"rms_norm_eps", 1e-6},
        {"layer_types", {"full_attention"}},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 16},
        {"head_dim", 8},
        {"intermediate_size", 24},
        {"rope_parameters",
         {{"rope_theta", 10000}, {"partial_rotary_factor", 0.5}, {"mrope_section", {1, 1, 0}}}},
    };
    directory.components["dflash2"].config = Json{
        {"architectures", {"DFlash2DraftModel"}},
        {"model_type", "qwen3"},
        {"intermediate_size", 24},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 16},
        {"head_dim", 8},
        {"num_hidden_layers", 1},
        {"max_position_embeddings", 128},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters", {{"rope_theta", 10000}}},
        {"layer_types", {"sliding_attention"}},
        {"sliding_window", 2048},
        {"dflash_config",
         {{"target_layer_ids", {0}},
          {"mask_token_id", 256},
          {"conv_kernel_size", 2},
          {"conv_group_size", 16},
          {"selector_rank", 256},
          {"selector_top_k", 16}}},
    };
    directory.components["dflash2"].target = "text";
    ninfer::models::LoadOptions options;
    options.speculative = ninfer::SpeculativeBackend::DFlash2;
    const auto config   = ninfer::models::qwen3_5::parse_config(directory, options);
    if (!config.draft || !config.draft->dflash2) {
        std::fprintf(stderr, "FAILED: dflash2 config did not parse\n");
        return 1;
    }
    std::printf("parse ok: layers=%u conv_group=%u rank=%u top_k=%u theta=%g\n",
                config.draft->num_hidden_layers, config.draft->dflash2->conv_group_size,
                config.draft->dflash2->selector_rank, config.draft->dflash2->selector_top_k,
                static_cast<double>(config.draft->rope_theta));
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "parse") == 0) { return parse_probe(); }
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <artifact> <none|dflash2> | parse\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const bool dflash2     = std::strcmp(argv[2], "dflash2") == 0;
    ninfer::EngineOptions options;
    options.artifact_path = path;
    options.max_context   = 8192;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(8192);
    options.speculative.backend =
        dflash2 ? ninfer::SpeculativeBackend::DFlash2 : ninfer::SpeculativeBackend::None;
    options.speculative.draft_tokens = dflash2 ? 7u : 0u;
    options.use_cuda_graph           = false;
    try {
        ninfer::artifact::Reader reader(path);
        ninfer::DeviceContext device(0);
        ninfer::artifact::Binder binder(reader);
        auto plan = ninfer::models::qwen4_35b_a3b::Package::plan_load(
            binder, options, ninfer::models::qwen4_35b_a3b::Package::WeightsProfile::Nvfp4);
        std::vector<ninfer::artifact::PlacementRequest> requests;
        requests.reserve(plan.device_objects().size());
        for (const auto object : plan.device_objects()) {
            requests.push_back({object, device.device(), ninfer::artifact::HostAccess::CpuOnly});
        }
        auto storage = ninfer::artifact::plan_materialization(reader, requests, plan.tier_inputs(),
                                                              ninfer::artifact::TierBudget{},
                                                              std::move(plan.materialization()));
        auto backing = ninfer::artifact::materialize(reader, std::move(storage),
                                                     device.transfer_view(), nullptr);
        const auto& stats = backing.stats();
        std::printf("plan ok: device_objects=%zu device_capacity=%llu host_capacity=%llu "
                    "retained_host=%llu h2d=%llu\n",
                    stats.device_object_count,
                    static_cast<unsigned long long>(stats.device_capacity_bytes),
                    static_cast<unsigned long long>(stats.host_capacity_bytes),
                    static_cast<unsigned long long>(stats.retained_host_bytes),
                    static_cast<unsigned long long>(stats.h2d_bytes));
        auto model = ninfer::models::qwen4_35b_a3b::Package::construct_loaded_model(
            std::move(plan), std::move(backing));
        std::printf("view ok: %s\n", dflash2 ? "dflash2" : "none");
        (void)model;
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
}
