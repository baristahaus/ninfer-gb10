"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from pathlib import Path

from .methods import (
    AuxiliaryValue,
    cast_direct,
    fp8_row_maxabs,
    grouped_absmax,
    import_encoded,
    stored_scale_mse,
)
from .sources.exllamav3 import (
    _check_architecture,
    check_quantization_config,
    exl3_expert_source,
)
from .recipe import AuxiliaryReference
from .sources.fp8_block import fp8_block_source
from .sources.modelopt_nvfp4 import ModelOptNvfp4
from .sources.safetensors import tensor_source

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"


def _assign(recipe, name, format, *, source=None):
    method = grouped_absmax if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format)
        elif name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8)
    for backend in ("dflash", "dflash2"):
        if backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        # The GDN value rows join the query/key parent: the role-rows arm
        # (separate (qkv, z) parents) describes the three qkv roles through ONE
        # parent, so a (query, key) | (value, z) split would make that describe
        # span two parents. Attention keeps its (query, key) | (gate, value)
        # Q4/Q5 pairing — the native paired form is correct there.
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)
    for name, parameter in model.parameters.items():
        if not name.endswith("/gdn/value"):
            continue
        layer = name.rsplit("/", 1)[0]
        names = [layer + "/" + role for role in ("query", "key", "value")]
        if all(n in model.parameters for n in names):
            recipe.group(names)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=fp8_row_maxabs)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_flash_next(model, recipe, sources):
    """Qwen4Exp: NVIDIA NVFP4/FP8 expert banks, Q8 projections and paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        nvidia_mtp="preserve_e4m3fn_codes_bf16_block128x128_scales",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_hidden_layers": 48,
        "num_experts": 512,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [2500012, 160],
        "ple_embed_dim": 2560,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(48)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen3_8_flash_next requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    if "dflash2" in model.components:
        recipe.place("dflash2/*", (3,))
        for name in model.parameters:
            if not name.startswith("dflash2/"):
                continue
            if name.endswith(("/attention/output", "/mlp/down")):
                # The dynamic-conv add op consumes these projections as Q8_G32_FP16.
                _assign(recipe, name, Q8)
            else:
                recipe.assign(name)
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2560, 640, 512
    width = h * intermediate
    nvidia = ModelOptNvfp4(sources["nvidia"])
    controls = []
    covered = set()
    for layer in range(48):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvidia.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvidia.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVIDIA source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (48, 2), b"".join(controls)),
    )
    for layer in range(48):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors", 2 * layer + int(role == "down")
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.source_factory is not None:
                recipe.assign(name, source=model.source(name, nvidia.store))
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    nvidia.store,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )




def qwen4_35b_a3b(model, recipe, sources):
    """Qwen4-35B-A3B: ModelOpt NVFP4 main experts, block-FP8 MTP experts, Q8 projections, paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        mtp_fp8="preserve_e4m3fn_codes_bf16_block128x128_scales",
        stored_scale_mse="g16_fp64_exhaustive_e4m3fn_v1",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    expected = {
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [1250028, 128],
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention"
            for l in range(40)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen4_35b_a3b requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h = cfg["hidden_size"]
    intermediate = cfg["moe_intermediate_size"]
    experts = cfg["num_experts"]
    layers = cfg["num_hidden_layers"]
    width = h * intermediate
    nvfp4 = ModelOptNvfp4(sources["nvfp4"])
    controls = []
    covered = set()
    for layer in range(layers):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvfp4.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvfp4.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvfp4.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVFP4 source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (layers, 2), b"".join(controls)),
    )
    for layer in range(layers):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors", 2 * layer + int(role == "down")
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        fp8 = sources["fp8"]
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    fp8,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    ple_layer = cfg["ple_layer_ids"][0]
    for shard in range(cfg["split_ngram_parts"]):
        name = (
            f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
            f"ngram_embedding.shard_{shard}.weight"
        )
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    f"text/layers/{ple_layer}/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=stored_scale_mse,
            order=(4, shard),
        )


def qwen3_8_27b_exl3_dense(model, recipe, sources):
    """The 27B dense route with EXL3-encoded projections (SP-7 contract 6.2 step 5).

    `sources["converted"]` names the fused quantize campaign's output directory: its
    `layer_NN.pt` files carry every projection group's packed result. Each mixer/FFN
    group (attention query/key/gate/value, GDN query/key/value/z, MLP gate/up) is ONE
    `exl3_dense_v1` object in the binding row order, bound through the model's packing
    groups; the campaign quantizes each group as a single linear with the group's shared
    input-side transform. The output projections (single parameters) are their own dense
    objects, and the a/b control projections plus every non-projection tensor keep the
    groupwise recipe's formats from the BF16 source.

    Bitrate map (the campaign's rate choice, recorded here because the recipe consumes
    its output): uniform k2 = 4 (K = 2 bits/weight, mcg) for every projection. The fused
    groups' measured budgets: the 64 layers' projection payloads total ~5.7 GiB, plus
    the Q8 token embedding / Q6 output head and the small remaining tensors, landing the
    artifact near 8.5 GiB against the 21.5 GiB NVFP4 artifact and the 32 GiB fully-hot
    envelope. The rate is fixed per quantize campaign; raising it (k2 = 6 or 8) also
    fits the envelope and is a measured quality-per-byte decision after the first
    artifact's perplexity, not an assumption.
    """

    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    converted = Path(sources["converted"])
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)

    # Parameter role -> the fused campaign tensor key. Attention layers fuse
    # (query, key, gate, value) where query and gate are the interleaved q_proj rows the
    # model binds separately; GDN layers fuse (query, key, value, z); every layer fuses
    # (gate, up). The campaign stores each group as one linear with a shared suh.
    layers = model.config["num_hidden_layers"]
    group_roles = ("query", "key", "gate", "value")
    gdn_group_roles = ("query", "key", "value", "z")
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            continue
        parts = name.split("/")
        layer = int(parts[2])
        role = parts[-1]
        gdn = "/gdn/" in name
        attention = "/attention/" in name
        fused_tensor = (
            "attention_fused" if attention else "gdn_fused" if gdn else "gate_up"
        )
        roles = group_roles if attention else gdn_group_roles if gdn else ("gate", "up")
        if role in roles:
            recipe.assign(
                name,
                format="exl3",
                layout="exl3_dense_v1",
                method="pack_exl3_dense_group",
                parameters={
                    "layer_file": str(converted / f"layer_{layer:02d}.pt"),
                    "tensor": fused_tensor,
                },
            )
            continue
        converted_key = {
            ("gdn", "output"): "out",
            ("attention", "output"): "output",
            ("mlp", "down"): "down",
        }.get(("gdn" if gdn else "attention" if attention else "mlp", role))
        if converted_key is None:
            continue
        recipe.assign(
            name,
            format="exl3",
            layout="exl3_dense_v1",
            method="pack_exl3_dense",
            parameters={
                "layer_file": str(converted / f"layer_{layer:02d}.pt"),
                "tensor": converted_key,
            },
        )
    # Bind each fused group as one parent object through the model's declared groups;
    # a layer carries either the attention or the GDN mixer.
    for layer in range(layers):
        prefix = f"text/layers/{layer}/"
        for roles in (group_roles, gdn_group_roles, ("gate", "up")):
            stem = "attention" if roles is group_roles else "gdn" if roles is gdn_group_roles else "mlp"
            names = [prefix + stem + "/" + role for role in roles]
            if all(name in model.parameters for name in names):
                recipe.group(names)


def qwen3_8_27b_exl3_sc385(model, recipe, sources):
    """Import the JRamirez-UAB Qwen3.8-27B EXL3 3.85bpw SC checkpoint verbatim (plan P0).

    His artifact carries one input transform (suh) per tensor, so the attention binds
    as per-role objects (the engine's role-rows form), the GDN as the paired
    (in_proj_qkv, in_proj_z) form and the MLP as separate gate/up — the forms the
    engine's planner already produces for native checkpoints and the speculative
    record path already serves. His q_proj interleaves each head's gate rows after
    its query rows, so query and gate import as two band selections of that one
    tensor. The token embedding re-encodes from the BF16 source at the qualified
    q8_g32 (his per-row int8 scale granularity has no qualified engine layout and no
    quality advantage over finer groups); the output head likewise re-encodes at
    q8_g32 (W0.2) because the DFlash2 draft self-selects candidates against it
    through linear_topk. Vision stays out of this artifact (plan 4a); the MTP and
    DFlash2 companions ride along through _optional's Q8 route.
    """

    if "num_experts" in model.config:
        raise ValueError("this official route requires Qwen3.5 Dense mathematics")
    exl3 = sources["exl3"]
    check_quantization_config(exl3.config)
    _check_architecture(exl3.config, model.config)
    checkpoint = str(exl3.path)
    layers = model.config["num_hidden_layers"]
    heads = model.config["num_attention_heads"]
    d = model.config["head_dim"]
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)

    def role_bands(role):
        # His q_proj rows: each head holds its query rows then its gate rows; the
        # binding order wants the query block then the gate block, in 16-row bands.
        stride, offset = (2 * d // 16, d // 16 if role == "gate" else 0)
        return [head * stride + offset + band
                for head in range(heads) for band in range(d // 16)]

    def dense_import(tensor, bands=None):
        parameters = {"checkpoint": checkpoint, "tensor": tensor}
        if bands is not None:
            parameters["row_bands"] = bands
        return parameters

    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            continue
        parts = name.split("/")
        layer = int(parts[2])
        role = parts[-1]
        stem = "self_attn" if "/attention/" in name else (
            "linear_attn" if "/gdn/" in name else "mlp")
        if "/attention/" in name:
            if role in ("query", "gate"):
                source_tensor, bands = (f"model.language_model.layers.{layer}.{stem}.q_proj",
                                        role_bands(role))
            else:
                source_tensor = (f"model.language_model.layers.{layer}.{stem}."
                                 + {"key": "k_proj", "value": "v_proj", "output": "o_proj"}[role])
                bands = None
        elif "/gdn/" in name:
            source_tensor = (f"model.language_model.layers.{layer}.{stem}."
                             + {"query": "in_proj_qkv", "key": "in_proj_qkv",
                                "value": "in_proj_qkv", "z": "in_proj_z",
                                "output": "out_proj"}[role])
            bands = None
        else:
            source_tensor = (f"model.language_model.layers.{layer}.{stem}."
                             + {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role])
            bands = None
        recipe.assign(name, format="exl3", layout="exl3_dense_v1",
                      method="import_exl3_dense",
                      parameters=dense_import(source_tensor, bands))
    # The GDN query/key/value rows are contiguous in his in_proj_qkv, so one verbatim
    # parent binds the three roles and z stays separate: the paired form.
    for layer in range(layers):
        names = [f"text/layers/{layer}/gdn/{role}" for role in ("query", "key", "value")]
        if all(name in model.parameters for name in names):
            recipe.group(names)
    # W0.2: the output head re-encodes at the qualified q8_g32 — the DFlash2 draft
    # self-selects candidates against the target head through linear_topk, whose
    # Q8Full profile this format feeds directly, and MTP's full-logits route reads
    # the same head. +0.37 GiB over his 5-bit object, zero engine work.
    _assign(recipe, "text/output_head", Q8)


def qwen3_6_35b_a3b_exl3(model, recipe, sources):
    """Import the routed experts as EXL3 banks; everything else per the groupwise recipe.

    The EXL3 checkpoint supplies only the routed banks' tensors (SP-7 contract
    6.1); every non-routed tensor keeps the existing recipe's format from the BF16
    source, so artifacts differ from `qwen3_6_35b_a3b` only in the routed banks.
    """

    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    exl3 = sources["exl3"]
    check_quantization_config(exl3.config)
    _check_architecture(exl3.config, model.config)
    experts = model.config["num_experts"]
    hidden = model.config["hidden_size"]
    intermediate = model.config["moe_intermediate_size"]
    layers = model.config["num_hidden_layers"]
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            continue
        _assign(recipe, name, Q8)
    for layer in range(layers):
        for role, k, n in (
            ("gate", hidden, intermediate),
            ("up", hidden, intermediate),
            ("down", intermediate, hidden),
        ):
            names = []
            for expert in range(experts):
                name = f"text/layers/{layer}/moe/experts/{expert}/{role}"
                tensor = f"model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                recipe.assign(
                    name,
                    format="exl3",
                    layout="exl3_expert_bank",
                    method="import_exl3_bank",
                    source=exl3_expert_source(exl3, tensor, expected=(k, n)),
                )
                names.append(name)
            recipe.group(names)


RECIPES = {
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_6_35b_a3b_exl3": qwen3_6_35b_a3b_exl3,
    "qwen3_8_27b_exl3_dense": qwen3_8_27b_exl3_dense,
    "qwen3_8_27b_exl3_sc385": qwen3_8_27b_exl3_sc385,
    "qwen3_8_flash_next": qwen3_8_flash_next,
    "qwen4_35b_a3b": qwen4_35b_a3b,
}
