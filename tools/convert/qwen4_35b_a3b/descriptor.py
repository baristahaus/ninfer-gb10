"""Qwen4-35B-A3B (Flash-Next vocabulary) v3 component and logical-use description.

Mirrors ``qwen3_8_flash_next_125b_a6b/descriptor.py``: one logical binding per
tensor object, an ``AllowA4`` Use with its activation-divisor auxiliary on every
NVFP4 expert bank, and an ``A16Only`` Use on every other multi-row projection.
The PLE table and the raw hash-control resource carry no mathematical Use.
"""

from __future__ import annotations

from . import inventory


def text_config() -> dict:
    """The stored text configuration (the q38fn registry and startup read these fields)."""
    return {
        "architectures": ["Qwen3_8FlashNextForCausalLM"],
        "model_type": "qwen3_8_flash_next_text",
        "hidden_size": inventory.HIDDEN,
        "num_hidden_layers": len(inventory.LAYERS),
        "vocab_size": inventory.VOCABULARY,
        "num_experts": inventory.EXPERTS,
        # Variant geometry the 35B package selects on.
        "full_attention_interval": inventory.FULL_ATTENTION_INTERVAL,
        "full_attention_layers": list(inventory.FULL_ATTENTION_LAYERS),
        "hc_count": inventory.HC_STREAMS,
        "hc_lowrank": inventory.HC_LOWRANK,
        "num_attention_heads": inventory.QUERY_HEADS,
        "num_key_value_heads": inventory.KV_HEADS,
        "head_dim": inventory.HEAD_DIM,
        "indexer_n_heads": inventory.INDEXER_HEADS,
        "indexer_kv_heads": inventory.INDEXER_KV_HEADS,
        "indexer_head_dim": inventory.INDEXER_HEAD_DIM,
        "linear_num_key_heads": inventory.GDN_KEY_HEADS,
        "linear_num_value_heads": inventory.GDN_VALUE_HEADS,
        "linear_key_head_dim": inventory.GDN_HEAD_DIM,
        "linear_value_head_dim": inventory.GDN_HEAD_DIM,
        "linear_conv_kernel_dim": inventory.GDN_CONV_KERNEL,
        "moe_intermediate_size": inventory.EXPERT_INTERMEDIATE,
        "shared_expert_intermediate_size": inventory.SHARED_INTERMEDIATE,
        "num_experts_per_tok": 8,
        "ple_layer_ids": [inventory.PLE_LAYER + 1],
        "ple_width": inventory.PLE_WIDTH,
        "ple_rows": inventory.PLE_ROWS,
        "ple_shards": inventory.PLE_SHARDS,
        "ple_rows_per_shard": inventory.PLE_ROWS_PER_SHARD,
    }


def describe(objects):
    components = {
        "text": {"config": text_config(), "resources": {}},
    }
    bindings, uses = {}, []
    names = {o["id"] for o in objects}
    for obj in objects:
        name = obj["id"]
        if obj["kind"] == "resource":
            role = name.removeprefix("frontend/")
            components["text"]["resources"][role] = name
            continue
        bindings[name] = {"object": name}
        if obj["layout"] == inventory.EXPERT_NVFP4:
            auxiliary = name + "_input_divisors"
            if auxiliary not in names:
                raise ValueError(f"{name}: missing activation divisors")
            uses.append({"parameter": name, "input": name + "/input",
                         "activation_policy": "AllowA4",
                         "auxiliaries": {"activation_divisor": {"object": auxiliary}}})
        elif len(obj["shape"]) >= 2 and obj["format"] not in ("fp8_e4m3fn", inventory.NF4):
            uses.append({"parameter": name, "input": name + "/input",
                         "activation_policy": "A16Only"})
    return {"components": components, "bindings": bindings, "uses": uses}
