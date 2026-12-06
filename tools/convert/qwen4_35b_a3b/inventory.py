"""Closed persistent-object contract for Qwen4-35B-A3B on the Flash-Next vocabulary.

The object ids, per-role shapes and representations mirror
``tools/convert/qwen3_8_flash_next_125b_a6b/inventory.py`` exactly; only the
geometry differs. The q38fn family consumes the checkpoint's native tensor
names and layouts (no logical rename or re-split), so the 35B sibling package
binds the same names with 2048-class dimensions:

    hidden 2048, 40 layers (10 full-attention QSA at layer % 4 == 3, 30 GDN),
    HyperConnection 4 streams / lowrank 256, QSA 16 query / 2 kv heads at
    head_dim 256, GDN 16 key / 32 value heads at head_dim 128,
    PLE 128-wide NF4 over 160,003,584 rows in 128 source shards,
    MoE 256 experts, top-8, intermediate 512 (+512 shared), vocab 248,320.
"""

from __future__ import annotations

from tools.artifact.schema import TensorSpec


MODEL_ID = "qwen4-35b-a3b-q38fn"
WEIGHTS_ID = "nvfp4-a16"
TARGET_KEY = "qwen4_35b_a3b"

BF16 = "bf16"
FP32 = "fp32"
NF4 = "nf4_g16_e4m3fn"
NVFP4 = "nvfp4"
Q8 = "q8_g32_fp16"
Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
I32 = "int32"
CONTIGUOUS = "contiguous_le_v1"
ROW_SPLIT = "row_split_k128_v1"
EXPERT_NVFP4 = "expert_block_scale_k16_m128x4_v1"
ROW_PAGED = "row_paged_g16_4k_v1"

# Routed-expert emission: "q8" (the native ops::sparse_moe route, default), "nvfp4"
# (the frozen 125B-family bank layout, kept for the A4 route), or "gwi" (the
# groupwise-int route the Qwen3.6-35B-A3B artifact uses: Q4_G64 gate_up, Q5_G64 down).
MOE_MODES = ("q8", "nvfp4", "gwi")

# Text geometry (the HF ``text_config`` values this recipe accepts).
HIDDEN = 2048
LAYERS = tuple(range(40))
FULL_ATTENTION_INTERVAL = 4
FULL_ATTENTION_LAYERS = tuple(layer for layer in LAYERS if layer % 4 == 3)
GDN_LAYERS = tuple(layer for layer in LAYERS if layer not in FULL_ATTENTION_LAYERS)
VOCABULARY = 248320
HC_STREAMS = 4
HC_LOWRANK = 256
RESIDUAL_WIDTH = HIDDEN * HC_STREAMS

QUERY_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
QUERY_SIZE = QUERY_HEADS * HEAD_DIM
KV_SIZE = KV_HEADS * HEAD_DIM
INDEXER_HEADS = 4
INDEXER_KV_HEADS = 1
INDEXER_HEAD_DIM = 128
INDEXER_ROWS = (INDEXER_HEADS + INDEXER_KV_HEADS) * INDEXER_HEAD_DIM

GDN_KEY_HEADS = 16
GDN_VALUE_HEADS = 32
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4
GDN_KEY_SIZE = GDN_KEY_HEADS * GDN_HEAD_DIM
GDN_VALUE_SIZE = GDN_VALUE_HEADS * GDN_HEAD_DIM
GDN_CONV_CHANNELS = 2 * GDN_KEY_SIZE + GDN_VALUE_SIZE

EXPERTS = 256
EXPERT_INTERMEDIATE = 512
SHARED_INTERMEDIATE = 512

PLE_LAYER = 1
PLE_WIDTH = 128
PLE_SHARDS = 128
PLE_ROWS_PER_SHARD = 1_250_028
PLE_ROWS = PLE_SHARDS * PLE_ROWS_PER_SHARD
PLE_CONV_KERNEL = 4

RESOURCE_SPECS = tuple(
    name
    for name in (
        "frontend/tokenizer.json",
        "frontend/tokenizer_config.json",
        "frontend/chat_template.jinja",
        "frontend/generation_config.json",
    )
)

# The PLE n-gram hash constants are stored verbatim (three int64 arrays) because the
# 35B hash moduli differ from the 125B family constants baked into the runtime.
PLE_HASH_CONTROL_RESOURCE = "frontend/ple_hash_controls"
PLE_HASH_FIELDS = (
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
)
PLE_HASH_ROWS = (3, 16, 16)


def direct(name: str, shape: tuple[int, ...], numeric_format: str = BF16) -> TensorSpec:
    return TensorSpec(name, shape, numeric_format, CONTIGUOUS)


def _hyperconnection(prefix: str, *, inject: bool) -> tuple[TensorSpec, ...]:
    specs = [
        direct(prefix + "hc_norm.weight", (RESIDUAL_WIDTH,)),
        direct(prefix + "input_mix_weight_down.weight", (HC_LOWRANK, RESIDUAL_WIDTH)),
        direct(prefix + "input_mix_weight_up.weight", (RESIDUAL_WIDTH, HC_LOWRANK)),
    ]
    if inject:
        specs.insert(
            0, direct(prefix + "block_inject_weight.weight", (HC_STREAMS, RESIDUAL_WIDTH))
        )
    return tuple(specs)


def _attention(prefix: str) -> tuple[TensorSpec, ...]:
    return (
        direct(prefix + "q_proj.weight", (2 * QUERY_SIZE, HIDDEN)),
        direct(prefix + "k_proj.weight", (KV_SIZE, HIDDEN)),
        direct(prefix + "v_proj.weight", (KV_SIZE, HIDDEN)),
        direct(prefix + "o_proj.weight", (HIDDEN, QUERY_SIZE)),
        direct(prefix + "q_norm.weight", (HEAD_DIM,)),
        direct(prefix + "k_norm.weight", (HEAD_DIM,)),
        direct(prefix + "indexer.index_qk_proj.weight", (INDEXER_ROWS, HIDDEN)),
        direct(prefix + "indexer.q_layernorm.weight", (INDEXER_HEAD_DIM,)),
        direct(prefix + "indexer.k_layernorm.weight", (INDEXER_HEAD_DIM,)),
    )


def _gdn(prefix: str) -> tuple[TensorSpec, ...]:
    return (
        # The control words are stored as exact FP32 expansions of the checkpoint BF16
        # words so the persistent state transition uses the shared Gated DeltaNet contract.
        direct(prefix + "A_log", (GDN_VALUE_HEADS,), FP32),
        direct(prefix + "dt_bias", (GDN_VALUE_HEADS,), FP32),
        direct(prefix + "conv1d.weight", (GDN_CONV_KERNEL, GDN_CONV_CHANNELS)),
        direct(prefix + "in_proj_a.weight", (GDN_VALUE_HEADS, HIDDEN)),
        direct(prefix + "in_proj_b.weight", (GDN_VALUE_HEADS, HIDDEN)),
        direct(prefix + "in_proj_qkv.weight", (GDN_CONV_CHANNELS, HIDDEN)),
        direct(prefix + "in_proj_z.weight", (GDN_VALUE_SIZE, HIDDEN)),
        direct(prefix + "norm.weight", (GDN_HEAD_DIM,)),
        direct(prefix + "out_proj.weight", (HIDDEN, GDN_VALUE_SIZE)),
    )


def _ple(prefix: str) -> tuple[TensorSpec, ...]:
    return (
        direct(prefix + "conv1d.weight", (PLE_CONV_KERNEL, RESIDUAL_WIDTH)),
        direct(prefix + "key_proj.weight", (RESIDUAL_WIDTH, HIDDEN)),
        direct(prefix + "norm_conv.weight", (RESIDUAL_WIDTH,)),
        direct(prefix + "norm_key.weight", (RESIDUAL_WIDTH,)),
        direct(prefix + "norm_query.weight", (RESIDUAL_WIDTH,)),
        direct(prefix + "value_proj.weight", (HIDDEN, HIDDEN)),
        TensorSpec(
            prefix + "ple_embedding.ngram_embedding.weight",
            (PLE_ROWS, PLE_WIDTH),
            NF4,
            ROW_PAGED,
        ),
    )


def _routed_banks(prefix: str, moe: str) -> tuple[TensorSpec, ...]:
    if moe == "nvfp4":
        return (
            TensorSpec(
                prefix + "experts.gate_up",
                (EXPERTS, 2 * EXPERT_INTERMEDIATE, HIDDEN),
                NVFP4,
                EXPERT_NVFP4,
            ),
            direct(prefix + "experts.gate_up_input_divisors", (EXPERTS,), FP32),
            TensorSpec(
                prefix + "experts.down",
                (EXPERTS, HIDDEN, EXPERT_INTERMEDIATE),
                NVFP4,
                EXPERT_NVFP4,
            ),
            direct(prefix + "experts.down_input_divisors", (EXPERTS,), FP32),
        )
    # The groupwise-int route (the Qwen3.6-35B-A3B artifact's expert quant):
    # flat row-split banks with Q4_G64_FP16 gate_up and Q5_G64_FP16 down —
    # the sparse_moe "main" codec profile (decode + prefill).
    if moe == "gwi":
        return (
            TensorSpec(
                prefix + "experts.gate_up",
                (EXPERTS * 2 * EXPERT_INTERMEDIATE, HIDDEN),
                Q4,
                ROW_SPLIT,
            ),
            TensorSpec(
                prefix + "experts.down",
                (EXPERTS * HIDDEN, EXPERT_INTERMEDIATE),
                Q5,
                ROW_SPLIT,
            ),
        )
    # The native sparse_moe route admits flat row-split Q8_G32_FP16 banks:
    # routed_gate_up [experts * 2 * intermediate, hidden], routed_down
    # [experts * hidden, intermediate], group 32, fp16 scales.
    return (
        TensorSpec(
            prefix + "experts.gate_up",
            (EXPERTS * 2 * EXPERT_INTERMEDIATE, HIDDEN),
            Q8,
            ROW_SPLIT,
        ),
        TensorSpec(
            prefix + "experts.down",
            (EXPERTS * HIDDEN, EXPERT_INTERMEDIATE),
            Q8,
            ROW_SPLIT,
        ),
    )


def _moe(prefix: str, moe: str = "q8") -> tuple[TensorSpec, ...]:
    return (
        direct(prefix + "gate.weight", (EXPERTS, HIDDEN)),
        direct(prefix + "shared_expert.gate_proj.weight", (SHARED_INTERMEDIATE, HIDDEN)),
        direct(prefix + "shared_expert.up_proj.weight", (SHARED_INTERMEDIATE, HIDDEN)),
        direct(prefix + "shared_expert.down_proj.weight", (HIDDEN, SHARED_INTERMEDIATE)),
        direct(prefix + "shared_expert_gate.weight", (1, HIDDEN)),
        *_routed_banks(prefix, moe),
    )


def _text_specs(moe: str = "q8") -> tuple[TensorSpec, ...]:
    specs: list[TensorSpec] = [
        direct("model.language_model.embed_tokens.weight", (VOCABULARY, HIDDEN))
    ]
    for layer in LAYERS:
        prefix = f"model.language_model.layers.{layer}."
        specs.extend(_hyperconnection(prefix + "attn_hyper_connection.", inject=True))
        if layer in FULL_ATTENTION_LAYERS:
            specs.extend(_attention(prefix + "self_attn."))
        else:
            specs.extend(_gdn(prefix + "linear_attn."))
        if layer == PLE_LAYER:
            specs.extend(_ple(prefix + "ple."))
        specs.extend(_hyperconnection(prefix + "mlp_hyper_connection.", inject=True))
        specs.extend(_moe(prefix + "mlp.", moe))
    specs.extend(
        _hyperconnection("model.language_model.hyper_connection_mixer.", inject=False)
    )
    specs.append(direct("lm_head.weight", (VOCABULARY, HIDDEN)))
    return tuple(specs)


def text_specs(moe: str = "q8") -> tuple[TensorSpec, ...]:
    if moe not in MOE_MODES:
        raise ValueError(f"unknown MoE mode {moe!r}")
    return _text_specs(moe)


def object_specs(moe: str = "q8") -> tuple[str | TensorSpec, ...]:
    return RESOURCE_SPECS + (PLE_HASH_CONTROL_RESOURCE,) + text_specs(moe)


TEXT_TENSOR_SPECS = _text_specs("q8")
TENSOR_SPECS = TEXT_TENSOR_SPECS
OBJECT_SPECS: tuple[str | TensorSpec, ...] = object_specs("q8")

__all__ = [
    "EXPERTS",
    "EXPERT_INTERMEDIATE",
    "FULL_ATTENTION_LAYERS",
    "GDN_LAYERS",
    "HIDDEN",
    "LAYERS",
    "MODEL_ID",
    "OBJECT_SPECS",
    "PLE_LAYER",
    "PLE_ROWS",
    "PLE_ROWS_PER_SHARD",
    "PLE_SHARDS",
    "PLE_WIDTH",
    "RESOURCE_SPECS",
    "TARGET_KEY",
    "TENSOR_SPECS",
    "TEXT_TENSOR_SPECS",
    "WEIGHTS_ID",
    "direct",
]
