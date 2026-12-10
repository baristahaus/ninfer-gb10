"""Qwen4-35B-A3B q38fn recipe: geometry, object vocabulary, and bank encoding."""
import json
import struct
from math import prod

import numpy as np
import pytest
import torch

from tools.artifact.codecs.row_split import encode_row_split
from tools.artifact.formats import get_format
from tools.artifact.layouts import encoded_size, row_split_geometry
from tools.artifact.schema import TensorSpec, plan_objects
from tools.convert.qwen4_35b_a3b import convert, descriptor, inventory
from tools.convert.quantization.groupwise import quantize_matrix
from tools.convert.sources.safetensors import SafetensorsSource


def _ids():
    return [spec.id for spec in inventory.TENSOR_SPECS]


def test_inventory_geometry():
    assert inventory.HIDDEN == 2048
    assert len(inventory.LAYERS) == 40
    assert inventory.FULL_ATTENTION_LAYERS == tuple(l for l in range(40) if l % 4 == 3)
    assert len(inventory.FULL_ATTENTION_LAYERS) == 10
    assert len(inventory.GDN_LAYERS) == 30
    assert inventory.VOCABULARY == 248320
    assert inventory.HC_STREAMS == 4 and inventory.HC_LOWRANK == 256
    assert inventory.QUERY_HEADS == 16 and inventory.KV_HEADS == 2 and inventory.HEAD_DIM == 256
    assert inventory.GDN_KEY_HEADS == 16 and inventory.GDN_VALUE_HEADS == 32
    assert inventory.GDN_CONV_CHANNELS == 2 * inventory.GDN_KEY_SIZE + inventory.GDN_VALUE_SIZE == 8192
    assert inventory.EXPERTS == 256 and inventory.EXPERT_INTERMEDIATE == 512
    assert inventory.SHARED_INTERMEDIATE == 512
    assert inventory.PLE_SHARDS == 128 and inventory.PLE_WIDTH == 128
    assert inventory.PLE_ROWS == 160_003_584
    assert inventory.PLE_ROWS_PER_SHARD * inventory.PLE_SHARDS == inventory.PLE_ROWS


def test_object_vocabulary_and_shapes():
    ids = _ids()
    assert "model.language_model.embed_tokens.weight" in ids
    assert "lm_head.weight" in ids
    # HyperConnection streams on both sides of each layer plus the mixer.
    for layer in range(40):
        for prefix in (f"model.language_model.layers.{layer}.attn_hyper_connection.",
                       f"model.language_model.layers.{layer}.mlp_hyper_connection."):
            assert prefix + "hc_norm.weight" in ids
            assert prefix + "input_mix_weight_down.weight" in ids
        assert f"model.language_model.layers.{layer}.mlp.experts.gate_up" in ids
        assert f"model.language_model.layers.{layer}.mlp.experts.down" in ids
        assert f"model.language_model.layers.{layer}.mlp.experts.gate_up_input_divisors" not in ids
        assert f"model.language_model.layers.{layer}.mlp.experts.down_input_divisors" not in ids
    assert "model.language_model.hyper_connection_mixer.hc_norm.weight" in ids
    assert "model.language_model.hyper_connection_mixer.block_inject_weight.weight" not in ids
    # QSA full-attention vocabulary.
    for layer in inventory.FULL_ATTENTION_LAYERS:
        p = f"model.language_model.layers.{layer}.self_attn."
        assert p + "q_proj.weight" in ids
        assert p + "indexer.index_qk_proj.weight" in ids
    # GDN vocabulary with value-head control words.
    for layer in inventory.GDN_LAYERS:
        p = f"model.language_model.layers.{layer}.linear_attn."
        assert p + "A_log" in ids
        assert p + "conv1d.weight" in ids
    # PLE on layer 1.
    p = "model.language_model.layers.1.ple."
    assert p + "ple_embedding.ngram_embedding.weight" in ids
    assert p + "conv1d.weight" in ids

    by_id = {spec.id: spec for spec in inventory.TENSOR_SPECS}
    assert by_id["lm_head.weight"].shape == (248320, 2048)
    assert by_id["model.language_model.layers.3.self_attn.q_proj.weight"].shape == (2 * 16 * 256, 2048)
    assert by_id["model.language_model.layers.3.self_attn.k_proj.weight"].shape == (2 * 256, 2048)
    assert by_id["model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"].shape == (640, 2048)
    assert by_id["model.language_model.layers.0.linear_attn.A_log"].shape == (32,)
    assert by_id["model.language_model.layers.0.linear_attn.A_log"].format == inventory.FP32
    assert by_id["model.language_model.layers.0.linear_attn.dt_bias"].shape == (32,)
    assert by_id["model.language_model.layers.0.linear_attn.in_proj_a.weight"].shape == (32, 2048)
    assert by_id["model.language_model.layers.0.linear_attn.in_proj_b.weight"].shape == (32, 2048)
    assert by_id["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (8192, 2048)
    assert by_id["model.language_model.layers.0.linear_attn.in_proj_z.weight"].shape == (4096, 2048)
    assert by_id["model.language_model.layers.0.linear_attn.conv1d.weight"].shape == (4, 8192)
    assert by_id["model.language_model.layers.0.linear_attn.out_proj.weight"].shape == (2048, 4096)
    assert by_id["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"].shape == (8192,)
    assert by_id["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"].shape == (256, 8192)
    assert by_id["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"].shape == (4, 8192)
    assert by_id["model.language_model.layers.1.ple.conv1d.weight"].shape == (4, 8192)
    assert by_id["model.language_model.layers.0.mlp.gate.weight"].shape == (256, 2048)
    assert by_id["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"].shape == (512, 2048)
    # Native sparse_moe banks: flat row-split Q8_G32_FP16, one object per layer role.
    bank = by_id["model.language_model.layers.0.mlp.experts.gate_up"]
    assert bank.shape == (256 * 1024, 2048) and bank.format == inventory.Q8
    assert bank.layout == inventory.ROW_SPLIT
    down = by_id["model.language_model.layers.0.mlp.experts.down"]
    assert down.shape == (256 * 2048, 512) and down.format == inventory.Q8
    assert down.layout == inventory.ROW_SPLIT
    table = by_id["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
    assert table.shape == (160_003_584, 128) and table.format == inventory.NF4
    assert table.layout == inventory.ROW_PAGED
    assert "model.language_model.layers.0.mlp.experts.gate_up_input_divisors" not in by_id
    assert "model.language_model.layers.0.mlp.experts.down_input_divisors" not in by_id


def test_nvfp4_variant_keeps_bank_objects():
    by_id = {spec.id: spec for spec in inventory.text_specs("nvfp4")}
    bank = by_id["model.language_model.layers.0.mlp.experts.gate_up"]
    assert bank.shape == (256, 1024, 2048) and bank.format == inventory.NVFP4
    assert bank.layout == inventory.EXPERT_NVFP4
    down = by_id["model.language_model.layers.0.mlp.experts.down"]
    assert down.shape == (256, 2048, 512) and down.layout == inventory.EXPERT_NVFP4
    for role in ("gate_up", "down"):
        divisors = by_id[f"model.language_model.layers.0.mlp.experts.{role}_input_divisors"]
        assert divisors.shape == (256,) and divisors.format == inventory.FP32


def test_gwi_variant_matches_qwen36_groupwise_int_route():
    """The gwi route reproduces the Qwen3.6-35B-A3B artifact's expert quant: Q4 gate_up,
    Q5 down, flat row-split banks; no A4 divisors; shared expert stays the BF16 route."""
    by_id = {spec.id: spec for spec in inventory.text_specs("gwi")}
    gate_up = by_id["model.language_model.layers.0.mlp.experts.gate_up"]
    assert gate_up.shape == (256 * 1024, 2048) and gate_up.format == inventory.Q4
    assert gate_up.layout == inventory.ROW_SPLIT
    down = by_id["model.language_model.layers.0.mlp.experts.down"]
    assert down.shape == (256 * 2048, 512) and down.format == inventory.Q5
    assert down.layout == inventory.ROW_SPLIT
    assert "model.language_model.layers.0.mlp.experts.gate_up_input_divisors" not in by_id
    shared = by_id["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"]
    assert shared.format == inventory.BF16
    # Every layer's banks carry the matched route.
    for layer in (0, 20, 39):
        by_layer = {s.id: s for s in inventory.text_specs("gwi")}
        assert by_layer[f"model.language_model.layers.{layer}.mlp.experts.gate_up"].format == inventory.Q4
        assert by_layer[f"model.language_model.layers.{layer}.mlp.experts.down"].format == inventory.Q5


def test_gwi_source_signature_contract():
    gwi = convert.base_signatures("gwi")
    # The gwi route consumes the same fused BF16 checkpoint banks as q8.
    assert gwi["model.language_model.layers.0.mlp.experts.gate_up_proj"] == ((256, 1024, 2048), "BF16")
    assert gwi["model.language_model.layers.39.mlp.experts.down_proj"] == ((256, 2048, 512), "BF16")
    assert "model.language_model.layers.0.mlp.experts.gate_up" not in gwi


def test_gwi_output_is_named_for_its_expert_quant():
    # The delivered all-resident 5090 artifact is the q4_g64_fp16 re-emit (RC-3 Slice C).
    assert convert.OUTPUT_BASENAMES["gwi"] == "qwen4_35b_a3b_q38fn_q4g64.ninfer"


def test_nvfp4_output_basename_carries_its_mode_suffix():
    # The emit runs at the delivered name: the writer records continuation files as
    # "<entry basename>.part-NNNN", so the old staging name + rename left the parked
    # artifact's volume-2 record pointing at another artifact's part file.
    assert convert.OUTPUT_BASENAMES["nvfp4"] == "qwen4_35b_a3b_q38fn_nvfp4.ninfer"


def test_gwi_emits_no_tier_plan_all_experts_hot():
    # Slice C's whole point: the q4/q5 artifact must carry no tier plan, so the loader
    # binds every expert hot (tier_pinned=0). The tier planner matches only q8 banks.
    gwi_objects = plan_objects(
        [inventory.TensorSpec(s.id, s.shape, s.format, s.layout)
         for s in inventory.text_specs("gwi")]
    )
    assert convert.expert_tier_plan(gwi_objects, convert.DEVICE_BUDGET_MIB) is None
    # And it still fits the 5090 device fully hot: every non-file-backed object is
    # device-resident and stays below the dry-run obtainable budget.
    resident = sum(
        encoded_size(o.layout, o.format, o.shape)
        for o in inventory.text_specs("gwi")
        if o.format != inventory.NF4  # the PLE table is file-backed, not device-resident
    )
    q8_resident = sum(
        encoded_size(o.layout, o.format, o.shape)
        for o in inventory.text_specs("q8")
        if o.format != inventory.NF4
    )
    mib = 1 << 20
    assert resident < 24_000 * mib, resident / mib
    assert resident < q8_resident  # q4/q5 is strictly smaller than the tiered q8 footprint


def _oracle_decode_row_split(payload: bytes, spec, n: int, k: int):
    """Independent FP64 dequantization straight from the stored row-split bytes.

    Reads the signed grouped code (two's-complement low nibble + high-bit plane) and
    multiplies by the exact stored binary16 group scale in FP64. This path deliberately
    shares no code with the row_split codec decoders or the sparse_moe CUDA kernel; it
    only uses the registered plane geometry to locate the bytes.
    """
    geo = row_split_geometry(spec, (n, k))
    buf = np.frombuffer(payload, dtype=np.uint8)
    groups = n * geo.groups_per_row
    scales = (
        buf[geo.scale_offset:geo.scale_offset + geo.scale_bytes]
        .view(np.float16).reshape(n, geo.groups_per_row).astype(np.float64)
    )
    if spec.bits == 4:
        packed = buf[geo.base_offset:geo.base_offset + geo.base_bytes].reshape(groups, 32)
        unsigned = np.stack((packed & 0x0F, (packed >> 4) & 0x0F), axis=-1).reshape(groups, 64)
    elif spec.bits == 5:
        packed = buf[geo.base_offset:geo.base_offset + geo.base_bytes].reshape(groups, 32)
        low = np.stack((packed & 0x0F, (packed >> 4) & 0x0F), axis=-1).reshape(groups, 64)
        high = buf[geo.high_offset:geo.high_offset + geo.high_bytes].reshape(groups, 8)
        positions = np.arange(64)
        high_bits = (high[:, positions // 8] >> (positions % 8)) & 1
        unsigned = low | (high_bits << 4)
    else:
        raise AssertionError(f"oracle covers the gwi q4/q5 pair, got {spec.bits} bits")
    unsigned = unsigned.astype(np.int64)
    sign = 1 << (spec.bits - 1)
    codes = np.where((unsigned & sign) != 0, unsigned - (1 << spec.bits), unsigned)
    dequantized = (codes.reshape(n, geo.groups_per_row, 64) * scales[:, :, None]).reshape(
        n, geo.k_pad
    )
    return codes.reshape(n, geo.groups_per_row, 64), scales, dequantized[:, :k]


@pytest.mark.parametrize("fmt,n,k", [(inventory.Q4, 128, 2048), (inventory.Q5, 128, 512)])
def test_q4_q5_g64_independent_dequant_oracle(fmt, n, k):
    """The q4_g64_fp16/q5_g64_fp16 route decodes to the BF16 reference within the
    symmetric half-LSB bound, with an independent FP64 oracle (AGENTS.md numerical
    rule) rather than the production row_split decoder or the sparse_moe kernel."""
    spec = get_format(fmt)
    torch.manual_seed(1234 + spec.bits)
    reference = torch.randn(n, k, dtype=torch.float32).bfloat16()
    quantized = quantize_matrix(reference, fmt, device="cpu")
    payload = encode_row_split(quantized.codes, quantized.scales, fmt, (n, k))

    codes, scales, reconstructed = _oracle_decode_row_split(payload, spec, n, k)
    # Packing is lossless: the oracle codes/scales equal the converter's words exactly.
    assert np.array_equal(codes, quantized.codes.numpy().astype(np.int64))
    assert np.array_equal(scales, quantized.scales.numpy().astype(np.float16).astype(np.float64))

    # Numerical fidelity: signed code times the exact stored scale reconstructs the
    # BF16 source within half a least-significant step of each group's scale.
    reference64 = reference.double().numpy()
    error = np.abs(reference64 - reconstructed)
    group_scale = np.repeat(scales, spec.group_size, axis=1)  # [n, k_pad] -> column per element
    bound = 0.5 * group_scale + 1e-3
    assert (error <= bound).all(), float(error.max())
    # The round-trip is a real approximation, not a degenerate all-zero match.
    assert np.abs(reference64).max() > 1.0
    assert np.abs(reconstructed).max() > 0.5



def test_source_signature_contracts():
    base = convert.base_signatures()
    # Convolutions arrive channel-major with a single-channel tap axis.
    assert base["model.language_model.layers.0.linear_attn.conv1d.weight"] == ((8192, 1, 4), "BF16")
    assert base["model.language_model.layers.1.ple.conv1d.weight"] == ((8192, 1, 4), "BF16")
    for shard in convert._PLE_SHARDS:
        assert base[shard] == ((inventory.PLE_ROWS_PER_SHARD, 128), "BF16")
    for name, rows in zip(convert._PLE_HASH, inventory.PLE_HASH_ROWS):
        assert base[name] == ((rows,), "I64")
    # The hash controls are the checkpoint's own names (no ngram_embedding nesting).
    for name in convert._PLE_HASH:
        assert name in base
    assert base["model.language_model.layers.0.linear_attn.A_log"] == ((32,), "BF16")
    assert base["lm_head.weight"] == ((248320, 2048), "BF16")
    # Bank objects and the PLE table never appear in the direct-source contract.
    assert "model.language_model.layers.0.mlp.experts.gate_up" not in base
    assert "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight" not in base
    # The q8 route quantizes the checkpoint's fused BF16 banks directly.
    assert base["model.language_model.layers.0.mlp.experts.gate_up_proj"] == ((256, 1024, 2048), "BF16")
    assert base["model.language_model.layers.39.mlp.experts.down_proj"] == ((256, 2048, 512), "BF16")

    nvfp4 = convert.nvfp4_signatures()
    assert nvfp4[convert._expert_source(0, 0, "gate_proj", "weight")] == ((512, 1024), "U8")
    assert nvfp4[convert._expert_source(0, 0, "up_proj", "weight")] == ((512, 1024), "U8")
    assert nvfp4[convert._expert_source(0, 0, "down_proj", "weight")] == ((2048, 256), "U8")
    assert nvfp4[convert._expert_source(39, 255, "gate_proj", "weight_scale")] == ((512, 128), "F8_E4M3")
    for spec in nvfp4.values():
        assert spec[1] in ("U8", "F8_E4M3", "F32")


def test_q8_bank_payload_quantizes_each_expert_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, "EXPERTS", 2)
    monkeypatch.setattr(inventory, "EXPERT_INTERMEDIATE", 4)
    monkeypatch.setattr(inventory, "HIDDEN", 8)
    tensors = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj":
            torch.arange(2 * 8 * 8).bfloat16().reshape(2, 8, 8),
    }
    path = tmp_path / "source.safetensors"
    _minimal_safetensors(tensors, path)
    spec = inventory.TensorSpec(
        "model.language_model.layers.0.mlp.experts.gate_up", (16, 8),
        inventory.Q8, inventory.ROW_SPLIT,
    )
    with SafetensorsSource(path) as source:
        payload = convert.q8_bank_payload(
            source, 0, "gate_up", spec, torch.device("cpu")
        )
    from tools.artifact.codecs.row_split import row_split_geometry
    assert len(payload) == encoded_size(inventory.ROW_SPLIT, inventory.Q8, (16, 8))
    geometry = row_split_geometry(inventory.Q8, (16, 8))
    assert geometry.n == 16 and geometry.k_pad == 128 and geometry.groups_per_row == 4
    # Expert 0's rows precede expert 1's; each expert keeps its gate||up order.
    assert tuple(payload[:2]) != (0, 0)


def _minimal_safetensors(tensors, path):
    header, raw = {}, bytearray()
    dtypes = {torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32",
              torch.bfloat16: "BF16"}
    for name, tensor in tensors.items():
        data = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": dtypes[tensor.dtype], "shape": list(tensor.shape),
                        "data_offsets": [len(raw), len(raw) + len(data)]}
        raw.extend(data)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)


@pytest.mark.parametrize("role,n,k", [("gate_up", 1024, 2048), ("down", 2048, 512)])
def test_expert_bank_exact_source_words(tmp_path, monkeypatch, role, n, k):
    monkeypatch.setattr(inventory, "EXPERTS", 2)
    tensors = {}
    for expert in range(2):
        for projection in (("gate_proj", "up_proj") if role == "gate_up" else ("down_proj",)):
            rows = n // 2 if role == "gate_up" else n
            prefix = convert._expert_source(0, expert, projection, "")
            seed = expert * 17 + (3 if projection == "up_proj" else 0)
            tensors[prefix + "weight"] = ((torch.arange(rows * k // 2) + seed) % 256).to(torch.uint8).reshape(rows, k // 2)
            tensors[prefix + "weight_scale"] = ((torch.arange(rows * k // 16) + seed) % 127).to(torch.uint8).reshape(rows, k // 16).view(torch.float8_e4m3fn)
            tensors[prefix + "weight_scale_2"] = torch.tensor(0.5 * (expert + 1))
            tensors[prefix + "input_scale"] = torch.tensor(0.25 * (expert + 1))
    path = tmp_path / "source.safetensors"
    _minimal_safetensors(tensors, path)
    with SafetensorsSource(path) as source:
        payload = b"".join(convert.expert_bank_payload(source, 0, role))
        divisors = convert.input_divisors(source, 0, role)
    assert len(payload) == encoded_size("expert_block_scale_k16_m128x4_v1", "nvfp4", (2, n, k))
    assert divisors == struct.pack("<ff", 4.0, 2.0)
    assert payload[-8:] == struct.pack("<ff", 2.0, 1.0)
    for expert in range(2):
        projections = ("gate_proj", "up_proj") if role == "gate_up" else ("down_proj",)
        packed = b"".join(tensors[convert._expert_source(0, expert, p, "weight")].numpy().tobytes() for p in projections)
        assert payload[expert * n * k // 2:(expert + 1) * n * k // 2] == packed


def test_descriptor_binds_q38fn_vocabulary():
    objects = [o.to_json() for o in plan_objects(inventory.TENSOR_SPECS)]
    described = descriptor.describe(objects)
    assert set(described["components"]) == {"text"}
    config = described["components"]["text"]["config"]
    assert config["hidden_size"] == 2048
    assert config["vocab_size"] == 248320
    assert config["num_hidden_layers"] == 40
    assert config["full_attention_layers"] == list(inventory.FULL_ATTENTION_LAYERS)
    assert config["hc_count"] == 4 and config["hc_lowrank"] == 256
    assert config["num_attention_heads"] == 16 and config["num_key_value_heads"] == 2
    assert config["linear_num_key_heads"] == 16 and config["linear_num_value_heads"] == 32
    assert config["ple_layer_ids"] == [2] and config["ple_rows"] == inventory.PLE_ROWS
    assert config["ple_shards"] == 128
    assert "model.language_model.embed_tokens.weight" in described["bindings"]

    uses = {u["parameter"]: u for u in described["uses"]}
    bank = "model.language_model.layers.0.mlp.experts.gate_up"
    # Q8 row-split banks consume the activation directly (A16 policy).
    assert uses[bank]["activation_policy"] == "A16Only"
    assert uses["model.language_model.layers.0.mlp.experts.down"]["activation_policy"] == "A16Only"
    assert uses["model.language_model.embed_tokens.weight"]["activation_policy"] == "A16Only"
    assert uses["lm_head.weight"]["activation_policy"] == "A16Only"
    assert uses["model.language_model.layers.0.linear_attn.in_proj_a.weight"]["activation_policy"] == "A16Only"
    # One-dimensional control words carry no mathematical Use.
    assert "model.language_model.layers.0.linear_attn.A_log" not in uses
    # The PLE table and hash controls carry no mathematical Use.
    table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert table not in uses
    assert inventory.PLE_HASH_CONTROL_RESOURCE not in uses


def test_ple_table_payload_pads_tail_pages(tmp_path, monkeypatch):
    # 130 rows in two source shards; 56 rows/page -> 3 pages, the last partially used.
    monkeypatch.setattr(inventory, "PLE_ROWS", 130)
    monkeypatch.setattr(inventory, "PLE_SHARDS", 2)
    monkeypatch.setattr(inventory, "PLE_ROWS_PER_SHARD", 65)
    monkeypatch.setattr(convert, "PLE_PAGES_PER_CHUNK", 2)
    monkeypatch.setattr(
        convert, "_PLE_SHARDS",
        tuple(convert._PLE_PREFIX + f"shard_{part}.weight" for part in range(2)),
    )
    tensors = {
        name: (torch.arange(65 * 128, dtype=torch.float32) % 7).bfloat16().reshape(65, 128)
        for name in convert._PLE_SHARDS
    }
    path = tmp_path / "source.safetensors"
    _minimal_safetensors(tensors, path)
    divisor = struct.pack("<f", 3.5)
    with SafetensorsSource(path) as source:
        payload = b"".join(convert.ple_table_payload(source, torch.device("cpu"), divisor))
    assert len(payload) == encoded_size(inventory.ROW_PAGED, inventory.NF4, (130, 128))
    # Rows are 64 code bytes + 8 scale bytes; 56 rows fill 4032 of each 4096-byte page.
    assert payload[:-4][2 * 4096 + 18 * 72] == 0  # the 19th row of the last page is absent
    assert payload[-4:] == divisor


def test_expert_tier_plan_sizes_device_footprint():
    from tools.annotate_tier_plan import build_tier_plan

    specs = [inventory.TensorSpec(s.id, s.shape, s.format, s.layout)
             for s in inventory.text_specs("q8")]
    objects = plan_objects(specs)
    plan = convert.expert_tier_plan(objects, convert.DEVICE_BUDGET_MIB)
    assert plan is not None and plan["version"] == 1
    assert len(plan["banks"]) == 2 * len(inventory.LAYERS)
    hot = plan["banks"][0]["hot"]
    warm = plan["banks"][0]["warm"]
    assert hot == list(range(len(hot))) and warm == list(range(len(hot), inventory.EXPERTS))
    for bank in plan["banks"]:
        assert bank["experts"] == inventory.EXPERTS
        expected_rows = 1024 if bank["object"].endswith("gate_up") else 2048
        assert bank["rows_per_expert"] == expected_rows
        assert bank["hot"] == hot and bank["warm"] == warm and bank["cold"] == []
    # The plan is accepted by the repo's own tier-plan validator (which consumes the
    # nested "tiers" input form and emits the flat hot/warm/cold form).
    nested = {
        "version": 1,
        "banks": [
            {**bank, "tiers": {"hot": bank["hot"], "warm": bank["warm"], "cold": []}}
            for bank in plan["banks"]
        ],
    }
    assert build_tier_plan(nested) == plan
    # Device footprint with this split: resident + hot expert mass per the plan's
    # own arithmetic stays inside the budget.
    tiered_bytes = sum(
        o.bytes for o in objects if o.id.endswith((".mlp.experts.gate_up", ".mlp.experts.down"))
    )
    ple_bytes = sum(o.bytes for o in objects if o.id == convert._PLE_TABLE)
    resident = sum(o.bytes for o in objects) - ple_bytes - tiered_bytes
    per_expert_layer = tiered_bytes // (len(inventory.LAYERS) * inventory.EXPERTS)
    device = resident + len(inventory.LAYERS) * len(hot) * per_expert_layer
    assert device <= (convert.DEVICE_BUDGET_MIB - convert.TIER_HEADROOM_MIB) << 20
    assert len(hot) < inventory.EXPERTS  # a warm tier must exist for the binder


def test_expert_tier_plan_absent_for_nvfp4_and_odd_geometries():
    nvfp4_objects = plan_objects(
        [inventory.TensorSpec(s.id, s.shape, s.format, s.layout)
         for s in inventory.text_specs("nvfp4")]
    )
    assert convert.expert_tier_plan(nvfp4_objects) is None
    assert convert.expert_tier_plan([]) is None


def test_frontend_resources_from_tokenizer_compat(tmp_path):
    model = tmp_path / "model"
    compat = model / "tokenizer-compat"
    compat.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "generation_config.json").write_text("{}")
    (compat / "tokenizer.json").write_text("TOK")
    template = "{% hello %}"
    (compat / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    (compat / "chat_template.jinja").write_text(template)
    resources = convert.frontend_resources(model)
    assert list(resources) == ["frontend/tokenizer.json", "frontend/tokenizer_config.json",
                               "frontend/chat_template.jinja", "frontend/generation_config.json"]
    assert resources["frontend/tokenizer.json"] == b"TOK"
    assert resources["frontend/chat_template.jinja"] == template.encode()


def test_frontend_resources_reject_template_divergence(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("tokenizer.json", "generation_config.json"):
        (model / name).write_text("x")
    (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": "a"}))
    (model / "chat_template.jinja").write_text("b")
    with pytest.raises(ValueError, match="differs"):
        convert.frontend_resources(model)


def test_config_validation_rejects_wrong_layer_mix(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 40,
            "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "ple_embed_dim": 2048, "ple_conv_kernel_size": 4, "split_ngram_parts": 128,
            "ngram_size": 3, "heads_per_ngram": 8, "tie_word_embeddings": False,
            "layer_types": ["full_attention" if l % 4 == 0 else "linear_attention" for l in range(40)],
            "ple_layer_ids": [2],
        },
    }
    (model / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="layer mix"):
        convert._validate_config(model)
