"""Build the Qwen4-35B-A3B `.ninfer` artifact on the Flash-Next (q38fn) vocabulary.

This is the 35B sibling of ``tools/convert/qwen3_8_flash_next_125b_a6b/convert.py``.
The checkpoint's numerical words are retained: BF16 projections and HyperConnection
weights are copied directly, channel-wise convolution kernels are transposed to
NInfer's channel-fast runtime layout, the GDN control words become exact FP32
expansions, and the PLE table is encoded once as NF4 group-16 rows in complete
4 KiB pages.

The routed experts come in two modes (``--moe``):

* ``q8`` (default)  the native ``ops::sparse_moe`` route: the checkpoint's fused
  BF16 banks (``mlp.experts.{gate_up,down}_proj``) are quantized to Q8_G32_FP16
  row-split banks — ``experts.gate_up`` [256*1024, 2048] and ``experts.down``
  [256*2048, 512] — matching the ``h2048_i512_e256_k8`` shape policy. Only the
  BF16 checkpoint is consumed.
* ``nvfp4``  the ModelOpt NVFP4 export: each per-projection bank is rearranged
  into the closed expert-bank layout without dequantizing, plus per-expert
  FP32 weight divisors and one ``..._input_divisors`` object per role (the A4
  route, exactly as the 125B artifact does).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import time
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.codecs.nf4 import divisor_word, nf4_rows
from tools.artifact.codecs.nvfp4 import swizzle_nvfp4_scales
from tools.artifact.codecs.row_split import encode_row_split
from tools.artifact.layouts import encoded_size, row_paged_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, plan_objects
from tools.artifact.writer import ArtifactWriter, verify_continuations
from tools.convert.quantization.groupwise import pick_device, quantize_matrix
from tools.convert.quantization.stored_scale import quantize_stored_scale
from tools.convert.sources.safetensors import SafetensorsSource, TensorInfo

from . import descriptor, inventory

OUTPUT_BASENAMES = {
    "q8": "qwen4_35b_a3b_q38fn_q8.ninfer",
    # The delivered NVFP4 artifact carries the mode suffix in its own basename; the emit
    # runs at the final name because the directory's continuation records name the entry
    # basename at write time (a post-emit rename strands them — the parked artifact's
    # volume-2 defect).
    "nvfp4": "qwen4_35b_a3b_q38fn_nvfp4.ninfer",
    # The gwi expert quant (q4_g64_fp16 gate_up / q5_g64_fp16 down) is the all-resident
    # 5090 route; the delivered artifact is named for its expert quant, not the internal mode.
    "gwi": "qwen4_35b_a3b_q38fn_q4g64.ninfer",
}
RECIPE_IDS = {
    "q8": "qwen4_35b_a3b_q38fn_q8_a16-v3",
    "nvfp4": "qwen4_35b_a3b_q38fn_nvfp4_a16-v3",
    "gwi": "qwen4_35b_a3b_q38fn_gwi_a16-v3",
}
# Per-mode checkpoint weights identity (the conversion report's identity block).
WEIGHTS_IDS = {
    "q8": inventory.WEIGHTS_ID,
    "nvfp4": inventory.WEIGHTS_ID,
    "gwi": "groupwise-int-q4q5",
}
SOURCE_REPOSITORY = "Qwen/Qwen4-35B-A3B"
NVFP4_REPOSITORY = "RadixArk/Qwen4-35B-A3B-NVFP4"

# SP-4 tiering: the resident device footprint the smoke gate plans against
# (NINFER_VRAM_BUDGET_MIB=24000), with slack for the CUDA context and decode
# workspace that the demand accounting does not include.
DEVICE_BUDGET_MIB = 24_000
TIER_HEADROOM_MIB = 512

_TEXT = "model.language_model."
_LAYERS = _TEXT + "layers."
_PLE_PREFIX = f"{_LAYERS}{inventory.PLE_LAYER}.ple.ple_embedding."
_PLE_TABLE = _PLE_PREFIX + "ngram_embedding.weight"
_PLE_SHARDS = tuple(
    _PLE_PREFIX + f"ngram_embedding.shard_{part}.weight"
    for part in range(inventory.PLE_SHARDS)
)
_PLE_HASH = tuple(_PLE_PREFIX + field for field in inventory.PLE_HASH_FIELDS)
_CONVOLUTIONS = frozenset(
    [
        f"{_LAYERS}{layer}.linear_attn.conv1d.weight"
        for layer in inventory.GDN_LAYERS
    ]
    + [f"{_LAYERS}{inventory.PLE_LAYER}.ple.conv1d.weight"]
)
# Frontend resources are read from the checkpoint root, falling back to the
# tokenizer-compatibility directory the Qwen4 release ships alongside it.
_RESOURCE_FALLBACK = "tokenizer-compat"

# Rows staged per PLE write; a batch always covers whole 4 KiB pages.
PLE_PAGES_PER_CHUNK = 4096


def read_tensor(reader: SafetensorsSource, name: str) -> torch.Tensor:
    return reader.read_flat(name).reshape(reader.describe(name).shape)


def check_members(label: str, values: dict, expected: dict) -> None:
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"{label}.{key}: expected {value!r}, got {values.get(key)!r}")


def _expert_source(layer: int, expert: int, projection: str, field: str) -> str:
    return (
        f"{_LAYERS}{layer}.mlp.experts.{expert}.{projection}.{field}"
    )


def _bank_name(layer: int, role: str) -> str:
    return f"{_LAYERS}{layer}.mlp.experts.{role}"


def _bank_geometry(role: str) -> tuple[int, int]:
    if role == "gate_up":
        return 2 * inventory.EXPERT_INTERMEDIATE, inventory.HIDDEN
    if role == "down":
        return inventory.HIDDEN, inventory.EXPERT_INTERMEDIATE
    raise ValueError(f"invalid expert bank role: {role}")


def _projections(role: str) -> tuple[str, ...]:
    return ("gate_proj", "up_proj") if role == "gate_up" else ("down_proj",)


def _source_role(object_id: str) -> str | None:
    """The expert-bank role an object id belongs to, or None for a direct object."""
    for layer in inventory.LAYERS:
        for role in ("gate_up", "down"):
            if object_id == _bank_name(layer, role):
                return role
    return None


def _ple_shard_name(row: int) -> tuple[str, int]:
    shard, local = divmod(row, inventory.PLE_ROWS_PER_SHARD)
    return _PLE_SHARDS[shard], local


def _direct_source_specs(moe: str = "q8") -> tuple[inventory.TensorSpec, ...]:
    banks = {
        _bank_name(layer, role)
        for layer in inventory.LAYERS
        for role in ("gate_up", "gate_up_input_divisors", "down", "down_input_divisors")
    }
    return tuple(
        spec
        for spec in inventory.text_specs(moe)
        if spec.id not in banks and spec.id != _PLE_TABLE
    )


def q8_source_signatures() -> dict[str, tuple[tuple[int, ...], str]]:
    """The fused BF16 expert banks the native q8 route quantizes, per layer."""
    return {
        f"{_LAYERS}{layer}.mlp.experts.gate_up_proj":
            ((inventory.EXPERTS, 2 * inventory.EXPERT_INTERMEDIATE, inventory.HIDDEN), "BF16")
        for layer in inventory.LAYERS
    } | {
        f"{_LAYERS}{layer}.mlp.experts.down_proj":
            ((inventory.EXPERTS, inventory.HIDDEN, inventory.EXPERT_INTERMEDIATE), "BF16")
        for layer in inventory.LAYERS
    }


def base_signatures(moe: str = "q8") -> dict[str, tuple[tuple[int, ...], str]]:
    """Exact source signatures the BF16 checkpoint must provide for every direct object.

    The FP32 objects and the transposed convolutions keep their checkpoint dtype
    and natural (channel-major, single-channel) kernel shape.
    """
    expected: dict[str, tuple[tuple[int, ...], str]] = {}
    for spec in _direct_source_specs(moe):
        if spec.id in _CONVOLUTIONS:
            taps, channels = spec.shape
            expected[spec.id] = ((channels, 1, taps), "BF16")
        else:
            expected[spec.id] = (spec.shape, "BF16")
    for name in _PLE_SHARDS:
        expected[name] = ((inventory.PLE_ROWS_PER_SHARD, inventory.PLE_WIDTH), "BF16")
    for name, rows in zip(_PLE_HASH, inventory.PLE_HASH_ROWS):
        expected[name] = ((rows,), "I64")
    if moe in ("q8", "gwi"):
        expected.update(q8_source_signatures())
    return expected


def nvfp4_signatures() -> dict[str, tuple[tuple[int, ...], str]]:
    expected: dict[str, tuple[tuple[int, ...], str]] = {}
    for layer in inventory.LAYERS:
        for expert in range(inventory.EXPERTS):
            for projection, n, k in (
                ("gate_proj", inventory.EXPERT_INTERMEDIATE, inventory.HIDDEN),
                ("up_proj", inventory.EXPERT_INTERMEDIATE, inventory.HIDDEN),
                ("down_proj", inventory.HIDDEN, inventory.EXPERT_INTERMEDIATE),
            ):
                prefix = _expert_source(layer, expert, projection, "")
                expected[prefix + "weight"] = ((n, k // 2), "U8")
                expected[prefix + "weight_scale"] = ((n, k // 16), "F8_E4M3")
                expected[prefix + "weight_scale_2"] = ((), "F32")
                expected[prefix + "input_scale"] = ((), "F32")
    return expected


def validate_signatures(
    reader: SafetensorsSource, expected: dict[str, tuple[tuple[int, ...], str]]
) -> dict[str, int]:
    """Require every expected tensor with its exact signature; report the dtype census."""
    metadata = {}
    for name in expected:
        if name not in reader.weight_map:
            raise ValueError(f"{reader.path}: missing tensor {name}")
        metadata[name] = reader.describe(name)
    counts: Counter[str] = Counter()
    for name, signature in expected.items():
        item = metadata[name]
        if (item.shape, item.dtype) != signature:
            raise ValueError(
                f"{name}: source signature {(item.shape, item.dtype)} != {signature}"
            )
        counts[item.dtype] += 1
    return dict(sorted(counts.items()))


def _validate_config(model_dir: Path) -> dict[str, object]:
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architectures") not in (
        ["Qwen4MoeForConditionalGeneration"],
        ["Qwen4MoeForCausalLM"],
    ):
        raise ValueError(f"unexpected architectures {config.get('architectures')!r}")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("checkpoint config is missing its text config")
    check_members(
        "text_config",
        text,
        {
            "hidden_size": inventory.HIDDEN,
            "vocab_size": inventory.VOCABULARY,
            "num_hidden_layers": len(inventory.LAYERS),
            "full_attention_interval": inventory.FULL_ATTENTION_INTERVAL,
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
            "num_experts": inventory.EXPERTS,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": inventory.EXPERT_INTERMEDIATE,
            "shared_expert_intermediate_size": inventory.SHARED_INTERMEDIATE,
            "ple_embed_dim": inventory.HIDDEN,
            "ple_conv_kernel_size": inventory.PLE_CONV_KERNEL,
            "split_ngram_parts": inventory.PLE_SHARDS,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "tie_word_embeddings": False,
        },
    )
    # The layer mix and the PLE position come from the checkpoint, not from this recipe.
    mix = text.get("layer_types")
    if not isinstance(mix, list) or len(mix) != len(inventory.LAYERS):
        raise ValueError("layer_types must cover every layer")
    actual = {index for index, kind in enumerate(mix) if kind == "full_attention"}
    if actual != set(inventory.FULL_ATTENTION_LAYERS):
        raise ValueError(f"full-attention layer mix differs: {sorted(actual)}")
    ple_layers = text.get("ple_layer_ids")
    if not isinstance(ple_layers, list) or [x - 1 for x in ple_layers] != [inventory.PLE_LAYER]:
        raise ValueError(f"expected the PLE on layer {inventory.PLE_LAYER + 1}, got {ple_layers!r}")
    return {
        "layers": len(inventory.LAYERS),
        "hidden_size": inventory.HIDDEN,
        "full_attention_layers": len(inventory.FULL_ATTENTION_LAYERS),
        "gdn_layers": len(inventory.GDN_LAYERS),
        "experts": inventory.EXPERTS,
        "active_experts": 8,
        "max_context": text.get("max_position_embeddings"),
        "ple_rows": inventory.PLE_ROWS,
        "ple_width": inventory.PLE_WIDTH,
    }


def frontend_resources(model_dir: Path) -> dict[str, bytes]:
    """The four text frontend objects, in the ids the q38fn frontend binds.

    ``chat_template.jinja`` comes from ``tokenizer_config.json``'s embedded
    ``chat_template`` string when present, otherwise from the standalone
    ``chat_template.jinja`` the Qwen4 release ships; if both exist they must
    be exactly equal.
    """
    names = ("tokenizer.json", "tokenizer_config.json", "generation_config.json")
    found: dict[str, Path] = {}
    for name in names:
        for candidate in (model_dir / name, model_dir / _RESOURCE_FALLBACK / name):
            if candidate.is_file():
                found[name] = candidate
                break
        else:
            raise ValueError(f"missing frontend resource {name} under {model_dir}")
    tokenizer_config = json.loads(found["tokenizer_config.json"].read_text())
    template = tokenizer_config.get("chat_template")
    standalone = model_dir / "chat_template.jinja"
    if not standalone.is_file():
        standalone = model_dir / _RESOURCE_FALLBACK / "chat_template.jinja"
    if not isinstance(template, str) or not template:
        if not standalone.is_file():
            raise ValueError("tokenizer_config.json must embed the chat template")
        template = standalone.read_text()
    elif standalone.is_file() and standalone.read_text() != template:
        raise ValueError(f"{standalone}: chat template differs from tokenizer_config.json")
    payloads = {
        f"frontend/{name}": path.read_bytes() for name, path in found.items()
    }
    payloads["frontend/chat_template.jinja"] = template.encode("utf-8")
    order = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
             "generation_config.json")
    return {f"frontend/{name}": payloads[f"frontend/{name}"] for name in order}


def ple_hash_controls(reader: SafetensorsSource) -> bytes:
    """The n-gram hash constants, verbatim as three little-endian int64 arrays."""
    arrays = []
    for name, rows in zip(_PLE_HASH, inventory.PLE_HASH_ROWS):
        info = reader.describe(name)
        if info.dtype != "I64" or info.shape != (rows,):
            raise ValueError(f"{name}: invalid hash control ({info.dtype} {info.shape})")
        arrays.append(reader.read_flat(name).view(torch.uint8).numpy().tobytes())
    return b"".join(arrays)


def _positive_reciprocal(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError(f"{name}: expected one FP32 scale")
    value = value.detach().reshape(()).cpu()
    if not bool(torch.isfinite(value)) or not bool(value > 0):
        raise ValueError(f"{name}: scale must be finite and positive")
    result = value.reciprocal()
    if not bool(torch.isfinite(result)) or not bool(result > 0):
        raise ValueError(f"{name}: reciprocal scale is not finite and positive")
    return result


def _matching_pair(reader: SafetensorsSource, layer: int, expert: int, field: str) -> torch.Tensor:
    gate = read_tensor(reader, _expert_source(layer, expert, "gate_proj", field))
    up = read_tensor(reader, _expert_source(layer, expert, "up_proj", field))
    gate = gate.detach().reshape(()).cpu()
    up = up.detach().reshape(()).cpu()
    if gate.dtype != up.dtype or not torch.equal(gate, up):
        raise ValueError(f"layer {layer} expert {expert}: gate/up {field} words differ")
    return gate


def expert_bank_payload(reader: SafetensorsSource, layer: int, role: str) -> Iterator[bytes]:
    """Codes plane, swizzled scales plane, then the per-expert weight divisors."""
    n, k = _bank_geometry(role)
    projections = _projections(role)

    for expert in range(inventory.EXPERTS):
        pieces = [
            read_tensor(reader, _expert_source(layer, expert, projection, "weight"))
            for projection in projections
        ]
        if any(piece.dtype != torch.uint8 for piece in pieces):
            raise ValueError(f"layer {layer} expert {expert}: packed weight is not U8")
        packed = (
            pieces[0].contiguous()
            if len(pieces) == 1
            else torch.cat(pieces, dim=0)
        )
        if tuple(packed.shape) != (n, k // 2):
            raise ValueError(f"layer {layer} expert {expert}: packed weight shape mismatch")
        yield packed.numpy().tobytes()

    for expert in range(inventory.EXPERTS):
        pieces = [
            read_tensor(reader, _expert_source(layer, expert, projection, "weight_scale"))
            for projection in projections
        ]
        if any(piece.dtype != torch.float8_e4m3fn for piece in pieces):
            raise ValueError(f"layer {layer} expert {expert}: weight scale is not E4M3FN")
        scales = (
            pieces[0].contiguous()
            if len(pieces) == 1
            else torch.cat(pieces, dim=0)
        )
        if tuple(scales.shape) != (n, k // 16):
            raise ValueError(f"layer {layer} expert {expert}: weight scale shape mismatch")
        yield swizzle_nvfp4_scales(scales.view(torch.uint8), (n, k)).numpy().tobytes()

    divisors = torch.empty(inventory.EXPERTS, dtype=torch.float32)
    for expert in range(inventory.EXPERTS):
        if role == "gate_up":
            name = _expert_source(layer, expert, "gate_proj", "weight_scale_2")
            scale = _matching_pair(reader, layer, expert, "weight_scale_2")
        else:
            name = _expert_source(layer, expert, "down_proj", "weight_scale_2")
            scale = read_tensor(reader, name)
        divisors[expert] = _positive_reciprocal(scale, name)
    yield encode_direct(divisors, inventory.FP32)


def input_divisors(reader: SafetensorsSource, layer: int, role: str) -> bytes:
    projection = _projections(role)[0]
    values = torch.empty(inventory.EXPERTS, dtype=torch.float32)
    for expert in range(inventory.EXPERTS):
        name = _expert_source(layer, expert, projection, "input_scale")
        if role == "gate_up":
            scale = _matching_pair(reader, layer, expert, "input_scale")
        else:
            scale = read_tensor(reader, name)
        values[expert] = _positive_reciprocal(scale, name)
    return encode_direct(values, inventory.FP32)


def ple_table_amax(reader: SafetensorsSource, device: torch.device) -> float:
    """One pass over the BF16 shard bank for the object divisor's amax."""
    maximum = torch.zeros((), dtype=torch.float32, device=device)
    for name in _PLE_SHARDS:
        total = inventory.PLE_ROWS_PER_SHARD * inventory.PLE_WIDTH
        for begin in range(0, total, 1 << 22):
            end = min(begin + (1 << 22), total)
            values = reader.read_flat(name, begin, end).to(device).abs().amax()
            maximum = torch.maximum(maximum, values)
    result = float(maximum.item())
    if not np.isfinite(result):
        raise ValueError("PLE table contains NaN or infinity")
    return result


def ple_table_payload(
    reader: SafetensorsSource, device: torch.device, divisor: bytes
) -> Iterator[bytes]:
    """The NF4 group-16 rows of every logical page, then the trailing divisor word."""
    geometry = row_paged_geometry(inventory.NF4, (inventory.PLE_ROWS, inventory.PLE_WIDTH))
    rows = geometry.rows_per_page * PLE_PAGES_PER_CHUNK
    for begin in range(0, geometry.n, rows):
        count = min(rows, geometry.n - begin)
        pages = -(-count // geometry.rows_per_page)
        pieces = []
        cursor = begin
        while cursor < begin + count:
            name, local = _ple_shard_name(cursor)
            limit = inventory.PLE_ROWS_PER_SHARD - local
            stop = min(begin + count, cursor + limit)
            pieces.append(
                reader.read_flat(name, local * inventory.PLE_WIDTH,
                                 local * inventory.PLE_WIDTH + (stop - cursor) * inventory.PLE_WIDTH)
            )
            cursor += stop - cursor
        values = (
            pieces[0] if len(pieces) == 1 and count == rows
            else torch.cat(pieces)
        ).reshape(count, inventory.PLE_WIDTH)
        encoded = quantize_stored_scale(
            values, inventory.NF4, divisor, device=device
        )
        words = nf4_rows(encoded.codes, encoded.scales, inventory.PLE_WIDTH)
        full, tail = divmod(count, geometry.rows_per_page)
        block = np.zeros((pages, 4096), dtype=np.uint8)
        used = geometry.rows_per_page * geometry.row_bytes
        block[:full, :used] = words[: full * geometry.rows_per_page].reshape(full, used)
        if tail:
            block[full, : tail * geometry.row_bytes] = words[full * geometry.rows_per_page:].reshape(-1)
        yield block.tobytes()
    yield divisor_word(divisor)


def q8_bank_payload(base: SafetensorsSource, layer: int, role: str, spec, device) -> bytes:
    """One fused BF16 checkpoint bank quantized to the spec's groupwise row-split format."""
    source = f"{_LAYERS}{layer}.mlp.experts.{role}_proj"
    tensor = read_tensor(base, source)
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{source}: fused bank must be BF16")
    natural = (
        (inventory.EXPERTS, 2 * inventory.EXPERT_INTERMEDIATE, inventory.HIDDEN)
        if role == "gate_up"
        else (inventory.EXPERTS, inventory.HIDDEN, inventory.EXPERT_INTERMEDIATE)
    )
    if tuple(tensor.shape) != natural:
        raise ValueError(f"{source}: fused bank shape {tuple(tensor.shape)} != {natural}")
    matrix = tensor.reshape(spec.shape)
    quantized = quantize_matrix(matrix, spec.format, device=device)
    return encode_row_split(quantized.codes, quantized.scales, spec.format, spec.shape)


def _payload(
    spec,
    base: SafetensorsSource,
    experts: SafetensorsSource,
    ple: Iterable[bytes],
    moe: str = "q8",
    device: torch.device | None = None,
) -> bytes | Iterable[bytes]:
    if moe == "nvfp4":
        role = _source_role(spec.id)
        if role is not None:
            layer = int(spec.id.removeprefix(_LAYERS).split(".", 1)[0])
            return expert_bank_payload(experts, layer, role)
        if spec.id.endswith("_input_divisors"):
            layer = int(spec.id.removeprefix(_LAYERS).split(".", 1)[0])
            return input_divisors(experts, layer, "gate_up" if "gate_up" in spec.id else "down")
    else:
        role = _source_role(spec.id)
        if role is not None:
            layer = int(spec.id.removeprefix(_LAYERS).split(".", 1)[0])
            return q8_bank_payload(base, layer, role, spec, device)
    if spec.id == _PLE_TABLE:
        return ple
    tensor = read_tensor(base, spec.id)
    if spec.id in _CONVOLUTIONS:
        taps, channels = spec.shape
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (channels, 1, taps):
            raise ValueError(f"{spec.id}: convolution source signature mismatch")
        tensor = tensor[:, 0, :].transpose(0, 1).contiguous()
    elif tuple(tensor.shape) != spec.shape or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{spec.id}: direct source signature mismatch")
    if spec.format == inventory.FP32:
        return encode_direct(tensor.float(), inventory.FP32)
    return encode_direct(tensor, spec.format)


def expert_tier_plan(objects, budget_mib: int = DEVICE_BUDGET_MIB) -> dict | None:
    """The SP-4 hot/warm expert split sized for the device budget, or None.

    Device-resident demand = every object payload except the file-backed PLE
    table and the tiered expert banks. Warm experts (pinned host) per bank are
    the minimum that brings the resident footprint under
    ``budget_mib - TIER_HEADROOM_MIB``; the hot experts are the positional
    prefix, identical across layers so each layer's paired banks carry the same
    slot count for the adaptive cache tail.
    """
    gate_up = [
        o for o in objects
        if o.id.endswith(".mlp.experts.gate_up") and o.format == inventory.Q8
    ]
    down = [
        o for o in objects
        if o.id.endswith(".mlp.experts.down") and o.format == inventory.Q8
    ]
    if len(gate_up) != len(inventory.LAYERS) or len(down) != len(inventory.LAYERS):
        return None
    tiered_bytes = sum(o.bytes for o in gate_up + down)
    ple_bytes = sum(o.bytes for o in objects if o.id == _PLE_TABLE)
    resident = sum(o.bytes for o in objects) - ple_bytes - tiered_bytes
    per_expert_layer = tiered_bytes // (len(gate_up) * inventory.EXPERTS)
    budget = (budget_mib - TIER_HEADROOM_MIB) << 20
    hot = min((budget - resident) // (len(gate_up) * per_expert_layer), inventory.EXPERTS - 1)
    hot = max(hot, 1)
    warm = inventory.EXPERTS - hot
    banks = []
    for bank in gate_up + down:
        rows_per_expert = bank.shape[0] // inventory.EXPERTS if len(bank.shape) == 2 else bank.shape[1]
        banks.append(
            {
                "object": bank.id,
                "experts": inventory.EXPERTS,
                "rows_per_expert": rows_per_expert,
                "hot": list(range(hot)),
                "warm": list(range(hot, inventory.EXPERTS)),
                "cold": [],
            }
        )
    return {"version": 1, "banks": banks}


def convert(
    model_dir: str | Path,
    nvfp4_dir: str | Path | None,
    out_path: str | Path,
    *,
    moe: str = "q8",
    device: str | torch.device = "cuda",
    max_file_bytes: int = 32_000_000_000,
) -> Path:
    if moe not in inventory.MOE_MODES:
        raise ValueError(f"unknown MoE mode {moe!r}")
    output_basename = OUTPUT_BASENAMES[moe]
    recipe_id = RECIPE_IDS[moe]
    source = Path(model_dir)
    quantized = Path(nvfp4_dir) if nvfp4_dir is not None else None
    output = Path(out_path)
    if output.name != output_basename:
        raise ValueError(f"output basename must be {output_basename!r}")
    started = time.perf_counter()
    resolved_device = pick_device(device)
    config_summary = _validate_config(source)
    resource_map = frontend_resources(source)
    started_resources = time.perf_counter()

    object_specs = inventory.object_specs(moe)
    specs: list[ResourceSpec] = [
        ResourceSpec(name, len(data)) for name, data in resource_map.items()
    ]
    if quantized is None and moe == "nvfp4":
        raise ValueError(f"the {moe} route requires --nvfp4")
    with SafetensorsSource(source) as base, (SafetensorsSource(quantized) if quantized else _NullSource()) as experts:
        hash_controls = ple_hash_controls(base)
        specs.append(ResourceSpec(inventory.PLE_HASH_CONTROL_RESOURCE, len(hash_controls)))
        resource_map[inventory.PLE_HASH_CONTROL_RESOURCE] = hash_controls
        base_counts = validate_signatures(base, base_signatures(moe))
        nvfp4_counts = (
            validate_signatures(experts, nvfp4_signatures()) if moe == "nvfp4" else {}
        )
        divisor = divisor_word(
            struct.pack("<f", 448.0 / ple_table_amax(base, resolved_device))
        )
        table = next(spec for spec in inventory.text_specs(moe) if spec.id == _PLE_TABLE)
        ple_bytes = encoded_size(table.layout, table.format, table.shape)
        specs.extend(inventory.text_specs(moe))
        objects = plan_objects(specs)
        description = descriptor.describe([o.to_json() for o in objects])
        tier_plan = expert_tier_plan(objects) if moe == "q8" else None
        metadata = {"name": inventory.MODEL_ID}
        if tier_plan is not None:
            metadata["tier_plan"] = tier_plan
            hot_count = len(tier_plan["banks"][0]["hot"])
            tier_summary = (
                f"SP-4 hot/warm split: hot experts [0, {hot_count}) on device, "
                f"warm [{hot_count}, {inventory.EXPERTS}) pinned host, per bank, "
                f"identical across layers; budget {DEVICE_BUDGET_MIB} MiB with "
                f"{TIER_HEADROOM_MIB} MiB headroom"
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(
            output,
            specs,
            **description,
            metadata=metadata,
            provenance={
                "source": SOURCE_REPOSITORY,
                "nvfp4_source": NVFP4_REPOSITORY if moe == "nvfp4" else None,
                "recipe": recipe_id,
                "moe": (
                    "q8_g32_fp16 row-split banks from the fused BF16 checkpoint banks"
                    if moe == "q8"
                    else "q4_g64_fp16 gate_up / q5_g64_fp16 down row-split banks from the "
                    "fused BF16 checkpoint banks (the Qwen3.6-35B-A3B groupwise-int route)"
                    if moe == "gwi"
                    else "preserve_codes_scales; RN_FP32(1/multiplier) divisors"
                ),
                "ple_encoding": "nf4_g16_e4m3fn stored-scale MSE, one object divisor",
                "ple_object_divisor": struct.unpack("<f", divisor)[0],
                "convolution_order": "tap_channel",
                "gdn_control_dtype": "fp32 expansion of the BF16 checkpoint words",
                **({"tier_plan": tier_summary} if tier_plan else {}),
            },
            max_file_bytes=max_file_bytes,
        ) as writer:
            ple = ple_table_payload(base, resolved_device, divisor)
            for index, spec in enumerate(object_specs, start=1):
                payload = (
                    resource_map[spec]
                    if isinstance(spec, str)
                    else _payload(spec, base, experts, ple, moe, resolved_device)
                )
                writer.write_object(spec if isinstance(spec, str) else spec.id, payload)
                print(f"[{index}/{len(object_specs)}] {spec if isinstance(spec, str) else spec.id}", flush=True)
        with Artifact(output) as artifact:
            file_bytes = artifact.file_bytes
        continuations = verify_continuations(output)

    report = {
        "identity": {
            "model_id": inventory.MODEL_ID,
            "weights_id": WEIGHTS_IDS[moe],
        },
        "target_key": inventory.TARGET_KEY,
        "recipe_id": recipe_id,
        "moe_mode": moe,
        "sources": {
            "base": {"repository": SOURCE_REPOSITORY, "path": str(source.resolve())},
            "nvfp4": {"repository": NVFP4_REPOSITORY, "path": str(quantized.resolve())} if quantized else None,
        },
        "output": str(output.resolve()),
        "continuation_files": continuations,
        "config_summary": config_summary,
        "base_source_dtype_counts": base_counts,
        "nvfp4_source_dtype_counts": nvfp4_counts,
        "ple_object_divisor": struct.unpack("<f", divisor)[0],
        "ple_payload_bytes": ple_bytes,
        "tier_plan": tier_summary if tier_plan else None,
        "objects": {"count": len(objects), "payload_bytes": sum(o.bytes for o in objects)},
        "file_bytes": file_bytes,
        "elapsed_seconds": time.perf_counter() - started,
        "resource_seconds": time.perf_counter() - started_resources,
        "conversion_device": str(resolved_device),
        "ple_materialization": "file-backed-read-only",
        "components": ["text"],
    }
    report_path = Path(str(output) + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"complete: {file_bytes} bytes in {report['elapsed_seconds']:.1f}s", flush=True)
    return report_path


class _NullSource:
    """Context manager standing in for the unused NVFP4 source on the q8 route."""

    def __enter__(self):
        return None

    def __exit__(self, *exception):
        return False


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="BF16 Qwen4-35B-A3B checkpoint")
    parser.add_argument("--nvfp4", type=Path, help="ModelOpt NVFP4 expert source (nvfp4 mode only)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--moe", default="q8", choices=inventory.MOE_MODES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-file-bytes", type=int, default=32_000_000_000)
    args = parser.parse_args(argv)
    convert(
        args.model,
        args.nvfp4,
        args.out,
        moe=args.moe,
        device=args.device,
        max_file_bytes=args.max_file_bytes,
    )


if __name__ == "__main__":
    main()
