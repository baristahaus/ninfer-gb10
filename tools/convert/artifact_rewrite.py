"""Shared artifact-to-artifact rewriting core for the qwen3_8 / qwen4_35b tools.

The package-local scripts carry model geometry, parameter tables and donor
handling; everything that is purely about rewriting a v3 `.ninfer` artifact
lives here: object selection and BF16 validation, row-scaled FP8 and NVFP4
encoding, Q8/BF16 payload encoding, the copy/append writer loop, and the
`.conversion.json` report writer.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.codecs.fp8_row import encode_fp8_row_scaled
from tools.artifact.codecs.nvfp4 import swizzle_nvfp4_scales
from tools.artifact.codecs.row_split import encode_row_split
from tools.artifact.layouts import align_up, encoded_size, row_split_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import (
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
    binding_parts,
)
from tools.artifact.writer import (
    DEFAULT_MAX_FILE_BYTES,
    ArtifactWriter,
    verify_continuations,
)
from tools.convert.quantization.fp8_row import RowScaledFp8Words, quantize_bf16_rows
from tools.convert.quantization.groupwise import quantize_matrix
from tools.convert.quantization.nvfp4 import (
    Nvfp4Words,
    quantize_bf16_nvfp4,
    represented_nvfp4,
)

BF16 = "bf16"
CONTIGUOUS = "contiguous_le_v1"
FP8_ROW = "fp8_e4m3fn_row_bf16"
ROW_SCALE = "row_scale_v1"
NVFP4 = "nvfp4"
EXPERT_NVFP4 = "expert_block_scale_k16_m128x4_v1"
Q8 = "q8_g32_fp16"
Q8_LAYOUT = "row_split_k128_v1"
# Row chunks of about this many elements are quantized concurrently; the NumPy
# rounding releases the GIL, so the pool scales with the host's cores.
QUANTIZE_CHUNK_ELEMENTS = 1 << 21
E4M3FN_VALUES = (
    torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
)


class PackedParent(NamedTuple):
    """One FP8 parent whose rows stack whole BF16 logical matrices in order."""

    parameters: tuple[str, ...]
    shape: tuple[int, int]


class ExpertBank(NamedTuple):
    """A BF16 expert bank re-encoded as an NVFP4 bank under a new parameter name.

    The bank's AllowA4 Use takes per-expert activation divisors: the smallest divisor over the
    main layers' `divisor_role` banks (`..._input_divisors`), repeated for every expert.
    """

    source: str
    shape: tuple[int, int, int]
    divisor_role: str


@dataclass(frozen=True)
class RewriteResult:
    """Identity and sizes captured while copying/rewriting an artifact."""

    source_id: str
    source_payload: int
    output: Path
    output_payload: int
    file_bytes: int


def read_tensor(reader, name: str):
    return reader.read_flat(name).reshape(reader.describe(name).shape)


def check_members(label: str, values: dict, expected: dict) -> None:
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"{label}.{key}: expected {value!r}, got {values.get(key)!r}")


def encode_tensor_payload(value, spec, device):
    if spec.layout == CONTIGUOUS:
        return encode_direct(value.float() if spec.format == "fp32" else value, spec.format)
    quantized = quantize_matrix(value, spec.format, device=device)
    return encode_row_split(quantized.codes, quantized.scales, spec.format, spec.shape)


def write_conversion_report(output: str | Path, report: Mapping[str, object]) -> Path:
    path = Path(str(output) + ".conversion.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def validate_source_signatures(reader, expected, *, ignored=frozenset()):
    actual_names = frozenset(reader.weight_map)
    expected_names = frozenset(expected)
    unexpected = actual_names - expected_names - ignored
    missing = expected_names - actual_names
    if unexpected or missing:
        detail = sorted(unexpected)[0] if unexpected else sorted(missing)[0]
        kind = "unexpected" if unexpected else "missing"
        raise ValueError(f"checkpoint tensor allocation is not closed: {kind} {detail}")
    metadata = {name: reader.describe(name) for name in expected_names}
    counts: Counter[str] = Counter()
    for name, signature in expected.items():
        item = metadata[name]
        if (item.shape, item.dtype) != signature:
            raise ValueError(
                f"{name}: source signature {(item.shape, item.dtype)} != {signature}"
            )
        counts[item.dtype] += 1
    return metadata, dict(sorted(counts.items()))


def positive_reciprocal(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError(f"{name}: expected one FP32 scale")
    value = value.detach().reshape(()).cpu()
    if not bool(torch.isfinite(value)) or not bool(value > 0):
        raise ValueError(f"{name}: scale must be finite and positive")
    result = value.reciprocal()
    if not bool(torch.isfinite(result)) or not bool(result > 0):
        raise ValueError(f"{name}: reciprocal scale is not finite and positive")
    return result


def matching_pair(reader, source_name, layer: int, expert: int, field: str) -> torch.Tensor:
    gate = read_tensor(reader, source_name(layer, expert, "gate_proj", field))
    up = read_tensor(reader, source_name(layer, expert, "up_proj", field))
    gate = gate.detach().contiguous().cpu()
    up = up.detach().contiguous().cpu()
    if gate.dtype != up.dtype or gate.shape != up.shape or not torch.equal(gate, up):
        raise ValueError(f"layer {layer} expert {expert}: gate/up {field} words differ")
    return gate


def expert_bank_payload(
    reader,
    layer: int,
    role: str,
    *,
    experts: int,
    source_name,
    projections: Sequence[str],
    n: int,
    k: int,
):
    """Codes plane, swizzled scales plane, then the per-expert weight divisors."""
    for expert in range(experts):
        pieces = [
            read_tensor(reader, source_name(layer, expert, projection, "weight"))
            for projection in projections
        ]
        if any(piece.dtype != torch.uint8 for piece in pieces):
            raise ValueError(f"layer {layer} expert {expert}: packed weight is not U8")
        packed = pieces[0].contiguous() if len(pieces) == 1 else torch.cat(pieces, dim=0)
        if tuple(packed.shape) != (n, k // 2):
            raise ValueError(f"layer {layer} expert {expert}: packed weight shape mismatch")
        yield packed.numpy().tobytes()
    for expert in range(experts):
        pieces = [
            read_tensor(reader, source_name(layer, expert, projection, "weight_scale"))
            for projection in projections
        ]
        if any(piece.dtype != torch.float8_e4m3fn for piece in pieces):
            raise ValueError(f"layer {layer} expert {expert}: weight scale is not E4M3FN")
        scales = pieces[0].contiguous() if len(pieces) == 1 else torch.cat(pieces, dim=0)
        if tuple(scales.shape) != (n, k // 16):
            raise ValueError(f"layer {layer} expert {expert}: weight scale shape mismatch")
        yield swizzle_nvfp4_scales(scales.view(torch.uint8), (n, k)).numpy().tobytes()
    divisors = torch.empty(experts, dtype=torch.float32)
    for expert in range(experts):
        if role == "gate_up":
            name = source_name(layer, expert, "gate_proj", "weight_scale_2")
            scale = matching_pair(reader, source_name, layer, expert, "weight_scale_2")
        else:
            name = source_name(layer, expert, "down_proj", "weight_scale_2")
            scale = read_tensor(reader, name)
        divisors[expert] = positive_reciprocal(scale, name)
    yield encode_direct(divisors, "fp32")


def input_divisors(reader, layer: int, role: str, *, experts: int, source_name) -> bytes:
    projection = "gate_proj" if role == "gate_up" else "down_proj"
    values = torch.empty(experts, dtype=torch.float32)
    for expert in range(experts):
        name = source_name(layer, expert, projection, "input_scale")
        if role == "gate_up":
            scale = matching_pair(reader, source_name, layer, expert, "input_scale")
        else:
            scale = read_tensor(reader, name)
        values[expert] = positive_reciprocal(scale, name)
    return encode_direct(values, "fp32")


def binding_objects(binding: object, objects: Mapping[str, object], label: str) -> set[str]:
    return {object_id for object_id, _, _ in binding_parts(binding, objects, label)}


def whole_bf16_object(artifact: Artifact, name: str, shape: tuple[int, ...]) -> str:
    """The id of the one whole contiguous BF16 object that parameter `name` binds."""

    binding = artifact.directory.bindings.get(name)
    if binding is None:
        raise ValueError(f"missing logical parameter {name}")
    parts = binding_parts(binding, artifact.by_id, name)
    object_id, begin, end = parts[0]
    obj = artifact.object(object_id)
    if (
        len(parts) != 1
        or not isinstance(obj, TensorObject)
        or obj.format != BF16
        or obj.layout != CONTIGUOUS
        or tuple(obj.shape) != shape
        or (begin, end) != (0, math.prod(shape))
    ):
        raise ValueError(f"{name}: expected one whole contiguous BF16 {list(shape)} object")
    return object_id


def select_objects(
    artifact: Artifact,
    parameters: Mapping[str, tuple[int, int]],
    packed: Mapping[str, PackedParent] | None = None,
    banks: Mapping[str, ExpertBank] | None = None,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[str, ...]], dict[str, str]]:
    """Resolve re-encoded parameters to whole BF16 objects no other consumer references.

    Returns the objects re-encoded in place with their shapes, each packed parent's source
    objects in row order, and each NVFP4 bank's source object mapped to the bank's parameter.
    """

    packed = packed or {}
    banks = banks or {}
    directory = artifact.directory
    selected: dict[str, tuple[int, int]] = {}
    sources: dict[str, tuple[str, ...]] = {}
    claimed: set[str] = set()

    def claim(name: str, object_id: str) -> None:
        if object_id in claimed:
            raise ValueError(f"{name}: object {object_id} is shared by two selected parameters")
        claimed.add(object_id)

    for name, shape in parameters.items():
        object_id = whole_bf16_object(artifact, name, shape)
        claim(name, object_id)
        selected[object_id] = shape
    for packed_id, parent in packed.items():
        if packed_id in artifact.by_id:
            raise ValueError(f"packed parent {packed_id} collides with an existing object")
        rows = parent.shape[0] // len(parent.parameters)
        if rows * len(parent.parameters) != parent.shape[0]:
            raise ValueError(f"packed parent {packed_id} does not split into equal row blocks")
        ids = []
        for name in parent.parameters:
            object_id = whole_bf16_object(artifact, name, (rows, parent.shape[1]))
            claim(name, object_id)
            ids.append(object_id)
        sources[packed_id] = tuple(ids)
    bank_sources: dict[str, str] = {}
    for parameter, bank in banks.items():
        for new_id in (parameter, parameter + "_input_divisors"):
            if new_id in artifact.by_id or new_id in directory.bindings:
                raise ValueError(f"NVFP4 bank {new_id} collides with an existing object or binding")
        object_id = whole_bf16_object(artifact, bank.source, bank.shape)
        claim(bank.source, object_id)
        bank_sources[object_id] = parameter
    names = set(parameters) | {name for parent in packed.values() for name in parent.parameters}
    names |= {bank.source for bank in banks.values()}
    for name, binding in directory.bindings.items():
        if name not in names and binding_objects(binding, artifact.by_id, name) & claimed:
            raise ValueError(f"{name} shares a re-encoded object with a BF16 consumer")
    for use in directory.uses:
        for role, binding in use.get("auxiliaries", {}).items():
            label = f"{use['parameter']}@{use['input']}/{role}"
            if binding_objects(binding, artifact.by_id, label) & claimed:
                raise ValueError(f"{label} references a re-encoded object")
    return selected, sources, bank_sources


def float64(bf16: torch.Tensor) -> np.ndarray:
    """Exact binary64 values of contiguous BF16 words."""

    words = bf16.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << np.uint32(16)
    return words.view(np.float32).astype(np.float64)


def quantize_rows(values: torch.Tensor) -> tuple[RowScaledFp8Words, float, float, float]:
    """Quantize BF16 rows; return the words and the represented-weight error sums."""

    words = quantize_bf16_rows(values)
    exact = float64(values)
    error = E4M3FN_VALUES[words.codes.numpy()] * float64(words.scales)[:, None] - exact
    return (
        words,
        float(np.square(error).sum()),
        float(np.square(exact).sum()),
        float(np.abs(error).max()),
    )


def fp8_payload(
    artifact: Artifact,
    object_ids: Sequence[str],
    shape: tuple[int, int],
    pool: Executor,
    *,
    chunk_elements: int = QUANTIZE_CHUNK_ELEMENTS,
) -> tuple[bytes, dict]:
    """Quantize the row-stacked BF16 objects in concurrent row chunks; return payload and error."""

    n, k = shape
    raw = bytearray(b"".join(artifact.read_object(object_id) for object_id in object_ids))
    values = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(n, k)
    rows = max(1, chunk_elements // k)
    chunks = list(pool.map(quantize_rows, (values[r : r + rows] for r in range(0, n, rows))))
    codes = torch.cat([words.codes for words, *_ in chunks])
    scales = torch.cat([words.scales for words, *_ in chunks])
    squared_error = sum(chunk[1] for chunk in chunks)
    squared_value = sum(chunk[2] for chunk in chunks)
    relative = math.sqrt(squared_error / squared_value) if squared_value > 0.0 else 0.0
    return encode_fp8_row_scaled(codes, scales, shape), {
        "shape": list(shape),
        "relative_rms_error": relative,
        "max_abs_error": max(chunk[3] for chunk in chunks),
    }


def quantize_expert(values: torch.Tensor) -> tuple[Nvfp4Words, float, float, float]:
    """Quantize one BF16 expert matrix to NVFP4; return the words and the error sums."""

    words = quantize_bf16_nvfp4(values)
    exact = float64(values)
    error = represented_nvfp4(words) - exact
    return (
        words,
        float(np.square(error).sum()),
        float(np.square(exact).sum()),
        float(np.abs(error).max()),
    )


def nvfp4_bank_bytes(
    values: torch.Tensor,
    shape: tuple[int, int, int],
    pool: Executor,
    *,
    name: str | None = None,
) -> tuple[bytes, torch.Tensor, dict]:
    """Quantize every expert of a BF16 bank concurrently; return payload, divisors and error.

    The payload is the `expert_block_scale_k16_m128x4_v1` bank: every expert's codes, padded to
    256 bytes, every expert's swizzled scale plane, then every expert's FP32 weight divisor.
    """

    experts, n, k = shape
    results = list(pool.map(quantize_expert, (values[e] for e in range(experts))))
    codes = b"".join(words.codes.numpy().tobytes() for words, *_ in results)
    padding = bytes(align_up(len(codes), 256) - len(codes))
    scales = b"".join(
        swizzle_nvfp4_scales(words.scales, (n, k)).numpy().tobytes() for words, *_ in results
    )
    divisors = torch.stack([words.divisor for words, *_ in results])
    payload = codes + padding + scales + encode_direct(divisors, "fp32")
    if len(payload) != encoded_size(EXPERT_NVFP4, NVFP4, shape):
        prefix = f"{name}: " if name else ""
        raise ValueError(f"{prefix}NVFP4 bank payload has the wrong size")
    squared_error = sum(result[1] for result in results)
    squared_value = sum(result[2] for result in results)
    return payload, divisors, {
        "shape": list(shape),
        "relative_rms_error": math.sqrt(squared_error / squared_value) if squared_value else 0.0,
        "max_abs_error": max(result[3] for result in results),
    }


def nvfp4_bank_payload(
    artifact: Artifact,
    object_id: str,
    shape: tuple[int, int, int],
    pool: Executor,
) -> tuple[bytes, dict]:
    raw = bytearray(artifact.read_object(object_id))
    values = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)
    payload, _divisors, report = nvfp4_bank_bytes(values, shape, pool, name=object_id)
    return payload, report


def activation_divisors(
    artifact: Artifact,
    role: str,
    experts: int,
    layers: Sequence[int],
    expert_count: int,
) -> tuple[bytes, dict]:
    """Per-expert activation divisors for an MTP bank: the smallest main-layer divisor of `role`.

    A divisor maps the site's activation range to the top of the E4M3FN scale grid, so the
    smallest one over the target's calibrated banks covers the largest input range they saw.
    """

    per_layer = []
    for layer in layers:
        name = f"model.language_model.layers.{layer}.mlp.experts.{role}_input_divisors"
        values = np.frombuffer(artifact.read_object(name), dtype="<f4")
        if values.shape != (expert_count,) or not (np.isfinite(values) & (values > 0)).all():
            raise ValueError(f"{name}: expected {expert_count} finite positive divisors")
        per_layer.append(values)
    stacked = np.stack(per_layer)
    chosen = np.float32(stacked.min())
    divisors = torch.full((experts,), float(chosen), dtype=torch.float32)
    return encode_direct(divisors, "fp32"), {
        "method": "min_over_main_layers",
        "role": role,
        "divisor": float(chosen),
        "main_layer_min": [float(v) for v in stacked.min(axis=1)],
        "main_layer_median": [float(v) for v in np.median(stacked, axis=1)],
    }


def rewrite_uses(uses: Sequence[dict], a8_parameters: set[str]) -> list[dict]:
    """Flip the re-encoded projections' Uses to AllowA8; the LM head and all else stay."""

    rewritten = []
    for use in uses:
        if use["parameter"] in a8_parameters:
            if use.get("auxiliaries"):
                raise ValueError(f"{use['parameter']}: re-encoded Use carries auxiliaries")
            use = {**use, "activation_policy": "AllowA8"}
        rewritten.append(use)
    return rewritten


def reencode(
    source_path: str | Path,
    out_path: str | Path,
    parameters: Mapping[str, tuple[int, int]],
    *,
    recipe_id: str,
    packed: Mapping[str, PackedParent] | None = None,
    banks: Mapping[str, ExpertBank] | None = None,
    a8_parameters: set[str] | None = None,
    verify_continuation_files: bool = False,
    report_activation_divisors: bool = False,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    chunk_elements: int = QUANTIZE_CHUNK_ELEMENTS,
    bank_layers: Sequence[int] = (),
    bank_expert_count: int = 0,
) -> dict:
    """Write a copy of `source_path` whose selected BF16 matrices are row-scaled FP8.

    `parameters` are re-encoded in place; each `packed` parent replaces its source objects, at
    the position of the first, and its parameters bind consecutive row ranges of it. Each of
    `banks` replaces its BF16 source bank, at its position, with an NVFP4 bank and its activation
    divisors under the bank's parameter name, and its A16 Use with an AllowA4 Use.
    """

    started = time.perf_counter()
    output = Path(out_path)
    packed = dict(packed or {})
    banks = dict(banks or {})
    with Artifact(source_path) as artifact:
        directory = artifact.directory
        selected, sources, bank_sources = select_objects(artifact, parameters, packed, banks)
        first_source = {ids[0]: packed_id for packed_id, ids in sources.items()}
        later_sources = {object_id for ids in sources.values() for object_id in ids[1:]}
        # One step per written object: (output id, kind, source ids, shape); kind is "copy",
        # "fp8", "nvfp4" or "divisors".
        steps: list[tuple[str, str, tuple[str, ...], tuple[int, ...] | None]] = []
        divisor_reports: dict[str, dict] = {}
        specs: list[TensorSpec | ResourceSpec] = []
        for obj in directory.objects:
            if obj.id in later_sources:
                continue
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
                steps.append((obj.id, "copy", (obj.id,), None))
            elif obj.id in first_source:
                packed_id = first_source[obj.id]
                shape = packed[packed_id].shape
                specs.append(TensorSpec(packed_id, shape, FP8_ROW, ROW_SCALE))
                steps.append((packed_id, "fp8", sources[packed_id], shape))
            elif obj.id in selected:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), FP8_ROW, ROW_SCALE))
                steps.append((obj.id, "fp8", (obj.id,), selected[obj.id]))
            elif obj.id in bank_sources:
                parameter = bank_sources[obj.id]
                bank = banks[parameter]
                divisor_id = parameter + "_input_divisors"
                specs.append(TensorSpec(parameter, bank.shape, NVFP4, EXPERT_NVFP4))
                steps.append((parameter, "nvfp4", (obj.id,), bank.shape))
                specs.append(TensorSpec(divisor_id, (bank.shape[0],), "fp32", CONTIGUOUS))
                steps.append((divisor_id, "divisors", (bank.divisor_role,), (bank.shape[0],)))
            else:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout))
                steps.append((obj.id, "copy", (obj.id,), None))
        bindings = dict(directory.bindings)
        for packed_id, parent in packed.items():
            elements = parent.shape[0] * parent.shape[1] // len(parent.parameters)
            for index, name in enumerate(parent.parameters):
                bindings[name] = {
                    "parts": [
                        {"object": packed_id, "range": [index * elements, (index + 1) * elements]}
                    ]
                }
        uses = list(directory.uses)
        for parameter, bank in banks.items():
            divisor_id = parameter + "_input_divisors"
            del bindings[bank.source]
            bindings[parameter] = {"object": parameter}
            bindings[divisor_id] = {"object": divisor_id}
            uses = [use for use in uses if use["parameter"] != bank.source]
            uses.append(
                {
                    "parameter": parameter,
                    "input": parameter + "/input",
                    "activation_policy": "AllowA4",
                    "auxiliaries": {"activation_divisor": {"object": divisor_id}},
                }
            )
        if a8_parameters is not None:
            uses = rewrite_uses(uses, a8_parameters)
        provenance = {
            "source": directory.provenance.get("source"),
            "recipe": recipe_id,
            "derived_from_recipe": directory.provenance.get("recipe"),
            "method": "fp8_row_maxabs" if not banks else "fp8_row_maxabs+nvfp4_maxabs",
        }
        tensors: dict[str, dict] = {}
        output.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool, ArtifactWriter(
            output,
            specs,
            components=directory.components,
            bindings=bindings,
            uses=uses,
            metadata=directory.metadata,
            provenance=provenance,
            max_file_bytes=max_file_bytes,
        ) as writer:
            for index, (object_id, kind, source_ids, shape) in enumerate(steps, start=1):
                if kind == "fp8":
                    payload, tensors[object_id] = fp8_payload(
                        artifact, source_ids, shape, pool, chunk_elements=chunk_elements
                    )
                    writer.write_object(object_id, payload)
                elif kind == "nvfp4":
                    payload, tensors[object_id] = nvfp4_bank_payload(
                        artifact, source_ids[0], shape, pool
                    )
                    writer.write_object(object_id, payload)
                elif kind == "divisors":
                    payload, divisor_reports[object_id] = activation_divisors(
                        artifact, source_ids[0], shape[0], bank_layers, bank_expert_count
                    )
                    writer.write_object(object_id, payload)
                else:
                    writer.write_object(object_id, artifact.iter_object(object_id))
                print(f"[{index}/{len(steps)}] {object_id}", flush=True)
        source_id = artifact.artifact_id.hex()
        source_payload = artifact.payload_bytes
    continuations = verify_continuations(output) if verify_continuation_files else None
    with Artifact(output) as written:
        output_payload = written.payload_bytes
        output_file_bytes = written.file_bytes
    worst = max(tensors.items(), key=lambda item: item[1]["relative_rms_error"], default=None)
    report: dict[str, object] = {
        "recipe_id": recipe_id,
        "source": {"path": str(Path(source_path).resolve()), "artifact_id": source_id},
        "output": str(output.resolve()),
    }
    if continuations is not None:
        report["continuation_files"] = continuations
    report["reencoded_tensors"] = len(tensors)
    if a8_parameters is not None:
        report["allow_a8_uses"] = sum(
            1 for use in uses if use.get("activation_policy") == "AllowA8"
        )
    report.update(
        {
            "payload_bytes": {"source": source_payload, "output": output_payload},
            "file_bytes": output_file_bytes,
            "worst_relative_rms_error": None
            if worst is None
            else {"object": worst[0], **worst[1]},
            "tensors": tensors,
        }
    )
    if report_activation_divisors:
        report["activation_divisors"] = divisor_reports
    report["elapsed_seconds"] = time.perf_counter() - started
    write_conversion_report(output, report)
    return report


def dflash2_parameters(
    *,
    hidden: int,
    intermediate: int,
    query_rows: int,
    kv_rows: int,
    head_dim: int,
    conv_width: int,
    layers: int,
    selector_rank: int = 256,
    vocabulary: int = 248320,
    q8: Callable[[str], bool] | bool = False,
) -> list[tuple[str, str, tuple[int, ...], tuple[str, ...], str]]:
    """The DFlash2 draft parameter table shared by the 125B and 35B artifact tools."""

    def fmt(name: str) -> str:
        return Q8 if (q8(name) if callable(q8) else q8) else BF16

    def entry(name: str, tensor: str, shape: tuple[int, ...], inputs: tuple[str, ...]):
        return (name, tensor, shape, inputs, fmt(name))

    parameters = [
        entry("dflash2/feature_projection", "fc.weight", (hidden, 5 * hidden),
              ("dflash2/feature_projection/input",)),
        entry("dflash2/context_norm", "hidden_norm.weight", (hidden,), ()),
        entry("dflash2/final_norm", "norm.weight", (hidden,), ()),
    ]
    for layer in range(layers):
        p = f"dflash2/layers/{layer}/"
        s = f"layers.{layer}."
        parameters += [
            entry(p + "input_norm", s + "input_layernorm.weight", (hidden,), ()),
            entry(p + "post_attention_norm", s + "post_attention_layernorm.weight", (hidden,), ()),
            entry(p + "attention/query_key_value", s + "self_attn.query_key_value.weight",
                  (query_rows + 2 * kv_rows, hidden), (p + "attention/query_key_value/input",)),
            entry(p + "attention/context_key", s + "self_attn.query_key_value.weight",
                  (kv_rows, hidden), (p + "attention/context_key/input",)),
            entry(p + "attention/context_value", s + "self_attn.query_key_value.weight",
                  (kv_rows, hidden), (p + "attention/context_value/input",)),
            entry(p + "attention/query_norm", s + "self_attn.q_norm.weight", (head_dim,), ()),
            entry(p + "attention/key_norm", s + "self_attn.k_norm.weight", (head_dim,), ()),
            entry(p + "attention/output", s + "self_attn.o_proj.weight", (hidden, query_rows),
                  (p + "attention/output/input",)),
            entry(p + "attention_conv/base_kernel", s + "attention_conv.base_kernel",
                  (2, 2, hidden), ()),
            entry(p + "attention_conv/kernel_projection",
                  s + "attention_conv.kernel_projection.weight", (conv_width, hidden),
                  (p + "attention_conv/kernel_projection/input",)),
            entry(p + "mlp_conv/base_kernel", s + "mlp_conv.base_kernel", (2, 2, hidden), ()),
            entry(p + "mlp_conv/kernel_projection", s + "mlp_conv.kernel_projection.weight",
                  (conv_width, hidden), (p + "mlp_conv/kernel_projection/input",)),
            entry(p + "mlp/gate_up", s + "mlp.gate_up_proj.weight",
                  (2 * intermediate, hidden), (p + "mlp/gate_up/input",)),
            entry(p + "mlp/down", s + "mlp.down_proj.weight", (hidden, intermediate),
                  (p + "mlp/down/input",)),
        ]
    parameters += [
        entry("dflash2/candidate_selector/hidden_projection",
              "candidate_selector.hidden_projection.weight", (selector_rank, hidden),
              ("dflash2/candidate_selector/hidden_projection/input",)),
        entry("dflash2/candidate_selector/predecessor_codebook",
              "candidate_selector.predecessor_codebook", (vocabulary, selector_rank), ()),
        entry("dflash2/candidate_selector/successor_codebook",
              "candidate_selector.successor_codebook", (vocabulary, selector_rank), ()),
    ]
    return parameters


def encode_tensor(name: str, value: torch.Tensor, shape: tuple[int, ...], fmt: str) -> bytes:
    """Encode one companion tensor as a Q8 row-split payload or a contiguous BF16 payload."""

    if fmt == Q8:
        encoded = quantize_matrix(value.contiguous(), Q8, device="cpu")
        geometry = row_split_geometry(Q8, shape)
        codes = encoded.codes.cpu().view(torch.uint8).numpy().tobytes()
        scales = encoded.scales.cpu().view(torch.float16).numpy().tobytes()
        if len(codes) != geometry.base_bytes or len(scales) != geometry.scale_bytes:
            raise SystemExit(f"{name}: Q8 planes disagree with the row-split geometry")
        payload = codes + bytes(geometry.scale_offset - len(codes)) + scales
        if len(payload) != geometry.payload_bytes:
            raise SystemExit(f"{name}: Q8 payload disagrees with the row-split geometry")
        return payload
    payload = value.contiguous().view(torch.uint8).numpy().tobytes()
    if len(payload) != prod(shape) * 2:
        raise SystemExit(
            f"{name}: payload {len(payload)} bytes disagrees with the declared shape {shape}"
        )
    return payload


def append_objects(
    source_path: str | Path,
    out_path: str | Path,
    *,
    components: Mapping[str, dict] | None = None,
    bindings: Mapping[str, dict] | None = None,
    uses: Sequence[dict] = (),
    provenance: Mapping[str, object] | None = None,
    tensors: Sequence[tuple[TensorSpec, bytes]] = (),
    resources: Sequence[tuple[ResourceSpec, bytes]] = (),
    progress: Callable[[int, int, str, bool], None] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> RewriteResult:
    """Copy every source object, append tensors/resources, and return the rewrite sizes."""

    output = Path(out_path)
    with Artifact(source_path) as artifact:
        directory = artifact.directory
        all_components = dict(directory.components)
        all_components.update(components or {})
        all_bindings = dict(directory.bindings)
        all_bindings.update(bindings or {})
        all_uses = [dict(use) for use in directory.uses] + list(uses)
        all_provenance = dict(directory.provenance)
        all_provenance.update(provenance or {})
        specs: list[TensorSpec | ResourceSpec] = []
        steps: list[tuple[str, bytes | str, bool]] = []
        for obj in directory.objects:
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
            else:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout))
            steps.append((obj.id, obj.id, False))
        for spec, payload in tensors:
            specs.append(spec)
            steps.append((spec.id, payload, True))
        for spec, payload in resources:
            specs.append(spec)
            steps.append((spec.id, payload, True))
        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(
            output,
            specs,
            components=all_components,
            bindings=all_bindings,
            uses=all_uses,
            metadata=directory.metadata,
            provenance=all_provenance,
            max_file_bytes=max_file_bytes,
        ) as writer:
            total = len(steps)
            for index, (object_id, payload, appended) in enumerate(steps, start=1):
                if appended:
                    writer.write_object(object_id, payload)
                else:
                    writer.write_object(object_id, artifact.iter_object(object_id))
                if progress is not None:
                    progress(index, total, object_id, appended)
        source_id = artifact.artifact_id.hex()
        source_payload = artifact.payload_bytes
    with Artifact(output) as written:
        output_payload = written.payload_bytes
        file_bytes = written.file_bytes
    return RewriteResult(source_id, source_payload, output, output_payload, file_bytes)
