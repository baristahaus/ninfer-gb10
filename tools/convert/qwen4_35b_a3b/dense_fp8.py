"""Re-encode the Qwen4-35B-A3B dense projections of a q38fn artifact in row-scaled FP8.

The input is an artifact written by ``tools.convert.qwen4_35b_a3b.convert`` (the nvfp4 or
q4g64 lane); its BF16 projection words are the checkpoint's words, so no source checkpoint
is needed. ``--lane`` selects the output lane: ``nvfp4`` writes
``qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer`` (the speed lane), ``q4g64`` (the default) writes
``qwen4_35b_a3b_q38fn_q4g64_fp8.ninfer``. This is the 35B sibling of
``tools/convert/qwen3_8_flash_next_125b_a6b/dense_fp8.py`` with the 35B parameter list and
no packed parents or NVFP4 banks.

- The projections whose Ops accept ``fp8_e4m3fn_row_bf16`` are quantized from those exact
  words with ``fp8_row_maxabs`` rounding: one BF16 row multiplier (the round-to-nearest-
  even BF16 value of the row's max |w| / 448) and E4M3FN codes rounded to nearest even.
  They are the GDN ``in_proj_qkv``/``in_proj_z``/``out_proj`` of every GDN layer, the QSA
  ``q_proj``/``k_proj``/``v_proj``/``o_proj``/``indexer.index_qk_proj`` of every
  full-attention layer, the HyperConnection down and up projections of every layer plus the
  final mixer, and ``lm_head.weight``. Each keeps its object id and binding.
- The rewritten Uses take ``AllowA8`` for the GDN/QSA/HyperConnection projections and keep
  ``A16Only`` for the LM head — the official artifact's policy split.

EXCLUDED on purpose: the shared expert (the 35B loader re-quantizes it from BF16 into
Q8_G32_FP16 at load; an FP8 shared object would be misread by ``host_rows``), the GDN
``in_proj_a``/``in_proj_b`` control projections and the PLE projections (BF16 in the
official too), the router, the embedding, every norm/convolution/control vector, the
routed expert banks and the PLE table. Every other Use, component, binding and object is
copied byte for byte.

The emit runs at the final basename (never a staging name plus rename: the directory's
continuation records name the entry basename at write time) and the published artifact's
continuation files are verified and recorded in the conversion report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from tools.artifact.codecs.fp8_row import encode_fp8_row_scaled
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
from tools.convert.quantization.fp8_row import quantize_bf16_rows

from . import inventory

FP8_ROW = "fp8_e4m3fn_row_bf16"
ROW_SCALE = "row_scale_v1"
BF16 = "bf16"
CONTIGUOUS = "contiguous_le_v1"
OUTPUT_BASENAME = "qwen4_35b_a3b_q38fn_q4g64_fp8.ninfer"
RECIPE_ID = "qwen4_35b_a3b_q38fn_q4g64_fp8-v3"
# The two served q38fn lanes re-encode through this step; --lane picks the output name
# and recipe id. The q4g64 lane keeps the historical constants above.
LANE_OUTPUTS = {
    "q4g64": (OUTPUT_BASENAME, RECIPE_ID),
    "nvfp4": ("qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer", "qwen4_35b_a3b_q38fn_nvfp4_fp8-v3"),
}
# Row chunks of about this many elements are quantized concurrently; the NumPy rounding
# releases the GIL, so the pool scales with the host's cores.
QUANTIZE_CHUNK_ELEMENTS = 1 << 21
_E4M3FN_VALUES = (
    torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
)

_TEXT = "model.language_model."


def _hyper_connection(prefix: str) -> dict[str, tuple[int, int]]:
    return {
        prefix + "input_mix_weight_down.weight": (inventory.HC_LOWRANK, inventory.RESIDUAL_WIDTH),
        prefix + "input_mix_weight_up.weight": (inventory.RESIDUAL_WIDTH, inventory.HC_LOWRANK),
    }


def dense_fp8_parameters() -> dict[str, tuple[int, int]]:
    """Logical text projections re-encoded in place, with their exact shapes."""

    parameters: dict[str, tuple[int, int]] = {}
    for layer in inventory.LAYERS:
        prefix = f"{_TEXT}layers.{layer}."
        for connection in ("attn_hyper_connection.", "mlp_hyper_connection."):
            parameters.update(_hyper_connection(prefix + connection))
        if layer in inventory.FULL_ATTENTION_LAYERS:
            attention = prefix + "self_attn."
            parameters[attention + "q_proj.weight"] = (2 * inventory.QUERY_SIZE, inventory.HIDDEN)
            parameters[attention + "k_proj.weight"] = (inventory.KV_SIZE, inventory.HIDDEN)
            parameters[attention + "v_proj.weight"] = (inventory.KV_SIZE, inventory.HIDDEN)
            parameters[attention + "o_proj.weight"] = (inventory.HIDDEN, inventory.QUERY_SIZE)
            parameters[attention + "indexer.index_qk_proj.weight"] = (
                inventory.INDEXER_ROWS,
                inventory.HIDDEN,
            )
        else:
            gdn = prefix + "linear_attn."
            parameters[gdn + "in_proj_qkv.weight"] = (
                inventory.GDN_CONV_CHANNELS,
                inventory.HIDDEN,
            )
            parameters[gdn + "in_proj_z.weight"] = (inventory.GDN_VALUE_SIZE, inventory.HIDDEN)
            parameters[gdn + "out_proj.weight"] = (inventory.HIDDEN, inventory.GDN_VALUE_SIZE)
    parameters.update(_hyper_connection(_TEXT + "hyper_connection_mixer."))
    parameters["lm_head.weight"] = (inventory.VOCABULARY, inventory.HIDDEN)
    return parameters


def allow_a8_parameters() -> set[str]:
    """Every re-encoded parameter except the LM head (which the official keeps A16Only)."""

    return {name for name in dense_fp8_parameters() if name != "lm_head.weight"}


def _whole_bf16_object(artifact: Artifact, name: str, shape: tuple[int, ...]) -> str:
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


def _select_objects(
    artifact: Artifact, parameters: Mapping[str, tuple[int, int]]
) -> dict[str, tuple[int, int]]:
    """Resolve the re-encoded parameters to whole BF16 objects no other consumer shares."""

    selected: dict[str, tuple[int, int]] = {}
    for name, shape in parameters.items():
        object_id = _whole_bf16_object(artifact, name, shape)
        if object_id in selected:
            raise ValueError(f"{name}: object {object_id} is shared by two selected parameters")
        selected[object_id] = shape
    names = set(parameters)
    for name, binding in artifact.directory.bindings.items():
        if name in names:
            continue
        if {object_id for object_id, _, _ in binding_parts(binding, artifact.by_id, name)} & set(
            selected
        ):
            raise ValueError(f"{name} shares a re-encoded object with a BF16 consumer")
    for use in artifact.directory.uses:
        for role, binding in use.get("auxiliaries", {}).items():
            label = f"{use['parameter']}@{use['input']}/{role}"
            if {
                object_id for object_id, _, _ in binding_parts(binding, artifact.by_id, label)
            } & set(selected):
                raise ValueError(f"{label} references a re-encoded object")
    return selected


def _float64(bf16: torch.Tensor) -> np.ndarray:
    """Exact binary64 values of contiguous BF16 words."""

    words = bf16.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << np.uint32(16)
    return words.view(np.float32).astype(np.float64)


def _quantize_rows(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Quantize BF16 rows; return the words and the represented-weight error sums."""

    words = quantize_bf16_rows(values)
    exact = _float64(values)
    error = _E4M3FN_VALUES[words.codes.numpy()] * _float64(words.scales)[:, None] - exact
    return (
        words.codes,
        words.scales,
        float(np.square(error).sum()),
        float(np.square(exact).sum()),
        float(np.abs(error).max()),
    )


def _fp8_payload(
    artifact: Artifact, object_id: str, shape: tuple[int, int], pool: Executor
) -> tuple[bytes, dict]:
    """Quantize one BF16 matrix; return its FP8 row-scale payload and the error report."""

    n, k = shape
    raw = bytearray(artifact.read_object(object_id))
    values = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(n, k)
    rows = max(1, QUANTIZE_CHUNK_ELEMENTS // k)
    chunks = list(pool.map(_quantize_rows, (values[r : r + rows] for r in range(0, n, rows))))
    codes = torch.cat([chunk[0] for chunk in chunks])
    scales = torch.cat([chunk[1] for chunk in chunks])
    squared_error = sum(chunk[2] for chunk in chunks)
    squared_value = sum(chunk[3] for chunk in chunks)
    relative = math.sqrt(squared_error / squared_value) if squared_value > 0.0 else 0.0
    return encode_fp8_row_scaled(codes, scales, shape), {
        "shape": list(shape),
        "relative_rms_error": relative,
        "max_abs_error": max(chunk[4] for chunk in chunks),
    }


def _rewrite_uses(uses: Sequence[dict], a8_parameters: set[str]) -> list[dict]:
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
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict:
    """Write a copy of `source_path` whose selected BF16 matrices are row-scaled FP8."""

    started = time.perf_counter()
    output = Path(out_path)
    with Artifact(source_path) as artifact:
        directory = artifact.directory
        selected = _select_objects(artifact, parameters)
        # One step per written object: (output id, kind, source id, shape).
        steps: list[tuple[str, str, str, tuple[int, ...] | None]] = []
        specs: list[TensorSpec | ResourceSpec] = []
        for obj in directory.objects:
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
                steps.append((obj.id, "copy", obj.id, None))
            elif obj.id in selected:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), FP8_ROW, ROW_SCALE))
                steps.append((obj.id, "fp8", obj.id, selected[obj.id]))
            else:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout))
                steps.append((obj.id, "copy", obj.id, None))
        a8 = allow_a8_parameters()
        uses = _rewrite_uses(directory.uses, a8)
        provenance = {
            "source": directory.provenance.get("source"),
            "recipe": recipe_id,
            "derived_from_recipe": directory.provenance.get("recipe"),
            "method": "fp8_row_maxabs",
        }
        tensors: dict[str, dict] = {}
        output.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool, ArtifactWriter(
            output,
            specs,
            components=directory.components,
            bindings=directory.bindings,
            uses=uses,
            metadata=directory.metadata,
            provenance=provenance,
            max_file_bytes=max_file_bytes,
        ) as writer:
            for index, (object_id, kind, source_id, shape) in enumerate(steps, start=1):
                if kind == "fp8":
                    payload, tensors[object_id] = _fp8_payload(artifact, source_id, shape, pool)
                    writer.write_object(object_id, payload)
                else:
                    writer.write_object(object_id, artifact.iter_object(object_id))
                print(f"[{index}/{len(steps)}] {object_id}", flush=True)
        source_id = artifact.artifact_id.hex()
        source_payload = artifact.payload_bytes
    continuations = verify_continuations(output)
    with Artifact(output) as written:
        output_payload = written.payload_bytes
        output_file_bytes = written.file_bytes
    worst = max(tensors.items(), key=lambda item: item[1]["relative_rms_error"], default=None)
    report = {
        "recipe_id": recipe_id,
        "source": {"path": str(Path(source_path).resolve()), "artifact_id": source_id},
        "output": str(output.resolve()),
        "continuation_files": continuations,
        "reencoded_tensors": len(tensors),
        "allow_a8_uses": sum(1 for use in uses if use.get("activation_policy") == "AllowA8"),
        "payload_bytes": {"source": source_payload, "output": output_payload},
        "file_bytes": output_file_bytes,
        "worst_relative_rms_error": None
        if worst is None
        else {"object": worst[0], **worst[1]},
        "tensors": tensors,
        "elapsed_seconds": time.perf_counter() - started,
    }
    Path(str(output) + ".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="q38fn BF16-projection artifact")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--lane",
        default="q4g64",
        choices=sorted(LANE_OUTPUTS),
        help="the output lane: q4g64 (default) or nvfp4",
    )
    args = parser.parse_args(argv)
    basename, recipe_id = LANE_OUTPUTS[args.lane]
    if args.out.name != basename:
        raise SystemExit(f"output basename must be {basename!r}")
    report = reencode(
        args.source,
        args.out,
        dense_fp8_parameters(),
        recipe_id=recipe_id,
    )
    print(
        f"complete: {report['reencoded_tensors']} tensors, "
        f"{report['payload_bytes']['source']} -> {report['payload_bytes']['output']} payload bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
