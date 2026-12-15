"""Add the published DFlash2 draft component to an existing Qwen4-35B artifact.

Artifact-to-artifact: every object of the source is copied byte for byte; the DFlash2
draft's tensors are appended from the prepared companion (``dflash2_prepare.py`` output)
as Q8 row-split projections and contiguous BF16 tables, with the component record, the
A16 uses for the input-carrying parameters, and the recipe/provenance bumped.

The Q8 selection follows the official's 35B recipe: every projection is Q8 except the
two-tap conv base kernels and the conv kernel projections the conv op consumes as BF16.
The two selector codebooks are Q8; the loader decodes them to the candidate-selector
op's BF16 form once at load (the Stage-2 Q8 selector port can consume the stored form).

The draft reuses the target's embedding and output head (``has_embed_tokens: false``), so
no embedding/head object is added. ``context_key``/``context_value`` are bindings onto
the fused ``query_key_value`` object's k/v row ranges -- the official recipe's alias --
so the 5.2 MB duplicate is not paid.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

import torch
from safetensors.torch import load_file

from tools.artifact.layouts import row_split_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceObject, ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.quantization.groupwise import quantize_matrix

OUTPUT_BASENAME = "qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer"
RECIPE_ID = "qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2-v1"
DRAFT_LAYERS = 5
HIDDEN = 2048
INTERMEDIATE = 6144
QUERY_ROWS = 16 * 128  # 2048
KV_ROWS = 2 * 128  # 256
CONTIGUOUS = "contiguous_le_v1"
Q8 = "q8_g32_fp16"
BF16 = "bf16"

# (parameter name, companion tensor, shape, inputs, stored format). The two context
# bindings share the fused qkv tensor and are written as slices of its object.
DRAFT_PARAMETERS: list[tuple[str, str, tuple[int, ...], tuple[str, ...], str]] = [
    (
        "dflash2/feature_projection",
        "fc.weight",
        (HIDDEN, 5 * HIDDEN),
        ("dflash2/feature_projection/input",),
        Q8,
    ),
    ("dflash2/context_norm", "hidden_norm.weight", (HIDDEN,), (), BF16),
    ("dflash2/final_norm", "norm.weight", (HIDDEN,), (), BF16),
]
for _layer in range(DRAFT_LAYERS):
    _p = f"dflash2/layers/{_layer}/"
    _s = f"layers.{_layer}."
    DRAFT_PARAMETERS += [
        (_p + "input_norm", _s + "input_layernorm.weight", (HIDDEN,), (), BF16),
        (
            _p + "post_attention_norm",
            _s + "post_attention_layernorm.weight",
            (HIDDEN,),
            (),
            BF16,
        ),
        (
            _p + "attention/query_key_value",
            _s + "self_attn.query_key_value.weight",
            (QUERY_ROWS + 2 * KV_ROWS, HIDDEN),
            (_p + "attention/query_key_value/input",),
            Q8,
        ),
        (
            _p + "attention/context_key",
            _s + "self_attn.query_key_value.weight",
            (KV_ROWS, HIDDEN),
            (_p + "attention/context_key/input",),
            Q8,
        ),
        (
            _p + "attention/context_value",
            _s + "self_attn.query_key_value.weight",
            (KV_ROWS, HIDDEN),
            (_p + "attention/context_value/input",),
            Q8,
        ),
        (_p + "attention/query_norm", _s + "self_attn.q_norm.weight", (128,), (), BF16),
        (_p + "attention/key_norm", _s + "self_attn.k_norm.weight", (128,), (), BF16),
        (
            _p + "attention/output",
            _s + "self_attn.o_proj.weight",
            (HIDDEN, QUERY_ROWS),
            (_p + "attention/output/input",),
            Q8,
        ),
        (
            _p + "attention_conv/base_kernel",
            _s + "attention_conv.base_kernel",
            (2, 2, HIDDEN),
            (),
            BF16,
        ),
        (
            _p + "attention_conv/kernel_projection",
            _s + "attention_conv.kernel_projection.weight",
            (512, HIDDEN),
            (_p + "attention_conv/kernel_projection/input",),
            BF16,
        ),
        (
            _p + "mlp_conv/base_kernel",
            _s + "mlp_conv.base_kernel",
            (2, 2, HIDDEN),
            (),
            BF16,
        ),
        (
            _p + "mlp_conv/kernel_projection",
            _s + "mlp_conv.kernel_projection.weight",
            (512, HIDDEN),
            (_p + "mlp_conv/kernel_projection/input",),
            BF16,
        ),
        (
            _p + "mlp/gate_up",
            _s + "mlp.gate_up_proj.weight",
            (2 * INTERMEDIATE, HIDDEN),
            (_p + "mlp/gate_up/input",),
            Q8,
        ),
        (
            _p + "mlp/down",
            _s + "mlp.down_proj.weight",
            (HIDDEN, INTERMEDIATE),
            (_p + "mlp/down/input",),
            Q8,
        ),
    ]
DRAFT_PARAMETERS += [
    (
        "dflash2/candidate_selector/hidden_projection",
        "candidate_selector.hidden_projection.weight",
        (256, HIDDEN),
        ("dflash2/candidate_selector/hidden_projection/input",),
        Q8,
    ),
    (
        "dflash2/candidate_selector/predecessor_codebook",
        "candidate_selector.predecessor_codebook",
        (248320, 256),
        (),
        Q8,
    ),
    (
        "dflash2/candidate_selector/successor_codebook",
        "candidate_selector.successor_codebook",
        (248320, 256),
        (),
        Q8,
    ),
]

# The component config is the published checkpoint's geometry trimmed to the shared
# draft parser's exact member set (the raw config.json carries training-side keys the
# parser rejects). It is still the checkpoint's own values.
DRAFT_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "intermediate_size": INTERMEDIATE,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "num_hidden_layers": DRAFT_LAYERS,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000.0},
    "layer_types": ["sliding_attention"] * DRAFT_LAYERS,
    "sliding_window": 2048,
    "dflash_config": {
        "target_layer_ids": [19, 23, 27, 31, 35],
        "mask_token_id": 248077,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    },
}

def _qkv_object(name: str) -> str:
    return name.split("/attention/")[0] + "/attention/query_key_value"


def _encode(name: str, value: torch.Tensor, shape: tuple[int, ...], fmt: str) -> bytes:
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


def add(source_path: str | Path, companion_path: Path, out_path: str | Path) -> dict:
    started = time.perf_counter()
    companion = load_file(companion_path / "model.safetensors")
    objects: list[tuple[str, tuple[int, ...], str, bytes]] = []
    written: set[str] = set()
    for name, tensor_name, shape, _inputs, fmt in DRAFT_PARAMETERS:
        if name.endswith(("/attention/context_key", "/attention/context_value")):
            continue  # a binding onto the fused qkv object, not an object of its own
        value = companion[tensor_name]
        if tuple(value.shape) != shape:
            raise SystemExit(f"{name}: companion shape {tuple(value.shape)} != {shape}")
        objects.append((name, shape, fmt, _encode(name, value, shape, fmt)))
        written.add(name)
    if len(written) != len(DRAFT_PARAMETERS) - 2 * DRAFT_LAYERS:
        raise SystemExit("draft object set disagrees with the parameter table")

    output = Path(out_path)
    with Artifact(source_path) as artifact:
        directory = artifact.directory
        components = dict(directory.components)
        components["dflash2"] = {"config": DRAFT_CONFIG, "target": "text"}
        bindings = dict(directory.bindings)
        existing_uses = [dict(use) for use in directory.uses]
        steps: list[tuple[str, bool]] = []
        specs: list[TensorSpec | ResourceSpec] = []
        for obj in directory.objects:
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.id, obj.bytes, obj.encoding))
            else:
                specs.append(TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout))
            steps.append((obj.id, False))
        for name, shape, fmt, payload in objects:
            specs.append(
                TensorSpec(
                    name,
                    shape,
                    fmt,
                    "row_split_k128_v1" if fmt == Q8 else CONTIGUOUS,
                )
            )
            steps.append((name, True))
        for name, _tensor_name, _shape, _inputs, _fmt in DRAFT_PARAMETERS:
            if name.endswith("/attention/context_key"):
                begin, end = QUERY_ROWS * HIDDEN, (QUERY_ROWS + KV_ROWS) * HIDDEN
            elif name.endswith("/attention/context_value"):
                begin, end = (QUERY_ROWS + KV_ROWS) * HIDDEN, (
                    QUERY_ROWS + 2 * KV_ROWS
                ) * HIDDEN
            else:
                bindings[name] = {"object": name}
                continue
            bindings[name] = {
                "parts": [{"object": _qkv_object(name), "range": [begin, end]}]
            }
        uses = existing_uses + [
            {"parameter": name, "input": input_name, "activation_policy": "A16Only"}
            for name, _tensor_name, _shape, inputs, _fmt in DRAFT_PARAMETERS
            for input_name in inputs
        ]
        provenance = dict(directory.provenance)
        provenance["dflash2_companion"] = str(Path(companion_path).resolve())
        output.parent.mkdir(parents=True, exist_ok=True)
        payloads = {name: payload for name, _shape, _fmt, payload in objects}
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool, ArtifactWriter(
            output,
            specs,
            components=components,
            bindings=bindings,
            uses=uses,
            metadata=directory.metadata,
            provenance=provenance,
        ) as writer:
            for index, (object_id, is_draft) in enumerate(steps, start=1):
                if not is_draft:
                    writer.write_object(object_id, artifact.iter_object(object_id))
                    continue
                writer.write_object(object_id, payloads[object_id])
                print(f"[{index}/{len(steps)}] {object_id}", flush=True)
        source_id = artifact.artifact_id.hex()
        source_payload = artifact.payload_bytes
    with Artifact(output) as written_artifact:
        written_payload = written_artifact.payload_bytes
        written_file_bytes = written_artifact.file_bytes
        dflash2_objects = [
            obj for obj in written_artifact.objects if obj.id.startswith("dflash2/")
        ]
        dflash2_payload = sum(obj.bytes for obj in dflash2_objects)
        bound = {
            name
            for name in written_artifact.directory.bindings
            if name.startswith("dflash2/")
        }
    report = {
        "recipe_id": RECIPE_ID,
        "source": {
            "path": str(Path(source_path).resolve()),
            "artifact_id": source_id,
            "payload_bytes": source_payload,
        },
        "companion": {
            "path": str(Path(companion_path).resolve()),
            "config": str((companion_path / "config.json").resolve()),
        },
        "output": str(output.resolve()),
        "payload_bytes": written_payload,
        "file_bytes": written_file_bytes,
        "payload_growth_bytes": written_payload - source_payload,
        "dflash2_object_count": len(dflash2_objects),
        "dflash2_object_bytes": dflash2_payload,
        "dflash2_binding_count": len(bound),
        "elapsed_seconds": time.perf_counter() - started,
    }
    Path(str(output) + ".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the existing nvfp4_fp8 artifact")
    parser.add_argument("companion", type=Path, help="the prepared DFlash2 companion")
    parser.add_argument("out", type=Path, help="the output artifact path")
    args = parser.parse_args(argv)
    if args.out.name != OUTPUT_BASENAME:
        raise SystemExit(f"output basename must be {OUTPUT_BASENAME!r}")
    report = add(args.source, args.companion, args.out)
    print(
        f"dflash2 artifact written: payload {report['payload_bytes']} bytes "
        f"(+{report['payload_growth_bytes']}), dflash2 {report['dflash2_object_bytes']} bytes, "
        f"{report['dflash2_binding_count']} bindings in {report['elapsed_seconds']:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
