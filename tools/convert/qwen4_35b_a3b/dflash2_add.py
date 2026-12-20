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
import time
from pathlib import Path

from safetensors.torch import load_file

from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.convert.artifact_rewrite import (
    CONTIGUOUS,
    Q8,
    Q8_LAYOUT,
    append_objects,
    dflash2_parameters,
    encode_tensor,
    write_conversion_report,
)

OUTPUT_BASENAME = "qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer"
RECIPE_ID = "qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2-v1"
DRAFT_LAYERS = 5
HIDDEN = 2048
INTERMEDIATE = 6144
QUERY_ROWS = 16 * 128  # 2048
KV_ROWS = 2 * 128  # 256

# Every projection is Q8 except the norms and the two-tap conv base kernels and
# kernel projections the conv op consumes as BF16.
DRAFT_PARAMETERS = dflash2_parameters(
    hidden=HIDDEN,
    intermediate=INTERMEDIATE,
    query_rows=QUERY_ROWS,
    kv_rows=KV_ROWS,
    head_dim=128,
    conv_width=512,
    layers=DRAFT_LAYERS,
    q8=lambda name: not name.endswith(("_norm", "base_kernel", "kernel_projection")),
)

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


def _progress(index: int, total: int, object_id: str, appended: bool) -> None:
    if appended:
        print(f"[{index}/{total}] {object_id}", flush=True)


def add(source_path: str | Path, companion_path: Path, out_path: str | Path) -> dict:
    started = time.perf_counter()
    companion = load_file(companion_path / "model.safetensors")
    tensors: list[tuple[TensorSpec, bytes]] = []
    written: set[str] = set()
    for name, tensor_name, shape, _inputs, fmt in DRAFT_PARAMETERS:
        if name.endswith(("/attention/context_key", "/attention/context_value")):
            continue  # a binding onto the fused qkv object, not an object of its own
        value = companion[tensor_name]
        if tuple(value.shape) != shape:
            raise SystemExit(f"{name}: companion shape {tuple(value.shape)} != {shape}")
        layout = Q8_LAYOUT if fmt == Q8 else CONTIGUOUS
        tensors.append(
            (TensorSpec(name, shape, fmt, layout), encode_tensor(name, value, shape, fmt))
        )
        written.add(name)
    if len(written) != len(DRAFT_PARAMETERS) - 2 * DRAFT_LAYERS:
        raise SystemExit("draft object set disagrees with the parameter table")

    bindings: dict[str, dict] = {}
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
    result = append_objects(
        source_path,
        out_path,
        components={"dflash2": {"config": DRAFT_CONFIG, "target": "text"}},
        bindings=bindings,
        uses=[
            {"parameter": name, "input": input_name, "activation_policy": "A16Only"}
            for name, _tensor_name, _shape, inputs, _fmt in DRAFT_PARAMETERS
            for input_name in inputs
        ],
        provenance={"dflash2_companion": str(Path(companion_path).resolve())},
        tensors=tensors,
        progress=_progress,
    )
    with Artifact(result.output) as written_artifact:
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
            "artifact_id": result.source_id,
            "payload_bytes": result.source_payload,
        },
        "companion": {
            "path": str(Path(companion_path).resolve()),
            "config": str((companion_path / "config.json").resolve()),
        },
        "output": str(result.output.resolve()),
        "payload_bytes": result.output_payload,
        "file_bytes": result.file_bytes,
        "payload_growth_bytes": result.output_payload - result.source_payload,
        "dflash2_object_count": len(dflash2_objects),
        "dflash2_object_bytes": dflash2_payload,
        "dflash2_binding_count": len(bound),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_conversion_report(result.output, report)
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
