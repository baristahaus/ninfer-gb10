"""Add the DFlash2 draft component to an existing Flash-Next 125B artifact.

Artifact-to-artifact: every object of the source is copied byte for byte; the
DFlash2 draft's tensors are appended from the prepared companion
(`dflash2_prepare.py` output) as contiguous BF16, with the component record
(the companion's config), the A16 uses for the input-carrying parameters, and
the recipe/provenance bumped. The runtime's DFlash2 execution is a separate
work item; until it lands the component binds and materializes inertly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from safetensors.torch import load_file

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

OUTPUT_BASENAME = "qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp_dflash2.ninfer"
RECIPE_ID = "qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp_dflash2-v1"
DRAFT_LAYERS = 5
DRAFT_HIDDEN = 2560
DRAFT_INTERMEDIATE = 7680
DRAFT_QUERY_ROWS = 4096
DRAFT_KV_ROWS = 1024
DRAFT_HEAD_DIM = 128
DRAFT_CONV_WIDTH = 640

# The dynamic-conv add op consumes attention/output and mlp/down as Q8_G32_FP16;
# everything else in the draft is contiguous BF16.
DRAFT_PARAMETERS = dflash2_parameters(
    hidden=DRAFT_HIDDEN,
    intermediate=DRAFT_INTERMEDIATE,
    query_rows=DRAFT_QUERY_ROWS,
    kv_rows=DRAFT_KV_ROWS,
    head_dim=DRAFT_HEAD_DIM,
    conv_width=DRAFT_CONV_WIDTH,
    layers=DRAFT_LAYERS,
    q8=lambda name: name.endswith(("/attention/output", "/mlp/down")),
)


def _progress(index: int, total: int, object_id: str, appended: bool) -> None:
    if appended:
        print(f"[{index}/{total}] {object_id}", flush=True)


def add(source_path: str | Path, companion_path: Path, out_path: str | Path) -> dict:
    started = time.perf_counter()
    companion = load_file(companion_path / "model.safetensors")
    config = json.loads((companion_path / "config.json").read_text())
    tensors: list[tuple[TensorSpec, bytes]] = []
    for name, tensor_name, shape, _inputs, fmt in DRAFT_PARAMETERS:
        value = companion[tensor_name]
        if name.endswith("attention/context_key"):
            value = value[DRAFT_QUERY_ROWS:DRAFT_QUERY_ROWS + DRAFT_KV_ROWS]
        elif name.endswith("attention/context_value"):
            value = value[
                DRAFT_QUERY_ROWS + DRAFT_KV_ROWS:DRAFT_QUERY_ROWS + 2 * DRAFT_KV_ROWS
            ]
        layout = Q8_LAYOUT if fmt == Q8 else CONTIGUOUS
        tensors.append((TensorSpec(name, shape, fmt, layout), encode_tensor(name, value, shape, fmt)))
    result = append_objects(
        source_path,
        out_path,
        components={"dflash2": {"config": config, "target": "text"}},
        bindings={name: {"object": name} for name, _, _, _, _ in DRAFT_PARAMETERS},
        uses=[
            {"parameter": name, "input": input_name, "activation_policy": "A16Only"}
            for name, _, _, inputs, _ in DRAFT_PARAMETERS
            for input_name in inputs
        ],
        provenance={"dflash2_companion": str(Path(companion_path).resolve())},
        tensors=tensors,
        progress=_progress,
    )
    report = {
        "recipe_id": RECIPE_ID,
        "source": {"path": str(Path(source_path).resolve()), "artifact_id": result.source_id,
                   "payload_bytes": result.source_payload},
        "companion": {"path": str(Path(companion_path).resolve()),
                      "config": str((companion_path / "config.json").resolve())},
        "output": str(result.output.resolve()),
        "payload_bytes": result.output_payload,
        "file_bytes": result.file_bytes,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_conversion_report(result.output, report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the existing FP8+MTP artifact")
    parser.add_argument("companion", type=Path, help="the prepared DFlash2 companion")
    parser.add_argument("out", type=Path, help="the output artifact path")
    args = parser.parse_args(argv)
    if args.out.name != OUTPUT_BASENAME:
        raise SystemExit(f"output basename must be {OUTPUT_BASENAME!r}")
    report = add(args.source, args.companion, args.out)
    print(
        f"dflash2 artifact written: payload {report['payload_bytes']} bytes in "
        f"{report['elapsed_seconds']:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
