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
from pathlib import Path
from typing import Mapping, Sequence

from tools.artifact.writer import DEFAULT_MAX_FILE_BYTES
from tools.convert.artifact_rewrite import (
    QUANTIZE_CHUNK_ELEMENTS,
    reencode as reencode_artifact,
)

from . import inventory

OUTPUT_BASENAME = "qwen4_35b_a3b_q38fn_q4g64_fp8.ninfer"
RECIPE_ID = "qwen4_35b_a3b_q38fn_q4g64_fp8-v3"
# The two served q38fn lanes re-encode through this step; --lane picks the output name
# and recipe id. The q4g64 lane keeps the historical constants above.
LANE_OUTPUTS = {
    "q4g64": (OUTPUT_BASENAME, RECIPE_ID),
    "nvfp4": ("qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer", "qwen4_35b_a3b_q38fn_nvfp4_fp8-v3"),
}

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


def reencode(
    source_path: str | Path,
    out_path: str | Path,
    parameters: Mapping[str, tuple[int, int]],
    *,
    recipe_id: str,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict:
    return reencode_artifact(
        source_path,
        out_path,
        parameters,
        recipe_id=recipe_id,
        a8_parameters=allow_a8_parameters(),
        verify_continuation_files=True,
        max_file_bytes=max_file_bytes,
        chunk_elements=QUANTIZE_CHUNK_ELEMENTS,
    )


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
