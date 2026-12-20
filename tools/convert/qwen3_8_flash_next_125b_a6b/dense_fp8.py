"""Re-encode the Qwen3.8 Flash-Next 125B-A6B projections and MTP experts in the target's formats.

The input is the BF16-projection artifact written by `convert` (or its v3 upgrade); its BF16 words
are the checkpoint's words, so no source checkpoint is needed.

- The projections whose Ops accept `fp8_e4m3fn_row_bf16` are quantized from those exact words with
  `fp8_row_maxabs` rounding: one BF16 row multiplier (the round-to-nearest-even BF16 value of the
  row's max |w| / 448) and E4M3FN codes rounded to nearest even. In every text layer and in the MTP
  layer they are the GDN query/key/value, output-gate and output projections, the QSA packed
  query/gate and output projections, the HyperConnection down and up projections and the
  shared-expert projections; the text and MTP final mixers and the output head join them. Each
  keeps its object id, except each shared expert's gate and up projections: their rows are stacked
  into one [1280,2560] parent (`...shared_expert.gate_up_proj.weight`, gate rows first) that the
  fused SwiGLU consumes whole, and their bindings become its two row ranges. Rows are quantized
  independently, so stacking does not change any code or multiplier.
- The MTP layer's BF16 expert banks become NVFP4 banks in the main layers' representation
  (`expert_block_scale_k16_m128x4_v1`, parameters `mtp.layers.0.mlp.experts.gate_up` and
  `.down`), quantized with `nvfp4_maxabs` (`tools.convert.quantization.nvfp4`), with an AllowA4
  Use whose per-expert activation divisors are the smallest divisor of the same role over the 48
  main layers: the largest calibrated input range of the target's own banks.

The MTP layer thereby takes the formats of a main layer; its router, norms and the two
[2560,2560] input projections, which no main layer has, stay BF16. Every other Use, component,
binding and object, including the routed text experts and the PLE table, is copied byte for byte.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Sequence

from tools.convert.artifact_rewrite import (
    QUANTIZE_CHUNK_ELEMENTS,
    ExpertBank,
    PackedParent,
    reencode as reencode_artifact,
)

from . import inventory

OUTPUT_BASENAME = "qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer"
RECIPE_ID = "qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp-v3"


def _hyper_connection(prefix: str) -> dict[str, tuple[int, int]]:
    return {
        prefix + "input_mix_weight_down.weight": (320, 10240),
        prefix + "input_mix_weight_up.weight": (10240, 320),
    }


def _attention(prefix: str) -> dict[str, tuple[int, int]]:
    return {
        prefix + "self_attn.q_proj.weight": (12288, 2560),
        prefix + "self_attn.o_proj.weight": (2560, 6144),
    }


def dense_fp8_parameters() -> dict[str, tuple[int, int]]:
    """Logical text and MTP projections re-encoded in place, with their exact shapes."""

    text = "model.language_model."
    parameters: dict[str, tuple[int, int]] = {}
    for layer in inventory.LAYERS:
        prefix = f"{text}layers.{layer}."
        if layer in inventory.FULL_ATTENTION_LAYERS:
            parameters.update(_attention(prefix))
        else:
            parameters[prefix + "linear_attn.in_proj_qkv.weight"] = (10240, 2560)
            parameters[prefix + "linear_attn.in_proj_z.weight"] = (6144, 2560)
            parameters[prefix + "linear_attn.out_proj.weight"] = (2560, 6144)
        for connection in ("attn_hyper_connection.", "mlp_hyper_connection."):
            parameters.update(_hyper_connection(prefix + connection))
        parameters[prefix + "mlp.shared_expert.down_proj.weight"] = (2560, 640)
    parameters.update(_hyper_connection(text + "hyper_connection_mixer."))
    parameters["lm_head.weight"] = (248320, 2560)
    mtp = "mtp.layers.0."
    parameters.update(_attention(mtp))
    for connection in ("attn_hyper_connection.", "mlp_hyper_connection."):
        parameters.update(_hyper_connection(mtp + connection))
    parameters[mtp + "mlp.shared_expert.down_proj.weight"] = (2560, 640)
    parameters.update(_hyper_connection("mtp.hyper_connection_mixer."))
    return parameters


def dense_fp8_packed_parents() -> dict[str, PackedParent]:
    """New FP8 parents by object id: each text and MTP shared expert's gate rows, then up rows."""

    prefixes = [f"model.language_model.layers.{layer}.mlp.shared_expert." for layer in inventory.LAYERS]
    prefixes.append("mtp.layers.0.mlp.shared_expert.")
    return {
        prefix + "gate_up_proj.weight": PackedParent(
            (prefix + "gate_proj.weight", prefix + "up_proj.weight"), (1280, 2560)
        )
        for prefix in prefixes
    }


def mtp_nvfp4_banks() -> dict[str, ExpertBank]:
    """New NVFP4 MTP banks by parameter (and object) id, named like the main layers' banks."""

    prefix = "mtp.layers.0.mlp.experts."
    return {
        prefix + "gate_up": ExpertBank(prefix + "gate_up_proj", (512, 1280, 2560), "gate_up"),
        prefix + "down": ExpertBank(prefix + "down_proj", (512, 2560, 640), "down"),
    }


def reencode(
    source_path: str | Path,
    out_path: str | Path,
    parameters: Mapping[str, tuple[int, int]],
    *,
    recipe_id: str,
    packed: Mapping[str, PackedParent] | None = None,
    banks: Mapping[str, ExpertBank] | None = None,
) -> dict:
    return reencode_artifact(
        source_path,
        out_path,
        parameters,
        recipe_id=recipe_id,
        packed=packed,
        banks=banks,
        report_activation_divisors=True,
        chunk_elements=QUANTIZE_CHUNK_ELEMENTS,
        bank_layers=inventory.LAYERS,
        bank_expert_count=inventory.EXPERTS,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="BF16-projection artifact")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.name != OUTPUT_BASENAME:
        raise SystemExit(f"output basename must be {OUTPUT_BASENAME!r}")
    report = reencode(
        args.source,
        args.out,
        dense_fp8_parameters(),
        recipe_id=RECIPE_ID,
        packed=dense_fp8_packed_parents(),
        banks=mtp_nvfp4_banks(),
    )
    print(
        f"complete: {report['reencoded_tensors']} tensors, "
        f"{report['payload_bytes']['source']} -> {report['payload_bytes']['output']} payload bytes",
        flush=True,
    )


if __name__ == "__main__":
    main()
