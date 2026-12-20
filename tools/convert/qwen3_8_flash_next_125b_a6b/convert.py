"""Build the Qwen3.8 Flash-Next 125B-A6B NVFP4 `.ninfer` artifact.

The checkpoint's numerical words are retained. BF16 projections and PLE FP8
tensors are copied directly, channel-wise convolution kernels are transposed
to NInfer's channel-fast runtime layout, and expert-major ModelOpt NVFP4
tensors are rearranged into the closed NInfer bank layout without dequantizing
or requantizing them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Iterable, Iterator, Sequence

import torch

from tools.artifact.writer import ArtifactWriter
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, plan_objects
from tools.artifact.codecs.direct import encode_direct
from tools.convert.artifact_rewrite import (
    check_members,
    encode_tensor_payload,
    expert_bank_payload as shared_expert_bank_payload,
    input_divisors as shared_input_divisors,
    read_tensor,
    validate_source_signatures,
    write_conversion_report,
)
from tools.convert.sources.safetensors import SafetensorsSource, TensorInfo
from tools.convert.quantization.groupwise import pick_device
from . import draft_head, inventory, descriptor, vision


OUTPUT_BASENAME = "qwen3_8_flash_next_125b_a6b_nvfp4.ninfer"
RECIPE_ID = "qwen3_8_flash_next_125b_a6b_nvfp4-v3"
SOURCE_REPOSITORY = "RadixArk/Qwen3.8-Flash-Next-NVFP4"

_PLE_PREFIX = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
)
_PLE_TABLE = _PLE_PREFIX + "weight"
_PLE_SHARDS = tuple(_PLE_PREFIX + f"shard_{part}.weight" for part in range(128))
_PLE_METADATA = frozenset(
    {
        "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
    }
)
_DRAFT_HEAD = "ninfer.optimized_proposal_head.weight"
_DRAFT_HEAD_IDS = "ninfer.optimized_proposal_head.token_ids"
_VISION_BY_NAME = vision.SOURCES
_CONVOLUTION_NAMES = frozenset(
    {
        *(f"model.language_model.layers.{layer}.linear_attn.conv1d.weight"
          for layer in inventory.GDN_LAYERS),
        "model.language_model.layers.1.ple.conv1d.weight",
    }
)


def _expert_source(layer: int, expert: int, projection: str, field: str) -> str:
    return (
        f"model.language_model.layers.{layer}.mlp.experts.{expert}."
        f"{projection}.{field}"
    )


def _bank_name(layer: int, role: str) -> str:
    return f"model.language_model.layers.{layer}.mlp.experts.{role}"


def _direct_source_specs() -> tuple[inventory.TensorSpec, ...]:
    special = {
        _bank_name(layer, role)
        for layer in inventory.LAYERS
        for role in (
            "gate_up",
            "gate_up_input_divisors",
            "down",
            "down_input_divisors",
        )
    }
    return tuple(
        spec
        for spec in inventory.TENSOR_SPECS
        if spec.id not in special
        and spec.id != _PLE_TABLE
        and spec.id not in (_DRAFT_HEAD, _DRAFT_HEAD_IDS)
        and spec.id not in _VISION_BY_NAME
    )


def _expected_source_signatures() -> dict[str, tuple[tuple[int, ...], str]]:
    expected = {
        spec.id: (spec.shape, "BF16") for spec in _direct_source_specs()
    }
    expected.update(
        vision.signatures()
    )
    for name in _CONVOLUTION_NAMES:
        expected[name] = ((10240, 1, 4), "BF16")
    for name in _PLE_SHARDS:
        expected[name] = ((2_500_012, 160), "F8_E4M3")
    for layer in inventory.LAYERS:
        for expert in range(inventory.EXPERTS):
            for projection, n, k in (
                ("gate_proj", 640, 2560),
                ("up_proj", 640, 2560),
                ("down_proj", 2560, 640),
            ):
                expected[_expert_source(layer, expert, projection, "weight")] = (
                    (n, k // 2),
                    "U8",
                )
                expected[_expert_source(layer, expert, projection, "weight_scale")] = (
                    (n, k // 16),
                    "F8_E4M3",
                )
                expected[_expert_source(layer, expert, projection, "weight_scale_2")] = (
                    (),
                    "F32",
                )
                expected[_expert_source(layer, expert, projection, "input_scale")] = (
                    (),
                    "F32",
                )
    return expected


def _validate_config(model_dir: Path) -> dict[str, object]:
    config = json.loads((model_dir / "config.json").read_text())
    text = config.get("text_config")
    vision = config.get("vision_config")
    quant = config.get("quantization_config")
    if not isinstance(text, dict) or not isinstance(vision, dict) or not isinstance(quant, dict):
        raise ValueError("checkpoint config is missing text, vision, or quantization config")
    check_members(
        "config",
        config,
        {
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "tie_word_embeddings": False,
        },
    )
    check_members(
        "text_config",
        text,
        {
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 320,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "max_position_embeddings": 262144,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 128,
            "ple_embedding_dtype": "float8_e4m3fn",
            "mtp_num_hidden_layers": 1,
        },
    )
    check_members(
        "vision_config",
        vision,
        {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "out_hidden_size": 2560,
        },
    )
    check_members(
        "quantization_config",
        quant,
        {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    )
    return {
        "layers": 48,
        "hidden_size": 2560,
        "experts": 512,
        "active_experts": 10,
        "max_context": 262144,
        "ple_rows": 320001536,
    }


def _validate_source(
    reader: SafetensorsSource,
) -> tuple[dict[str, TensorInfo], dict[str, int]]:
    return validate_source_signatures(
        reader, _expected_source_signatures(), ignored=_PLE_METADATA
    )


def _expert_bank_payload(
    reader: SafetensorsSource,
    layer: int,
    role: str,
) -> Iterator[bytes]:
    if role not in ("gate_up", "down"):
        raise ValueError(f"invalid expert bank role: {role}")
    projections = ("gate_proj", "up_proj") if role == "gate_up" else ("down_proj",)
    n, k = (1280, 2560) if role == "gate_up" else (2560, 640)
    yield from shared_expert_bank_payload(
        reader, layer, role, experts=inventory.EXPERTS, source_name=_expert_source,
        projections=projections, n=n, k=k,
    )


def _input_divisors(reader: SafetensorsSource, layer: int, role: str) -> bytes:
    return shared_input_divisors(
        reader, layer, role, experts=inventory.EXPERTS, source_name=_expert_source
    )


def _ple_payload(reader: SafetensorsSource) -> Iterator[bytes]:
    for name in _PLE_SHARDS:
        tensor = read_tensor(reader, name)
        if tensor.dtype != torch.float8_e4m3fn or tuple(tensor.shape) != (2_500_012, 160):
            raise ValueError(f"{name}: PLE shard signature mismatch")
        yield encode_direct(tensor, inventory.FP8)


def _payload(
    spec: inventory.TensorSpec,
    reader: SafetensorsSource,
    device: torch.device,
    draft: draft_head.DraftHeadContext,
) -> bytes | Iterable[bytes]:
    if spec.id == _DRAFT_HEAD_IDS:
        return encode_direct(draft_head.materialize_draft_head_token_ids(draft), inventory.I32)
    if spec.id == _DRAFT_HEAD:
        full_head = read_tensor(reader, "lm_head.weight")
        selected = draft_head.materialize_draft_head(full_head, draft)
        return encode_tensor_payload(selected, spec, device)
    if spec.id == _PLE_TABLE:
        return _ple_payload(reader)
    for layer in inventory.LAYERS:
        prefix = _bank_name(layer, "")
        if spec.id == prefix + "gate_up":
            return _expert_bank_payload(reader, layer, "gate_up")
        if spec.id == prefix + "down":
            return _expert_bank_payload(reader, layer, "down")
        if spec.id == prefix + "gate_up_input_divisors":
            return _input_divisors(reader, layer, "gate_up")
        if spec.id == prefix + "down_input_divisors":
            return _input_divisors(reader, layer, "down")
    if spec.id in _VISION_BY_NAME:
        value = read_tensor(reader, _VISION_BY_NAME[spec.id]).reshape(spec.shape)
        return encode_tensor_payload(value, spec, device)
    tensor = read_tensor(reader, spec.id)
    expected_shape = (10240, 1, 4) if spec.id in _CONVOLUTION_NAMES else spec.shape
    if tuple(tensor.shape) != expected_shape or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{spec.id}: direct source signature mismatch")
    if spec.id in _CONVOLUTION_NAMES:
        tensor = tensor[:, 0, :].transpose(0, 1).contiguous()
    if spec.format == inventory.FP32:
        return encode_direct(tensor.float(), inventory.FP32)
    return encode_direct(tensor, inventory.BF16)


def convert(
    model_dir: str | Path,
    out_path: str | Path,
    *,
    device: str | torch.device = "cuda",
) -> Path:
    source = Path(model_dir)
    output = Path(out_path)
    if output.name != OUTPUT_BASENAME:
        raise ValueError(f"output basename must be {OUTPUT_BASENAME!r}")
    started = time.perf_counter()
    resolved_device = pick_device(device)
    config_summary = _validate_config(source)
    resource_map = {name: (source / name.removeprefix("frontend/")).read_bytes()
                    for name in inventory.RESOURCE_SPECS}
    specs = [ResourceSpec(name, len(data)) for name, data in resource_map.items()] + list(inventory.TENSOR_SPECS)
    objects = plan_objects(specs)
    description = descriptor.describe([o.to_json() for o in objects])

    with SafetensorsSource(source) as reader:
        _, dtype_counts = _validate_source(reader)
        draft = draft_head.compute_shortlist(
            Path(__file__).resolve().parents[3] / draft_head.DEFAULT_RANKING,
            source,
            read_tensor(reader, "lm_head.weight"),
            n=147_456,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(
            output,
            specs, **description, metadata={"name": inventory.MODEL_ID},
            provenance={"source": SOURCE_REPOSITORY, "recipe": RECIPE_ID},
        ) as writer:
            for index, spec in enumerate(inventory.OBJECT_SPECS, start=1):
                payload = (
                    resource_map[spec]
                    if isinstance(spec, str)
                    else _payload(spec, reader, resolved_device, draft)
                )
                writer.write_object(spec if isinstance(spec, str) else spec.id, payload)
                print(f"[{index}/{len(inventory.OBJECT_SPECS)}] {spec if isinstance(spec, str) else spec.id}", flush=True)

    with Artifact(output) as artifact:
        file_bytes = artifact.file_bytes
    elapsed = time.perf_counter() - started
    report = {
        "identity": {"model_id": inventory.MODEL_ID, "weights_id": inventory.WEIGHTS_ID},
        "target_key": inventory.TARGET_KEY,
        "recipe_id": RECIPE_ID,
        "source": {"repository": SOURCE_REPOSITORY, "path": str(source.resolve())},
        "output": str(output.resolve()),
        "config_summary": config_summary,
        "source_dtype_counts": dtype_counts,
        "objects": {"count": len(objects), "payload_bytes": sum(o.bytes for o in objects)},
        "file_bytes": file_bytes,
        "elapsed_seconds": elapsed,
        "conversion_device": str(resolved_device),
        "ple_materialization": "file-backed-read-only",
        "proposal_shortlist": "frequency-rank-plus-lm-head-norm-rank",
    }
    report_path = write_conversion_report(output, report)
    print(f"complete: {file_bytes} bytes in {elapsed:.1f}s", flush=True)
    return report_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    convert(args.model, args.out, device=args.device)


if __name__ == "__main__":
    main()
