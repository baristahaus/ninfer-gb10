"""Add the Vision component to an existing Qwen4-35B-A3B artifact.

The qwen4_35b_a3b converter emits text only (components: ["text"]), so the
vision tower is added by this artifact-to-artifact step. The donor is the
a16-lineage artifact (recipe qwen4_35b_a3b_a16, built with `tools.convert`
--recipe qwen4_35b_a3b --components text,vision,mtp — see docs/artifacts.md)
from the same source revision; its byte counts match the current format
geometries exactly. This tool copies that tower byte for byte:

  * every object of the source (text + dflash2) is copied byte for byte;
  * the 84 dedicated vision objects are copied verbatim (shapes and formats are
    verified against build_vision_specs(2048) before writing);
  * the 27 attention qkv objects arrive pre-fused in the donor, so each becomes
    the single fused parameter the current runtime binds;
  * the vision component record and its two preprocessor resources come from the
    donor, with model_type rewritten to the name the current loader requires
    (qwen3_8_flash_next_vision); the donor's pre-rename value is refused;
  * vision uses are copied, with the donor's split query/key/value uses
    rewritten as one fused-qkv use per layer.

Usage: add_vision.py <text+dflash2 artifact> <a16 donor artifact> <out>
"""
from __future__ import annotations

import json
import struct
import time
from math import prod
from pathlib import Path

from tools.artifact.layouts import row_split_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorObject, TensorSpec
from tools.convert.artifact_rewrite import append_objects, write_conversion_report

VISION_MODEL_TYPE = "qwen3_8_flash_next_vision"
# The a16-lineage donor spells some vision parameters with underscores where the
# current inventory uses slashes.
DONOR_ALIAS = {
    "vision/merger/norm/weight": "vision/merger/norm_weight",
    "vision/merger/norm/bias": "vision/merger/norm_bias",
}
for _l in range(27):
    for _n in ("norm1", "norm2"):
        DONOR_ALIAS[f"vision/layers/{_l}/{_n}/weight"] = f"vision/layers/{_l}/{_n}_weight"
        DONOR_ALIAS[f"vision/layers/{_l}/{_n}/bias"] = f"vision/layers/{_l}/{_n}_bias"
QKV_SHAPE = (3456, 1152)
QKV_FORMAT = "q4_g64_fp16"
LAYERS = 27
HIDDEN = 1152


def donor_directory(path: Path) -> dict:
    """Parse the donor's directory JSON (same framing the C++ reader uses)."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic[:6] != b"NINFER" or magic[6] != 0 or magic[7] != 3:
            raise SystemExit(f"{path}: not a v3 NInfer artifact")
        (json_bytes,) = struct.unpack("<Q", f.read(8))
        blob = f.read(json_bytes)
    text = blob[blob.find(b"{"): blob.rfind(b"}") + 1]
    return json.loads(text)


def expected_bytes(spec: TensorSpec) -> int:
    if spec.format.lower() == "bf16":
        return prod(spec.shape) * 2
    return row_split_geometry(spec.format, spec.shape).payload_bytes


donor_tensors_cache: dict = {}


def extract_binding_bytes(donor, donor_bindings, parameter: str) -> bytes:
    """Raw payload bytes of a donor parameter, whether 1:1 or range-bound."""
    binding = donor_bindings[parameter]
    if "object" in binding:
        return donor.read_object(binding["object"])
    out = bytearray()
    for part in binding["parts"]:
        obj = donor_tensors_cache[part["object"]]
        if obj.format.lower() != "bf16":
            raise SystemExit(f"element-unit ranges only handled for bf16, got {obj.format}")
        base = donor.read_object(part["object"])
        out += base[part["range"][0] * 2: part["range"][1] * 2]
    return bytes(out)


def _progress(index: int, total: int, object_id: str, appended: bool) -> None:
    if index % 200 == 0:
        print(f"[{index}/{total}]", flush=True)


def add(source_path: str | Path, donor_path: str | Path, out_path: str | Path) -> dict:
    started = time.perf_counter()
    donor_json = donor_directory(Path(donor_path))
    donor_objs = {o["id"]: o for o in donor_json["objects"]}
    donor_bindings = donor_json["bindings"]

    vision_config = dict(donor_json["components"]["vision"]["config"])
    if vision_config.get("model_type") != "qwen4_moe_vision":
        raise SystemExit(f"donor vision model_type is {vision_config.get('model_type')!r}")
    vision_config["model_type"] = VISION_MODEL_TYPE
    vision_resources = dict(donor_json["components"]["vision"]["resources"])

    # Plan the vision objects: one per current-spec parameter.
    planned: dict[str, tuple[tuple[int, ...], str, str, str]] = {}
    donor_tensors_cache.clear()
    fused_bias: dict[str, bytes] = {}  # name -> (shape, fmt, layout, donor_obj)
    vision_specs = build_specs()
    with Artifact(donor_path) as donor:
        donor_tensors = {
            o.id: o for o in donor.objects if isinstance(o, TensorObject)
        }
        donor_tensors_cache.update({o.id: o for o in donor.objects if isinstance(o, TensorObject)})
        for spec in vision_specs:
            if spec.id.endswith("/attention/qkv_bias"):
                base = spec.id[: -len("qkv_bias")]
                chunks = []
                for part in ("query_bias", "key_bias", "value_bias"):
                    binding = donor_bindings.get(base + part)
                    if not binding:
                        raise SystemExit(f"donor has no fused-able binding for {base}{part}")
                    chunks.append(extract_binding_bytes(donor, donor_bindings, base + part))
                payload = b"".join(chunks)
                if len(payload) != QKV_SHAPE[0] * 2:
                    raise SystemExit(f"{spec.id}: fused bias payload {len(payload)} != {QKV_SHAPE[0] * 2}")
                fused_bias[spec.id] = payload
                planned[spec.id] = ((QKV_SHAPE[0],), "bf16", "contiguous_le_v1", None)
                continue
            if spec.id.endswith("/attention/qkv"):
                base = spec.id[: -len("qkv")]
                for part in ("query", "key", "value"):
                    binding = donor_bindings.get(base + part)
                    if not binding:
                        raise SystemExit(f"donor has no fused-able binding for {base}{part}")
                obj_id = (donor_bindings[base + "query"].get("object")
                          or donor_bindings[base + "query"]["parts"][0]["object"])
                obj = donor_tensors[obj_id]
                if tuple(obj.shape) != QKV_SHAPE or obj.format != QKV_FORMAT:
                    raise SystemExit(f"{base}attention/qkv: donor object {obj_id} is not the fused qkv")
                planned[spec.id] = (QKV_SHAPE, QKV_FORMAT, obj.layout, obj_id)
            else:
                binding = donor_bindings.get(DONOR_ALIAS.get(spec.id, spec.id))
                if not binding:
                    raise SystemExit(f"donor has no dedicated object for {spec.id}")
                obj_id = binding.get("object") or binding["parts"][0]["object"]
                obj = donor_tensors[obj_id]
                if tuple(obj.shape) != tuple(spec.shape) or obj.format != spec.format:
                    raise SystemExit(
                        f"{spec.id}: donor {obj.shape}/{obj.format} != expected {spec.shape}/{spec.format}"
                    )
                if expected_bytes(spec) != obj.bytes:
                    raise SystemExit(f"{spec.id}: donor payload {obj.bytes} != expected {expected_bytes(spec)}")
                planned[spec.id] = (tuple(obj.shape), obj.format, obj.layout, obj_id)
        payloads = {
            name: (fused_bias.get(name) or donor.read_object(donor_obj))
            for name, (_s, _f, _l, donor_obj) in planned.items()
        }
        resource_payloads = {
            rid: donor.read_object(rid) for rid in vision_resources.values()
        }

    with Artifact(source_path) as src:
        if "vision" in src.directory.components:
            raise SystemExit("source artifact already carries a vision component")

    result = append_objects(
        source_path,
        out_path,
        components={
            "vision": {
                "config": vision_config,
                "target": "text",
                "resources": vision_resources,
            }
        },
        bindings={name: {"object": name} for name in planned},
        # The loader requires a Use record for every vision parameter under its
        # current name (binder.use(name, name + "/input")). Generate them from the
        # spec table rather than translating the donor's record-by-record.
        uses=[
            {
                "parameter": spec.id,
                "input": spec.id + "/input",
                "activation_policy": "A16Only",
            }
            for spec in vision_specs
        ],
        provenance={
            "vision_donor": f"{Path(donor_path).resolve()} (recipe qwen4_35b_a3b_a16)"
        },
        tensors=[
            (TensorSpec(name, shape, fmt, layout), payloads[name])
            for name, (shape, fmt, layout, _donor_obj) in planned.items()
        ],
        resources=[
            (
                ResourceSpec(
                    resource_id,
                    donor_objs[resource_id]["bytes"],
                    donor_objs[resource_id]["encoding"],
                ),
                resource_payloads[resource_id],
            )
            for resource_id in vision_resources.values()
        ],
        progress=_progress,
    )

    with Artifact(result.output) as written:
        vision_objects = [o for o in written.objects if o.id.startswith("vision/")]
        vision_resource_objects = [
            o for o in written.objects if o.id.startswith("resource/vision/")
        ]

    report = {
        "recipe_id": "qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2-v1",
        "source": {
            "path": str(Path(source_path).resolve()),
            "artifact_id": result.source_id,
            "payload_bytes": result.source_payload,
        },
        "vision_donor": {
            "path": str(Path(donor_path).resolve()),
            "recipe": "qwen4_35b_a3b_a16",
        },
        "output": str(result.output.resolve()),
        "payload_bytes": result.output_payload,
        "file_bytes": result.file_bytes,
        "payload_growth_bytes": result.output_payload - result.source_payload,
        "vision_object_count": len(vision_objects),
        "vision_resource_count": len(vision_resource_objects),
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_conversion_report(result.output, report)
    return report


def build_specs():
    """The current 35B vision inventory (build_vision_specs(2048), restated)."""
    from tools.convert.qwen3_8_flash_next_125b_a6b.inventory import build_vision_specs

    return build_vision_specs(2048)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("donor", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = add(args.source, args.donor, args.out)
    print(
        f"vision artifact written: payload {report['payload_bytes']} bytes "
        f"(+{report['payload_growth_bytes']}), {report['vision_object_count']} vision objects "
        f"in {report['elapsed_seconds']:.1f} s"
    )
