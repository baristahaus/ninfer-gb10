"""Artifact-to-artifact FP8 re-encoding of the Qwen4-35B dense projections (S1)."""

import json

import pytest
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.codecs.fp8_row import decode_fp8_row_scaled_words
from tools.artifact.schema import ArtifactError, ResourceSpec, TensorSpec
from tools.artifact.reader import Artifact
from tools.artifact.writer import ArtifactWriter, verify_continuations
from tools.convert.qwen4_35b_a3b import dense_fp8, inventory
from tools.convert.quantization.fp8_row import quantize_bf16_rows

_TEXT = "model.language_model."
HC_DOWN = "input_mix_weight_down.weight"
HC_UP = "input_mix_weight_up.weight"
QKV_SHAPE = (3000, 256)
HC_SHAPE = (3000, 512)


def _hc_down():
    hc_down = torch.linspace(-3.0, 5.0, HC_SHAPE[0] * HC_SHAPE[1], dtype=torch.float32).reshape(
        HC_SHAPE
    )
    hc_down[1] = 0.0
    hc_down[2] *= 1.0e-3
    return hc_down.to(torch.bfloat16)


def _qkv():
    return (
        torch.arange(QKV_SHAPE[0] * QKV_SHAPE[1], dtype=torch.float32)
        .remainder(256.0)
        .reshape(QKV_SHAPE)
        .to(torch.bfloat16)
    )


def _expected_parameters() -> dict[str, tuple[int, int]]:
    parameters: dict[str, tuple[int, int]] = {}
    for layer in inventory.LAYERS:
        prefix = f"{_TEXT}layers.{layer}."
        for connection in ("attn_hyper_connection.", "mlp_hyper_connection."):
            parameters[prefix + connection + HC_DOWN] = (
                inventory.HC_LOWRANK,
                inventory.RESIDUAL_WIDTH,
            )
            parameters[prefix + connection + HC_UP] = (
                inventory.RESIDUAL_WIDTH,
                inventory.HC_LOWRANK,
            )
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
    mixer = _TEXT + "hyper_connection_mixer."
    parameters[mixer + HC_DOWN] = (inventory.HC_LOWRANK, inventory.RESIDUAL_WIDTH)
    parameters[mixer + HC_UP] = (inventory.RESIDUAL_WIDTH, inventory.HC_LOWRANK)
    parameters["lm_head.weight"] = (inventory.VOCABULARY, inventory.HIDDEN)
    return parameters


def test_parameter_set_is_the_official_fp8_class_with_inventory_shapes():
    # NOTE: handoff brief said "223 / official 299-300": both miscounted the
    # HyperConnection pair -- every layer carries attn AND mlp mixers, each with a down and
    # an up matrix (4 objects/layer, 160 total) plus the final mixer's pair. The official
    # artifact is not on this host, so the exact official count is an E1-time check; this
    # set is every dense projection of the classes the official treats as FP8 row-scale.
    parameters = dense_fp8.dense_fp8_parameters()
    assert parameters == _expected_parameters()
    assert len(parameters) == 303  # 162 HC + 90 GDN + 50 QSA + lm_head
    by_id = {spec.id: spec for spec in inventory.TENSOR_SPECS}
    for name, shape in parameters.items():
        assert name in by_id, name
        assert tuple(by_id[name].shape) == shape, name
        assert by_id[name].format == "bf16", name
    # Excluded on purpose: controls, norms, PLE, shared expert, router, embedding, banks.
    excluded = ("in_proj_a", "in_proj_b", "shared_experts", "ple_", "mlp_gate", "embed_tokens")
    assert not [name for name in parameters if any(tag in name for tag in excluded)]
    assert dense_fp8.allow_a8_parameters() == set(parameters) - {"lm_head.weight"}


def _source(path, *, alias=False):
    """A tiny artifact carrying four real 35B object ids at reduced shapes."""

    hc_down = _hc_down()
    qkv = _qkv()
    other = torch.ones(3, dtype=torch.float32)
    specs = [
        ResourceSpec("frontend/tokenizer.json", 2),
        TensorSpec("w.hc_down", HC_SHAPE, "bf16", "contiguous_le_v1"),
        TensorSpec("w.qkv", QKV_SHAPE, "bf16", "contiguous_le_v1"),
        TensorSpec("w.other", (3,), "fp32", "contiguous_le_v1"),
    ]
    bindings = {
        _TEXT + "layers.0.mlp_hyper_connection." + HC_DOWN: {"object": "w.hc_down"},
        _TEXT + "layers.1.linear_attn.in_proj_qkv.weight": {"object": "w.qkv"},
        _TEXT + "layers.0.mlp_gate.weight": {"object": "w.other"},
    }
    if alias:
        bindings[_TEXT + "layers.0.attn_hyper_connection." + HC_DOWN] = {"object": "w.hc_down"}
    components = {
        "text": {
            "config": {"architectures": ["Synthetic"]},
            "resources": {"tokenizer.json": "frontend/tokenizer.json"},
        }
    }
    uses = [
        {
            "parameter": _TEXT + "layers.0.mlp_hyper_connection." + HC_DOWN,
            "input": "text/x",
            "activation_policy": "A16Only",
        },
        {
            "parameter": _TEXT + "layers.1.linear_attn.in_proj_qkv.weight",
            "input": "text/x",
            "activation_policy": "A16Only",
        },
        {
            "parameter": _TEXT + "layers.0.mlp_gate.weight",
            "input": "text/x",
            "activation_policy": "A16Only",
        },
    ]
    with ArtifactWriter(
        path,
        specs,
        components=components,
        bindings=bindings,
        uses=uses,
        metadata={"name": "synthetic"},
        provenance={"source": "unit-test", "recipe": "synthetic-q38fn"},
    ) as writer:
        writer.write_object("frontend/tokenizer.json", b"{}")
        writer.write_object("w.hc_down", encode_direct(hc_down, "bf16"))
        writer.write_object("w.qkv", encode_direct(qkv, "bf16"))
        writer.write_object("w.other", encode_direct(other, "fp32"))
    return (
        {
            _TEXT + "layers.0.mlp_hyper_connection." + HC_DOWN: HC_SHAPE,
            _TEXT + "layers.1.linear_attn.in_proj_qkv.weight": QKV_SHAPE,
        },
        {"w.hc_down": hc_down, "w.qkv": qkv},
    )


def test_selected_matrices_are_quantized_and_everything_else_is_copied(tmp_path, monkeypatch):
    source = tmp_path / "source.ninfer"
    parameters, words = _source(source)
    output = tmp_path / "out" / "fp8.ninfer"
    # One row per chunk: the concurrent chunks must reassemble in row order.
    monkeypatch.setattr(dense_fp8, "QUANTIZE_CHUNK_ELEMENTS", 64)
    report = dense_fp8.reencode(source, output, parameters, recipe_id="test-fp8")

    expected = quantize_bf16_rows(words["w.hc_down"])
    with Artifact(source) as before, Artifact(output) as after:
        converted = after.object("w.hc_down")
        assert (converted.format, converted.layout) == ("fp8_e4m3fn_row_bf16", "row_scale_v1")
        codes, scales = decode_fp8_row_scaled_words(after.read_object("w.hc_down"), HC_SHAPE)
        assert torch.equal(codes, expected.codes)
        assert torch.equal(scales.view(torch.int16), expected.scales.view(torch.int16))
        for object_id in ("frontend/tokenizer.json", "w.other"):
            assert after.read_object(object_id) == before.read_object(object_id)
        # The second selected matrix is FP8 too; its codes match the reference quantizer.
        codes, _ = decode_fp8_row_scaled_words(after.read_object("w.qkv"), QKV_SHAPE)
        assert torch.equal(codes, quantize_bf16_rows(words["w.qkv"]).codes)
        assert after.directory.bindings == before.directory.bindings
        assert after.directory.components == before.directory.components
        assert after.directory.metadata == before.directory.metadata
        assert after.directory.provenance["recipe"] == "test-fp8"
        assert after.directory.provenance["derived_from_recipe"] == "synthetic-q38fn"
        policies = {use["parameter"]: use["activation_policy"] for use in after.directory.uses}
        assert policies[_TEXT + "layers.0.mlp_hyper_connection." + HC_DOWN] == "AllowA8"
        assert policies[_TEXT + "layers.1.linear_attn.in_proj_qkv.weight"] == "AllowA8"
        # A Use outside the re-encoded set keeps its stored policy.
        assert policies[_TEXT + "layers.0.mlp_gate.weight"] == "A16Only"

    written = json.loads((tmp_path / "out" / "fp8.ninfer.conversion.json").read_text())
    assert written["reencoded_tensors"] == report["reencoded_tensors"] == 2
    assert written["allow_a8_uses"] == 2
    assert 0.0 < written["tensors"]["w.hc_down"]["relative_rms_error"] < 0.1


def test_shared_representation_is_refused(tmp_path):
    source = tmp_path / "source.ninfer"
    parameters, _ = _source(source, alias=True)
    with pytest.raises(ValueError, match="shares a re-encoded object"):
        dense_fp8.reencode(
            source, tmp_path / "fp8.ninfer", parameters, recipe_id="test-fp8"
        )


def test_multivolume_emit_names_and_verifies_its_continuation(tmp_path):
    source = tmp_path / "source.ninfer"
    parameters, _ = _source(source)
    output = tmp_path / "fp8.ninfer"
    dense_fp8.reencode(
        source, output, parameters, recipe_id="test-fp8", max_file_bytes=1024 * 1024
    )

    part = output.with_name(output.name + ".part-0001")
    assert part.is_file()
    names = [output.name + f".part-{index:04d}" for index in (1, 2)]
    report = json.loads((tmp_path / "fp8.ninfer.conversion.json").read_text())
    assert report["continuation_files"] == names
    with Artifact(output) as artifact:
        assert [entry.path for entry in artifact.directory.files[1:]] == names

    # The parked defect: renaming the continuation after publication is caught by
    # verification, and any read past volume 1 fails.
    part.rename(output.with_name("renamed.ninfer.part-0001"))
    with pytest.raises(ArtifactError, match=r"fp8\.ninfer\.part-0001.*missing"):
        verify_continuations(output)
    with Artifact(output) as reader:
        with pytest.raises(FileNotFoundError):
            reader.read_object("w.qkv")
    output.with_name("renamed.ninfer.part-0001").rename(part)

    # A same-named part from a different artifact (entry id in its header) is refused.
    other = tmp_path / "other.ninfer"
    dense_fp8.reencode(
        source, other, parameters, recipe_id="test-fp8", max_file_bytes=1024 * 1024
    )
    foreign = other.with_name(other.name + ".part-0001")
    assert foreign.is_file()  # the writer itself verified this artifact's continuation
    part.write_bytes(foreign.read_bytes())
    with pytest.raises(ArtifactError, match="does not belong to this entry"):
        verify_continuations(output)


def test_output_basename_is_the_serving_name():
    assert dense_fp8.OUTPUT_BASENAME == "qwen4_35b_a3b_q38fn_q4g64_fp8.ninfer"


def test_lane_outputs_cover_both_served_lanes():
    assert dense_fp8.LANE_OUTPUTS["q4g64"] == (dense_fp8.OUTPUT_BASENAME, dense_fp8.RECIPE_ID)
    assert dense_fp8.LANE_OUTPUTS["nvfp4"] == (
        "qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer",
        "qwen4_35b_a3b_q38fn_nvfp4_fp8-v3",
    )
