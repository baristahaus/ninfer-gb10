# Building the artifacts — the Qwen4-35B-A3B lanes

We do not distribute `.ninfer` artifacts. Everything here is the how-to and the tools:
fetch the public model sources, run the conversion chain in this repository, and verify
the result against the recorded sizes and checksums.

## The sources (public, Hugging Face)

| Source | Used for |
|---|---|
| `Qwen/Qwen4-35B-A3B` | the BF16 base checkpoint — non-expert weights, PLE, vision, tokenizer |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | the ModelOpt NVFP4 main expert banks |
| `Qwen/Qwen4-35B-A3B-FP8` | the FP8 MTP expert banks (a16-lineage donor) |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | the published DFlash2 draft companion |

The reference builds used source revision `849378c8db0d4537` of the Qwen checkpoint.
Download the four repositories with the Hugging Face CLI (`hf download <repo>`).

## The lanes and how each is built

| Lane | Artifact basename | Carries | Serve flags | Built by |
|---|---|---|---|---|
| **base** | `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer` | text + vision + DFlash2 | `--spec dflash2 --draft-tokens 7 --vision` | the full chain below |
| text+DFlash2 | `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer` | text + DFlash2 | `--spec dflash2 --draft-tokens 7` | steps 1–3 |
| speed (MTP) | `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` | text + MTP | `--spec mtp` | steps 1–2 |
| quality (MTP) | `qwen4_35b_a3b_q38fn_q4g64.ninfer` | text + MTP | `--spec mtp` | `convert.py --moe gwi` (the measured 93.4 lane) |
| quality FP8 | `qwen4_35b_a3b_q38fn_q4g64_fp8.ninfer` | text + MTP | `--spec mtp` | `dense_fp8.py --lane q4g64` on the q4g64 artifact |
| Q8 (reference) | `qwen4_35b_a3b_q38fn_q8.ninfer` | text | — | `convert.py --moe q8` |
| a16 donor | `qwen4_35b_a3b.ninfer` | text + vision + MTP | — (the vision-tower donor) | step 0 |

Run every command from the repository root. Build to the final basename (the multi-volume
continuation records name the entry basename at write time — never stage under another name
and rename).

## The build chain — step by step

### 0. The a16-lineage donor (the vision tower source)

The `qwen4_35b_a3b` recipe in the generic converter emits `components: [text, vision, mtp]`
(recipe id `qwen4_35b_a3b_a16`). Its vision tower is the donor for the vision step:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B \
  --recipe qwen4_35b_a3b \
  --source nvfp4=/path/to/Qwen4-35B-A3B-NVFP4 \
  --source fp8=/path/to/Qwen4-35B-A3B-FP8 \
  --components text,vision,mtp \
  --resource tokenizer.json=/path/to/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json \
  --resource tokenizer_config.json=/path/to/Qwen4-35B-A3B/tokenizer-compat/tokenizer_config.json \
  --resource chat_template.jinja=/path/to/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --name qwen4-35b-a3b \
  --out qwen4_35b_a3b.ninfer
```

### 1. The q38fn text base (NVFP4 experts, BF16 dense projections)

```bash
python3 -m tools.convert.qwen4_35b_a3b.convert \
  --model /path/to/Qwen4-35B-A3B \
  --nvfp4 /path/to/Qwen4-35B-A3B-NVFP4 \
  --moe nvfp4 \
  --out qwen4_35b_a3b_q38fn_nvfp4.ninfer
```

### 2. Dense FP8 re-encode (the speed lane)

```bash
python3 -m tools.convert.qwen4_35b_a3b.dense_fp8 \
  --source qwen4_35b_a3b_q38fn_nvfp4.ninfer \
  --lane nvfp4 \
  --out qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer
```

(`--lane q4g64` re-encodes the q4g64 quality-lane artifact to `q4g64_fp8`; the measured
quality lane in [performance.md](performance.md) is the `convert.py --moe gwi` output
itself.)

### 3. The DFlash2 companion (prepare + append)

```bash
python3 tools/convert/qwen3_8_flash_next_125b_a6b/dflash2_prepare.py \
  /path/to/Qwen4-35B-A3B-Dflash2 prepared-dflash2

python3 -m tools.convert.qwen4_35b_a3b.dflash2_add \
  qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer \
  prepared-dflash2 \
  qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer
```

`dflash2_prepare.py` fuses the published companion's separate q/k/v projections into one
`query_key_value` tensor and packs the gate/up pair; it is shape-generic and used for both
the 125B and the 35B companion. `dflash2_add.py` copies the source artifact byte for byte
and appends the DFlash2 component (66 objects, ~430 MB).

### 4. The vision tower (the base lane)

```bash
python3 -m tools.convert.qwen4_35b_a3b.add_vision \
  qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer \
  qwen4_35b_a3b.ninfer \
  qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer
```

`add_vision.py` copies the source artifact (text + DFlash2) byte for byte and copies the
vision tower from the a16 donor: the 84 dedicated vision objects, the 27 attention qkv
objects (pre-fused in the donor), the vision component record, and the two preprocessor
resources — with `model_type` rewritten to `qwen3_8_flash_next_vision` and the donor's
split query/key/value uses rewritten as one fused-qkv use per layer.

## Verify the build

A faithful build of the base lane reproduces the recorded sizes and checksums (SHA-256):

| File | Bytes | SHA-256 |
|---|---:|---|
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer` | 32,000,000,000 | `777c9b7acea29fe533246da4d5c896e2775764d6e2db1cada32ee73ecd715750` |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer.part-0001` | 2,060,130,995 | `5c30873ecd57c9c453b71fb9446a94b68b91548568e8a4ca7c61f3c49ab15c43` |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer` | 32,000,000,000 | `b26113514b16a4c115c29f79f6308b82a975104294938c8c40dad5116b7b9da2` |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2.ninfer.part-0001` | 1,779,338,496 | `62dfc10535c28150f5e83aed7fce456b118fc1db4c7c242af7535333b911a347` |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer` | 32,000,000,000 | `f8001ecedb79c22b02c7a296cb20ff9488abed6b941bcf1667d6084f36077bf5` |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8.ninfer.part-0001` | 1,349,526,272 | `d76e0524a5c151a412c7c000ae3e44655c5db8e35408429dab5ab345d2d66e22` |

Each conversion writes a `.conversion.json` beside the artifact — the recipe id, the
sources, the per-object accounting. Carry it with the artifact; it is the provenance.

## Run the built artifact

Split artifacts travel as two files (`.ninfer` + `.part-0001`): keep both in the same
directory, on local NVMe — the loader uses direct I/O and blocks uninterruptibly on
network storage. Then:

```bash
build/dgx-spark-release/apps/ninfer-serve \
  qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer \
  --host 0.0.0.0 --port 8000 --max-context 32768 --kv-dtype fp8 \
  --max-concurrency 4 --spec dflash2 --draft-tokens 7 --vision
```

Validate in three steps: `GET /v1/models` returns `qwen4-35b-a3b-q38fn`; a text chat
round-trips ("What is 17*23?" → `391`); an image request returns the right content (red /
blue / green → `Red` / `Blue` / `Green`; a red|blue composite is described).

## What the reference builds measured

On a GB10 (the product target):

- the base lane: text `391`; images `Red`/`Blue`/`Green` + composite correct **with DFlash2
  drafting active**; sustained decode **199.8–205 tok/s** at acceptance ~0.45; 8 concurrent
  validated (128.5 tok/s aggregate at 8 vs 104.1 at 4 on one box)
- `--vision` alone (no spec): sustained decode 65.6 tok/s
- the MTP speed lane on the RTX 5090: 325.1 tok/s decode, tool-use score 91.99 ± 0.95

The validation transcript: [designs/qwen4-vision-artifact-report.md](designs/qwen4-vision-artifact-report.md).
The measurement record: [performance.md](performance.md). The full recipe for the generic
(a16-lineage) converter: [weight-conversion.md](weight-conversion.md).
