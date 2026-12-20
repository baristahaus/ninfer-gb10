# NInfer GB10

A from-scratch C++/CUDA inference engine for the Qwen3.5/3.6/3.8 family, the Qwen3.8
Flash-Next 125B-A6B, and the Qwen4-35B-A3B. Built for the NVIDIA GB10 desktop superchip,
with the RTX 5090 as the performance-reference lane. One GPU, one resident model, maximum
single-device serving.

Status: development fork, no tagged release yet. Run NInfer from a source build. The product
line is `master`. Validated on the GB10 (`sm_121a`, aarch64) and the RTX 5090 (`sm_120a`,
x86_64).

This repository is a fork of [Neroued/ninfer](https://github.com/Neroued/ninfer). The
earlier README content, including the upstream quick start and the RTX 5090 measurement
tables, is preserved in [HISTORY.md](HISTORY.md). The record of where the code came from is
in [PROVENANCE.md](PROVENANCE.md).

---

## Get running in five minutes (GB10)

```bash
# 1. Get the code
git clone https://github.com/baristahaus/ninfer-gb10.git
cd ninfer-gb10

# 2. Build (GB10 = aarch64; CUDA 13.4 is the validated toolkit)
cmake --preset dgx-spark-release
cmake --build build/dgx-spark-release -j

# 3. Build an artifact — no artifacts are distributed; build them from the
#    public HF sources with the tools here. The how-to, sources, recipes
#    and expected checksums: docs/artifacts.md. A built artifact is a
#    ~30 GB .ninfer file; split artifacts ship as .ninfer + .part-0001 —
#    keep both files together, on LOCAL disk, never on NFS (the loader
#    blocks uninterruptibly on network storage).

# 4. Serve the base lane: text + images + DFlash2 speculative decoding
build/dgx-spark-release/apps/ninfer-serve \
  qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer \
  --host 0.0.0.0 --port 8000 --max-context 32768 --kv-dtype fp8 \
  --max-concurrency 4 --spec dflash2 --draft-tokens 7 --vision

# 5. Validate (two steps, always)
curl -s http://127.0.0.1:8000/v1/models          # must list qwen4-35b-a3b-q38fn
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-q38fn","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
```

**On an RTX 5090?** One difference: build with `cmake --preset rtx5090-release` and build
`build/rtx5090-release`. Everything else — the artifact, the flags, the validation — is the
same. The 5090 decodes ~5× faster (see the performance table); the GB10 is the target this
engine is tuned for.

---

## For agents (the machine contract)

- **Model id**: `qwen4-35b-a3b-q38fn` (what `GET /v1/models` reports).
- **Endpoints**: OpenAI Chat Completions, OpenAI Responses, Anthropic Messages — one port,
  streaming, tools, token usage, vision (`image_url` parts), thinking
  (`reasoning_content`).
- **Base flags** (do not drop any): `--spec dflash2 --draft-tokens 7 --vision` on the
  `vision_dflash2` artifact. Text-only deployments drop only `--vision`.
- **Context**: up to 1,048,576 tokens (`--max-context 1048576` on a GB10 with the memory
  for it; 32768 is the conservative default).
- **Concurrency**: `--max-concurrency` accepts 1..8; 4 is the validated GB10 value.
- **Known refusal**: `--model` is positional only; `--max-concurrency`'s range lives in
  [docs/serving.md](docs/serving.md).
- **Startup**: ~17–23 s to `engine ready`. If a load hangs silently, the artifact is on
  network storage — copy it to local NVMe.
- **Full agent contract**: [AGENTS.md](AGENTS.md). Serving flags:
  [docs/serving.md](docs/serving.md). Startup settings:
  [docs/startup-configuration.md](docs/startup-configuration.md).

---

## What runs today

- Text generation with thinking and non-thinking prompts (`reasoning_content` separated).
- Image and video input (vision), on the same server as text and DFlash2.
- DFlash2 speculative decoding: the model drafts several tokens per step, verified against
  the target. Per-position acceptance is visible on `GET /metrics`.
- MTP speculative decoding for the Flash-Next artifacts (`--spec mtp`).
- Exact prefix reuse across requests: the server reuses work from earlier prompts.
- Tool calling with grammar-constrained draft rounds (476.7 tok/s on tool rows).
- OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages APIs, with streaming,
  tools, token counting, and usage accounting.

---

## Measured performance

**GB10 (the target machine).** The unified memory pool reads at 237 GB/s sustained, which
puts the Qwen4-35B-A3B speed artifact's decode ceiling near 80 tok/s; the engine runs at
82–88% of that.

| Metric (Qwen4-35B-A3B) | GB10 | RTX 5090 (reference) |
|---|---|---|
| Decode, speed lane | 63–66.5 tok/s | 325 tok/s |
| Decode, quality lane | — | 187 tok/s |
| Tool-calling rows | 476.7 tok/s | 476.7 tok/s |
| Prefill at 8K | 15,500 tok/s | 15,500 tok/s |
| Prefill at 253K | 13,298 tok/s | 13,298 tok/s |
| Tool-use score (104 scenarios, hard mode) | 92.3 ± 2.5 | 92.0 |
| Context | 1M | 1M |

The model author's own serving stack scores 91.3 at 354 tok/s on the 5090. Our speed
artifact matches its answer quality (92.0) and reaches 91.8% of its decode. The largest
remaining 5090 gap is the attention core's reduction order: that port is 4.4% faster but
costs about 1.5 score points, so it stays out ([docs/performance.md](docs/performance.md)).

The 5090 exists in this table as the reference, not the target: the GB10 numbers are what
the machine in your office does, and the engine's tuning work targets that box.

---

## The artifact lanes

| Artifact | Carries | Serve with | How to build |
|---|---|---|---|
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2` | text + vision + DFlash2 | `--spec dflash2 --draft-tokens 7 --vision` — **the base** | the full chain |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8_dflash2` | text + DFlash2 | `--spec dflash2 --draft-tokens 7` | steps 1–4 |
| `qwen4_35b_a3b_q38fn_nvfp4_fp8` | text + MTP (speed first) | `--spec mtp` | steps 1–2 |
| `qwen4_35b_a3b_q38fn_q4g64` | text + MTP (quality first) | `--spec mtp` | `convert.py --moe gwi` (then optionally `dense_fp8.py --lane q4g64` → `q4g64_fp8`) |

Scores: 92.0 (speed), 93.4 (quality), 92.3 ± 2.5 (GB10). Do not pass `--vision` to an
artifact without the vision component — the load fails with a missing-component error.
**No artifacts are distributed.** Sources, the step-by-step build chain, expected sizes
and SHA-256: [docs/artifacts.md](docs/artifacts.md).

---

## Serving notes (field-proven)

- **Copy the artifact to local disk first.** The loader uses direct I/O and blocks
  uninterruptibly on network storage. A hung load looks like a silent hang with no error.
- **Split artifacts**: keep the `.ninfer` and its `.part-0001` in the same directory.
- **Check the GPU is free before launching.** A leftover server holds memory and the new
  one fails late with an opaque error.
- **The conversion report travels with the artifact** (source recipe, verification). Never
  start from an artifact whose report is missing.
- Converting your own weights: [docs/weight-conversion.md](docs/weight-conversion.md).

---

## Track record

| Cycle | What landed |
|---|---|
| 1–2 | The 35B port; decode 272.6 → 314.9 tok/s (+15.5%) on the 5090 |
| 3 | 325.1 tok/s (+3.2%), bitwise-neutral; score 91.99 ± 0.95 vs the 91.3 bar |
| 4 | The GB10 validation, the DFlash2 serve, the configurable PLE geometry |
| 5 | Tool rows 476.7 tok/s (1.4×); prefill 10.0k → 15.5k (+55%), now bitwise deterministic — speculative score stddev 0.858 → **0.000**; the vision+DFlash2 combined prefill |

Every rejected lever is recorded with its reason in
[docs/performance.md](docs/performance.md); the full narrative is in
[HISTORY.md](HISTORY.md), and the idea lineage is in [PROVENANCE.md](PROVENANCE.md).

---

## Where the work lives

- `src/models/qwen3_8_flash_next/` and `src/models/qwen4_35b_a3b/` — the two served families.
- `src/ops/` — the kernels, grouped by family and geometry.
- `apps/` — `ninfer-serve`, `ninfer`, `ninfer-perplexity`, and the benchmark tools.
- `bench/` — the benchmark contracts (the AGENTS.md rules bind here).
- `docs/designs/` — the design records, including
  [docs/designs/qwen4-on-q38fn.md](docs/designs/qwen4-on-q38fn.md) and
  [docs/designs/refactor-proposal.md](docs/designs/refactor-proposal.md).

## What the fork owns

The Qwen4-35B-A3B support end to end (conversion, PLE geometry, DFlash2 serving, staged
multimodal prefill), the GB10 lane, the five optimization cycles, and this documentation.
Everything inherited from upstream is documented in
[PROVENANCE.md](PROVENANCE.md).

## Boundaries

- One GPU, one resident model per server. Multi-node is designed
  ([docs/distributed-execution-design.md](docs/distributed-execution-design.md)) but not
  served yet.
- No tagged release; the product line is `master`, and `master` is what the fleet runs.

## Documentation

- [AGENTS.md](AGENTS.md) — the agent contract (read this first if you are an agent).
- [docs/artifacts.md](docs/artifacts.md) — the artifact inventory: lanes, sizes, checksums, provenance.
- [docs/serving.md](docs/serving.md) — every serving flag.
- [docs/startup-configuration.md](docs/startup-configuration.md) — the startup settings.
- [docs/operations.md](docs/operations.md) — the fleet operations.
- [docs/weight-conversion.md](docs/weight-conversion.md) — converting weights.
- [docs/performance.md](docs/performance.md) — the measured record, per kernel.
- [docs/gb10-field-report.md](docs/gb10-field-report.md) — the GB10 field notes.

## Related engines

[Basalt](https://github.com/) (NVFP4 serving), Tintero, llama.cpp, and the upstream
[Neroued/ninfer](https://github.com/Neroued/ninfer). The peer review that shaped this
fork's choices is recorded in [PROVENANCE.md](PROVENANCE.md).

## License

Same as upstream NInfer. See [LICENSE](LICENSE).
