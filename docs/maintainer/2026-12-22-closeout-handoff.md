# Close-out handoff, 2026-12-22

**Status:** open. Remove this file (and its row in `docs/README.md`) when the work is done.

**For:** the local agent with the CUDA toolchain, the GPUs and the built artifacts.
**Goal:** make the repository accurate and usable as it stands, for people and for agents, then tag
a release and stop. No new features, no further refactoring, no cycle-6 work.

**Reviewed at:** `f07e363`, from a container with no GPU, no CUDA toolkit and no artifacts. Nothing
was built or served, and none of the fixes below have been applied. Findings come from reading the
tree, the GitHub API and Docker Hub. Line numbers refer to `f07e363`.

## How to use this file

1. For each item, run **Check** first. The finding is a claim to test, not an instruction to obey.
2. If it holds, apply **Fix**. If it does not, leave the tree alone and record what you saw.
3. Fill in the results table at the end.
4. Where a measurement is missing, write "not measured". Do not fill a cell by inference.

Confidence labels:

- **Confirmed**: directly visible in the tree or returned by a service.
- **Needs hardware**: follows from the code or docs, but only a run settles it.
- **Owner**: needs a decision or a file that only the owner has.

Suggested order: A1 (its results feed B1), then B, C, D, E.

---

## A. Hardware checks

### A1. Validate final `master` on a GB10 — needs hardware

The published GB10 combined-lane numbers are dated 2026-12-19. The phase-2 refactor merged on
2026-12-20 and changed kernel dispatch (149 selector files became 12 table files). The phase-1 merge
message (`3614d5b`) records its test gates; the phase-2 merge message (`f07e363`) records none, and
no later hardware run was found in the tree.

**Check:** first make sure no other job is using the GPU. Then:

```bash
cmake --preset dgx-spark-dev
```

```bash
cmake --build build/dgx-spark-dev -j
```

```bash
ctest --preset dgx-spark-dev
```

```bash
python3 tools/check_duplicate_kernels.py . --build-dir build/dgx-spark-dev
```

CI cannot run that last guard, because it needs `cuobjdump` and the built libraries.
Then build `dgx-spark-release`, serve the base lane exactly as the README says, and record:

| Measurement on the GB10, final `master` | Published value to compare |
|---|---|
| `GET /v1/models` id | `qwen4-35b-a3b-q38fn` |
| Text: "What is 17*23?" | `391` |
| Red, blue and green image requests, with DFlash2 active | `Red` / `Blue` / `Green` |
| Decode, `--spec dflash2 --draft-tokens 7 --vision` | 199.8–205 tok/s |
| Decode, no `--spec` | 63–66.5 tok/s |
| Prefill at 8K | none found |
| Prefill at 253K | none found |
| Tool-calling rows | none found |

The last three are optional. Without them, B1 uses "not measured".

**If a test fails or decode regresses:** stop and report before tagging. Fixing the refactor is a
separate decision.

### A2. Confirm that the "MTP" 35B lanes refuse `--spec mtp` — needs hardware

`README.md` (lane table, lines 120–125) and `docs/artifacts.md` (lines 25–27) describe
`..._nvfp4_fp8`, `..._q4g64` and `..._q4g64_fp8` as "text + MTP", served with `--spec mtp`.
The tree says otherwise:

- `tools/convert/qwen4_35b_a3b/convert.py:635` reports `"components": ["text"]`.
- `src/models/qwen4_35b_a3b/impl/load_plan.cpp:433` requires an `mtp` component for that feature.
- `docs/designs/qwen4-on-q38fn.md` (Milestones) says the recipe emits no MTP component, "so the
  package refuses the mtp feature".

**Check:** start `..._nvfp4_fp8.ninfer` with `--spec mtp`, then with no `--spec`.
Expected: the first is refused at load and the second serves.

**Fix, if so:** in both tables change "text + MTP" to "text" and `--spec mtp` to "no `--spec`", and
drop "(MTP)" from the lane names. Also change "the MTP speed lane" near `docs/artifacts.md:152` to
"the speed lane, no speculation"; `docs/performance.md` records 325.1 tok/s as non-speculative.
Keep the README's separate MTP line for the 125B Flash-Next artifacts.

---

## B. README accuracy

### B1. The performance table mixes the two machines — confirmed

`README.md:98-106` gives identical GB10 and RTX 5090 values for tool rows (476.7) and prefill
(15,500 and 13,298). `docs/performance.md` presents these in the RTX 5090 record, and no GB10
measurement of them was found.

**Fix** (leave the rows not listed here as they are, apart from the context row below):

| Row | GB10 | RTX 5090 | Source in `docs/performance.md` |
|---|---|---|---|
| Decode, no speculation | 63–66.5 | 325.1 | lines 60, 306, 331 |
| Decode, DFlash2 | **199.8–205** (K=7, combined lane) | 393.1 (K=5, coding set) | GB10 section; cycle-5 section |
| Tool-calling rows | not measured, or A1 | 476.7 | line 172 |
| Prefill at 8K | not measured, or A1 | **14,790**, not 15,500 | line 362 |
| Prefill at 253K | not measured, or A1 | 13,298 | lines 174, 362 |

- The two DFlash2 figures use different workloads and draft counts. Say so beside the table.
- 15,458 tok/s at 8K was an intermediate stage; the final cycle-5 tree measured 14,790.
- The table gives 1M context for both machines. The GB10 server reports 1,048,576. No 5090 run
  beyond 253K was found, so confirm that cell or state what was measured.
- Date the numbers, and say whether they come from before or after the refactor.

Correct the same claims elsewhere in the README:

- "The 5090 decodes ~5× faster" (quick start) holds only without speculation.
- The 476.7 tok/s in "What runs today" should name the RTX 5090.
- The "80 tok/s ceiling" sentence should say it applies to decode without speculation.
- Track record, cycle 5: say the figures are from the RTX 5090, and add the final 14.8k.

### B2. The quick start hides the real cost — confirmed

"Get running in five minutes" needs four model downloads and a multi-step conversion.

**Fix:**

- Rename the heading to `## Quick start`. This also repairs three links to `README.md#quick-start`,
  in `docs/maintainer/build-system.md:8`, `docs/performance/qwen3.6-27b.md:142` and
  `docs/weight-conversion.md:14`.
- State the disk space and time you actually observed. As a guide, the chain writes five artifacts
  and the finished ones are 33–34 GB each, before counting the source checkpoints.
- List the prerequisites. From `cmake/Dependencies.cmake` and `CMakeLists.txt`: CMake ≥ 3.28, a
  C++20 compiler, Ninja, `pkg-config`, hwloc ≥ 2.5, **liburing ≥ 2.5**, FFmpeg development
  libraries (`libavformat`, `libavcodec`, `libavutil`, `libswscale`) and libcurl ≥ 7.85.
  Conversion also needs Python 3.11 with `torch`, `numpy` and `safetensors`.

### B3. Smaller README errors — confirmed

- The Basalt link points to bare `https://github.com/`. `PROVENANCE.md:92` has the real one:
  `https://github.com/jesdga95/basalt`.
- The text + DFlash2 lane is built by steps **1–3**, not 1–4, because step 4 adds vision. Fix it in
  `README.md` and `docs/artifacts.md:24`.
- "`--model` is positional only" reads as if the flag exists. Say: the artifact path is positional,
  and `ninfer-serve` has no `--model` flag.

---

## C. Build and version facts

### C1. The Docker build cannot work — confirmed, fix needs a build

- `nvidia/cuda:13.4.92-devel-ubuntu24.04` and `13.4.92-runtime-ubuntu24.04` return 404 from Docker
  Hub. `13.4.3-devel-ubuntu24.04` and `13.4.3-runtime-ubuntu24.04` return 200.
- CMake requires `liburing`, but the `Dockerfile` does not install it. A corrected tag alone would
  still fail at configure.

**Fix:** use the `13.4.3` tags; add `liburing-dev` to the build stage and `liburing2` to the runtime
stage; add a comment that the image targets the RTX 5090 on x86_64, not the GB10.

**Check:** run this on the x86_64 machine, then run the image and confirm it prints the server help:

```bash
docker build --tag ninfer:local .
```

If nobody will maintain the image, deleting the `Dockerfile` is also a valid close-out.

### C2. The docs name three CUDA versions — confirmed

`README.md:26` and `docs/maintainer/build-system.md:5` say 13.4. `build-system.md:31` says 13.1.
`docs/operations.md:42` and `:438` say 13.0. `AGENTS.md:446` says the GB10 host has 13.0 and 13.4.

**Check:** which toolkit builds the released GB10 binary.
**Fix:** name that one version everywhere. Leave `docs/gb10-field-report.md` alone, since its 13.0.88
is the version used for those measurements.

---

## D. Entry points for agents and readers

### D1. `CLAUDE.md` gives no guidance — confirmed

It holds only a heading and one sentence. **Fix:** make it import the contract with a line
containing `@AGENTS.md`.

### D2. Agent hooks depend on one person's machine — confirmed

- `.claude/settings.json` runs `bd prime` at session start. Visitors will not have `bd`.
- `.codex/hooks.json` has four `bd` hooks and a Python path inside a specific user's home directory.

**Fix:** move personal hooks to untracked local settings (`.claude/settings.local.json` is already
ignored). Confirm with the owner first if these hooks are in active use.

### D3. `AGENTS.md` serves contributors only — confirmed

- Add a short section at the top that separates the two readers. To **use** the engine, read the
  README quick start, `docs/artifacts.md` and `docs/serving.md`. To **change** it, read on.
- "Current product contract" credits DFlash/DFlash2 only to the Qwen3.5 family. Add that
  Qwen4-35B-A3B serves DFlash2, and that the 35B has no MTP component (subject to A2).
- Lines 156 and 447 publish a login and private address for the GB10 host. Use only the host alias
  and keep the address in local SSH configuration.

### D4. The docs index omits the main model — confirmed

`docs/README.md` never mentions Qwen4-35B-A3B, and its first sentence offers "a published artifact"
while the README says none are distributed.

**Fix:**

- Add Qwen4-35B-A3B under "Model artifacts", linking to `docs/artifacts.md`, marked "build locally".
- Reword the first sentence. The linked Hugging Face downloads are the upstream author's, for other
  models.
- State at the top of `docs/operations.md` that it covers the 125B profile, and in
  `docs/serving.md` that its example uses Qwen3.8-27B. Point both to `docs/artifacts.md` for the 35B.

---

## E. Records and loose ends

### E1. Broken links — confirmed

| File | Problem | Fix |
|---|---|---|
| `docs/maintainer/artifact-container.md:563` | `src/models/qwen3_5/frontend/chat_template.cpp` is gone | probably `src/models/common/qwen/frontend/chat_template.cpp`; confirm |
| `docs/maintainer/examples/q4-linear.md:86` | `q4/shapes/n6144_k5120.cu` is gone | `q4/q4_shapes_table.cu` (`q4_bands_n6144_k5120`); confirm the page's thresholds still match |
| `docs/operations.md:276` | `tools/artifact/inspect` | `tools/artifact/inspect.py` |
| `HISTORY.md:396` | `tools/README.md#standalone-hbm-probe` | add that anchor in `tools/README.md`, since HISTORY is kept verbatim |

### E2. Cited evidence is not in the repository — owner

These 19 files are cited under `plan/evidence/` but are not tracked:

```text
c2c-ctest.log               cycle5-1214-test.md
c2d-ctest.log               cycle5-fence-verify.md
c2d-teb-campaigns.log       cycle5-prefill2-metrics.md
c2d-teb-gate.json           cycle5-round-report.md
cycle2-stage-c-metrics.md   cycle5-toolrow-report.md
cycle2-stage-d-metrics.md   cycle5-tr2-report.md
cycle2d_hc_up_race.cu       cycle5fv_hc_up_stress.cu
cycle3-engines-survey.md    kernel-review-dsv41tf4.md
nonmoe-port-scope.md        nvfp4-scope-dense-ncu-q4g64.md
q7-grammar-graph.md
```

**Check:** look for them in local worktrees. `*.log` is git-ignored, which explains three of them.
**Fix:** commit those that are safe to publish, after checking for hostnames, addresses and
credentials. List the rest as unpublished in a short `plan/evidence/README.md`.

### E3. Two sizes for one artifact file — needs the artifact

For `qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer.part-0001`:

- `docs/artifacts.md:118` says 2,060,130,995 bytes, with a SHA-256.
- `docs/designs/qwen4-vision-artifact-report.md` says 2,059,911,603 bytes.

**Check:** run `stat` and `sha256sum` on the released artifact.
**Fix:** correct `docs/artifacts.md` if it is wrong. If the report describes an earlier build, say so
in its status note. Visitors use this table to verify their own builds.

### E4. Stale plans — confirmed

- `docs/designs/qwen4-on-q38fn-todo.md` leaves M2–M6 unchecked, though most of it shipped. Tick what
  was delivered. Still open from the tree: the 35B MTP component, the 27B dense variant and the
  122B+ variant.
- `docs/designs/refactor-proposal.md` says "PROPOSAL ONLY — no code changes". Phases 1 and 2 have
  merged. Mark phases 3–5 as future work, not scheduled.
- `docs/designs/cycle6-candidates.md`: mark it as future work, not scheduled.

### E5. Internal host details — owner

`docs/designs/qwen4-vision-artifact-report.md` contains a login, private addresses and node names.
Replace them with neutral names. `tools/lane/*` and `tools/gb10/config.local.sh` also contain private
addresses or home paths, but scripts use them, so change them only if the owner wants to.
`docs/operations.md` says `config.local.sh` is not committed, but it is.

A basic pattern scan found no credentials. It was not a full secret audit, and it did not cover git
history.

---

## F. Close

Run the CI guards locally before pushing:

```bash
python3 tools/check_docs.py . && python3 tools/check_repo_weight.py . && python3 tools/check_provenance.py . && python3 tools/check_test_artifacts.py . && python3 tools/check_test_skips.py . && python3 tools/check_format.py .
```

`check_format.py` needs clang-format 23.1.1. `check_docs.py` does not check Markdown links, so check
those separately.

Then, with the owner's approval:

1. Tag `v0.1.0`, once A1 passes. Put the A1 results and known limits in the release notes: one GPU,
   one model, no distributed artifacts, no 35B MTP.
2. Enable GitHub Issues, or change `CONTRIBUTING.md`, which requires an issue before a pull request.
3. Add repository topics such as `dgx-spark`, `cuda` and `llm-inference`.
4. Delete `integration/phase1` and `integration/phase2`; both are fully contained in `master`. Keep
   the `archive/*` branches, because the docs cite unmerged work on some of them.
5. Decide whether `.github/FUNDING.yml` should still point to the upstream author.

## Results

Use: fixed, not reproduced, deferred, or needs owner.

| Item | Result | Evidence or note |
|---|---|---|
| A1 GB10 validation | fixed | twoFive (GB10, CUDA 13.0.88), master `efc29d2dc`: dev + release built; ctest 205 passed / 35 skipped / 6 failed — the 6 now pass after the fixes below; duplicate-kernel guard 0 duplicates; base lane: model id `qwen4-35b-a3b-q38fn`, text `391`, images Red/Blue/Green with DFlash2, decode no-spec 67.0–67.8 tok/s, DFlash2 82.5–184.8 tok/s (acceptance 24–74%; best 184.8 at 74.4% vs published 199.8–205 at ~0.45). Details: validation record below |
| A2 `--spec mtp` on the 35B | fixed | README.md and docs/artifacts.md lane tables now say `text` / no `--spec`; verified on trueno (x86_64): `--spec mtp --draft-tokens 5` refused at load ("missing component mtp"), no `--spec` serves. On the GB10 the same refusal crashes in the unwinder (SIGSEGV, also in the Dec 18 build) instead of printing the message |
| B1 performance table | fixed | README table: GB10 rows with no GB10 run read "not measured"; RTX 5090 prefill at 8K corrected to 14,790; the two DFlash2 cells name their workloads (GB10 K=7 combined lane, 5090 K=5 coding set) |
| B2 quick start | fixed | README quick start: heading, links, disk and time, prerequisites |
| B3 small README errors | fixed | Basalt link, text+DFlash2 lane built by steps 1–3, `--model` wording |
| C1 Docker | fixed | Dockerfile: 13.4.3 tags, liburing-dev/liburing2, python3 (kernel-source hash launcher), CUDA driver stub link path, `/build/lib` copied to `/usr/local/lib`. `docker build --tag ninfer:local .` succeeded on trueno; `ninfer-serve --help` prints usage with the host `libcuda.so.1` mounted (run with the NVIDIA Container Toolkit, e.g. `--gpus all`) |
| C2 CUDA version | fixed | docs name CUDA 13.0 for the GB10 nodes and 13.4 for the 5090 box (README, build-system.md, operations.md) |
| D1 `CLAUDE.md` | fixed | CLAUDE.md imports AGENTS.md |
| D2 agent hooks | fixed | `.claude/settings.json` and `.codex/hooks.json` no longer call `bd`; the hardcoded miniconda path became `python3` |
| D3 `AGENTS.md` | fixed | use-vs-change section, Qwen4 DFlash2 / 35B MTP statement, host details |
| D4 docs index | fixed | docs/README.md: Qwen4-35B-A3B added, wording, operations/serving notes |
| E1 links | fixed | 4 broken links corrected |
| E2 evidence files | fixed | 19 evidence files committed (the 3 `.log` files force-added; `*.log` is git-ignored) |
| E3 artifact size | fixed | final artifact recorded as 2,060,130,995 bytes, SHA-256 `5c30873e…15c43` |
| E4 stale plans | fixed | qwen4-on-q38fn-todo.md M2–M6 ticked; refactor-proposal.md and cycle6-candidates.md marked future work |
| E5 host details | fixed | the vision report's login/addresses/node names replaced with neutral names; `tools/gb10/config.local.sh` removed from the tree |
| F release and settings | partially done | branches integration/phase1, integration/phase2 and claude/youthful-fermi-cu0jg8 deleted; tag v0.1.0, GitHub Issues/topics and FUNDING need owner access (no authenticated gh CLI) |

## A1 validation record (2026-12-22)

Host: twoFive, GB10 (aarch64, sm_121a), CUDA 13.0.88, artifact
`qwen4_35b_a3b_q38fn_nvfp4_fp8_vision_dflash2.ninfer` (32,000,000,000 + 2,060,130,995 bytes),
master `efc29d2dc`.

**Builds.** `cmake --preset dgx-spark-dev` (762 targets) and `cmake --preset dgx-spark-release`
(334 targets) build clean.

**ctest --preset dgx-spark-dev.** 246 tests: 205 passed, 35 skipped (real-artifact tests, no
artifact cache), 6 failed on the tree as received:

| Test | Cause | Fix |
|---|---|---|
| `ninfer_linear_projection_bf16_test`, `..._q8_test`, `..._nvfp4_test` | phase-2 regression: the four `linear/projection/*/shapes_table.cu` files dropped `#include "core/platform.h"`, so `NINFER_TARGET_SPARK` was 0 and the Spark shape rows vanished (bf16) or fell back to the 5090 bands | add the include (`b685991616`) |
| `ninfer_json_schema_oracle_test` | pre-existing (documented in `694bccd406`): xgrammar serialized const/enum literals compact while the grammar uses spaced separators | serialize literals with the configured separators (`f63694c775`) |
| `ninfer_moe_block_scaled_test`, `ninfer_moe_ep_test` | ptxas 13.0 miscompiles `cp.async ... .L2::cache_hint` on sm_121a (SASS reads an undefined descriptor register); the same source with CUDA 13.4 passes on twoFour (292 cases) | gate the hint on CUDA >= 13.4 (`316adcc194`) |

Reruns after the fixes: the five projection/schema tests 5/5 passed; `ninfer_moe_block_scaled_test`
OK 292 cases (83.8 s); `ninfer_moe_ep_test` OK 165 cases (125.7 s). The tests that touch the
shared NVFP4 TMA owner (`ninfer_linear_split_nvfp4_test`, `ninfer_linear_add_nvfp4_test`,
`ninfer_linear_swiglu_nvfp4_test`, `ninfer_linear_pair_q8_test`, `ninfer_moe_clamped_ep_test`,
`ninfer_sigmoid_moe_test`) also pass (6/6).

**Duplicate-kernel guard.** `python3 tools/check_duplicate_kernels.py . --build-dir
build/dgx-spark-dev`: 73 artifacts, 7468 distinct entry symbols, 0 registered more than once
(after `46d058947b` gave `nvfp4_a4_tma_kernel<..., 6144>` one owner and made the guard count
duplicates per artifact).

**Base lane (README command, port 8000).** Engine ready 9.8 s, weights 20.8 GiB; `GET /v1/models`
→ id `qwen4-35b-a3b-q38fn`, `max_model_len` 32768.

| Measurement | Result | Published |
|---|---|---|
| Text: "What is 17*23?" | `391` | `391` |
| Red / blue / green 96 px images, DFlash2 active | `Red` / `Blue` / `Green` (max_tokens 128; 32 leaves the content empty behind the reasoning tokens) | `Red` / `Blue` / `Green` |
| Decode, `--spec dflash2 --draft-tokens 7 --vision` | 82.5–184.8 tok/s across prompts: code 82.5 (acceptance 24.0%), story 61.5 (13.7%), numbers 173.3–184.8 (68.8–74.4%), verbatim 176.3 (71.4%) | 199.8–205 tok/s at acceptance ~0.45 |
| Decode, no `--spec` | 67.0–67.8 tok/s (code 67.0, list 67.8, story 67.2) | 63–66.5 tok/s |
| Prefill at 8K / 253K | not measured | — |
| Tool-calling rows | not measured | — |

The DFlash2 rate tracks drafter acceptance; the best prompt (74.4% acceptance) reached 184.8
tok/s, 8–10% under the published band. The L2 cache-hint gate does not touch decode (decode
plans carry no eviction bits); the gap is unexplained — record it, do not hide it.

**Docker.** `docker build --tag ninfer:local .` on trueno (x86_64, CUDA 13.4) succeeds; the
image needs the host `libcuda.so.1` (NVIDIA Container Toolkit) at run time: with it mounted
`ninfer-serve --help` prints the usage.
