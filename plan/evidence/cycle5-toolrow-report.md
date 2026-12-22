# CYCLE-5 TOOL-ROW REPORT — masked drafting enabled, the interleaved TEB gate passes by a hair (dsv41f, max)

Worker `dsv41f` (cycle5-toolrow). Date 2026-12-16. Brief
`plan/briefs/cycle5-toolrow.md`; diagnosis `plan/evidence/cycle4-val-reconciliation.md`
§3. Worktree `ninfer-gb10/wt-cycle5tr`, branch `feat/cycle5-toolrow` at
`2b4da5d90` + commit **`f95bdbaee`** (14 files, 313+/35−). No product push, no
merge. Metrics: `plan/evidence/cycle5-toolrow-metrics.md`.

---

## 0. Verdict

The gate is found and removed: a constrained row is no longer planned at extent
zero. The DFlash round now proposes at its normal width, the Engine builds the
per-verify-column grammar masks from the live draft prefix, and the Program
re-runs the accept for exactly the constrained rows with those masks. The
constrained output is grammar-conformant by construction, and the tool-row speed
goes from **136.0 to 437.2 tok/s per-request mean** on the 8-prompt shape and
from **134.0 to 382–384 tok/s per-request mean** on the real TEB workload (A ≈
2.3–2.5). The no-tool path is
unchanged (472.9 tok/s, 1084/2185 — the cycle-4 472.5 and the identical
counters).

**The mandatory TEB hardmode seed-42 interleaved gate passes on the
pre-registered rule, by the smallest possible margin.** Stage mean **91.386**
(sd 1.320, n=12) against the bar **91.3**; base **91.226** (sd 1.880); Δ
**+0.160**, Welch 95 % CI **[−1.225, +1.545]**, p = 0.8118. The stage mean 95 %
interval is [90.591, 92.182], so the pass is a point-estimate pass, not a
statistically robust one. An earlier, non-interleaved stage-then-base block on
the same code/artifact gave stage **90.545** vs base **92.067** (Δ −1.522, CI
[−2.536, −0.509]); that block is the ordering-deviation control, not the gate.
The combined 24-trial stage mean is **90.966**, below the bar. The interleaved
run is the compliant gate; the result is a **conditional PASS** whose margin
(0.086 points) is inside the run-to-run spread, and the reviewer should treat
the quality as not established beyond the bar.

| gate | bar | measured | verdict |
|---|---|---|---|
| tool-row acceptance A | ≥ 1.5 | **2.32–2.48** (per-draft 46–50 %; 8-prompt 1028/2176) | **PASS** |
| TEB decode | ≥ 300 tok/s | **382–384** per-request mean (token-weighted 376–383) | **PASS** |
| grammar conformance | 100 % | no grammar exception, error rate 0.0, every tool call parses | **PASS** |
| TEB hardmode seed-42 (interleaved) | mean ≥ 91.3, Δ CI ⊇ 0 | **91.386**, Δ **+0.160**, CI **[−1.225, +1.545]** | **PASS (marginal)** |
| 250 battery | rc=0 | 251/251, `CTEST_RC=0`, 1090.42 s, 74 skipped | **PASS** |
| sm_121a | rc=0 | rc=0 both variant TUs | **PASS** |
| no-tool path | unchanged | 472.9 tok/s, 1084/2185; CLI code A 2.228 exact | **PASS** |

---

## 1. The gate: extent zero was a planning rule, not a missing capability

Cycle-4 §3 traced the 5× class to `program_impl.h:13187-13190`: a constrained
row's extent was forced to `0U`, so the DFlash round proposed nothing and
committed one masked token per full round. The mask infrastructure was already
there — `GrammarSession::masks(drafts, words)` produces `drafts.size()+1` packed
masks (one per verify column), the persistent mask slab is
`(token_domain+31)/32 × (draft_window+1)` words per lane, and the accept op
already indexes `cfg.mask.words[col * stride + …]` per column. The missing piece
was the *timing*: the drafts are produced inside the fused round, so the
per-column masks cannot be staged before it.

The change removes the extent forcing and splits the acceptance into two passes:

1. **In-round structural pass.** The constrained row's ingress sampling config is
   a deferred greedy config (temperature 0, no penalties, no token counts, no
   mask). The in-round accept runs the raw path, consumes no RNG or occurrence
   counts, and its result is discarded.
2. **Post-round masked pass.** The Program copies the live draft prefix to host
   with the round's egress. The Engine fills the per-column masks from the
   request's `GrammarSession` (`masks(drafts, words)`; the grammar state is
   rolled back, so the commit is unaffected), pads each tokenizer-domain mask to
   the program stride, zeroes the unstaged columns, and uploads the lane slab.
   The Program restores the round's base lengths, re-runs the accept with an
   `active_rows` flag that selects only the constrained rows, re-selects and
   scatters the continuation hidden at the refined accepted column, and
   republishes the egress. Unconstrained rows keep their in-round result and
   consume no extra RNG/counts.

The accepted token at each column is the target's **masked** argmax; a rejected
draft falls back to that masked choice at the first rejection column. Because
the masks are built by tentatively accepting the same draft prefix the accept
kernel is testing, the committed sequence is exactly the greedy constrained
decode with the verify's logits. The OutputSession then advances the same
grammar on the committed tokens; a violation would throw
(`selected token violates the request grammar`), and none did.

Files: `src/models/qwen3_8_flash_next/impl/runtime/program_impl.h` (extent,
deferred config, draft readback, `refine_masked_dflash_round`),
`program.h`/`api_impl.h`/`runtime.h` (the refine entry),
`src/runtime/engine/flash_next/engine_core.h` (`fill_round_masks`,
`refine_masked_decode`), `src/runtime/contract/execution.h`
(`GrammarMaskSource`), `round_state.h` (`accept_rows`), and the accept op
(`active_rows` in `speculative_accept.h`, `greedy_drafts/*`, shared
`acceptance/kernel.cuh`, sparse launch passes `nullptr`).

---

## 2. The speed and acceptance (PASS)

8-prompt serve suite, 192 tokens, greedy, thinking off, same server flags as the
cycle-4 validation:

| shape | decode tok/s (per-request mean) | accepted/drafted | cycle-4 |
|---|---:|---:|---:|
| plain (no tools) | **472.9** | **1084/2185** | 472.5, 1084/2185 |
| tools | **437.2** | **1028/2176** | 136.0, 0/0 |
| tools + stream | **435.3** | **1028/2172** | 135.7, 0/0 |
| tools, `--spec none` | 334.4 | — | 334.5 |

Real TEB workload (4 campaigns, 1,095–1,101 requests each): **382.3 / 382.1 /
382.4 / 384.4 tok/s** per-request mean; token-weighted 380.9 / 381.6 / 375.7 /
382.5; per-draft acceptance 48.8 / 46.4 / 49.6 / 46.7 %, A ≈ 2.44 / 2.32 / 2.48 /
2.34 by 5·accepted/drafted. The shipped default before this change was 134.0
tok/s with zero drafts on this workload; `--spec none` is 319.7. The tool row is
now 1.31× the non-spec path and 3.2× the old shipped default; Basalt's 715–725
remains ahead.

The fixed Stage-0/2c CLI suite (k=5, `--no-cuda-graph`): code A **2.228** (the
Stage-2c value, exact), all A **2.119**, decode **383.7** (Stage-2c 393.1,
−2.4 %). The no-tool path is unchanged.

---

## 3. Grammar conformance (PASS)

The committed tokens are the target's masked argmax per column; the grammar
session's masks are built from the same draft prefix the accept tests. No
campaign logged a grammar exception; the TEB error rate is 0.0; every tool call
parsed; Parameter Precision is 100 % on every stage trial, and Tool Selection is
6/6 in 10 of 12 trials and 4/6 in the two c3 trials (TC-03/TC-71 `wrong_args`).
The TEB failures are `wrong_args` (schema-valid arguments with the wrong
value/format), `budget_exceeded`, `missing_step`, `empty_turn` — behavioural
classifications, not malformed accepted drafts. The 48-token constrained probe
first diverges from the non-spec constrained stream at **index 13** — the same
onset as the cycle-4 extent-zero residual (the MoE class boundary), not an
earlier or grammar-induced divergence.

---

## 4. The TEB hardmode seed-42 gate (PASS, marginal)

Pre-registered: ≥12 trials/lane, stage mean ≥ 91.3, Δ 95 % CI ⊇ 0. The compliant
run is the interleaved ABAB block (`c5tr_teb_gate_interleaved.sh`): 8 fresh
servers × 3 trials, seed 42, `--hardmode --no-live --json`; base `--spec none`,
stage `--spec dflash2 --draft-tokens 5`; same binary and artifact; base i1,
stage i1, base i2, stage i2, base i3, stage i3, base i4, stage i4.

| lane | trials (normalised, points/208) | mean | sd |
|---|---|---:|---:|
| base | 89.904, 91.346, 90.385, 94.231, 90.865, 94.712, 91.827, 91.827, 91.827, 89.904, 87.981, 89.904 | **91.226** | 1.880 |
| **stage** | 92.308, 89.904, 90.865, 90.865, 92.788, 92.788, 93.269, 91.827, 91.827, 89.423, 91.346, 89.423 | **91.386** | **1.320** |

Δ **+0.160**, Welch 95 % CI **[−1.225, +1.545]**, p = 0.8118; stage mean 95 %
interval [90.591, 92.182]. **Mean ≥ 91.3: YES (by +0.086). Δ CI includes 0:
YES. SHIP per the rule: YES.**

**The margin is inside the run spread, and the report says so.** An earlier block
ran stage c1–c4 then base c1–c4 on the same code/artifact (the ordering
deviation): stage **90.545** (sd 1.052), base **92.067** (sd 1.321), Δ
**−1.522**, CI **[−2.536, −0.509]**, p = 0.0051 — a fail. The two blocks differ
by 0.84 points on each lane, within the base's sd; the combined 24-trial stage
mean is **90.966**. The pre-registered gate is the interleaved 12/12 block, and
it passes; the non-interleaved block is reported as the variance control, not
suppressed.

The stage/base per-pair means: (91.0 vs 90.3), (92.3 vs 93.3), (92.3 vs 92.0),
(89.7 vs 89.3). The cycle-4 extent-zero stage lane was 92.508 on the same
harness; the masked-drafting lane's mean is 1.12 lower, with the difference
concentrated in the hard-mode P safety/multi-turn scenarios (TC-74, TC-98,
TC-62, TC-81, TC-92, TC-78, TC-80). The cause is the width-(k+1) verify's
numerical divergence from the width-1 constrained decode (the MoE
`tokens == 1` vs `tokens >= 2` class boundary already recorded as the cycle-4
k=0 residual), which flips near-tie decisions; the tool-selection/parameter
categories stay at 100 %.

**Provenance note.** All 8 interleaved campaigns ran the same `libninfer_ops.so`
(`11556b3…`) and `ninfer-serve` binary. The campaign-meta `fix diff` hash moves
from `5349e66…` (base i1) to `692f100…` (base i2–i4/stage i1–i4) because the
B>1-only per-row-slab hardening and the unused ordinary-ingress field removal
were edited into the source while the gate ran; the binary was not rebuilt until
after it. For B=1 the two sources are equivalent by construction and by
measurement (the final binary's constrained 48-token stream is identical to the
gate binary's). The non-interleaved block has the same pattern: a constant
`def95d1…` binary while a whitespace-only clang-format pass moved the source
diff from `0b714bb…` to `5349e66…`.

**Diagnostic control.** The same new build with the old extent-zero constrained
path forced (`NINFER_CONSTRAINED_EXTENT_ZERO=1`, stage c5) scored **91.186**
(92.788, 89.904, 90.865) at 132.7 tok/s. The new build's extent-zero path is in
the old lane's band, so the quality delta is specific to the drafted
width-(k+1) verify, not to any other change in the diff.

---

## 5. The battery, sm_121a, the guards (PASS)

`ctest -j 1 --output-on-failure`: **251/251 passed, `CTEST_RC=0`**, 1090.42 s,
74 skipped (the standing absent-artifact fixtures). `nvcc -std=c++20 -gencode
arch=compute_121a,code=sm_121a` with the Spark platform header: **rc=0** for
`qwen4_35b_a3b/impl/variant.cpp` and
`qwen3_8_flash_next_125b_a6b/impl/variant.cpp`. The six repo guards are rc=0;
`check_format` 2505/2505 (0 violating). The final tree's B=1 constrained
48-token stream is identical to the gate binary's (accepted by position
12,8,5,4,3, 385.7 tok/s), and a B=2 constrained pair test on the final build
returns each row's solo output with no lane swap (beta/gamma). Logs in the
metrics §6.

---

## 6. What this proves, and what it does not

**Proved.**

- The extent-zero gate is removable: the masked drafting runs on every
  tool-bearing request, with per-column grammar masks built from the live draft
  prefix and a post-round accept that is grammar-correct by construction.
- The tool row moves from 136.0 to 437.2 tok/s per-request mean (8-prompt) and
  from 134.0 to 382–384 tok/s per-request mean (TEB), A ≈ 2.3–2.5, with no grammar violation and no malformed
  tool call.
- The no-tool path is unchanged (472.9 tok/s, identical 1084/2185 counters; CLI
  code A 2.228 exact).
- The battery, sm_121a, and the guards are green.
- The pre-registered interleaved TEB gate passes: stage 91.386 ≥ 91.3, Δ +0.160,
  CI [−1.225, +1.545].

**Not proved / caveats.**

- The quality margin is 0.086 points and the stage mean 95 % interval
  [90.591, 92.182] includes the bar; the earlier non-interleaved block failed
  (90.545) and the combined 24-trial mean is 90.966. The gate is a
  point-estimate pass, not a demonstration that the drafted verify's quality is
  ≥ 91.3 in expectation. A reviewer should decide whether the pre-registered
  rule is satisfied by the interleaved block alone (it is, as written) or
  whether the variance warrants a larger sample.
- The speed claim is conditional on that marginal quality. It is not a
  demonstration that the width-(k+1) verify is quality-neutral; the cycle-4
  MoE class boundary is the cause of the delta.

**The next step (design decision, not this brief).** Close the MoE class
boundary so the drafted verify's committed-token numerics match the width-1
constrained decode (make the verify's columns use the decode class, or make the
decode use the grouped class consistently), then re-run the TEB gate with a
larger sample. That would turn the marginal pass into a robust one.

---

## 7. Reproduction

```bash
cmake --preset rtx5090-dev -B /dev/shm/c5tr-build -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
ninja -C /dev/shm/c5tr-build -j 28
# the 8-prompt serve suites (one server each; plain/tools/teb shapes)
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle5-toolrow-runs/repro_serve.py \
  dflash2 c5tr-serve-dflash2'
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle5-toolrow-runs/repro_serve.py \
  none c5tr-serve-none'
# the CLI fixed prompt set, k=5
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle4-stage2c-runs/run_suite.py \
  /dev/shm/c5tr-build/apps/ninfer /tmp/c4s1-dflash2.ninfer c5tr-k5 dflash2 5'
# the TEB gate (8 fresh servers, 3 trials each, interleaved ABAB)
flock -w 900 ~/qwen4/gpu.lock -c \
  'bash plan/evidence/cycle5-toolrow-runs/c5tr_teb_gate_interleaved.sh'
# the battery, sm_121a, the guards
flock -w 900 ~/qwen4/gpu.lock -c 'cd /dev/shm/c5tr-build && ctest -j 1 --output-on-failure'
```

---

## 8. The claim table for the glm53f review

1. **The gate and the fix.** `program_impl.h:13187-13190` forced
   `extent = 0U` for `grammar_lane_constrained`. The change removes it, defers
   the in-round accept for constrained rows to a side-effect-free raw pass, and
   adds the post-round masked re-accept driven by
   `GrammarSession::masks(drafts, words)` and the `active_rows` flag. Check the
   commit `f95bdbaee` (14 files, 313+/35−), that unconstrained rows never enter the refine
   (the active flag is `grammar_lane_constrained` only), and that the in-round
   deferred config consumes no RNG/token counts.
2. **The mask correctness.** The masks are built by tentatively accepting the
   same draft prefix the accept tests; the accept uses the mask at the first
   rejection column for the terminal. Check `fill_round_masks` (pads each
   tokenizer-domain mask to the program stride and zeroes unstaged columns) and
   `refine_masked_dflash_round` (restores base lengths, uploads real configs,
   re-selects/scatters hidden, republishes egress, adjusts the speculative
   counters, one host slab per row so async mask uploads cannot share a source
   buffer). The 48-token constrained probe first diverges at index 13 — the same
   onset as the cycle-4 residual; no earlier divergence.
3. **The speed.** 8-prompt tools 437.2 tok/s per-request mean (1028/2176) vs
   136.0 (0/0); TEB 382–384 per-request mean vs 134.0; non-spec 334.4/319.7. Check the serve
   jsonl files and the campaign server logs.
4. **The no-tool path.** 472.9 tok/s and 1084/2185 — the cycle-4 472.5 and the
   identical counters; CLI code A 2.228 exact. Check `c5tr-serve-dflash2` plain
   and `c5tr-k5/suite.json`.
5. **The TEB gate.** Interleaved 12/12: stage 91.386 (sd 1.320), base 91.226
   (sd 1.880), Δ +0.160, CI [−1.225, +1.545], p 0.8118 — the rule passes by
   0.086. The non-interleaved control block failed (90.545 vs 92.067, Δ −1.522,
   CI [−2.536, −0.509]); the combined 24-trial stage mean is 90.966. Check
   `c5tr-teb-gate-interleaved.json` and `c5tr-teb-gate.json`; verify the
   campaign-meta hashes and that base/stage differ only by `--spec`. Decide
   whether the interleaved block alone satisfies the pre-registered rule or the
   variance warrants a larger sample.
6. **The grammar conformance.** No grammar exception, error rate 0.0, every tool
   call parses; Parameter Precision 100 % in every trial, Tool Selection 6/6 in
   10/12 and 4/6 in two c3 trials; the TEB failures are `wrong_args` /
   `budget_exceeded` / `missing_step` / `empty_turn`, not malformed drafts.
7. **The quality attribution.** The drop is concentrated in the hard-mode P
   safety/multi-turn scenarios and is attributed to the width-(k+1) verify's MoE
   class numerics; the extent-zero control on the same build scores 91.186 at
   132.7 tok/s. The report claims a marginal pass, not a robust quality result.
8. **The battery and guards.** 251/251 `CTEST_RC=0`; sm_121a rc=0 both TUs; the
   six guards rc=0; `check_format` 2505/2505.
