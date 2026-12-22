# CYCLE-5 TR2 REPORT — MoE class closure + the n=24 gate (dsv41f, max)

Worker `dsv41f` (cycle5-tr2). Date 2026-12-16/17. Brief
`plan/briefs/cycle5-tr2.md`; review `plan/briefs/review-cycle5-toolrow.md`.
Worktree `ninfer-gb10/wt-cycle5tr`, branch `feat/cycle5-toolrow` at
`2b4da5d90` + `f95bdbaee` + commit **`7eaef2dbd`** (8 files, 33+/26−). No push,
no merge. Metrics: `plan/evidence/cycle5-tr2-metrics.md`.

---

## 0. Verdict

The reviewer's condition 1 is applied (control CI [−2.536, −0.509]; decode
numbers labelled per-request mean). The **MoE class boundary is closed** at the
op level: the 35B-A3B's `ops::moe` h2048 route now serves the width-1 decode and
the multi-token verify with the same W4A16 vector expert path, the same
token-tile router and one select path — the router scores/ids/coefficients and
the layer-0 MoE output are bitwise identical between the width-1 decode and the
width-6 verify. The BF16 small-T linear/hyperconnection family was also extended
to T=1 so the decode and verify share the exact MMA path. The constrained
48-token stream is bitwise identical. The unconstrained 8-prompt stream still
diverges at 13–125 tokens from the remaining **non-MoE** token-count classes
(attention/QSA, PLE transform, final combine); that residual is outside the MoE
scope and is reported, not hidden.

**The larger TEB hardmode seed-42 gate passes clearly.** n = 24 trials/lane,
both orderings pooled (ABAB ×4 and BABA ×4), same binary/artifact:

| lane | n | mean | sd | 95 % interval |
|---|---:|---:|---:|---|
| base | 24 | **92.107** | 1.479 | — |
| **stage** | 24 | **92.087** | 1.367 | **[91.510, 92.664]** |

Δ **−0.020**, Welch 95 % CI **[−0.848, +0.808]**, p = 0.9614. **Mean ≥ 91.3:
YES (0.79 above; the stage mean's 95 % interval is entirely above the bar).
Δ CI includes 0: YES. SHIP per the rule: YES.** The stage and base means are
statistically indistinguishable, which is the expected result of the boundary
closure: the drafted verify's committed-token numerics now follow the width-1
decode's.

The speed is re-confirmed and slightly better: tool-row 8-prompt **476.7 tok/s**
(1072/2247), TEB stage **406.2 tok/s** per-request mean (45.9 % per-draft,
A ≈ 2.3); the no-tool path is a documented delta (the T=1 small-T exact path),
483.8 tok/s, 1075/2233 (A ≈ 2.41 — the 2.398 holds). Battery 251/251,
sm_121a rc=0, all six guards green.

| gate | bar | measured | verdict |
|---|---|---|---|
| tool-row acceptance A | ≥ 1.5 | **2.3–2.4** (TEB 45.9 % per-draft; 8-prompt 1072/2247) | **PASS** |
| TEB decode | ≥ 300 tok/s | **404.8** per-request mean (token-weighted 401.9) | **PASS** |
| grammar conformance | 100 % | no grammar exception, error 0.0; constrained stream bitwise | **PASS** |
| MoE boundary | bitwise op-level | router 0/1028 differing; layer-0 MoE output bitwise | **PASS** |
| strict token test | bitwise on both sets | constrained 48/48 bitwise; unconstrained residual 13–125 tokens | **PARTIAL** |
| TEB hardmode seed-42 (n=24) | mean ≥ 91.3, Δ CI ⊇ 0 | **92.087**, Δ **−0.020**, CI **[−0.848, +0.808]** | **PASS** |
| battery | rc=0 | 251/251, `CTEST_RC=0`, 1082.55 s | **PASS** |
| sm_121a | rc=0 | rc=0 both variant TUs | **PASS** |
| no-tool path | A 2.398 holds | 483.8 tok/s, 1075/2233 (A ≈ 2.41) | **PASS (documented delta)** |

---

## 1. Condition 1 (the review's doc fix)

The cycle-5 tool-row report/metrics now quote the non-interleaved control CI as
**[−2.536, −0.509]** (the JSON's Welch block: `t_crit 2.0799 × se 0.4873 =
1.014` around the −1.522 centre), and the 8-prompt/TEB decode numbers are
labelled **per-request mean** where that is the convention. No verdict changes.

---

## 2. The MoE class closure

The 35B-A3B's MoE is the general `ops::moe` route on the h2048_i512_e256_k8
geometry (not the 125B's `flash_next_moe`). Its token-count class boundary was
in `src/ops/moe/nvfp4_h2048_policy.h`, `src/ops/moe/kernels/cuda/routing/route.cu`
and the standalone h2048 route dispatch:

| route | before | after |
|---|---|---|
| routed expert | `.vector = tokens == 1` (W4A16 GEMV at T=1; packed A4 at T>=2) | `.vector = tokens <= 16` (the same W4A16 vector path at decode and verify widths) |
| shared expert | `Vector` for `tokens < 8`, `Mma` above | `Vector` for `tokens <= 16` |
| router | `Vector` at T=1, `TokenTile` at T>=2 | `TokenTile` at `tokens < 47` |
| select | `tokens == 1` took the fixed-indices sort, T>=2 the insertion path | one insertion path at every width |

The vector gate/down kernels process assignments/tokens independently
(`blockIdx.y` = assignment or token), so the T=1 and T=6 per-token arithmetic is
the same. On the same prompt (`def fib(n):`, layer-0 MoE call, decode T=1 token 0
vs verify T=6 column 0):

| object | result |
|---|---|
| router scores (1028 floats, token 0) | **0/1028 differing**, maxabs 0.0 |
| router ids / coefficients (token 0) | **bitwise identical** |
| shared-gate beta | **bitwise identical** |
| layer-0 GDN input / output | cos 1.0, relRMS 0, maxabs 0 |
| layer-0 MoE input / output | cos 1.0, relRMS 0, maxabs 0 |
| layer-0 tap 0 (embedding) | cos 1.0, relRMS 0, maxabs 0 |

The evidence dumps are preserved at `/tmp/c5tr2-route-{none,spec}/route.80.bin`
and `/tmp/c5tr2-probe-{none,spec}/layers.2.bin`; the temporary probe/route-dump
instrumentation was removed from the tree before the gate.

### 2.1 The BF16 small-T linear/hyperconnection match

The strict token test also exposed a second token-count class outside the MoE:
the BF16 small-T family served T=2..16 with the exact MMA path but T=1 with the
GEMV decode route (`bf16_dispatch.cpp`), and the hyperconnection down used a T=1
decode kernel. The tr2 change extends the small-T exact path to T=1
(`kBf16SmallTMinTokens = 1`, the schedule static_asserts opened to `>= 1`) and
removes the hyperconnection T=1 decode branch, so the decode and verify use the
same exact MMA path for the flash-next linears and the hyperconnection down. The
dense-route and PLE 2048×2048 special cases keep their routes.

### 2.2 The strict token test

| set | before tr2 | after tr2 |
|---|---|---|
| constrained 48-token JSON schema | first diff 13, 35/48 differing | **bitwise identical, 0/48 differing** |
| unconstrained `code_python` | first diff 31, 145/192 differing | first diff **13**, 177/192 differing |
| unconstrained `code_typescript` | 55 | 47 |
| unconstrained `code_sql` | 37 | 37 |
| unconstrained `code_rust` | 46 | 70 |
| unconstrained `chat_printing` | 34 | 45 |
| unconstrained `chat_bridges` | 84 | 62 |
| unconstrained `jsonl_products` | 125 | **125, 1/192 differing** |
| unconstrained `jsonl_events` | 179 | 65 |

The MoE kernels are bitwise at the op level (above) and the constrained stream
is bitwise end to end. The unconstrained streams still diverge at 13–125 tokens
because of the remaining non-MoE token-count classes (the attention/QSA, the PLE
transform and the final combine); `jsonl_products` differs in one token. The
strict end-to-end unconstrained contract is therefore **not fully met**; the MoE
boundary itself is closed and proven at the op level. No grammar or acceptance
bug is present: the constrained stream is bitwise and no grammar throws occur.

---

## 3. The speed and acceptance (re-confirmed)

8-prompt serve suite, 192 tokens, greedy, thinking off, the cycle-4 validation
server flags:

| shape | decode tok/s (per-request mean) | accepted/drafted | cycle-5 toolrow |
|---|---:|---:|---:|
| plain (no tools) | **483.8** | 1075/2233 | 472.9, 1084/2185 |
| tools | **476.7** | 1072/2247 | 437.2, 1028/2176 |
| tools + stream | **464.6** | 1064/2287 | 435.3, 1028/2172 |

CLI fixed Stage-0/2c suite, k=5, `--no-cuda-graph`: code A **1.993**, all A
**1.954**, decode **396.4 tok/s** (pre-tr2 1.780/1.864/377.4). Non-spec CLI decode
**307.4** (the small-T T=1 change costs the non-spec decode ~5 %; the drafted
verify is unchanged).

TEB stage (the 8 gate campaigns, 24 trials, 8,847 requests): **403.1–407.2
tok/s** per-request mean per campaign, overall **404.8** (token-weighted 401.9);
per-draft acceptance 46.0–49.3 %, overall **47.2 %**, A ≈ **2.36**. The pilot
campaign (t1) measured 406.2 tok/s and 45.9 %. TEB base pilot: 91.346; stage
pilot: 92.788.

The no-tool path is a **documented delta**: the T=1 decode now uses the exact
small-T MMA instead of the GEMV, so the no-tool tokens are not bitwise the
cycle-5 ones. The A holds (~2.41 vs the 2.398) and the no-tool serve rate
improves (483.8 vs 472.9).

---

## 4. The larger TEB gate (n = 24 trials/lane, both orderings)

Pre-registered rule: **stage mean ≥ 91.3, Δ 95 % CI (stage − base) ⊇ 0**, with
n ≥ 24 trials/lane. 16 fresh servers × 3 trials, seed 42, `--hardmode
--no-live --json`; base `--spec none`, stage `--spec dflash2 --draft-tokens 5`;
same binary (`libninfer_ops.so 7734035a…`) and artifact. Both orderings pooled:
block A is ABAB ×4 (base then stage), block B is BABA ×4 (stage then base).

| lane | trials (normalised, points/208) | mean | sd |
|---|---|---:|---:|
| base | 92.788, 92.788, 93.75, 90.865, 90.865, 89.423, 93.269, 88.462, 91.827, 92.788, 92.788, 91.827, 95.192, 91.346, 92.788, 92.308, 91.346, 93.75, 92.308, 93.75, 91.346, 91.827, 90.385, 92.788 | **92.107** | 1.479 |
| **stage** | 91.346, 91.346, 89.904, 92.788, 94.231, 92.788, 91.827, 92.308, 91.827, 90.865, 89.423, 92.788, 89.904, 91.346, 93.269, 92.788, 91.346, 94.231, 92.308, 91.346, 91.346, 92.788, 94.712, 93.269 | **92.087** | 1.367 |

Δ **−0.020**, Welch 95 % CI **[−0.848, +0.808]**, p = 0.9614; stage mean 95 %
interval **[91.510, 92.664]** — entirely above the 91.3 bar. **Mean ≥ 91.3:
YES. Δ CI includes 0: YES. SHIP per the rule: YES.**

Per-campaign means: base 93.109 / 90.384 / 91.186 / 92.468 / 93.109 / 92.468 /
92.468 / 91.667; stage 90.865 / 93.269 / 91.987 / 91.025 / 91.506 / 92.788 /
91.667 / 93.590. The stage and base means are statistically indistinguishable
(Δ −0.02): after the boundary closure the drafted verify follows the width-1
decode's numerics, so the quality matches the base rather than sitting below it.

Provenance: all 16 campaigns ran the same `libninfer_ops.so` (`7734035a…`) and
`ninfer-serve` binary, the same artifact (`b2611351…`), the tree at `f95bdbaee` +
the working diff `64584913…` (committed as `7eaef2dbd`, same content). Base and
stage differ only by `--spec`.

---

## 5. The battery, sm_121a, the guards (PASS)

`ctest -j 1 --output-on-failure`: **251/251 passed, `CTEST_RC=0`**, 1082.55 s,
74 skipped (the standing absent-artifact fixtures). `nvcc -std=c++20 -gencode
arch=compute_121a,code=sm_121a` with the Spark platform header: **rc=0** for
`qwen4_35b_a3b/impl/variant.cpp` and
`qwen3_8_flash_next_125b_a6b/impl/variant.cpp`. The six repo guards are rc=0;
`check_format` 2505/2505 (0 violating). Logs in the metrics §5.

---

## 6. What this proves, and what it does not

**Proved.**

- The MoE class boundary is closed at the op level: the width-1 decode and the
  width-6 verify produce bitwise-identical router scores/ids/coefficients, the
  same shared beta, and a bitwise layer-0 MoE output; the constrained 48-token
  stream is bitwise identical end to end.
- The BF16 small-T linear/hyperconnection path now serves T=1 with the same
  exact MMA path as the verify widths.
- The larger TEB gate passes clearly: stage 92.087 (n=24, 95 % interval
  [91.510, 92.664]) ≥ 91.3, base 92.107, Δ −0.020, CI [−0.848, +0.808].
- The tool-row speed holds and improves: 476.7 tok/s (8-prompt tools), 404.8
  tok/s (TEB stage, 8,847 requests), A ≈ 2.36–2.39.
- The battery, sm_121a and the guards are green.

**Not proved / caveats.**

- The strict end-to-end unconstrained token contract is **not fully met**: the
  unconstrained 8-prompt stream still diverges at 13–125 tokens (one prompt,
  `jsonl_products`, differs in one token). The residual is outside the MoE (the
  attention/QSA, PLE transform and final combine token-count classes); closing
  it is a separate follow-up.
- The no-tool path is a documented delta (the T=1 small-T exact path), not
  bitwise-unchanged; the A holds (~2.41 vs 2.398) and the no-tool rate improves.
- The non-spec decode speed drops ~5 % (the T=1 small-T change); the stage
  (drafted verify) speed is unchanged/improved.

---

## 7. Reproduction

```bash
cmake --preset rtx5090-dev -B /dev/shm/c5tr2-build -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
ninja -C /dev/shm/c5tr2-build -j 28
# the 8-prompt serve suite (plain/tools/teb shapes)
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle5-toolrow-runs/repro_serve_tr2.py \
  dflash2 c5tr2-serve-dflash2'
# the CLI fixed prompt set, k=5 and non-spec
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle4-stage2c-runs/run_suite.py \
  /dev/shm/c5tr2-build/apps/ninfer /tmp/c4s1-dflash2.ninfer c5tr2d-k5 dflash2 5'
flock -w 900 ~/qwen4/gpu.lock -c 'python3 plan/evidence/cycle4-stage2c-runs/run_suite.py \
  /dev/shm/c5tr2-build/apps/ninfer /tmp/c4s1-dflash2.ninfer c5tr2d-none none 0'
# the larger TEB gate (16 fresh servers, 3 trials each, ABAB x4 + BABA x4)
flock -w 900 ~/qwen4/gpu.lock -c \
  'bash plan/evidence/cycle5-toolrow-runs/c5tr2_teb_gate.sh'
# the battery, sm_121a, the guards
flock -w 900 ~/qwen4/gpu.lock -c 'cd /dev/shm/c5tr2-build && ctest -j 1 --output-on-failure'
```

---

## 8. The claim table for the glm53f review

1. **Condition 1.** The cycle-5 tool-row report/metrics quote the control CI as
   [−2.536, −0.509] and label the decode numbers per-request mean where that is
   the convention.
2. **The MoE closure.** `nvfp4_h2048_policy.h` (`.vector = tokens <= 16`,
   shared `Vector` for `tokens <= 16`, router `TokenTile` for `tokens < 47`),
   `route.cu` (one select path; the `tokens == 1` fixed-indices sort is gone),
   `topk_softmax_route/bf16/shapes/h2048_e256_k8.cpp` (`TokenTile` at
   `tokens < 33`). The op-level evidence: router scores 0/1028 differing,
   ids/coefficients and shared beta bitwise, layer-0 GDN/MoE input/output
   bitwise (cos 1.0, relRMS 0).
3. **The small-T match.** `kBf16SmallTMinTokens = 1`, the schedule
   static_asserts opened to `>= 1`, `bf16_dispatch.cpp` serves the flash-next
   problems with the small-T exact path at T=1, and the hyperconnection T=1
   decode down branch is removed. The constrained stream is bitwise; the
   unconstrained residual is 13–125 tokens (jsonl_products 1/192 differing).
4. **The speed/acceptance.** 8-prompt serve: plain 483.8 (1075/2233), tools
   476.7 (1072/2247), teb 464.6 (1064/2287). CLI k5 code A 1.993, all A 1.954,
   decode 396.4; CLI none 307.4. TEB stage gate 404.8 tok/s (8,847 requests),
   47.2 % per-draft, A ≈ 2.36. The no-tool path is a documented delta (T=1
   small-T exact path), A ≈ 2.41.
5. **The larger gate.** n=24/lane, both orderings pooled, same binary/artifact:
   stage 92.087 (sd 1.367), base 92.107 (sd 1.479), Δ −0.020, CI [−0.848,
   +0.808], p 0.9614; stage mean 95 % interval [91.510, 92.664]. The rule
   passes clearly. Recompute from `c5tr2-teb-gate.json`; verify the
   campaign-meta hashes.
6. **The battery and guards.** 251/251 `CTEST_RC=0`; sm_121a rc=0 both TUs; the
   six guards rc=0; `check_format` 2505/2505.
7. **The residual.** The unconstrained end-to-end token divergence (non-MoE
   classes) is reported, not claimed fixed.
