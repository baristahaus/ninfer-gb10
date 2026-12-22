# CYCLE-5 ROUND REPORT — the DFlash2 round fixed-cost stage (dsv41f, max)

Worker `dsv41f` (cycle5-round). Date 2026-12-17. Brief
`plan/briefs/cycle5-round.md`; findings #7/#8/#10 of
`plan/evidence/kernel-review-dsv41tf4.md`; the Basalt study §2.3/§2.4 and
§3.3–3.5. Worktree `ninfer-gb10/wt-cycle5rd2`, branch `feat/cycle5-round2` at
base `fe43914ee` + **`6bdea0b8e`** (the fused draft-head top-k + the draft MLP
small-token ladder) + **`490cc4247`** (the PLE end_round fix) +
**`ab5a37b85`** (the contract test) + **`acd613bb2`** (format). No push, no
merge. Metrics: `plan/evidence/cycle5-round-metrics.md`.

---

## 0. Verdict

The round's three findings were priced by an E-A probe first, and the probe
redistributed the brief's expectations: **#7 owns ~0.82 ms/round** (2.5× its
review estimate — the underfilled `column_topk`, not the head GEMM), **#10 owns
~17 µs**, and **#8's named structures own almost nothing** (the PLE spin's
median is 1.3 µs in the earlier plain trace and 65 µs, p90 136, in the fresh
final-tree plain trace — host-scheduling sensitive, still ≤0.14 ms; the host
tail 21–31 µs; and draft→verify is a true data dependency) — so the
split-graph/deferred-commit/emit-in-shadow restructure was **not built**; the
probe refutes its EV on this engine. What shipped is the fused FP8 draft-head
top-k (bitwise to the separate route), the draft MLP small-token ladder
(bitwise per token), and the error-path `end_round()` fix.

The three items sum to **~0.85 ms/round of pure fixed cost**: the k=5 round
falls 7427 → 6520–6601 µs (probe; fresh final-tree trace 6601 µs topk→topk,
6530 µs NVTX wall), the CLI decode 391.6 → 444.3 tok/s (earlier round-build
445.3), the serve plain suite 485.5 → 555.8 tok/s (+14.5 % on the fe43914ee
A/B; earlier round-build 552.9) with the accept counters bitwise identical.
**The ≤ 5.0 ms fixed-cost gate is honestly missed** (~5.6 ms: 6.53–6.60 ms
round span minus the 5 × 0.19 ms marginal = 5.58–5.65 ms; 5.57–5.69 ms
including the earlier trace): the remaining fixed cost is the verify body
(~5.6 ms at width 6 — the W4A4 verify class is the Basalt S4 lever, closed on
the toolrow/tr2 line) and the verify's own full-vocabulary head GEMM (308 µs,
at bandwidth). The acceptance contract holds exactly: the CLI ids and the
drafted/accepted/rounds counters are **bitwise** the baseline's on all 8
prompts (code A 1.993, all A 1.954 on both; the 2.228 is the cycle-4 Stage-2c
value, already superseded by tr2's 1.993), because both fused kernels
reproduce the numerics of what they replaced.

The pre-registered TEB hardmode seed-42 gate (n = 24 trials/lane, both
orderings pooled, 8 fresh-server campaigns per lane) completed: stage
**91.687** (sd 1.400) vs base **92.849** (sd 1.278), Δ **−1.162**, Welch 95 %
CI **[−1.941, −0.383]**, p = 0.0043 (stage mean 95 % CI [91.11, 92.26]). The
stage point estimate clears 91.3, but the Δ CI excludes 0 on the negative
side, so the pre-registered SHIP rule (`mean ≥ 91.3 AND Δ CI ⊇ 0`) is **NOT
met: the gate FAILS on the delta criterion**. No re-run or cherry-pick was
done. Provenance: the 16 campaigns ran on the same gate binary
(`/dev/shm/c5round-build`, `libninfer_ops.so` sha256 `83caeeec…`, artifact
`b2611351…`); that build predates only the 3-line error-path `end_round()` fix
and the format commit (neither exercised by the TEB path).

## 1. The probe (finds before fixes)

`nsys --cuda-graph-trace=node` on the serve dflash2 lane, rounds segmented by
the per-round marker kernel (baseline n=519, earlier round trace n=1009, fresh
final-tree trace n=478 steady; medians). Full tables in the metrics file. The
headline rows:

| component | baseline | final (earlier) | final (fresh tree) | Δ |
|---|---:|---:|---:|---:|
| draft head GEMM + `column_topk` | 307 + **838** = 1145 µs | fused 311 + merge 11 = **322 µs** | fused **311** + verify head 308 | **−823** |
| draft MLP swiglu (5 × 64-token tile → small-T ladder) | 176 µs | 159 µs | 159.5 µs | −17 |
| PLE wait spin (in-graph, layer 1) | med 47 / p90 118 µs | med 1.3 (p90 98) µs | **med 65 / p90 136** µs | ≈0 |
| stream idle (host tail) | 21 µs | ~31 µs | 24 µs | ≈0 |
| round span | 7427 µs | 6520–6637 µs | 6601 topk→topk / 6530 wall | **−790 to −835** |

The fresh final-tree trace (`/dev/shm/c5rd2-test`, 06:31) confirms the
decomposition. The PLE spin's median moved from 1.3 µs (earlier plain group;
39 µs in the tools group) to 65 µs (p90 136) on this run — it is
host-scheduling sensitive, but even the 136 µs p90 tail is ~0.1–0.14 ms, an
order below the study's ~0.6 ms mailbox estimate. The #8 reading matters for
the ledger: the Basalt study priced the PLE mailbox at ~0.6 ms and the round
overlap at ~0.4 ms on our engine. Both are refuted — the gather already hides
behind verify layer 0 (the spin kernel's median is 1–65 µs; its p90 tail
~100–136 µs is the only exposure), and the post-sync host work is ~24–31 µs.
The remaining fixed cost is structural: the verify body and the verify head.
This closes the study's §7 probe 3 (the "unattributed ~2.5 ms") for the draft
side: it was the verify all along.

## 2. What shipped, and why it is bitwise

**#7 — the fused FP8 draft-head top-k** (`Fp8Narrow` profile, 248320×2048).
The old round projected all 248,320 rows to BF16 logits and ranked them with a
one-block-per-column `column_topk` (5 CTAs on 170 SMs, thread-0 serial merge of
512 candidates) — 838 µs. The new producer runs the same sliced-K mainloop the
dense vocabulary route runs at these token extents (the same per-warp K order,
the same split combine), applies the row scale, **rounds the score through
BF16** (`__float2bfloat16_rn`, exactly the logit store), and feeds a
warp-merge top-16 whose key packing and tie order match `column_topk`'s
(monotonic key, lower row id wins). Result: the candidate ids and scores are
bitwise the separate route's at every sliced extent; the logits
materialization (2.5 MB write + read) and the underfilled scan disappear. The
sliced ladder serves columns ≤ 24; a 2048-hidden MMA producer (the 5120 head's
own MMA top-k kernel family) serves 25..128 so every concurrency stays on one
code path. The DFlash2 round selects the fused path for the FP8 248320×2048
head and keeps the separate path for anything else.

**#10 — the draft MLP small-token ladder** (12288×2048 Q8 SwiGLU). The draft's
5–8 token columns paid a 64-token MMA tile (10.7× the staging, 10.7× the MMA
issue). The ladder keeps the same schedule family (`BlockRows=32, BlockK=64`),
the same per-token K chain and the same paired gate/up epilogue — bitwise per
token — and drops only the dead token columns (BlockTokens 8..56). Measured:
176 → 159 µs/round. Honest note: the win is small because the 25 MB/layer
weight read dominates any tile; the review's 0.1–0.2 ms derived value assumed
the staging was recoverable, and only ~17 µs of it was.

**#8 — the error-path fix.** `decode_dflash_batch`'s catch now ends the PLE
gather round (matching the MTP catch), so a failed DFlash submit cannot leave
the gather thread polling the mailbox until the next round. The
split-graph/deferred-commit/emit-in-shadow remedies are recorded as
probe-refuted (§1), not skipped silently.

## 3. The contracts

`tests/ops/dflash_head_contract.cu` (new) — PASS on the final tree:

- fused vs `linear`+`column_topk`: **0 differing ids or score bits** at
  columns 1..24, eager and under two graph replays;
- the MMA-producer extents (25..56): bitwise replay-to-replay and
  eager-vs-replay (the dense route has no bitwise counterpart above its
  sliced-K ladder — disclosed, not hidden);
- the draft MLP rungs vs the 64-token tile: **0 differing words** at tokens
  1..16.

Engine level: the CLI k=5 suite vs the `fe43914ee` baseline — **ids and
drafted/accepted/rounds bitwise on all 8 prompts** (`cli_ab.py`: BITWISE A/B
PASS); code A **1.993** and all A **1.954** on both sides (the brief's 2.228 is
the cycle-4 Stage-2c value; `fe43914ee` already carries tr2's 1.993/1.954 and
the round leaves it unchanged). The serve A/B's per-prompt draft/accept
counters are identical on 8/8 for all three shapes (plain 1075/2233, tools
1056/2329, teb 1045/2382; base and final). The acceptance contract holds
because the draft's numerics did not move.

## 4. The gates

| gate | result |
|---|---|
| round fixed cost ≤ 5.0 ms | **~5.6 ms (5.58–5.65 fresh; 5.57–5.69 incl. earlier trace; from ~6.5–7.4) — missed, honestly.** The three items sum to ~0.85 ms; §1 shows the remainder is the verify body + the verify head, which the brief's three items do not own |
| acceptance A unchanged (2.228 reference) | **A unchanged vs `fe43914ee`**: CLI code A **1.993**, all A **1.954** on both base and final, ids + drafted/accepted/rounds **bitwise 8/8** (`cli_ab.py` PASS); serve draft/accept counters identical 8/8 for plain/tools/teb. The 2.228 is the Stage-2c value; `fe43914ee` already has 1.993 |
| decode tok/s | CLI k=5 391.6 → **444.3** (earlier round-build 445.3); serve plain 485.5 → **555.8** (earlier 552.9), tools 472.6 → **537.4**, teb 459.9 → **521.6**; non-spec CLI 305.7 vs 306.4 (unchanged path) |
| TEB hardmode seed-42 (n=24/lane) | **FAIL on the delta criterion** — stage **91.687** (sd 1.400) vs base **92.849** (sd 1.278), Δ **−1.162**, Welch 95 % CI **[−1.941, −0.383]**, p = 0.0043. Mean ≥ 91.3 at the point estimate (stage 95 % CI [91.11, 92.26]) but Δ CI ⊇ 0 is **FALSE** → pre-registered SHIP = **False**. 16 campaigns (8/lane × 3 trials), both orderings pooled, same binary `83caeeec…`/artifact `b2611351…`, all exit 0 |
| 250 battery | **252/252 passed**, rc=0 on the final tree (251 + the new contract test; 1178.23 s, `c5rd2-battery.log`) |
| sm_121a | **rc=0**, both variant TUs, re-run on the final tree (`/tmp/c5rd2-sm121-final/`) |
| guards | format **2508/2508** clean; the five check_* guards rc=0 (re-run on the final tree) |
| no-tool serve | plain **485.5 → 555.8** tok/s, tools 472.6 → 537.4, teb 459.9 → 521.6; `none` lane unchanged (plain 317.7 → 317.8, tools 315.3 → 315.5, teb 315.5 → 315.5); accept counters bitwise identical |

## 5. Provenance and reconciliation

An interrupted session of this round left an independent implementation
(`feat/cycle5-round`, worktree `wt-cycle5rd`) while the resumed session produced
`feat/cycle5-round2` and started its TEB campaign. The trees were reconciled:
**`feat/cycle5-round2` ships** (superset: the MMA producer covers wide
concurrency), the interrupted tree's two additive commits were grafted, and its
probe evidence was kept (the two trees' probe numbers agree to ~2 %). The
interrupted branch is closed; nothing was pushed or merged.

## 6. Artifacts

- Metrics: `plan/evidence/cycle5-round-metrics.md`.
- Probe: `plan/evidence/cycle5-round-runs/` (`probe_serve.py`,
  `probe_analyze.py`, `probe_serve_final_tree.sh`, `c5rd-probe-base.sqlite`,
  `c5rd-probe-v2.sqlite`, and the fresh final-tree trace
  `c5rd2-probe-final/trace.sqlite`); the shipping tree's earlier trace parsed
  by `/tmp/c5round/probe_parse.py`.
- Serve suites: `plan/evidence/cycle5-round-runs/c5round-serve-dflash2/`,
  the A/B `c5base-serve-*` / `c5final-serve-*`; CLI suites
  `plan/evidence/cycle4-stage2c-runs/{c5base-k5,c5final-k5,c5final-none}/`
  (logs in `cycle5-round-runs/`).
- TEB: `plan/evidence/cycle5-round-runs/c5r2_teb_gate.sh`,
  `plan/evidence/cycle5-round-runs/c5r2-teb-gate.json`,
  `~/qwen4/logs/teb-compare/c5r2-speed-*`.
- Contract test: `tests/ops/dflash_head_contract.cu`
  (`ninfer_dflash_head_contract_test`); battery
  `plan/evidence/cycle5-round-runs/c5rd2-battery.log`.
- sm_121a: `/tmp/c5rd2-sm121-final/` (final tree). Builds
  `/dev/shm/c5rd2-test` (final), `/dev/shm/c5base-build` (fe43914ee),
  `/dev/shm/c5round-build` (the gate) — removed after the gates.
