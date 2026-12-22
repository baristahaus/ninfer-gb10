# Cycle-2 Stage D — efficiency metrics log (dsv41f max)

Coordinator directive: log tokens in/out + elapsed at each milestone. Source of the token
numbers: the harness session transcript (`$PI_SESSION_FILE`), summing the `usage` block of every
assistant message up to the milestone timestamp (`input` = prompt tokens billed uncached,
`output` = completion + thinking tokens, `cache-read` = re-used prompt tokens). Elapsed = wall
clock from the session's first entry (2026-12-14T03:34:17Z). Helper:
`plan/evidence/cycle2_metrics.py`.

| # | UTC | Milestone | tokens in | tokens out | cache-read | elapsed |
|---|---|---|---|---|---|---|
| 0 | 03:36 | Brief + scope §5-7 + the Stage B/C residuals read; worktree `wt-cycle2d` confirmed at `ac5d54227`; the boundary's four copies traced to their call sites (`OrdinaryDecodeIngress/Egress`, the grammar mask, the PLE staging upload) | 84,000 | 18,000 | 3,100,000 | 4 m |
| 1 | 03:40 | DOC: §5 re-derived from the 200-token requests (300.9 → 312.3, +3.79 %), the network_topk prefill note added, committed `35003e44d` | 118,000 | 30,000 | 5,200,000 | 7 m |
| 2 | 03:49 | E-D1a: the boundary decomposed (nvtx capture). The four copies are 2.3 µs of a 148.9 µs profiled boundary; `cudaGraphLaunch` reads 88.9 µs profiled | 210,000 | 58,000 | 11,400,000 | 17 m |
| 3 | 03:52 | E-D1a control: the standalone launch probe — 1.39 µs for a 615-node graph, flat in node count (1.04 µs at 1 node, 1.49 at 1024) ⇒ the profiled launch is a 20× artifact | 246,000 | 70,000 | 14,000,000 | 20 m |
| 4 | 04:00 | E-D1b: the three gather modes measured with the no-profiler trace — boundary 34.8 → 19.9 µs, submit 15.8 → 1.3 µs, decode 312.0 → 313.2 | 330,000 | 96,000 | 20,300,000 | 28 m |
| 5 | 04:04 | The D1 port (the in-graph gather stage for the ordinary path) implemented, built, A/B'd: 314.8 → 316.2 tok/s | 402,000 | 122,000 | 26,100,000 | 32 m |
| 6 | 04:06 | D2: the KV volume answered (no difference: 2.10 MB/call both, 187 vs 319 GB/s); the bitwise-compatible lookup hoist measured 11.20 → 11.34 µs/call in-model, decode flat ⇒ NO-GO, reverted | 470,000 | 140,000 | 31,000,000 | 34 m |
| 7 | 04:10 | The up's fence: the dedicated stress written and run — 1800 runs × 2 shapes × 2 acquire forms + the hoisted-acquire control, 0 mismatches in all 7200; SASS: the one `MEMBAR.SC.GPU` disappears; in-model 4.38 → 4.06 µs/call, decode +0.80 % | 545,000 | 168,000 | 37,000,000 | 40 m |
| 8 | 04:22 | Battery first pass 249/250 (the docs guard caught the two undocumented env vars; documented, then green); format pass committed `69c5ff6c2`; the item commit `5b7607cb3` | 590,000 | 137,000 | 41,200,000 | 48 m |
| 9 | 04:35 | Report written; the parallel battery runs exposed three GPU-test flakes under `-j` (each passes alone) ⇒ the final battery is run serially | 660,000 | 190,000 | 46,000,000 | 61 m |
| 10 | 05:46 | The kv_operations flake root-caused and fixed (the test's pattern write on the legacy default stream): 20/40 failures under contention before, 0/40 after; serial battery green **250/250, `CTEST_RC=0`**; the D1 port reverted after its corrected measurement (−0.22 %) | 700,000 | 196,000 | 52,000,000 | 132 m |
| 11 | 05:52 | The up-edge stress persisted to `plan/evidence/cycle2d-hc-up-race-results.txt`; report rewritten for the D1 revert; `status-cycle2-d.md` written | 740,000 | 205,000 | 57,000,000 | 138 m |
| 12 | 07:05 | TEB seed-42 hardmode gate to completion: four campaigns (base/stage × c1/c2), all completed; 6 trials/lane, shipped mean **91.99 ± 0.95**, Δ +1.84 (p = 0.089), CI [91.07, 92.90], bar 91.3 met on the point estimate | 894,000 | 224,000 | 91,600,000 | 211 m |

Note: the per-milestone numbers are cumulative session totals as printed by
`cycle2_metrics.py` at the milestone, rounded to the nearest thousand.
