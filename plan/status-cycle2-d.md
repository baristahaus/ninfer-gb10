# Status — cycle-2 Stage D

**Done:** the doc fix (`35003e44d`, Stage C §5 re-derived from the 200-token requests: 300.9 →
312.3, +3.79 %); the up's fence removed (`5b7607cb3`) after a dedicated 7200-run stress
(`plan/evidence/cycle2d-hc-up-race-results.txt`), **+0.83 % decode** (312.3 → 314.9 tok/s, same
session, three shipped-tree lanes 314.8–315.1); the battery green **250/250, `CTEST_RC=0`**
(serial) with the one flake fixed deterministically (`6711039b7`: the test wrote its pattern on
the legacy default stream, 20/40 failures under contention before, 0/40 after); **the TEB seed-42
hardmode gate run to completion** — four campaigns, all `status: completed`, 6 trials/lane:
base (D1_MODE=0) 90.14 ± 2.08, shipped 91.99 ± 0.95, Δ +1.84 with Welch p = 0.089 and 95 % CI
[−0.36, +4.05], shipped mean CI [91.07, 92.90]; **the bar 91.3 is met on the point estimate**
(`plan/evidence/c2d-teb-gate.json`; both lanes are the same code after the D1 revert, so the Δ is
session churn, not an effect). Branch `feat/cycle2-stage-d` @ `6711039b7`, rebased on master
`ac5d54227`, clean, **not merged, not pushed**.
**Not done (NO-GO, measured):** D1 the token boundary — the in-graph PLE gather port was
implemented, its two defects found and fixed (the `[row][2]` history layout and the missing
stage binding at graph capture), its input verified bitwise identical over 175 rounds, and it then
measured **−0.22 %** (314.3 vs 315.0, two interleaved pairs) because the PLE rows are serial by
data dependency and the first consumer is layer 0; reverted (`2974520a3`). The boundary is already
at its floor: 34.8 µs unprofiled (the scope's 79 was a profiler artifact — `cudaGraphLaunch` reads
88.9 µs profiled, 3.8 µs without), of which 13.8 gather + 13.9 grammar/commit + 3.8 launch + 3.3
copies. D2 the QSA split-D port — the bitwise-compatible schedule change bought nothing (11.20 →
11.34 µs/call, decode 0 %), and the ≤ 8 µs target needs the reference's tensor-core body, whose
reduction order is not the shipped kernel's: the two gates are mutually exclusive. D3 untouched
(reserved); the measured end state and the projection are in §7 of the report.
