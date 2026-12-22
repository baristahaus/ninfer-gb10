# Cycle-2 Stage C — efficiency metrics log (dsv41f max)

Coordinator directive: log tokens in/out + elapsed at each milestone. Source of the token
numbers: the harness session transcript (`$PI_SESSION_FILE`), summing the `usage` block of every
assistant message up to the milestone timestamp (`input` = prompt tokens billed uncached,
`output` = completion + thinking tokens, `cache-read` = re-used prompt tokens). Elapsed = wall
clock from the session's first entry (2026-12-14T01:09:34Z). Helper:
`plan/evidence/cycle2_metrics.py`.

| # | UTC | Milestone | tokens in | tokens out | cache-read | elapsed |
|---|---|---|---|---|---|---|
| 0 | 01:15 | Brief + scope §5-6 + the MoE anomaly study read; worktree/lane recon; the C1/C2/C3 code paths mapped | 62,000 | 16,000 | 1,300,000 | 6 m |
| 1 | 01:30 | Base decode capture on the stage-C experiment build (reproduces c2b-base: select 3.69, gate 8.06, down 8.10 µs/call; prepare 0.117 ms) | 128,000 | 45,000 | 7,800,000 | 20 m |
| 2 | 01:31 | C1 probe: 288-thread and eight-row structures bitwise (0/2048); in-model down 8.14 → 8.11, wall 0.874 → 0.871 → **NO-GO** | 180,000 | 66,000 | 13,200,000 | 22 m |
| 3 | 01:34 | C2: acquire forms worth 0.1 µs, fixed-indices sort 3.84 → 1.86 µs; stress 280/280 all forms; in-model select 3.69 → 1.66, wall 0.874 → 0.832 | 258,000 | 92,000 | 20,600,000 | 24 m |
| 4 | 02:04 | C3 fused prepare implemented + oracle 0 differing bytes / 6 trials; in-model prepare 0.1168 → 0.0451 ms | 470,000 | 160,000 | 40,500,000 | 55 m |
| 5 | 02:06 | Switch A/B decode gate: 300.3 → 311.9 tok/s (+3.9 %); switches removed from the tree, master lane built | 556,000 | 182,000 | 47,800,000 | 56 m |
| 6 | 02:14 | Final gate (master build vs branch): 300.3 → 311.6 tok/s (+3.77 %); final nsys: select 1.66, fused prepare 3.23 µs/call | 585,000 | 190,000 | 50,200,000 | 65 m |
| 7 | 02:35 | Battery 250/250 (455.8 s); sm_121a rc = 0 both changed TUs; SASS 5,667 bodies identical, diffs are the intended kernels; commits `65b044674` + `27c7ca4ab` | 640,000 | 205,000 | 53,500,000 | 86 m |
| 8 | 02:51 | Report + metrics written; evidence in plan/evidence; C1 NO-GO documented; final stage perf re-run after the C1 revert (311.6 tok/s) | 663,881 | 212,178 | 55,054,336 | 101 m |
