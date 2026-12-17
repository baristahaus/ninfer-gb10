# AGENTS.md

These rules apply to the whole repository.

## Governing objective

Complete the user's explicit deliverable within the applicable product contract. For the declared
product target and requested outcome, choose the technically strongest coherent solution. Optimize
for architectural integrity, clear ownership, functional and numerical correctness, and maximum
relevant performance. Never optimize a solution for a small diff, few changed files, low
implementation effort, short-term simplicity, backward compatibility, or preservation of a
superseded internal path. Make every affected implementation, test, tool, and active authority
consistent with the selected design.

Correctness, performance, tests, profiling, documentation, provenance, cleanup, and tooling are
means to the requested outcome, not independent objectives. Do not let supporting work replace,
delay, or materially enlarge the requested deliverable.

For implementation tasks, record the user's requirements, promised work, affected implementations
and routes, and the quality dimensions to be evaluated before judging results. For comparative
claims, also identify the baseline, workloads, metrics, aggregation method, and acceptance criteria.
Keep this accounting current as the task develops. Explain justified changes and preserve the
earlier findings; never narrow the scope or change the criteria after seeing unfavorable results
to make the task appear successful. This accounting may live in the working conversation or
existing task artifacts; it does not require a new permanent planning document.

For analysis or design, deliver the explanation or design. For diagnosis, establish the cause and
supporting evidence; implement a fix when requested. For implementation, complete the selected
design across its affected implementations, callers, tests, tools, and active documentation.

Requests for analysis or proposals for review do not authorize applying them;
implementation authorization must cover that same scope.

Skills provide task-specific methods, not additional deliverables or approval requirements beyond
the user's instructions and the actual execution environment.

## Responding to user corrections

When the user points out an error in the agent's execution or reasoning, never reply with the
formulaic opening “你说得对，……” ("you're right, ..."). This phrase and cosmetic variants of it
are strictly prohibited in correction responses because they sound reflexive and insincere. Do not
replace it with another generic agreement such as “确实如此”, “完全正确”, or “好问题”. Instead,
state the specific mistake directly, explain its concrete effect when relevant, and say what has
been or will be changed. Keep the response proportionate; do not add performative apology or praise.

When choosing between possible work, use this order:

1. respect applicable product and external-contract constraints;
2. satisfy the user's explicit deliverable and acceptance criteria;
3. preserve functional and numerical correctness of supported behavior;
4. choose the strongest architecture and clearest ownership for the declared product model;
5. maximize performance at the scope relevant to the task;
6. gather only the evidence and provenance needed to support the result.

The product and architecture described here are the current contract for ordinary work. A task may
explicitly change that contract; when it does, update the affected implementation, tests, and active
authorities consistently rather than treating the current description as an immutable prohibition.

## Scope control

Before substantial work, determine the requested output, the behavior or decision it must support,
and the conditions under which it is complete. This is an execution discipline, not a requirement
to create a separate planning artifact.

Work is in scope only when it:

- directly contributes to the requested deliverable;
- is necessary to preserve an applicable product, semantic, or external contract;
- resolves uncertainty that could materially change the result; or
- checks a realistic regression introduced by the change.

An architectural redesign, cross-cutting refactor, or replacement of an existing path is in scope
when it is necessary to deliver the strongest solution for the requested outcome. Do not use scope
control as a reason to ship an inferior patch. Do not expand into unrelated audits, cleanup,
hardening, compatibility work, benchmark campaigns, or documentation projects. General engineering
preferences, possible future scenarios, and concerns outside the declared product model do not
create requirements by themselves.

Handle incidental findings proportionally:

- address them when they block the requested outcome or make it materially incorrect;
- include them when they are inseparable from a coherent implementation;
- otherwise leave them unchanged and mention them only when they are useful to the user.

For analysis, review, or design work, the requested explanation or design artifact is the
deliverable; experiments and code inspection serve only to resolve material questions. For
implementation work, implement the selected design completely across its affected boundaries,
remove the superseded project-owned path, and validate its supported observable behavior. For
diagnosis, establish the cause and supporting evidence without turning the task into an unrequested
fix or redesign.

## Evidence, provenance, and completion

Select evidence from the claim or decision it supports. The availability of a tool, test suite,
artifact, or profiler does not make its use necessary. Prefer representative evidence over
exhaustive evidence, and do not repeat an experiment unless the previous result is invalid or
inconclusive, or the new result could change a live decision.

Verification must match the semantic contract: use exact comparison for exact formats and
transformations, and numerical or behavioral criteria for floating-point and probabilistic work.
Do not substitute final-output plausibility for verification of an operator or state transition.

Record only the provenance needed to interpret a material result. By default, this is the relevant
target, hardware/toolchain, workload or command, and summarized outcome. Fixed hashes, clean
worktrees, full command transcripts, raw profiler inventories, byte-identical regeneration, and
exact probabilistic outputs are not validity requirements unless a concrete contract or the user
requires them.

Stop when:

- the requested deliverable exists;
- applicable contracts are satisfied;
- material claims have sufficient evidence;
- relevant checks pass, or their limitations are stated clearly; and
- no known in-scope issue prevents the result from being used.

Do not continue merely to eliminate all uncertainty, collect more metrics, complete a process loop,
improve descriptive provenance, investigate unrelated observations, or make working notes
exhaustive. The final result should lead with the deliverable, key decisions, relevant verification,
and material limitations. Raw logs, experiment diaries, exhaustive command histories, hashes, and
intermediate artifacts are excluded unless requested or themselves the deliverable.

## Current product contract

NInfer is a from-scratch C++/CUDA inference engine for maximum single-GPU performance on
Qwen3.5 Dense/MoE, the fixed Qwen3.8 Flash-Next 125B-A6B architecture, and the
Qwen4-35B-A3B variant of the Flash-Next family. V3 artifacts supply
model configuration, encoded objects, logical bindings, Uses and selected component resources.
Text, image/video Vision, MTP, prefix reuse, CLI,
OpenAI/Anthropic serving and measurement share the public `.ninfer` Engine route. The Qwen3.5
family additionally supports DFlash/DFlash2 with the corresponding companion components.

### Fork identity and upstream relationship

This fork is independent. It is the fork of the fork-of-the-Origin — the design went
strictly RTX 5090, then PRO 6000, then GB10 as this fork's platform — and it does not track,
rebase against, or sync with the Neroued/ninfer repository: upstream accepts only RTX 5090
implementation patches, and this fork's direction — the GB10 platform with the 5090-side
multi-strata tiering, the context-cache/pressure/host-restore machinery, and the serving stack —
does not land there. The relationship with upstream is bounded and explicit: a specific upstream
feature may be ported into the fork when it is coherent, self-contained, and better than building
fresh (constrained decoding and tuple schemas are the sanctioned ports), and RTX
5090-relevant correctness fixes may be offered upstream as goodwill. Nothing else flows from
upstream, and no fork work waits on upstream.

### Hardware lanes and model classes

The fork serves two hardware lanes with one engine. **RTX 5090-class** (`sm_120a`, the
default build target and this repository's development and validation hardware) is the tiered
lane and the active engineering lane: it carries the hard problem — running models larger than
the card's 32 GB — through the multi-strata (GPU + RAM + disk) per the ratified strategy. The
27B-class serves fully hot today; the MoE class is the tiering target. **GB10** (`sm_121a`) is
the native unified-memory lane, where tiering needs far less work: models serve mostly in memory
from the 121 GiB unified pool, with the 125B Flash-Next's file-mapped PLE table as the existing
disk tier. The GB10 native 125B bring-up is the strategy's SP-6. It executed on 2026-11-04 and was
revalidated at master `8d1703c6` on 2026-11-17. `twofour` (`apollo11@172.30.30.24`) is the native
validation host; it holds a `dgx_spark` build tree and local artifact copies.

The **27B class** (Qwen 3.5/3.6/3.8 27B only) is the fully-hot baseline: its in-memory
capability on RTX 5090-class hardware — weights, KV, state slots, concurrency, CUDA Graph
decode, prefix reuse — must not regress, and it is the validation baseline for all strategy
work. The **MoE class** (Qwen 3.6 35B-A3B fully hot today, Qwen 3.8 Flash-Next 125B-A6B,
Qwen4-35B-A3B, and future MoEs) is the tiering-aligned class. **Qwen 4.0/4.x** is the family
being brought up on the shared Flash-Next runtime: Qwen4-35B-A3B is a Variant extension of
`qwen3_8_flash_next` and serves, and the 27B dense and 122B+ MoE peers are anticipated. An
experimental `src/models/qwen4_exp` family also exists at master; the registry selects it as
`Qwen4ExpForCausalLM` / `qwen4_exp_text`, and it remains an experiment rather than a product
route.

The ratified strategy is `docs/maintainer/2026-10-12-fork-strategy.md`. Its packages (tiering,
the family convergence, EXL3/Trellis, telemetry, multi-GPU phase gates) execute with task-level
authorization, and each revises the affected contract lines in this file at execution time, not
before. EngineMetrics-compatible Prometheus `/metrics` serving telemetry is part of the serving layer
(SP-1, executed); `/health` remains the liveness probe.

The current workload is one GPU and one resident model instance with a startup-fixed one to eight
active requests. The Engine forms one compact decode batch at every round boundary and uses bounded
FIFO ingress with no request preemption. Large-scale or preemptive continuous batching, priority/QoS
scheduling, additional checkpoint targets, and retargeting the implementation to another execution
platform are outside the current product. This is a local, single-owner project. Registered models,
generated artifacts, and the local workflow are trusted.
Requirements derived from a different workload, trust model, or deployment model are out of scope
until that product contract is explicitly changed.

The Qwen3.5 family owns config-driven Dense/MoE mathematics, loading, execution parameters,
frontend/output semantics, Text/Vision/speculative schedules, state, workspaces and CUDA Graphs
under `src/models/qwen3_5`. Architecture, configuration and actual bindings select supported
execution; former checkpoint identity strings are descriptive metadata. No mutable state or
device allocation is shared between Programs. Only selected components are bound at startup.

Qwen3.8 Flash-Next is a separate model family. `src/models/qwen3_8_flash_next` independently owns
its frontend/output types, Vision definitions, planning/Program/Text/Vision/MTP algorithms, state
transactions, workspace composition, and CUDA Graph machinery; no Flash-Next state, schedule, or
compile-time feature switch lives in `src/models/qwen3_5`. Its 125B-A6B package owns the exact
dimensions, artifact binder, immutable model view, projection leaves, graph frontiers, and Program
instance. The public Engine carries the prepared prompt as an opaque family alternative and selects
the matching family only at the closed registry/Engine boundary. The semantically closed
HyperConnection, PLE, QSA, Flash-Next GDN, and 512-way MoE Ops live under `src/ops`; file-backed PLE
hashing and gathering live under `src/models/qwen3_8_flash_next`.

## Engineering priorities

Prioritize functional correctness, architectural quality, clear ownership, direct code, and maximum
requested inference performance. Change size, implementation difficulty, short-term simplicity,
and backward compatibility for project-owned contracts are not quality criteria. Low maintenance
cost may distinguish otherwise equivalent designs, but it never justifies worse architecture or
performance. Generality, defensive hardening, formal completeness, broad compatibility, and test
coverage are not goals by themselves.

Prefer explicit target-specific implementation over framework-like abstraction. Do not add generic
model graphs, family base classes, plugin discovery, string-driven execution, hidden device
allocation, runtime weight repacking, or placeholders for hypothetical models or hardware unless an
explicitly changed product contract requires them.

## Sources of truth

Read only current authorities relevant to a live decision in the task. The following list is a
routing map, not a mandatory reading list:

- `docs/maintainer/2026-10-12-fork-strategy.md`: ratified fork strategy (tiering lanes, model
  classes, the sovereign work packages, and the delegation split); its packages execute with
  task-level authorization;
- `README.md` and executable `--help`: delivered capabilities and exact commands;
- `docs/README.md`: public documentation map;
- `docs/cli.md`: CLI input, output, sampling, MTP, and runtime options;
- `docs/serving.md`: OpenAI/Anthropic HTTP behavior;
- `docs/performance.md`: published performance methodology and results;
- `docs/maintainer/engine-architecture.md`: Gateway/Frontend/Engine/Runtime boundaries, execution
  ownership, request/response/continuation lifecycles, admission, scheduling, output transactions,
  batched execution, and CUDA Graph semantics;
- `docs/maintainer/resource-scheduling-and-context-cache.md`: resource selection and accounting,
  continuation/checkpoint ownership, materialization transactions, and Device/Host replica policy;
- `docs/maintainer/paged-kv-cache.md`: shared KV capacity, page ownership, retention, physical
  layouts, and paged consumer contracts;
- `docs/maintainer/artifact-container.md`, `storage-layouts.md`, and `tensor-formats.md`:
  generic `.ninfer` contracts;
- `docs/maintainer/qwen3_5-model.md`: Qwen3.5 instance/config, mathematics and state semantics;
- `docs/maintainer/qwen3.8-flash-next-125b-a6b-artifact.md` and
  `qwen3.8-flash-next-125b-a6b-model.md`: Flash-Next binding/conversion and exact mathematics;
- `docs/maintainer/op-development.md`: Op admission, contracts, implementation ownership,
  qualification, and performance evidence rules;
- `include/ninfer/engine.h` and `include/ninfer/types.h`: in-tree C++ product interface.

Do not survey unrelated references for completeness. Read additional documents only when they
govern a live decision in the current task.

## Product and ownership boundaries

These boundaries govern ordinary implementation work. An explicit architecture task may revise
them, but must update the corresponding active authorities and affected implementation together.

- `.ninfer` is the only C++ product artifact. Do not add extension detection, compatibility shims,
  or a second product lane.
- `include/ninfer/engine.h` and `include/ninfer/types.h` are the opaque Engine interface used by
  in-tree applications and owning host values. NInfer does not currently install or export a C++
  SDK. `include/ninfer/ops/` contains repository-internal semantic Op contracts.
- `src/core` owns device primitives, tensors/views, checked layouts, arenas, graph RAII, physical
  KV-cache containers, and raw transfer mechanisms.
- `src/artifact` owns generic `.ninfer` framing, descriptors, binding primitives, and
  materialization. It has no checkpoint execution semantics.
- `src/ops` owns every semantically closed Op implementation, including fused, fixed-shape, and
  device-specialized paths. Op ownership follows the mathematical or state-transition contract,
  not its first model caller or demonstrated cross-target reuse.
- `src/models/qwen3_5` owns the Qwen3.5 Dense/MoE architecture, config validation, v3 loading,
  Frontend, execution parameters, Program, Text/Vision/speculative schedules, state and graphs.
- `src/models/qwen3_8_flash_next` owns the independent Flash-Next family frontend and output
  semantics, media preprocessing and MRoPE construction, prepared-prompt/output-session types,
  passive Vision definitions, PLE table lookup, and fixed
  planning/Program/Text/Vision/MTP/state/workspace/CUDA-Graph algorithms. It does not reuse or
  conditionally specialize the Qwen3.5 family runtime.
- `src/models/qwen3_8_flash_next_125b_a6b` owns its fixed configuration, storage profile, v3 binder,
  `LoadedModel`, configuration, populated family model-view values and private leaf payloads,
  diagnostics, graph frontier values, and exactly three execution-leaf families: attention
  projection, GDN projection/control, and post-mixer. It aliases and instantiates the Flash-Next family
  runtime types; it does not own a copied Program, Text/Vision/speculative schedule, workspace
  composition, state transaction, or graph-capture algorithm. Leaf Ops remain implemented under
  `src/ops`.
- `src/models/qwen4_35b_a3b` owns its fixed configuration, storage profile, v3 binder, `LoadedModel`,
  populated family model-view values and private leaf payloads, diagnostics, graph frontier values,
  and its post-mixer route. The post-mixer is the general `ops::moe` Op on the
  `h2048_i512_e256_k8` NVFP4 family; the former tiered `sparse_moe` route is gone and the 35B has
  no EXL3 route. Its decode-side fused Ops — the h2048 NVFP4 chain with the shared expert fused
  into the routed gate/down, the two-launch FP8 HyperConnection block, the fused GDN
  `conv_control` input block, the fused QSA decode prepare, and the fused QSA decode projection
  set (one narrow launch in place of four, with the packed query/gate as its programmatic
  dependent) — remain implemented under
  `src/ops` and are guarded by artifact format and geometry. Since cycle 5 the post-mixer
  serves one kernel class at every token width — the W4A16 vector path and the Vector shared
  algorithm through 16 tokens, the TokenTile router below 47 tokens, and one select path — so
  the width-1 decode and the multi-token verify are bitwise at the op level, and the h2048
  router → select PDL edge is retired (`.programmatic = false`). The constrained decode
  contract is owned by the Program: the DFlash round proposes at its normal width for
  grammar-constrained lanes and the Program re-runs the accept for exactly those rows with
  per-column grammar masks built from the live draft prefix, so the committed sequence is the
  greedy constrained decode. The prefill contract is deterministic: the PLE BF16 projections
  take the registered fixed-reduction kernels rather than cuBLAS, the down product writes BF16
  token-major pair rows with an assignment-order combine above 128 tokens, the QSA selection
  and attention slabs are windowed (256/1,024 tokens), and an omitted `--prefill-chunk`
  auto-fits from the post-weights budget (resident-expert ceiling 16,384). The package aliases and instantiates
  the Flash-Next family runtime types; it does not own a copied Program, Text/Vision/speculative
  schedule, workspace composition, state transaction, or graph-capture algorithm.
- `src/runtime` owns common contracts, generated-token transaction/publication policy, and the
  public Engine PIMPL. It does not own model mathematics or target state.
- `src/media/decode` consumes already-owned bytes. URL/path/data acquisition belongs to
  `src/product/media_acquire`, CLI, or serving and is not linked into a target.
- `src/product/prompt_input` owns the shared product-side JSON/message-to-owning-input adapter.
- `src/serve` owns protocol translation and transport. CLI, server, and benchmark call only the
  public Engine for inference.
- `tools/convert/<target>` owns target-private artifact inventories, source recipes, conversion,
  and converter-side payload verification. NInfer maintains no Python model-inference route.

## Compatibility and document lifecycle

Project-owned C++ APIs, CLIs, Python tools, fixtures, reports, formats, and active documentation do
not preserve backward compatibility. When a task replaces project-owned behavior, remove the
obsolete aliases, fallbacks, transition branches, and tests in the affected contract instead of
maintaining two paths. Do not turn that rule into unrelated repository-wide cleanup.

The advertised OpenAI and Anthropic protocol surfaces are real external contracts. A change to
their behavior must update the affected schema tests and serving documentation together.

Integrate stable requirements into the existing active reference. Use a temporary dated plan only
when active work genuinely needs one; a plan is not a substitute for the requested deliverable.
Remove completed or abandoned plans instead of retaining a historical documentation tree. Do not
create parallel `final`, `v2`, or `new-design` references.

## Numerical correctness

When a task changes numerical behavior or makes a numerical claim, identify the mathematical
oracle, represented public inputs, explicit semantic cast/quantization/state boundaries, output
criterion, and real model shapes relevant to that claim. If a route's private precision or
reduction profile matters to the evidence, describe it as an implementation profile rather than a
semantic requirement. Apply exact, tolerance-based, or behavioral comparison according to the
actual semantic contract.

Every floating-point Op has one independent naive FP32/FP64 mathematical oracle; exact transforms
and codecs have one independent exact oracle. The oracle evaluates the complete logical formula
from the represented public inputs and, for packed weights, decodes the signed code with the exact
stored scale. It does not copy a production kernel's staging casts, reduction tree, workspace dtype,
or another implementation's output.

The oracle does not prescribe a production arithmetic path. Unless an intermediate value is an
observable Op output, explicit Cast/quantize/dequantize result, registered codec value, or specified
persistent state, kernels may choose the natural intermediate precision, instruction operands,
reduction association, workspace representation, and kernel decomposition for their route. A fused
kernel is neither required to reproduce an unfused BF16 materialization nor forbidden from using a
lower-precision intermediate when that is the natural qualified implementation. Every production
route is checked directly against the same oracle with a criterion appropriate to its output and
implementation profile; pairwise implementation parity is supplementary evidence only.

Where relevant to the changed behavior, account for numeric-format decode, BF16 fusion order, FP32
GDN state, BF16/INT8 KV, MTP accept/commit state, arena lifetime, and CUDA Graph address stability.
This is a risk map, not a checklist for every numerical task.

## Performance work

Define a performance claim at the level where it matters: operator, schedule, request phase, or
end-to-end inference. Measure that level directly when practical. An isolated microbenchmark can
support an operator-level claim but does not establish an end-to-end improvement.

Use whole-inference profiling when end-to-end attribution remains unresolved. Use kernel profiling
only after a relevant kernel has been identified and a kernel-level answer could materially change
the current design or implementation decision. Do not collect additional profiling data once the
relevant alternatives can be distinguished and the requested claim has adequate support.

Retain concise context sufficient to interpret a reported result: relevant hardware/toolchain,
artifact identity at the descriptive level, workload or command, and summarized measurements. Raw
reports and fixed repository or artifact hashes are not required by default.

## Tests and verification

Add or retain a test only when it protects supported observable behavior or a realistic regression:
numerical kernel/model correctness, `.ninfer` framing/binding, external schema/report behavior, a
small real integration route, GPU lifetime, or a reproduced bug. Do not add tests for coverage,
private file/class shape, getters/constructors, deleted compatibility, source-string scans,
hypothetical failures, or test ceremony.

Run a focused set of checks sufficient to support the changed behavior and its material claims.
The following are typical choices, not a cumulative checklist:

| Change | Relevant evidence |
|---|---|
| documentation | affected active-link/stale-reference review and `git diff --check` |
| C++ runtime/API | affected explicit targets and meaningful tests |
| Python tooling | `py_compile` and affected Python tests |
| `.ninfer` reader/converter/binder | affected contract tests and a real artifact when semantics require it |
| CUDA math | independent numerical oracle at relevant shapes |
| memory/lifetime | the affected execution; sanitizer only for a concrete lifetime risk |
| performance | measurement at the claimed scope; attribution tools only when needed |
| serving | affected OpenAI/Anthropic schema tests and observable request/stream behavior |

Do not replace weak verification with low-value tests. State clearly when a relevant check could not
run and why.

## Reporting and completion

Selective reporting and evidence gaming are prohibited, even when every disclosed
statement is individually true. For every implementation task:

1. Cover the entire agreed deliverable, its completion status, and all affected or
   evaluated dimensions: behavior, numerical semantics, interfaces, architecture,
   performance, resources, and maintenance. Distinguish completed, incomplete, and
   unverified work; never describe an unmeasured aspect as unchanged.

2. Put favorable and unfavorable findings in the final reply itself, including
   regressions, costs, rejected approaches, failures subsequently fixed, unresolved
   issues, and verification gaps. Explain their disposition. Group repetition
   without hiding distinct problems or exceptions. Small or unexplained adverse
   results must remain visible; attachments cannot substitute for disclosure.

3. Make comparisons representative and comparable. State the baseline, workload,
   conditions, metrics, coverage, outcome distribution, worst changes, and exceptions.
   Distinguish new capability, fallback replacement, and improvement to an optimized
   implementation. Keep claims within the measured scope; neither a best case nor
   an average may stand in for the full results.

4. Apply the same evidence standard to gains and regressions. Label uncertainty;
   do not dismiss slowdowns as noise without evidence. Explain changes to scope,
   baselines, methods, or acceptance criteria and preserve earlier adverse findings.
   Never change these choices to manufacture a favorable conclusion.

5. Reuse sufficient evidence. Additional or repeated checks must satisfy required
   verification, replace invalidated evidence, or resolve a concrete question that
   could change implementation or acceptance. Once the deliverable and acceptance
   conditions are satisfied, stop and report. Report review checks existing work
   and findings; it must not become a new audit, sweep, or reporting-tool project.
   Disclose remaining uncertainty without silently making it a new requirement.
   Disclosure does not excuse unmet completion conditions.

## Local environment

Use unrestricted build-tool parallelism for repository compilation. Invoke CMake builds as
`cmake --build <build-dir> -j`; do not supply a numeric job limit such as `-j2` or `-j32`.

These are conventional project resources, not a checklist of resources every task must use:

| Purpose | Path |
|---|---|
| repository | current checkout |
| Python 3.11 | `python3` in the selected maintainer environment |
| BF16 source checkpoint | explicit local checkpoint directory |
| product artifact | `out/qwen3_8_27b_exl3.ninfer` (accepted EXL3 dense route); `out/qwen3_8_27b.ninfer` (symlink to the serving artifact) |
| conversion report | `out/qwen3_8_27b_exl3.ninfer.conversion.json` |
| normal build | `build/` |
| profiler output | `profiles/ncu/`, `profiles/nsys/`, `profiles/bench/` |
| hardware/toolchain | RTX 5090 (32 GiB VRAM + 123 GiB host RAM — the local box `grym0ss`, tiered lane), `sm_120a` (default); GB10 (Grace Blackwell), `sm_121a` (native lane) on `twofour`; CUDA 13.4.92 on the 5090 box, CUDA 13.0 and 13.4 on `twofour` |
| GB10 native host | `apollo11@172.30.30.24` (`twofour`, hostname `aitopatom-0c82`); repo at `~/ninfer-gb10` with a `dgx_spark`/`sm_121a` Release build in `build/` |
| GB10 artifacts | `~/models/qwen3_8_27b_v3-plain.ninfer`; `~/artifacts/qwen3_8_flash_next_125b_a6b_nvfp4_fp8_mtp.ninfer` (multi-volume, 126,921,610,496 B); `~/models/qwen3_8_flash_next_v3_fork/qwen3_8_flash_next_125b_a6b_nvfp4.ninfer` (multi-volume); test cache `~/.cache/ninfer/test-artifacts/` holds local copies, because the loader refuses NFS artifacts |

Use the selected Python 3.11 interpreter explicitly. Do not install or upgrade dependencies unless
the task requires it. Never select an artifact by glob, modification time, or an unqualified
“latest” name. Large artifacts, source checkpoints, and profiler outputs are local prerequisites;
do not download or regenerate them unless that work is in scope.
- GPU work is single-instance. Never launch a second device-allocating run (real-artifact
  tests, serve batteries, sweeps) while one is in flight: the resident server fills the 32 GiB
  VRAM, and the box's full pool (VRAM + 123 GiB host RAM) fits one 73.7 GiB tiered 125B-class
  load at a time. Wait for the running job to complete before starting the next. The same rule
  applies on `twofour`: its 121 GiB unified pool holds one resident 125B-class load
  (68–102 GiB GPU-side) at a time.

```bash
PYTHON=python3
MODEL=/path/to/Qwen3.8-27B
NINFER_WEIGHTS=out/qwen3_8_27b_exl3.ninfer
```

## Commits

Create a commit only when the user requests one. Use Conventional Commit-style subjects, for
example:

```text
feat(engine): cut over the registered target to native artifacts
```

Use concise lowercase types consistent with repository history (`feat`, `fix`, `perf`, `bench`,
`test`, `build`, `refactor`, `docs`, `chore`).

## Language

English only. Anything touched in a task (code, docs, commit messages) is
written in English; non-English content in a touched section is translated to
English (as done for engine-architecture.md §7.4 on 2026-09-28).

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
