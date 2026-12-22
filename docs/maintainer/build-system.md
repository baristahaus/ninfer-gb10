# Build system

NInfer builds from its source tree with CMake 3.28+ and C++/CUDA 20.
The supported architectures are `sm_120a` (RTX 5090 / RTX PRO 6000 — the default, and this
fork's development hardware) and `sm_121a` (GB10 Grace Blackwell); the GB10 nodes build with
CUDA 13.0, the RTX 5090 development box uses CUDA 13.4.
Product commands and prerequisites are in the
[README](../../README.md#quick-start); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

The CUDA 13.0 ptxas miscompiles the `.L2::cache_hint` form of `cp.async` on `sm_121a`: the
emitted SASS reads a descriptor uniform register it never defines, and the kernel traps with an
illegal instruction (the NVFP4 block-scaled MoE tests fail on a CUDA 13.0 build; the same source
built with 13.4 passes them). The two `block_scaled/*/nvfp4/compute.cuh` headers gate the hint on
CUDA 13.4 (`kL2CacheHint`); a 13.0 build drops only the L2 eviction hint and keeps the cg/ca copy
policy.

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA.
The default configuration is Release. Ninja links and archives share the single-slot
`ninfer_link` pool; compilation uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `NINFER_TARGET` | `rtx5090` | `rtx5090` or `dgx_spark`; selects the CUDA architecture and the required host processor |
| `NINFER_BUILD_APPS` | ON | CLI, HTTP server and perplexity evaluator |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `NINFER_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg belongs
to model media decoding and remains required when apps are disabled. Curl and spdlog are needed
only for product support. A Python 3 interpreter is found when tests are configured. The larger Python
pytest suites and conversion/evaluation scripts run separately from CMake and CTest.

Python 3.11 and the CUDA toolkits named above describe the maintained environment, not
configuration version gates.
CMake also discovers FFmpeg without imposing library version floors. Actual language/API support
is exercised by compilation and tests. The libcurl 7.85 minimum has a concrete API basis:
media acquisition uses `CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`, introduced in
[that release](https://curl.se/libcurl/c/CURLOPT_PROTOCOLS_STR.html).

The checked-in `CMakePresets.json` provides three configure presets for each target:

- `<target>-release`: Release product binaries, tests and benchmarks disabled;
- `<target>-dev`: Release products, tests and benchmarks enabled;
- `<target>-ops`: Core, Artifact and Ops development only, with apps and the Engine disabled.

Each preset has a matching build preset, and `<target>-dev` also has a test preset with failure
output enabled. The preset prefix is `rtx5090` or `dgx-spark`, while the cache value it sets is
`NINFER_TARGET=rtx5090` or `NINFER_TARGET=dgx_spark` — the hyphen is the preset's, the underscore
is the cache variable's, and the two are deliberately not the same string. Each configure
preset uses `build/<preset>/` as its binary directory, so the products of `rtx5090-dev` are under
`build/rtx5090-dev/apps/`. Switching between presets explicitly resets all three build options; it
does not create independent build trees. Build with `cmake --build build/<preset> -j`.
For a separate configuration, override the binary directory with `-B build-<name>` and use that
directory in subsequent build/test commands.

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "rtx5090-dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA, Threads, FFmpeg and conditional curl, and
exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. External include
requirements follow their consuming targets. `cmake/NinferTargets.cmake` provides private
project includes and the two CUDA archive policies.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `ninfer_core` |
| `artifact/` | `ninfer_artifact` |
| `text/` | `ninfer_text`, including bundled utf8proc C source |
| `media/` | `ninfer_media_decode` |
| `ops/` | `ninfer_ops`, `ninfer_ops_non_rdc` |
| `models/` | `ninfer_model_loading`, `ninfer_model_control`, `ninfer_model_execution` |
| `runtime/` | `ninfer_runtime_support`, `ninfer_engine` and its `ninfer::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `ninfer_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](engine-architecture.md) and [Op development](op-development.md).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8. Each manifest lists
  all its shape filenames and their actual `.cpp`/`.cu` extensions.
- Models separate loading, frontend, execution and Program source lists while retaining the
  distinct immutable-loading and mutable-runtime targets. Checkpoints/recipes do not define
  additional compile owners.
- A model family whose body is shared by more than one compile-time variant uses include-fragments
  rather than a copy of the body per variant. `src/models/qwen3_8_flash_next/impl/runtime/*_impl.h`
  are those fragments: the family body, split by responsibility. A fragment carries no `#pragma
  once` and is included exactly once, from `impl/runtime/instantiate.h`, by a translation unit that
  first defines `NINFER_QWEN38_FLASH_NEXT_VARIANT` and `NINFER_QWEN38_FLASH_NEXT_RUNTIME_NS`. A
  fragment is not a header: it must not be included from anywhere else, and the selected variant is
  compile-time data rather than a runtime branch. The `instantiate.h` header states the rule at the
  include site; this bullet states why the missing include guard is deliberate and not a defect.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, no generated shape/dispatch registry, and exactly one directory
  glob: `src/ops/basic_sources.cmake` globs the restored Flash-Next BF16 bank kernels into
  `ninfer_ops`.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

`ninfer_core` and `ninfer_ops` enable separable compilation (RDC) and resolve device symbols in
the static archive build. Keep this device-link boundary explicit.

`ninfer_ops_non_rdc` disables separable compilation and device-symbol resolution. It contains
the warp-specialized Linear, LinearSwiGLU and causal-attention NVFP4 sources that depend on
`setmaxnreg` register transfer. Their owning family manifests register these sources into the
non-RDC target; host launchers connect them to the normal Ops. All three CUDA archive targets
retain `-lineinfo`.

Source-list maintenance must preserve language, architecture, RDC mode, device-link ownership
and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the three product executables. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/<preset>/tests/`, `build/<preset>/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.
