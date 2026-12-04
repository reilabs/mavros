# Contributing

This document provides a brief introduction to how you can contribute to the Mavros project. We
welcome all kinds of contributions, whether they be code or otherwise. This repository is written in
[Rust](https://rust-lang.org), though there are components written in [Noir](https://noir-lang.org)
as well.

## Building

As Mavros relies on LLVM as a dependency, we use [Nix](https://lix.systems) to encapsulate the build
environment. You can build Mavros as follows:

1. Install Nix by following the [instructions](https://lix.systems/install/) for your system. Once
   done, check you have the `nix` command in your path.
2. Run `nix develop` to drop into a development shell for the project (devshell). This will download
   all of the dependencies onto your system without polluting your normal development environment
   and then drop you into a basic bash shell that has the necessary tools on the path.
3. Inside the devshell you can run your usual commands such as `cargo build` and so on.
4. You can also run commands directly using `nix develop --command <...>` and passing your command.
   This can also be used to launch the devshell using your shell of choice.

By default the environment in the devshell inherits from your system environment, appending it after
the environment-specific paths. To control what is available in the devshell, you can pass the
following flags to the invocation. `--ignore-environment` / `-i` clears the entire parent
environment and retains only the entries specified with `--keep` / `-k`. You can also use `--unset`
/ `-u` to unset specific environment variables in the environment inherited by the devshell.

### The Makefile

This repo includes a makefile with some useful shorthand commands. In particular, it can cope with
running its embedded commands that involve builds whether it is inside or outside of the nix
devshell (e.g. you can run `make build` in your normal shell and it will spawn a devshell to run the
build, or if you are already in the devshell it will not).

- Run `make` to see a list of the available commands with help.
- Run `make shell` to launch your user `$SHELL` inside the nix environment devshell.

### Common Issues

Below is a list of common issues that may be encountered when trying to build Mavros.

- On macOS, if you have Apple's SDK `clang` and `cc` in your path ahead of the one provided by the
  flake, you may get a linker error about not being able to find `libtinfo`. Hide these from your
  path (commonly located in `/usr/bin`) inside the devshell to fix it (e.g. by using `-u` as
  described above), or checking `$IN_NIX_SHELL` in your shell configuration.

## Testing

All of the tests in the repository can be run using `make test`. There are two main types of test
for Mavros:

- The **functional tests** are encapsulated in a special test driver included in the repository.
  They are most easily run using `make func-test`. This runner executes every test it has discovered
  on every supported field (BN254, Goldilocks and BLS12-381).
- The **unit tests** in the codebase can be run simply using `make unit-test`.

`STATUS.md` reports each row's field and a separate success rate per field, and the regression and
growth checks compare only matching test/field pairs. CI runs each field as a separate parallel job
and merges the reports with `test-runner --merge-status`, which refuses a missing field or
mismatched test lists. Pass `--field <id>` to run the full corpus for one field locally.

A package under `noir_failure_tests/` is expected to fail. One the compiler should refuse holds an
`expected_error.txt` naming the error's text, which the refusal must say on every field; a program
that compiles, or a refusal for another reason, then fails the test. A fixture the runner cannot
mark with a file, such as one of Noir's programs, takes its expectation from the override tables in
`compiler/src/bin/test_runner/expectations.rs`, which the runner checks against the discovered
tests. To run a few tests into a partial report, pass `--only <test>` (repeatable) with
`--output <path>`.

Freiwire programs live in `freiwire_tests/` (expected to run) and `freiwire_failure_tests/`
(expected to fail), one directory per test holding `program.sexp` and `Prover.toml`; the runner
treats them as it does Noir packages. Each `program.sexp` is printed by Freigen, and its first line
names the Freigen commit and the Lean definition it came from. A failure test links to the program
it runs with a wrong input or `return`. Their circuit and binary sizes are in `STATUS.md` with the
Noir tests'.

Pass `--only-failing <status-file>` to run only the tests that report names as failing on a selected
field, for example `--field goldilocks --only-failing STATUS.md --output STATUS-goldilocks.md`. The
report written holds only those tests, so it needs `--output` too, away from the baseline.

TEMPORARY: `expected_failures.txt`, in the directory the runner starts in, lists tests expected to
fail on a field, one per line as `<test> [<field>]: <reason>`. The runner does not run a listed test
on that field: its row counts as a success, stating the reason in the `Compiled` cell and N/A in the
other stages. The reason is never checked.

Pass `--skip-wasm` to leave the WASM stages out of every test. They take most of the memory and
about half the time of a large program, so the option lets several large tests run side by side. The
WASM cells then read N/A, which says nothing of WASM, so the report needs `--output` too.
`--run-single` takes the option as well.

`test-runner --bench <table.csv>` compiles every test on each field as the `mavros` CLI does, one at
a time, then generates its witness, and appends a row per test and field to the table: the time of
each compilation phase and of witness generation in microseconds, and the rows, columns and
non-zeros of the R1CS. A test that takes under 30 seconds is run `--runs` times (3 by default) and
each time is its shortest; the times of every run go to `<table>-runs.csv` and the children's errors
to `<table>.log`. It takes `--field` and `--only` as a full run does and writes no status report. A
test and field the table already has is skipped, so a stopped run resumes when started again.
`scripts/bench-summary.py <table.csv>` summarises the table.

Each `nix develop` leaves a `nix-shell.*` and a `nix-develop-*` directory in `/tmp`, along with
whatever ran in the shell and did not clean up. A full run removes the `/tmp/nix-*` directories that
no live process uses, before the tests and again after them: a directory stays while a process has
its temporary directory in it, as the shell the run is in does. The run's own temporary files go
with the run, and a `--run-single` child removes only its own.

To investigate one package and field, run
`cargo run --bin test-runner -- --run-single <package-path> --field <field>` inside the devshell.
`--check-determinism` takes `--field` too, and checks every field without it. Library callers name
the field as the `FieldConfig` they pass to `Driver::run_noir_compiler`, or as the type parameter of
`mavros_compiler::api`'s functions.

`make unit-test` uses [cargo-nextest](https://nexte.st/), pinned by the Nix flake, to schedule tests
across all workspace test binaries in parallel. It first builds the WASM runtime once and shares its
archive with the tests, avoiding repeated Cargo invocations and build-lock contention. The optimized
Cargo test profile and 8 MiB test-thread stack are preserved. As before, ignored tests and doctests
are not part of this target.

Pass nextest options through `NEXTEST_ARGS`, for example:

```bash
make unit-test NEXTEST_ARGS='--test-threads 4'
make unit-test NEXTEST_ARGS="-E 'binary(bigints)'"
make unit-test NEXTEST_ARGS='--profile ci'
make unit-test NEXTEST_ARGS='--profile ci --partition hash:1/2'
```

By default, nextest runs as many tests concurrently as there are available CPUs. The CI profile runs
all selected tests even after a failure, without retries, and writes per-test results and timings to
`target/nextest/ci/junit.xml`, which CI uploads even when tests fail. The existing `JOBS` variable
controls only the functional test runner. CI divides the suite into two disjoint hash partitions,
each on its own runner. Every shard builds the same test binaries, so they share a build cache; only
the first shard uploads it. The aggregate `Run Unit Tests` check succeeds only when both shards
pass.

## Integer Semantics

Noir is what determines the [semantics](./int-semantics.md) of integer operations in Mavros, so the
[`mavros-int-semantics`](../int-semantics/) crate provides a unified statement of those semantics.
Every place in this repository that evaluates an integer either should use that crate directly or
demonstrate it implements the relevant relation on this crate. The register of those relations is in
[`register.rs`](../int-semantics/src/register.rs).

Registering a place that implements integer semantics means three things:

1. Add an `Evaluator` entry to `int-semantics/src/register.rs`, naming the relation it owes and the
   files it lives in. Not every relation is equality: a folder that runs before the guard IR may
   decline where one that runs after it may not, and an abstract interpreter owes soundness rather
   than a value.
2. Write a test that holds it to that relation, and name that test in the register. A relation
   nothing checks is a belief.
3. Give it a row in the register table of [docs/int-semantics.md](int-semantics.md).

`register.rs` checks all three, and additionally sweeps the workspace for arithmetic that defines an
out-of-range answer without going through the model. The best outcome is that you don't need any of
it: delegating to the model, or deleting a second definition in favor of an existing one, is always
better than keeping two in step.

## Debugging

This section contains a few debugging tips for working on Mavros.

- **IR Graph Output:** Passing `--draw-graphs` to the `mavros` binary generates a `mavros_debug/`
  folder in the project root. This contains an SSA diagram and CFG graph for each compiler pass.
  Doing this requires [graphviz](https://graphviz.org), which is provided in the
  [self-contained development environment](#building).

## PRs

Mavros operates on a fork-and-PR [model](https://en.wikipedia.org/wiki/Fork_and_pull_model) for
contributing new code to `main`. The workflow is as follows:

1. Fork the repository if needed.
2. Create a new branch to contain your work with a descriptive name.
3. Perform your changes and commit them (in a single commit or across multiple commits) with a
   descriptive commit message.
4. Pull-request this branch against `main` in the Mavros repository. Make sure that your code passes
   `make lint` without any warnings or errors.

## Workspace Crates

The following is a summary of the crates in the workspace and their roles.

| Crate                 | Description                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `mavros` (root)       | Main compiler crate. Contains the CLI binary, compiler pipeline (SSA → R1CS), driver, and public API.              |
| `mavros-artifacts`    | Shared data types: `R1CS`, `R1C`, `WitnessLayout`, `ConstraintsLayout`, `Field`. Used by both the compiler and VM. |
| `mavros-vm`           | Bytecode interpreter that runs witness generation and automatic differentiation programs.                          |
| `opcode-gen`          | Proc-macro crate that generates VM opcode definitions.                                                             |
| `ssa-builder`         | Proc-macro crate with helpers for constructing SSA IR.                                                             |
| `mavros-wasm-runtime` | Minimal runtime compiled to WebAssembly, linked with the generated `.wasm` binary at runtime.                      |

## WASM Output

Mavros can emit the witness generation binary as a [WebAssembly](https://webassembly.org) `.wasm`
file in addition to (or instead of) executing it natively. This is designed for hosts—such as
browsers or a mobile device that can only load signed code—that prefer to execute using WASM.

```bash
mavros --emit-wasm
```

This works as follows:

1. The compiler lowers the witness generator SSA to LLVM IR (using
   [`inkwell`](https://github.com/TheDan64/inkwell)/LLVM 22), compiling it for the `wasm32` target.
2. The generated WASM calls a small set of runtime functions that are implemented in the
   [`mavros-wasm-runtime`](../wasm-runtime/) crate and linked into the module: field arithmetic
   (`__bn254_*`, `__goldilocks_*` and `__bls12_381_*`), wide-integer helpers (`__int_*`) and the
   allocator (`malloc`, `free`). It exports `__mavros_field` to ensure that it is not loaded on a
   host that does not support its field.
3. A `.wasm.meta.json` sidecar file is written alongside the `.wasm` with the ABI and R1CS layout
   info, so the host knows how to set up the witness generator's inputs and interpret its outputs.

Running with `--emit-wasm` will execute the full compilation pipeline, and _additionally_ emit the
`mavros_debug/program.wasm` and `mavros_debug/program.wasm.meta.json`. This can be combined with the
`--emit-llvm` flag to also save the intermediate LLVM IR as an `.ll` file, and with `--field` to
emit a module over another field.

Pass `--include-debug-info` to additionally emit `mavros_debug/program.debug.wasm`. It is a valid,
standalone WebAssembly debug companion containing the module structure and DWARF custom sections.
`program.wasm` remains stripped apart from a tiny `external_debug_info` custom section pointing to
the relative `program.debug.wasm` URL. Browser developer tools can therefore fetch the sidecar
automatically when both files are served from the same directory. DWARF source paths are relative to
the Noir package root by default; pass `--absolute-paths` to retain absolute paths.

Wasmtime 31 does not follow `external_debug_info` itself. Rust hosts can use
`mavros_compiler::wasm_runtime::load_wasmtime_module`, which follows the local reference, or
`load_wasmtime_module_with_debug_info`, which accepts both paths explicitly. Both reconstruct the
DWARF-bearing module in memory while leaving the executable artifact stripped on disk.

```rust
let module = mavros_compiler::wasm_runtime::load_wasmtime_module_with_debug_info(
    &engine,
    "mavros_debug/program.wasm",
    "mavros_debug/program.debug.wasm",
)?;
```

> **Note:** WASM output is only currently available via the default command (no subcommand), not via
> `mavros compile`.
