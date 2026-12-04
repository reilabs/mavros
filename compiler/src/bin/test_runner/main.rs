use std::{
    cell::OnceCell,
    env, fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use cargo_metadata::MetadataCommand;

use mavros_artifacts::{Bls12_381, Bn254, FieldId, Goldilocks, MavrosField, WitnessManifest};
use mavros_compiler::{
    Project, abi_helpers, api,
    collections::{HashMap, HashSet},
    compiler::codegen::{
        CodeGenOptions,
        hlssa_to_r1cs::SealedR1CS,
        llssa_to_llvm::{WasmCompileOpts, wasm_debug_info_path},
        r1cs_compact,
    },
    driver::{Driver, Error as DriverError},
    freiwire,
    vm::interpreter,
    wasm_host, wasm_runtime,
};
use rand::SeedableRng;

mod bench;
mod child;
mod determinism;
mod expectations;
mod expected_failures;
mod report;
mod scoring;
mod temp_dirs;
#[cfg(test)]
mod tests;

use bench::*;
use child::*;
use determinism::*;
use expectations::*;
use expected_failures::*;
use report::*;
use scoring::*;
use temp_dirs::*;

fn main() {
    let args: Vec<String> = env::args().collect();

    // Child mode: --run-single <path> --field F [--expect-failure] [--expected-error TEXT]
    // [--analyze-r1cs] [--skip-wasm], as `child_args` spells it.
    if let Some(child) = ChildArgs::parse(&args) {
        run_single(
            child.path,
            child.expect_failure,
            child.expected_error,
            child.options,
            child.field,
        );
        return;
    }

    // Benchmark child mode: --bench-single <path> --field F.
    if args.len() >= 3 && args[1] == "--bench-single" {
        let field = parse_field_arg(&args).expect("--bench-single requires --field");
        bench_single(PathBuf::from(&args[2]), field);
        return;
    }

    // Benchmark mode: --bench <output.csv> [--field F] [--only TEST]... [--runs N]
    // [--timeout SECONDS]. Compiles every test on each field, one at a time, and appends each
    // test's phase times and matrix sizes to the table. It writes no STATUS report.
    if args.len() >= 3 && args[1] == "--bench" {
        run_bench(&BenchArgs::parse(&args));
        return;
    }

    // Combine the independently executed field reports without rerunning the corpus.
    if args.get(1).is_some_and(|arg| arg == "--merge-status") {
        let paths: Vec<_> = args[2..]
            .iter()
            .take_while(|arg| *arg != "--output")
            .collect();
        let reports: Vec<_> = paths
            .iter()
            .map(|path| {
                fs::read_to_string(path)
                    .unwrap_or_else(|error| panic!("Cannot read {path}: {error}"))
            })
            .collect();
        let markdown = merge_status_reports(&reports).expect("Cannot merge field reports");
        fs::write(parse_output_arg(&args), markdown).expect("Cannot write merged report");
        return;
    }

    // Regression check mode: --check-regression <baseline> <current>
    if args.len() >= 4 && args[1] == "--check-regression" {
        let baseline = PathBuf::from(&args[2]);
        let current = PathBuf::from(&args[3]);
        std::process::exit(check_regression(&baseline, &current));
    }

    // Growth check mode: --check-growth <baseline> <current> [--comments <dir>]
    // Prints markdown to stdout if any rows/cols grew; exits 0 always. With `--comments`, also
    // writes the report split into PR comments that each fit GitHub's limit, as
    // `<dir>/comment-NN.md`.
    if args.len() >= 4 && args[1] == "--check-growth" {
        let baseline = PathBuf::from(&args[2]);
        let current = PathBuf::from(&args[3]);
        let report = check_growth(&baseline, &current);
        print!("{}", report.render());
        if args.len() >= 6 && args[4] == "--comments" {
            let dir = PathBuf::from(&args[5]);
            fs::create_dir_all(&dir).expect("Cannot create the comment directory");
            for (index, comment) in report
                .into_comments(GROWTH_COMMENT_BYTES)
                .iter()
                .enumerate()
            {
                fs::write(dir.join(format!("comment-{:02}.md", index + 1)), comment)
                    .expect("Cannot write a growth report comment");
            }
        }
        return;
    }

    // Determinism check mode: --check-determinism [--runs N] [--jobs N] [--field F] [test names...]
    // Compiles each test several times in fresh processes and verifies the compiler
    // output (SSA dumps, bytecode, R1CS shape) is byte-identical across runs, over `--field` or
    // over every field.
    if args.len() >= 2 && args[1] == "--check-determinism" {
        let runs = parse_runs_arg(&args);
        let jobs = parse_jobs_arg(&args);
        let tests = parse_determinism_tests(&args);
        let codes: Vec<i32> = parse_fields_arg(&args)
            .into_iter()
            .map(|field| check_determinism(&tests, runs, jobs, field))
            .collect();
        std::process::exit(first_failure(codes));
    }

    // Parent mode
    validate_parent_args(&args);
    let output_path = parse_output_arg(&args);
    let jobs = parse_jobs_arg(&args);
    // Opt-in, developer-only: run the report-only R1CS compaction analysis for every test and print
    // its per-test stats to stdout. Off by default so CI (and the STATUS.md it produces) never pays
    // for it.
    let analyze = args.iter().any(|a| a == "--analyze-r1cs");
    // `--skip-wasm`: leave the WASM stages out of every test, which is most of the memory and
    // about half the time of a large program. Their cells then read N/A, so the report says
    // nothing of WASM and may not land in the default STATUS.md.
    let skip_wasm = args.iter().any(|a| a == "--skip-wasm");
    assert!(
        !skip_wasm || args.iter().any(|arg| arg == "--output"),
        "--skip-wasm leaves the WASM stages out of the report, so it needs --output"
    );
    let fields = parse_fields_arg(&args);
    // `--only <test>`, repeatable: run only the tests each names, as `DEFAULT_IGNORED_TESTS` names
    // them. The report then covers those tests alone, so it may not land in the default STATUS.md.
    let only = parse_only_args(&args);
    assert!(
        only.is_empty() || args.iter().any(|arg| arg == "--output"),
        "--only writes a partial report, so it needs --output"
    );
    // `--only-failing <status-file>`: run only the tests that report names as failing on a field
    // being run. The report covers those tests alone, as with `--only`.
    let only_failing = parse_only_failing_arg(&args);
    assert!(
        only_failing.is_none() || args.iter().any(|arg| arg == "--output"),
        "--only-failing writes a partial report, so it needs --output"
    );
    run_parent(
        &output_path,
        jobs,
        DEFAULT_IGNORED_TESTS,
        &only,
        ChildOptions { analyze, skip_wasm },
        &fields,
        only_failing.as_deref(),
    );
}

/// What a run asks of every child besides its test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChildOptions {
    /// Run the report-only R1CS compaction analysis.
    analyze: bool,
    /// Leave out the WASM stages.
    skip_wasm: bool,
}

/// What a child is asked to run, as `child_args` spells it.
struct ChildArgs<'a> {
    path: PathBuf,
    expect_failure: bool,
    expected_error: Option<&'a str>,
    options: ChildOptions,
    field: FieldId,
}

impl<'a> ChildArgs<'a> {
    /// The child's arguments, if `args` runs one.
    fn parse(args: &'a [String]) -> Option<Self> {
        if args.len() < 3 || args[1] != "--run-single" {
            return None;
        }
        let flags = &args[3..];
        Some(Self {
            path: PathBuf::from(&args[2]),
            expect_failure: flags.iter().any(|a| a == "--expect-failure"),
            expected_error: parse_expected_error_arg(flags),
            options: ChildOptions {
                analyze: flags.iter().any(|a| a == "--analyze-r1cs"),
                skip_wasm: flags.iter().any(|a| a == "--skip-wasm"),
            },
            field: parse_field_arg(args).unwrap_or_else(|| {
                panic!(
                    "--run-single requires --field, one of {}",
                    FieldId::ALL.map(FieldId::name).join(", ")
                )
            }),
        })
    }
}

/// The text `--expected-error TEXT` names among a child's `args`, if any.
///
/// # Panics
///
/// If `--expected-error` is the last argument.
fn parse_expected_error_arg(args: &[String]) -> Option<&str> {
    let flag = args.iter().position(|arg| arg == "--expected-error")?;
    Some(
        args.get(flag + 1)
            .unwrap_or_else(|| panic!("--expected-error requires the error's text"))
            .as_str(),
    )
}

/// The flags a full run takes that are followed by a value.
const PARENT_VALUE_FLAGS: &[&str] = &["--output", "--jobs", "--field", "--only", "--only-failing"];

/// The flags a full run takes alone.
const PARENT_SWITCHES: &[&str] = &["--analyze-r1cs", "--skip-wasm"];

/// Refuses any argument a full run does not take. A full run writes `STATUS.md` unless told
/// otherwise, so a mistyped flag, or a mode given too few arguments, must not start one.
///
/// # Panics
///
/// If an argument is unknown, or a flag is missing its value.
fn validate_parent_args(args: &[String]) {
    let mut rest = args.iter().skip(1);
    while let Some(arg) = rest.next() {
        if PARENT_VALUE_FLAGS.contains(&arg.as_str()) {
            assert!(rest.next().is_some(), "{arg} requires a value");
        } else {
            assert!(
                PARENT_SWITCHES.contains(&arg.as_str()),
                "unknown argument {arg:?}: a full run takes {PARENT_VALUE_FLAGS:?} with a value \
                 and {PARENT_SWITCHES:?}"
            );
        }
    }
}

/// The path `--output PATH` names, or `STATUS.md`.
///
/// # Panics
///
/// If `--output` is the last argument.
fn parse_output_arg(args: &[String]) -> PathBuf {
    let Some(flag) = args.iter().position(|arg| arg == "--output") else {
        return PathBuf::from("STATUS.md");
    };
    PathBuf::from(
        args.get(flag + 1)
            .unwrap_or_else(|| panic!("--output requires a path")),
    )
}

fn parse_jobs_arg(args: &[String]) -> usize {
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--jobs" && i + 1 < args.len() {
            let n: usize = args[i + 1]
                .parse()
                .expect("--jobs requires a positive integer");
            assert!(n >= 1, "--jobs must be >= 1");
            return n;
        }
        i += 1;
    }
    1
}

fn parse_only_args(args: &[String]) -> Vec<String> {
    args.iter()
        .enumerate()
        .filter(|(_, arg)| *arg == "--only")
        .map(|(i, _)| {
            args.get(i + 1)
                .unwrap_or_else(|| panic!("--only requires a test name"))
                .clone()
        })
        .collect()
}

/// The first nonzero exit code among `codes`, or 0 when every one succeeded.
fn first_failure(codes: impl IntoIterator<Item = i32>) -> i32 {
    codes.into_iter().find(|&code| code != 0).unwrap_or(0)
}

/// The report named by `--only-failing <status-file>`, whose failing tests the run is limited to.
fn parse_only_failing_arg(args: &[String]) -> Option<PathBuf> {
    let index = args.iter().position(|arg| arg == "--only-failing")?;
    let path = args
        .get(index + 1)
        .expect("--only-failing requires the path of a status report");
    Some(PathBuf::from(path))
}

/// The field `--field` names, or `None` without the flag.
fn parse_field_arg(args: &[String]) -> Option<FieldId> {
    let index = args.iter().position(|arg| arg == "--field")?;
    let name = args.get(index + 1).map_or("", String::as_str);
    Some(
        name.parse()
            .unwrap_or_else(|error| panic!("--field: {error}")),
    )
}

/// The field `--field` names, or every field without the flag.
fn parse_fields_arg(args: &[String]) -> Vec<FieldId> {
    parse_field_arg(args).map_or_else(|| FieldId::ALL.to_vec(), |field| vec![field])
}

// ── Parent: discover & run all tests ──────────────────────────────────

/// Use `cargo metadata` to find the root of the noir dependency, a git checkout or a local path,
/// then return the path to `test_programs` inside it.
fn find_noir_test_programs_dir() -> Option<PathBuf> {
    let metadata = MetadataCommand::new().exec().ok()?;
    // `nargo` is one of the noir crates the compiler depends on, whatever its source.
    let noir_pkg = metadata
        .packages
        .iter()
        .find(|p| p.name.as_str() == "nargo")?;
    // Walk up from the package manifest to find the repo root containing
    // `test_programs`.
    let mut dir: &Path = noir_pkg.manifest_path.as_std_path();
    loop {
        dir = dir.parent()?;
        let candidate = dir.join("test_programs");
        if candidate.join("execution_success").is_dir() {
            return Some(candidate);
        }
    }
}

/// A package test with its fixture name for workspace-level ignores.
struct TestEntry {
    path: PathBuf,
    fixture_name: String,
    display_name: String,
    expectation: TestExpectation,
}

fn discover_test_packages(
    path: PathBuf,
    fixture_name: String,
    expectation: TestExpectation,
) -> Vec<TestEntry> {
    let root = match fs::canonicalize(&path) {
        Ok(root) => root,
        Err(error) => {
            eprintln!("Cannot resolve test directory {}: {error}", path.display());
            // Let the child report the directory error as a test result.
            return vec![TestEntry {
                path,
                display_name: fixture_name.clone(),
                fixture_name,
                expectation,
            }];
        }
    };
    let packages = Project::binary_package_roots(&root).unwrap_or_else(|error| {
        eprintln!("Cannot discover packages in {}: {error}", root.display());
        vec![root.clone()]
    });
    packages
        .into_iter()
        .map(|path| {
            // Use full paths to label workspace members outside the test directory.
            let member = path.strip_prefix(&root).unwrap_or(&path);
            let display_name = if member.as_os_str().is_empty() {
                fixture_name.clone()
            } else {
                format!("{fixture_name}/{}", member.display())
            };
            let expectation =
                expected_error_of(&path).map_or(expectation, TestExpectation::CompileRejection);
            TestEntry {
                path,
                fixture_name: fixture_name.clone(),
                display_name,
                expectation,
            }
        })
        .collect()
}

fn collect_test_dirs(base: &Path, prefix: &str, expectation: TestExpectation) -> Vec<TestEntry> {
    let Ok(entries) = fs::read_dir(base) else {
        return Vec::new();
    };
    let mut dirs: Vec<TestEntry> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("Nargo.toml").is_file())
        .flat_map(|p| {
            let test_name = p.file_name().unwrap().to_string_lossy().into_owned();
            discover_test_packages(p, format!("{prefix}{test_name}"), expectation)
        })
        .collect();
    dirs.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    dirs
}

/// The freiwire programs under `base`: each directory holding a [`freiwire::PROGRAM_FILE`] and
/// the `Prover.toml` it runs on.
fn collect_freiwire_dirs(
    base: &Path,
    prefix: &str,
    expectation: TestExpectation,
) -> Vec<TestEntry> {
    let Ok(entries) = fs::read_dir(base) else {
        return Vec::new();
    };
    let mut dirs: Vec<TestEntry> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join(freiwire::PROGRAM_FILE).is_file())
        .map(|p| {
            let fixture_name = format!("{prefix}{}", p.file_name().unwrap().to_string_lossy());
            let expectation =
                expected_error_of(&p).map_or(expectation, TestExpectation::CompileRejection);
            TestEntry {
                path: fs::canonicalize(&p).unwrap_or(p),
                display_name: fixture_name.clone(),
                fixture_name,
                expectation,
            }
        })
        .collect();
    dirs.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    dirs
}

/// Every test of the corpus with its expectation, and the tests listed as expected to fail.
///
/// # Panics
///
/// If no test is found, or an expectation override or an expected failure is refused.
fn discover_tests() -> (Vec<TestEntry>, Vec<ExpectedFailure>) {
    let mut entries: Vec<TestEntry> = Vec::new();

    // 1. Local noir_tests/ directory
    let local_tests = PathBuf::from("noir_tests");
    if local_tests.is_dir() {
        entries.extend(collect_test_dirs(
            &local_tests,
            "noir_tests/",
            TestExpectation::ExecutionSuccess,
        ));
    }

    // 2. Local programs expected to be rejected — at compile time (frontend or Mavros-specific)
    // or at witness generation (a bounds check that only a real input can violate). Keeping these
    // separate from `noir_tests` lets the same child runner exercise them without treating a
    // clean rejection as a regression.
    let local_failure_tests = PathBuf::from("noir_failure_tests");
    if local_failure_tests.is_dir() {
        entries.extend(collect_test_dirs(
            &local_failure_tests,
            "noir_failure_tests/",
            TestExpectation::ExecutionFailure,
        ));
    }

    // 3. Freiwire programs (`mavros::freiwire`), expected to run and expected to fail.
    for (dir, expectation) in [
        ("freiwire_tests", TestExpectation::ExecutionSuccess),
        ("freiwire_failure_tests", TestExpectation::ExecutionFailure),
    ] {
        entries.extend(collect_freiwire_dirs(
            Path::new(dir),
            &format!("{dir}/"),
            expectation,
        ));
    }

    // 4. Noir repo test_programs/* (discovered via cargo-metadata)
    let noir_test_programs = find_noir_test_programs_dir();
    if let Some(test_programs) = &noir_test_programs {
        eprintln!("Found noir test_programs at: {}", test_programs.display());
        entries.extend(collect_test_dirs(
            &test_programs.join("execution_success"),
            "noir/test_programs/execution_success/",
            TestExpectation::ExecutionSuccess,
        ));
        entries.extend(collect_test_dirs(
            &test_programs.join("execution_failure"),
            "noir/test_programs/execution_failure/",
            TestExpectation::ExecutionFailure,
        ));
        entries.extend(collect_test_dirs(
            &test_programs.join("execution_panic"),
            "noir/test_programs/execution_panic/",
            TestExpectation::ExecutionFailure,
        ));
    } else {
        eprintln!("Warning: could not locate noir test_programs via cargo-metadata");
    }

    assert!(!entries.is_empty(), "No test directories found");
    let overrides: Vec<_> = test_expectation_overrides().collect();
    validate_overrides(
        &entries,
        &overrides,
        FIELD_EXPECTATION_OVERRIDES,
        noir_test_programs.is_some(),
    );
    apply_test_expectation_overrides(&mut entries);
    // TEMPORARY: the tests listed as expected to fail are reported without being run.
    let expected_failures = load_expected_failures(Path::new(EXPECTED_FAILURES_FILE));
    validate_expected_failures(&entries, &expected_failures, noir_test_programs.is_some());
    (entries, expected_failures)
}

fn run_parent(
    output_path: &Path,
    jobs: usize,
    ignored_tests: &[&str],
    only: &[String],
    options: ChildOptions,
    fields: &[FieldId],
    only_failing: Option<&Path>,
) {
    // Free the space earlier nix shells left behind before the tests need it.
    sweep_nix_temp_dirs();

    let (mut entries, expected_failures) = discover_tests();
    select_tests(&mut entries, only);

    if let Some(baseline_path) = only_failing {
        let baseline = parse_status_table(baseline_path);
        validate_layout(&baseline, baseline_path);
        let failing = failing_tests(&baseline, fields);
        entries.retain(|entry| failing.contains(&entry.display_name));
        if entries.is_empty() {
            eprintln!("No test fails in {}", baseline_path.display());
            return;
        }
    }

    // Build the wasm runtime once before spawning workers and hand children the artifact path.
    // If children built it themselves, their `cargo metadata`/`cargo build` invocations would
    // walk the noir git checkout while other children create and delete `mavros_debug` dirs for
    // tests living inside it, crashing whichever child loses the race.
    let wasm_runtime_lib = (!options.skip_wasm)
        .then(|| wasm_runtime::locate_or_build().unwrap_or_else(|error| panic!("{error}")));
    if let Some(path) = &wasm_runtime_lib {
        eprintln!("Built wasm runtime at: {}", path.display());
    }

    // Children keep their temporary files in a directory of this run's own, which goes with the
    // run even where a child crashes before removing what it made.
    let run_temp_dir = tempfile::Builder::new()
        .prefix("mavros-test-runner-")
        .tempdir()
        .expect("Cannot create the run's temporary directory");

    let exe = env::current_exe().expect("Cannot determine own exe path");
    let total = entries.len() * fields.len();
    let ignored_count = entries
        .iter()
        .filter(|entry| is_ignored_test(entry, ignored_tests))
        .count()
        * fields.len();
    let expected_failure_count = entries
        .iter()
        .flat_map(|entry| fields.iter().map(move |&field| (entry, field)))
        .filter(|(entry, field)| expected_failure_on(&expected_failures, entry, *field).is_some())
        .count();
    eprintln!(
        "Running {total} test(s) with {jobs} parallel job(s) ({ignored_count} ignored, \
         {expected_failure_count} expected to fail)"
    );

    let next_idx = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<TestResult>>> = (0..total).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::SeqCst);
                    if idx >= entries.len() {
                        break;
                    }
                    let entry = &entries[idx];
                    // Each driver clears its package's mavros_debug directory. Run fields for
                    // one package sequentially so they never delete each other's dumps.
                    for (field_idx, &field) in fields.iter().enumerate() {
                        let ignored = is_ignored_test(entry, ignored_tests);
                        let expectation = expectation_on(entry, field);
                        let expected_failure =
                            expected_failure_on(&expected_failures, entry, field);
                        let result = if let Some(reason) = expected_failure {
                            expected_failure_result(&entry.display_name, field, reason)
                        } else if ignored {
                            ignored_test_result(&entry.display_name, field)
                        } else {
                            let mut cmd = Command::new(&exe);
                            cmd.args(child_args(&entry.path, field, expectation, options));
                            if let Some(path) = &wasm_runtime_lib {
                                cmd.env(wasm_runtime::WASM_RUNTIME_LIB_ENV, path);
                            }
                            cmd.env("TMPDIR", run_temp_dir.path());
                            let mut child = cmd
                                .stdout(Stdio::piped())
                                .stderr(Stdio::inherit())
                                .spawn()
                                .expect("Failed to spawn child");
                            let stdout = child.stdout.take().unwrap();
                            let lines: Vec<String> = BufReader::new(stdout)
                                .lines()
                                .map_while(Result::ok)
                                .collect();
                            let _ = child.wait();
                            let mut result =
                                parse_child_output(&entry.display_name, field, expectation, &lines);
                            if options.skip_wasm {
                                mark_wasm_skipped(&mut result);
                            }
                            result
                        };
                        let n = completed.fetch_add(1, Ordering::SeqCst) + 1;
                        let suffix = if expected_failure.is_some() {
                            " (expected failure)"
                        } else if ignored {
                            " (ignored)"
                        } else {
                            ""
                        };
                        eprintln!(
                            "[{n}/{total}] {} [{}]{suffix}",
                            entry.display_name,
                            field.name()
                        );
                        *slots[idx * fields.len() + field_idx].lock().unwrap() = Some(result);
                    }
                }
            });
        }
    });

    drop(run_temp_dir);

    let results: Vec<TestResult> = slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("test slot unfilled"))
        .collect();

    // Developer-only: echo the per-test R1CS compaction breakdown to stdout, in test order. Only
    // present under `--analyze-r1cs`; never written to STATUS.md.
    if options.analyze {
        for r in &results {
            if let Some(stats) = &r.analysis_stats {
                println!("{} [{}]: {stats}", r.name, r.field.name());
            }
        }
    }

    let md = render_markdown(&results);
    fs::write(output_path, &md).expect("Cannot write output file");
    eprintln!("Wrote {}", output_path.display());
    print!("{md}");

    // The nix shells that ended during the run left their directories too.
    sweep_nix_temp_dirs();
}

/// The arguments that run the test at `path` on `field` in a child, which `main` reads back.
fn child_args(
    path: &Path,
    field: FieldId,
    expectation: TestExpectation,
    options: ChildOptions,
) -> Vec<std::ffi::OsString> {
    let mut args: Vec<std::ffi::OsString> = vec!["--run-single".into(), path.into()];
    args.extend(["--field", field.name()].map(Into::into));
    if expectation != TestExpectation::ExecutionSuccess {
        args.push("--expect-failure".into());
    }
    if let TestExpectation::CompileRejection(text) = expectation {
        args.extend(["--expected-error", text].map(Into::into));
    }
    if options.analyze {
        args.push("--analyze-r1cs".into());
    }
    if options.skip_wasm {
        args.push("--skip-wasm".into());
    }
    args
}

fn is_ignored_test(entry: &TestEntry, ignored_tests: &[&str]) -> bool {
    ignored_tests
        .iter()
        .any(|ignored| names_test(entry, ignored))
}

/// Whether `name` names `entry`: it is a trailing run of path components of the entry's fixture
/// or display name, or of one of their ancestors, so a workspace's name names each member.
fn names_test(entry: &TestEntry, name: &str) -> bool {
    let name = Path::new(name.trim_matches('/'));
    !name.as_os_str().is_empty()
        && [&entry.fixture_name, &entry.display_name]
            .iter()
            .any(|entry_name| {
                Path::new(entry_name)
                    .ancestors()
                    .any(|ancestor| ancestor.ends_with(name))
            })
}

/// Keeps only the entries some name in `only` names, unless `only` is empty.
///
/// # Panics
///
/// If a name in `only` names no entry.
fn select_tests(entries: &mut Vec<TestEntry>, only: &[String]) {
    if only.is_empty() {
        return;
    }
    for name in only {
        assert!(
            entries.iter().any(|entry| names_test(entry, name)),
            "--only {name}: no test has this name"
        );
    }
    entries.retain(|entry| only.iter().any(|name| names_test(entry, name)));
}
