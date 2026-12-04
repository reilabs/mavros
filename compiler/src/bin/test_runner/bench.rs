//! The compile benchmark: every test compiled on each field, one at a time, with the time of each
//! phase, the shape of the R1CS it produces, and the time of generating its witness.
//!
//! A child compiles one test as the `mavros` CLI does and reports `BENCH:<key>=<value>` lines. The
//! parent compiles a fast test several times and keeps each phase's shortest time, and appends one
//! row per test and field to a CSV table, so a run that stops can be resumed.

use std::time::{Duration, Instant};

use super::*;

/// The phases of a compilation, in order. Each is a time column of the table, in microseconds.
pub(crate) const BENCH_PHASES: &[&str] = &[
    // Loading and parsing the package, and creating its driver.
    "project",
    // The Noir frontend, and the lowering of its monomorphized AST.
    "frontend",
    "struct_access",
    "monomorphize",
    "spill_witness",
    "r1cs",
    "bytecode",
];

/// What a child reports of the R1CS it generated and the bytecode it compiled, in table order.
pub(crate) const BENCH_SIZES: &[&str] = &[
    "rows",
    "rows_algebraic",
    "rows_tables",
    "rows_lookups",
    "cols",
    "cols_algebraic",
    "cols_multiplicities",
    "cols_challenges",
    "cols_tables",
    "cols_lookups",
    "logup_repetitions",
    "nnz_a",
    "nnz_b",
    "nnz_c",
    "bytecode_bytes",
];

/// A program that took at least this long to compile and to generate its witness is not run
/// again: run-to-run noise is small beside it.
const RERUN_BELOW: Duration = Duration::from_secs(30);

// ── Child ─────────────────────────────────────────────────────────────

pub(crate) fn bench_single(root: PathBuf, field: FieldId) {
    let _ = match field {
        FieldId::Bn254 => bench_single_in::<Bn254>(root),
        FieldId::Goldilocks => bench_single_in::<Goldilocks>(root),
    };
}

/// Runs `phase` and reports the time it took, or that it failed and with which error.
fn timed<T, E: std::fmt::Debug>(name: &str, phase: impl FnOnce() -> Result<T, E>) -> Option<T> {
    let start = Instant::now();
    let result = phase();
    let micros = start.elapsed().as_micros();
    match result {
        Ok(value) => {
            emit(&format!("BENCH:t_{name}={micros}"));
            Some(value)
        }
        Err(error) => {
            let error = format!("{error:?}");
            eprintln!("{name} failed: {error}");
            // The error's variant names it well enough for the table.
            let kind: String = error
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            emit(&format!("BENCH:failed={name}"));
            emit(&format!("BENCH:error={kind}"));
            None
        }
    }
}

/// Compiles the package at `root` over `F` as the `mavros` CLI does, phase by phase.
fn bench_single_in<F: MavrosField>(root: PathBuf) -> Option<()> {
    let mut driver = timed("project", || {
        Project::new(root).map(|project| Driver::new(project, false))
    })?;
    timed("frontend", || driver.run_noir_compiler(F::CONFIG))?;
    timed("struct_access", || driver.make_struct_access_static())?;
    timed("monomorphize", || driver.monomorphize())?;
    timed("spill_witness", || driver.spill_witness())?;
    let r1cs = timed("r1cs", || driver.generate_r1cs::<F>())?;

    let rows = &r1cs.constraints_layout;
    let cols = &r1cs.witness_layout;
    let nonzeros = |terms: fn(&mavros_artifacts::R1C<F>) -> &[(usize, F)]| -> usize {
        r1cs.constraints
            .iter()
            .map(|row| {
                terms(row)
                    .iter()
                    .filter(|(_, coefficient)| *coefficient != F::ZERO)
                    .count()
            })
            .sum()
    };
    for (key, value) in [
        ("rows", r1cs.constraints.len()),
        ("rows_algebraic", rows.algebraic_size),
        ("rows_tables", rows.tables_data_size),
        ("rows_lookups", rows.lookups_data_size),
        ("cols", cols.size()),
        ("cols_algebraic", cols.algebraic_size),
        ("cols_multiplicities", cols.multiplicities_size),
        ("cols_challenges", cols.challenges_size),
        ("cols_tables", cols.tables_data_size),
        ("cols_lookups", cols.lookups_data_size),
        ("logup_repetitions", cols.logup_repetitions),
        ("nnz_a", nonzeros(|row| &row.a)),
        ("nnz_b", nonzeros(|row| &row.b)),
        ("nnz_c", nonzeros(|row| &row.c)),
    ] {
        emit(&format!("BENCH:{key}={value}"));
    }

    let artifact = timed("bytecode", || {
        driver.compile_bytecode_artifact(CodeGenOptions::default())
    })?;
    emit(&format!(
        "BENCH:bytecode_bytes={}",
        artifact.binary.len() * 8
    ));
    emit("BENCH:done=1");

    // Witness generation on the package's own inputs, which no compile time counts.
    let Ok((params, _)) = api::read_prover_inputs::<F>(driver.package_root(), driver.abi()) else {
        emit("BENCH:witgen=no_inputs");
        return Some(());
    };
    let mut binary = artifact.binary;
    let start = Instant::now();
    let result = api::run_witgen_from_binary(&mut binary, &r1cs, &params, artifact.debug_info);
    let micros = start.elapsed().as_micros();
    match result {
        Ok(_) => {
            emit(&format!("BENCH:t_witgen={micros}"));
            emit("BENCH:witgen=ok");
        }
        Err(error) => {
            eprintln!("witgen failed: {error}");
            emit("BENCH:witgen=fail");
        }
    }
    Some(())
}

// ── Parent ────────────────────────────────────────────────────────────

/// What `--bench <output.csv>` was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BenchArgs {
    /// The table, one row per test and field. The times of every run go next to it.
    pub(crate) output: PathBuf,
    pub(crate) fields: Vec<FieldId>,
    pub(crate) only: Vec<String>,
    /// How many times a fast program is compiled.
    pub(crate) runs: usize,
    /// How long one compilation may take.
    pub(crate) timeout: Duration,
}

impl BenchArgs {
    /// # Panics
    ///
    /// On an argument the benchmark does not take, or a flag missing its value.
    pub(crate) fn parse(args: &[String]) -> Self {
        let number = |flag: &str, default: u64| -> u64 {
            let Some(index) = args.iter().position(|arg| arg == flag) else {
                return default;
            };
            args.get(index + 1)
                .and_then(|value| value.parse().ok())
                .filter(|value| *value >= 1)
                .unwrap_or_else(|| panic!("{flag} requires a positive integer"))
        };
        let mut rest = args.iter().skip(3);
        while let Some(arg) = rest.next() {
            assert!(
                ["--field", "--only", "--runs", "--timeout"].contains(&arg.as_str()),
                "unknown argument {arg:?}: --bench takes --field, --only, --runs and --timeout"
            );
            assert!(rest.next().is_some(), "{arg} requires a value");
        }
        Self {
            output: PathBuf::from(&args[2]),
            fields: parse_fields_arg(args),
            only: parse_only_args(args),
            runs: number("--runs", 3) as usize,
            timeout: Duration::from_secs(number("--timeout", 1800)),
        }
    }
}

/// What one child reported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BenchRun {
    /// The `BENCH:` values by key.
    values: HashMap<String, String>,
    /// Whether the child was stopped for taking too long.
    timed_out: bool,
}

impl BenchRun {
    pub(crate) fn parse(lines: &[String], timed_out: bool) -> Self {
        let values = lines
            .iter()
            .filter_map(|line| line.strip_prefix("BENCH:")?.split_once('='))
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        Self { values, timed_out }
    }

    fn value(&self, key: &str) -> &str {
        self.values.get(key).map_or("", String::as_str)
    }

    /// The microseconds `phase` took, if it finished.
    fn micros(&self, phase: &str) -> Option<u128> {
        self.values.get(&format!("t_{phase}"))?.parse().ok()
    }

    /// The microseconds every phase took together, if all finished.
    fn total(&self) -> Option<u128> {
        BENCH_PHASES.iter().map(|phase| self.micros(phase)).sum()
    }

    /// How the compilation ended: `ok`, `fail` for a phase that returned an error, `timeout`, or
    /// `crash` for a child that ended in the middle of a phase.
    pub(crate) fn status(&self) -> &'static str {
        if self.values.contains_key("done") {
            "ok"
        } else if self.timed_out {
            "timeout"
        } else if self.values.contains_key("failed") {
            "fail"
        } else {
            "crash"
        }
    }

    /// How witness generation ended after a compilation that is `ok`: `ok`, `fail` for a trap,
    /// `no_inputs` for a package whose inputs cannot be read, `timeout` or `crash`.
    pub(crate) fn witgen_status(&self) -> &str {
        match self.values.get("witgen") {
            _ if self.status() != "ok" => "",
            Some(status) => status,
            None if self.timed_out => "timeout",
            None => "crash",
        }
    }

    /// The phase that did not finish, or nothing for a run that is `ok`.
    fn failed_phase(&self) -> &str {
        match self.status() {
            "ok" => "",
            "fail" => self.value("failed"),
            _ => BENCH_PHASES
                .iter()
                .find(|phase| self.micros(phase).is_none())
                .copied()
                .unwrap_or(""),
        }
    }
}

/// The table's columns.
pub(crate) fn bench_header() -> Vec<String> {
    ["test", "field", "status", "failed_phase", "error", "runs"]
        .into_iter()
        .map(str::to_string)
        .chain(BENCH_PHASES.iter().map(|phase| format!("t_{phase}_us")))
        .chain(["t_total_us", "witgen", "t_witgen_us"].map(str::to_string))
        .chain(BENCH_SIZES.iter().map(|size| size.to_string()))
        .collect()
}

/// The columns of the table of every run.
fn bench_runs_header() -> Vec<String> {
    ["test", "field", "run", "status"]
        .into_iter()
        .map(str::to_string)
        .chain(BENCH_PHASES.iter().map(|phase| format!("t_{phase}_us")))
        .chain(["witgen", "t_witgen_us"].map(str::to_string))
        .collect()
}

/// The table row of a test compiled on `field` in `runs`, the first of which decides its status.
/// Each phase's time is the shortest among the runs that are `ok`, as are the total and the time
/// of witness generation.
///
/// # Panics
///
/// If `runs` is empty.
pub(crate) fn bench_row(test: &str, field: FieldId, runs: &[BenchRun]) -> Vec<String> {
    let first = &runs[0];
    let counted: Vec<&BenchRun> = if first.status() == "ok" {
        runs.iter().filter(|run| run.status() == "ok").collect()
    } else {
        vec![first]
    };
    let shortest = |time: &dyn Fn(&BenchRun) -> Option<u128>| {
        counted
            .iter()
            .filter_map(|run| time(run))
            .min()
            .map_or(String::new(), |micros| micros.to_string())
    };
    [test, field.name(), first.status(), first.failed_phase()]
        .into_iter()
        .map(str::to_string)
        .chain([first.value("error").to_string(), counted.len().to_string()])
        .chain(
            BENCH_PHASES
                .iter()
                .map(|phase| shortest(&|run| run.micros(phase))),
        )
        .chain([
            shortest(&BenchRun::total),
            first.witgen_status().to_string(),
            shortest(&|run| run.micros("witgen")),
        ])
        .chain(BENCH_SIZES.iter().map(|size| first.value(size).to_string()))
        .collect()
}

/// The table row of a test the corpus does not run on `field`, for the reason `status` names.
fn bench_skipped_row(test: &str, field: FieldId, status: &str) -> Vec<String> {
    let mut row = vec![String::new(); bench_header().len()];
    row[0] = test.to_string();
    row[1] = field.name().to_string();
    row[2] = status.to_string();
    row
}

fn csv_line(cells: &[String]) -> String {
    let cells: Vec<String> = cells.iter().map(|cell| cell.replace(',', ";")).collect();
    format!("{}\n", cells.join(","))
}

/// The path next to `output` whose name ends in `suffix` in place of the extension.
fn beside(output: &Path, suffix: &str) -> PathBuf {
    let stem = output.file_stem().unwrap_or_default().to_string_lossy();
    output.with_file_name(format!("{stem}{suffix}"))
}

/// Opens the table at `path` to append to, writing `header` to a new one, and returns the tests
/// and fields the rows it already has name.
///
/// # Panics
///
/// If the table has other columns, as one from another version of the benchmark does.
fn open_table(path: &Path, header: &[String]) -> (fs::File, HashSet<(String, String)>) {
    let existing = fs::read_to_string(path).unwrap_or_default();
    let mut lines = existing.lines();
    let mut done = HashSet::default();
    if let Some(first) = lines.next() {
        assert_eq!(
            first,
            csv_line(header).trim_end(),
            "{} has other columns: move it away to start a new table",
            path.display()
        );
        done.extend(lines.filter_map(|line| {
            let mut cells = line.split(',');
            Some((cells.next()?.to_string(), cells.next()?.to_string()))
        }));
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|error| panic!("Cannot open {}: {error}", path.display()));
    if existing.is_empty() {
        file.write_all(csv_line(header).as_bytes())
            .expect("Cannot write the table's header");
    }
    (file, done)
}

/// Compiles the test at `path` on `field` in a child, which is stopped after `timeout`.
fn run_bench_child(
    exe: &Path,
    path: &Path,
    field: FieldId,
    timeout: Duration,
    log: &fs::File,
) -> BenchRun {
    let mut child = Command::new(exe)
        .arg("--bench-single")
        .arg(path)
        .args(["--field", field.name()])
        .stdout(Stdio::piped())
        .stderr(log.try_clone().expect("Cannot share the log"))
        .spawn()
        .expect("Failed to spawn child");
    let stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
            .collect::<Vec<String>>()
    });
    let deadline = Instant::now() + timeout;
    let timed_out = loop {
        match child.try_wait().expect("Cannot wait for the child") {
            Some(_) => break false,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break true;
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    BenchRun::parse(&reader.join().expect("the reader panicked"), timed_out)
}

/// Compiles every test on each field, one at a time, and appends each one's row to the table.
/// A test and field the table already has is left alone, so a stopped run resumes.
pub(crate) fn run_bench(args: &BenchArgs) {
    let (mut entries, expected_failures) = discover_tests();
    select_tests(&mut entries, &args.only);

    let (mut table, done) = open_table(&args.output, &bench_header());
    let (mut runs_table, _) = open_table(&beside(&args.output, "-runs.csv"), &bench_runs_header());
    let log_path = beside(&args.output, ".log");
    let mut log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .unwrap_or_else(|error| panic!("Cannot open {}: {error}", log_path.display()));

    let exe = env::current_exe().expect("Cannot determine own exe path");
    let total = entries.len() * args.fields.len();
    let mut count = 0;
    for entry in &entries {
        // A driver leaves its dumps in the package; only those this run brought are removed.
        let debug_dir = entry.path.join("mavros_debug");
        let had_debug_dir = debug_dir.exists();
        for &field in &args.fields {
            count += 1;
            let test = entry.display_name.as_str();
            if done.contains(&(test.to_string(), field.name().to_string())) {
                continue;
            }
            let row = if expected_failure_on(&expected_failures, entry, field).is_some() {
                bench_skipped_row(test, field, "expected_failure")
            } else if is_ignored_test(entry, DEFAULT_IGNORED_TESTS) {
                bench_skipped_row(test, field, "ignored")
            } else {
                let mut runs: Vec<BenchRun> = Vec::new();
                loop {
                    let _ = writeln!(log, "=== {test} [{}] run {}", field.name(), runs.len() + 1);
                    let run = run_bench_child(&exe, &entry.path, field, args.timeout, &log);
                    let mut cells = vec![
                        test.to_string(),
                        field.name().to_string(),
                        (runs.len() + 1).to_string(),
                        run.status().to_string(),
                    ];
                    let micros = |phase: &str| {
                        run.micros(phase)
                            .map_or(String::new(), |micros| micros.to_string())
                    };
                    cells.extend(BENCH_PHASES.iter().map(|phase| micros(phase)));
                    cells.extend([run.witgen_status().to_string(), micros("witgen")]);
                    runs_table
                        .write_all(csv_line(&cells).as_bytes())
                        .expect("Cannot write a run");
                    runs.push(run);
                    let first = &runs[0];
                    let fast = first.total().is_some_and(|micros| {
                        micros + first.micros("witgen").unwrap_or(0) < RERUN_BELOW.as_micros()
                    });
                    if first.status() != "ok" || !fast || runs.len() >= args.runs {
                        break;
                    }
                }
                bench_row(test, field, &runs)
            };
            table
                .write_all(csv_line(&row).as_bytes())
                .expect("Cannot write a row");
            let total_micros = row[6 + BENCH_PHASES.len()].parse::<u128>().ok();
            eprintln!(
                "[{count}/{total}] {test} [{}] {}{}",
                field.name(),
                row[2],
                total_micros.map_or(String::new(), |micros| format!(" {} ms", micros / 1000))
            );
        }
        if !had_debug_dir {
            let _ = fs::remove_dir_all(&debug_dir);
        }
    }
    eprintln!("Wrote {}", args.output.display());
}
