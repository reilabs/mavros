use super::*;

fn lines(input: &[&str]) -> Vec<String> {
    input.iter().map(|line| line.to_string()).collect()
}

#[test]
fn corpus_field_selection_defaults_to_every_field() {
    assert_eq!(parse_fields_arg(&lines(&["test-runner"])), FieldId::ALL);
    for field in FieldId::ALL {
        assert_eq!(
            parse_fields_arg(&lines(&["test-runner", "--field", field.name()])),
            vec![field]
        );
    }
}

#[test]
fn determinism_tests_skip_the_field_selector() {
    let args = lines(&[
        "test-runner",
        "--check-determinism",
        "--field",
        "goldilocks",
        "--runs",
        "2",
        "sha256",
    ]);
    assert_eq!(parse_determinism_tests(&args), ["sha256"]);
    assert_eq!(parse_field_arg(&args), Some(FieldId::Goldilocks));
}

#[test]
fn separate_field_reports_merge_to_the_combined_report() {
    let mut results = Vec::new();
    for name in ["suite/z", "suite/a"] {
        for field in FieldId::ALL {
            let mut result = parse_child_output(
                name,
                field,
                TestExpectation::ExecutionSuccess,
                &lines(&[
                    "START:COMPILED",
                    "END:COMPILED:ok",
                    "START:R1CS",
                    "END:R1CS:ok:10:20",
                    "START:COMPILE",
                    "END:COMPILE:ok:30:40",
                    "START:WITGEN_RUN",
                    "END:WITGEN_RUN:error",
                    "START:AD_RUN",
                    "START:WASM_COMPILE",
                    "END:WASM_COMPILE:ok:50:60",
                ]),
            );
            result
                .steps
                .insert("AD_CORRECT".into(), Status::NotApplicable);
            results.push(result);
        }
    }
    let expected = render_markdown(&results);
    // One report per field. Every report after the first lists its rows reversed, which checks
    // that the merge takes the row order of the first report.
    let mut by_field: Vec<Vec<_>> = FieldId::ALL.map(|_| Vec::new()).into();
    for result in results {
        let index = FieldId::ALL
            .iter()
            .position(|&field| field == result.field)
            .unwrap();
        by_field[index].push(result);
    }
    let reports: Vec<String> = FieldId::ALL
        .into_iter()
        .zip(by_field)
        .enumerate()
        .map(|(index, (field, mut rows))| {
            if index > 0 {
                rows.reverse();
            }
            let report = render_markdown(&rows);
            for other in FieldId::ALL.into_iter().filter(|&other| other != field) {
                assert!(!report.contains(&format!("{} success rate", other.name())));
            }
            report
        })
        .collect();
    assert_eq!(merge_status_reports(&reports).unwrap(), expected);
}

#[test]
fn merging_refuses_incomplete_or_ambiguous_field_reports() {
    let bn254 = single_row_status("suite/test", "✅");
    let goldilocks = bn254.replace("bn254", "goldilocks");
    let bls12_381 = bn254.replace("bn254", "bls12_381");
    // Every field's report, with the Goldilocks one replaced.
    let with = |goldilocks: String| [bn254.clone(), goldilocks, bls12_381.clone()];
    assert!(merge_status_reports(&with(goldilocks.clone())).is_ok());
    assert!(merge_status_reports(&[]).is_err());
    assert!(merge_status_reports(&[bn254.clone()]).is_err());
    assert!(merge_status_reports(&[bn254.clone(), goldilocks.clone()]).is_err());
    assert!(merge_status_reports(&with(bn254.clone())).is_err());
    assert!(merge_status_reports(&with(goldilocks.replace("suite/test", "other"))).is_err());
    assert!(merge_status_reports(&with(goldilocks.replace("✅", "unknown"))).is_err());
    let unknown =
        merge_status_reports(&with(goldilocks.replace("goldilocks", "babybear"))).unwrap_err();
    assert!(unknown.contains("unsupported report field"), "{unknown}");
    let duplicate = format!("{goldilocks}{}\n", goldilocks.lines().nth(2).unwrap());
    assert!(merge_status_reports(&with(duplicate)).is_err());
    let mixed = format!("{goldilocks}{}\n", bn254.lines().nth(2).unwrap());
    assert!(merge_status_reports(&with(mixed)).is_err());
}

#[test]
fn fields_have_independent_rates_and_round_trip_without_collisions() {
    let mut bn254 = ignored_test_result("same/test", FieldId::Bn254);
    bn254
        .steps
        .values_mut()
        .for_each(|status| *status = Status::Pass);
    let mut goldilocks = ignored_test_result("same/test", FieldId::Goldilocks);
    goldilocks.steps.insert("COMPILED".into(), Status::Fail);
    let ignored = ignored_test_result("ignored/test", FieldId::Goldilocks);
    let results = [bn254, goldilocks, ignored];
    assert_eq!(success_counts(&results, FieldId::Bn254), (16, 16));
    assert_eq!(success_counts(&results, FieldId::Goldilocks), (0, 16));
    let markdown = render_markdown(&results);
    assert!(markdown.contains("bn254 success rate: 100.0%"));
    assert!(markdown.contains("goldilocks success rate: 0.0%"));
    let table = parse_status_content(&markdown);
    assert_eq!(table.rows.len(), 3);
    assert_eq!(table.rows[0].field, "bn254");
    assert_eq!(table.rows[1].field, "goldilocks");
    assert_eq!(table.rows[0].name, table.rows[1].name);
}

#[test]
fn regression_checks_match_fields_and_accept_legacy_bn254_baselines() {
    let baseline = tempfile::NamedTempFile::new().unwrap();
    let current = tempfile::NamedTempFile::new().unwrap();
    let bn_pass = single_row_status("same/test", "✅");
    let gold_pass = bn_pass.replace("bn254", "goldilocks");
    let gold_fail = single_row_status("same/test", "❌").replace("bn254", "goldilocks");
    let append_row =
        |table: &str, other: &str| format!("{table}{}\n", other.lines().nth(2).unwrap());
    fs::write(baseline.path(), append_row(&bn_pass, &gold_fail)).unwrap();
    // Reversing the row order must not compare Goldilocks failures against BN254 passes.
    fs::write(current.path(), append_row(&gold_fail, &bn_pass)).unwrap();
    assert_eq!(check_regression(baseline.path(), current.path()), 0);
    fs::write(baseline.path(), append_row(&bn_pass, &gold_pass)).unwrap();
    assert_eq!(check_regression(baseline.path(), current.path()), 1);
    let legacy: String = bn_pass
        .lines()
        .map(|line| {
            let mut cells = markdown_cells(line);
            cells.pop();
            format!("| {} |\n", cells.join(" | "))
        })
        .collect();
    fs::write(baseline.path(), legacy).unwrap();
    assert_eq!(check_regression(baseline.path(), current.path()), 0);
}

#[test]
fn host_failure_fixtures_accept_only_their_intended_rejection() {
    for (name, expected_kind) in [
        ("prover_file_missing", "input-error"),
        ("prover_missing_param", "input-error"),
        ("return_wrong_value", "return-mismatch"),
    ] {
        let display_name = format!("noir_failure_tests/{name}");
        let mut entries = vec![TestEntry {
            path: PathBuf::from(&display_name),
            fixture_name: display_name.clone(),
            display_name: display_name.clone(),
            expectation: TestExpectation::ExecutionFailure,
        }];
        apply_test_expectation_overrides(&mut entries);
        let expectation = entries[0].expectation;
        assert_ne!(expectation, TestExpectation::ExecutionFailure);
        for kind in ["input-error", "return-mismatch", "error", "fail", "ok"] {
            let result = parse_child_output(
                &display_name,
                FieldId::Bn254,
                expectation,
                &lines(&[
                    "START:COMPILED",
                    "END:COMPILED:ok",
                    "START:WITGEN_RUN",
                    &format!("END:WITGEN_RUN:{kind}"),
                    "START:WITGEN_WASM_RUN",
                    &format!("END:WITGEN_WASM_RUN:{kind}"),
                ]),
            );
            let status = if kind == expected_kind {
                Status::Pass
            } else {
                Status::Fail
            };
            assert_eq!(result.steps["WITGEN_RUN"], status, "{name}: {kind}");
            assert_eq!(result.steps["WITGEN_WASM_RUN"], status, "{name}: {kind}");
            assert_eq!(result.steps["AD_RUN"], Status::NotApplicable);
        }
        let rejected = parse_child_output(
            &display_name,
            FieldId::Bn254,
            expectation,
            &lines(&["START:COMPILED", "END:COMPILED:reject"]),
        );
        assert_eq!(rejected.steps["COMPILED"], Status::Fail);
        let crashed = parse_child_output(
            &display_name,
            FieldId::Bn254,
            expectation,
            &lines(&["START:WITGEN_RUN", "START:WITGEN_WASM_RUN"]),
        );
        assert_eq!(crashed.steps["WITGEN_RUN"], Status::Crash);
        assert_eq!(crashed.steps["WITGEN_WASM_RUN"], Status::Crash);
    }
}

/// A fixture expected to trap passes on a trap only: a crash of the VM or of the host stays a
/// crash, where an expected execution failure takes either.
#[test]
fn an_expected_trap_is_not_satisfied_by_a_crash() {
    for (expectation, crash) in [
        (TestExpectation::WitgenTrap, Status::Crash),
        (TestExpectation::ExecutionFailure, Status::Pass),
    ] {
        let trapped = parse_child_output(
            "trap",
            FieldId::Bn254,
            expectation,
            &lines(&["START:WITGEN_RUN", "END:WITGEN_RUN:fail"]),
        );
        assert_eq!(trapped.steps["WITGEN_RUN"], Status::Pass, "{expectation:?}");
        let ran = parse_child_output(
            "trap",
            FieldId::Bn254,
            expectation,
            &lines(&["START:WITGEN_RUN", "END:WITGEN_RUN:ok"]),
        );
        assert_eq!(ran.steps["WITGEN_RUN"], Status::Fail, "{expectation:?}");
        let crashed = parse_child_output(
            "trap",
            FieldId::Bn254,
            expectation,
            &lines(&["START:WITGEN_RUN", "START:WITGEN_WASM_RUN"]),
        );
        assert_eq!(crashed.steps["WITGEN_RUN"], crash, "{expectation:?}");
        assert_eq!(crashed.steps["WITGEN_WASM_RUN"], crash, "{expectation:?}");
    }
}

#[test]
fn input_errors_do_not_satisfy_expected_runtime_failures() {
    for kind in ["error", "input-error", "return-mismatch"] {
        let result = parse_child_output(
            "invalid_input",
            FieldId::Bn254,
            TestExpectation::ExecutionFailure,
            &lines(&["START:WITGEN_RUN", &format!("END:WITGEN_RUN:{kind}")]),
        );
        assert_eq!(result.steps["WITGEN_RUN"], Status::Fail);
    }
}

#[test]
fn frontend_field_selection_reaches_the_noir_compiler() {
    fn run<F: MavrosField>() {
        let tmp = tempfile::tempdir().unwrap();
        fs::create_dir(tmp.path().join("src")).unwrap();
        fs::write(
            tmp.path().join("Nargo.toml"),
            "[package]\nname = 'field_test'\ntype = 'bin'\nauthors = []\n",
        )
        .unwrap();
        let modulus_minus_one = match F::ID {
            FieldId::Bn254 => {
                "21888242871839275222246405745257275088548364400416034343698204186575808495616"
            }
            FieldId::Goldilocks => "18446744069414584320",
            FieldId::Bls12381 => {
                "52435875175126190479447740508185965837690552500527637822603658699938581184512"
            }
        };
        fs::write(
            tmp.path().join("src/main.nr"),
            format!(
                "fn main() {{ let x: Field = -1; assert(x == {modulus_minus_one}); \
             let wide: u256 = 0xffffffffffffffffffffffffffffffff; \
             assert(wide + 1 == 0x100000000000000000000000000000000); }}"
            ),
        )
        .unwrap();
        let mut run = run_single_vm::<F>(tmp.path().to_path_buf(), false, None, false).unwrap();
        let r1cs = run.r1cs.as_ref().expect("R1CS generation must succeed");
        let artifact = run
            .driver
            .compile_bytecode_artifact(CodeGenOptions {
                check_constraints: true,
                include_debug_info: false,
            })
            .unwrap();
        let result = interpreter::run::<F>(
            &artifact.binary,
            r1cs.witness_layout,
            r1cs.constraints_layout,
            &[],
            None,
        )
        .unwrap();
        assert!(r1cs.check_witgen_output(
            &result.out_wit_pre_comm,
            &result.out_wit_post_comm,
            &result.out_a,
            &result.out_b,
            &result.out_c
        ));
    }
    mavros_artifacts::for_each_field!(|F| run::<F>());
}

#[test]
#[should_panic(expected = "--run-single requires --field, one of bn254, goldilocks, bls12_381")]
fn a_child_without_a_field_is_refused() {
    ChildArgs::parse(&lines(&["runner", "--run-single", "suite/fixture"]));
}

#[test]
fn a_determinism_check_fails_when_any_field_fails() {
    assert_eq!(first_failure([0, 0]), 0);
    assert_eq!(first_failure([0, 1]), 1);
    assert_eq!(first_failure([1, 0]), 1);
    assert_eq!(first_failure([]), 0);
}

/// The text a fixture expects reaches its child, which is told to expect a failure; a fixture
/// expected to succeed passes neither.
#[test]
fn an_expected_error_reaches_the_child() {
    let path = Path::new("suite/fixture");
    let options = ChildOptions {
        analyze: true,
        skip_wasm: false,
    };
    let parsed = |field, expectation| {
        let args: Vec<String> = std::iter::once("runner".to_string())
            .chain(
                child_args(path, field, expectation, options)
                    .iter()
                    .map(|arg| arg.to_string_lossy().into_owned()),
            )
            .collect();
        let child = ChildArgs::parse(&args).unwrap();
        assert_eq!((child.path.as_path(), child.field), (path, field));
        assert_eq!(child.options, options);
        (
            child.expect_failure,
            child.expected_error.map(str::to_string),
        )
    };
    for field in FieldId::ALL {
        assert_eq!(
            parsed(field, TestExpectation::CompileRejection(DATA_BUS_REFUSAL)),
            (true, Some(DATA_BUS_REFUSAL.to_string()))
        );
        assert_eq!(
            parsed(field, TestExpectation::ExecutionSuccess),
            (false, None)
        );
    }
}

/// The child holds a refusal to the text its fixture expects, on every field: the frontend's
/// data bus refusal is a `reject` with its text and a `fail` with any other.
#[test]
fn a_child_holds_a_refusal_to_its_expected_error() {
    fn outcomes<F: MavrosField>() -> [&'static str; 2] {
        let tmp = tempfile::tempdir().unwrap();
        fs::create_dir(tmp.path().join("src")).unwrap();
        fs::write(
            tmp.path().join("Nargo.toml"),
            "[package]\nname = 'data_bus'\ntype = 'bin'\nauthors = []\n",
        )
        .unwrap();
        fs::write(
            tmp.path().join("src/main.nr"),
            "fn main(x: call_data(0) u32) -> return_data u32 { x }\n",
        )
        .unwrap();
        let mut driver = Driver::new(Project::new(tmp.path().to_path_buf()).unwrap(), false);
        let result = driver.run_noir_compiler(F::CONFIG);
        [Some(DATA_BUS_REFUSAL), Some("another refusal")]
            .map(|expected| compile_outcome(F::ID, &result, expected))
    }
    let outcomes = mavros_artifacts::for_each_field!(|F| (F::ID, outcomes::<F>()));
    for (field, outcome) in outcomes {
        assert_eq!(outcome, ["reject", "fail"], "{field}");
    }
}

fn write_discovery_workspace(base: &Path, name: &str) -> PathBuf {
    let root = base.join(name);
    fs::create_dir_all(&root).unwrap();
    fs::write(
        root.join("Nargo.toml"),
        "[workspace]\nmembers = ['crates/a', 'crates/b', 'lib']\n",
    )
    .unwrap();
    for (member, name, kind) in [
        ("crates/a", "a", "bin"),
        ("crates/b", "b", "bin"),
        ("lib", "shared", "lib"),
    ] {
        let dir = root.join(member);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Nargo.toml"),
            format!("[package]\nname = '{name}'\ntype = '{kind}'\nauthors = []\n"),
        )
        .unwrap();
        let source = if kind == "bin" { "main.nr" } else { "lib.nr" };
        fs::write(dir.join("src").join(source), "fn main() {}\n").unwrap();
    }
    root
}

#[test]
fn workspace_discovery_reports_binary_members_and_honors_default() {
    let tmp = tempfile::tempdir().unwrap();
    let root = write_discovery_workspace(tmp.path(), "workspace");
    let discover = || collect_test_dirs(tmp.path(), "tests/", TestExpectation::ExecutionSuccess);
    let entries = discover();
    assert_eq!(
        entries
            .iter()
            .map(|e| e.display_name.as_str())
            .collect::<Vec<_>>(),
        ["tests/workspace/crates/a", "tests/workspace/crates/b"]
    );
    assert_eq!(
        entries[0].path,
        fs::canonicalize(root.join("crates/a")).unwrap()
    );
    assert!(
        entries
            .iter()
            .all(|e| e.expectation == TestExpectation::ExecutionSuccess)
    );

    fs::write(
        root.join("Nargo.toml"),
        "[workspace]\nmembers = ['crates/a', 'crates/b', 'lib']\ndefault-member = 'crates/b'\n",
    )
    .unwrap();
    let entries = discover();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].display_name, "tests/workspace/crates/b");

    // Ordinary packages use their directory names; invalid manifests produce test entries.
    let entries = collect_test_dirs(
        &root.join("crates"),
        "tests/",
        TestExpectation::ExecutionSuccess,
    );
    assert_eq!(
        entries
            .iter()
            .map(|e| e.display_name.as_str())
            .collect::<Vec<_>>(),
        ["tests/a", "tests/b"]
    );
    fs::write(root.join("Nargo.toml"), "invalid manifest").unwrap();
    let entries = discover();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].display_name, "tests/workspace");
}

#[test]
fn workspace_discovery_assigns_mixed_member_expectations() {
    let tmp = tempfile::tempdir().unwrap();
    write_discovery_workspace(tmp.path(), "workspace_fail");
    let mut entries = collect_test_dirs(
        tmp.path(),
        "noir/test_programs/execution_failure/",
        TestExpectation::ExecutionFailure,
    );
    // The parent applies suite-specific expectations after discovery.
    assert!(
        entries
            .iter()
            .all(|e| e.expectation == TestExpectation::ExecutionFailure)
    );
    apply_test_expectation_overrides(&mut entries);
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0].display_name,
        "noir/test_programs/execution_failure/workspace_fail/crates/a"
    );
    assert_eq!(entries[0].expectation, TestExpectation::ExecutionFailure);
    assert_eq!(
        entries[1].display_name,
        "noir/test_programs/execution_failure/workspace_fail/crates/b"
    );
    assert_eq!(entries[1].expectation, TestExpectation::ExecutionSuccess);
    // The passing-member exception belongs only to this specific upstream fixture.
    let mut entries = collect_test_dirs(tmp.path(), "local/", TestExpectation::ExecutionFailure);
    apply_test_expectation_overrides(&mut entries);
    assert!(
        entries
            .iter()
            .all(|e| e.expectation == TestExpectation::ExecutionFailure)
    );
}

/// A frontend error whose diagnostics are `errors`, each with `note`, and a warning saying
/// `warning`.
fn frontend_error(errors: &[&str], note: &str, warning: &str) -> DriverError {
    use noirc_errors::reporter::{CustomDiagnostic, DiagnosticKind};

    let mut diagnostics: Vec<_> = errors
        .iter()
        .map(|message| {
            let mut diagnostic = CustomDiagnostic::from_message(message, fm::FileId::dummy());
            diagnostic.add_note(note.to_string());
            diagnostic
        })
        .collect();
    diagnostics.push(CustomDiagnostic {
        kind: DiagnosticKind::Warning,
        ..CustomDiagnostic::from_message(warning, fm::FileId::dummy())
    });
    let rendered = errors
        .iter()
        .chain([&warning])
        .map(|message| format!("{message}\n  = {note}"))
        .collect();
    DriverError::NoirCompilerError {
        diagnostics,
        rendered,
    }
}

/// Without an expected text a frontend refusal counts on bn254 only: off bn254 it can mean a
/// missing builtin.
#[test]
fn an_unnamed_frontend_refusal_counts_on_bn254_only() {
    let error = frontend_error(
        &["break is only allowed in unconstrained functions"],
        "",
        "",
    );
    assert!(frontend_rejection_expected(FieldId::Bn254, &error, None));
    assert!(!frontend_rejection_expected(
        FieldId::Goldilocks,
        &error,
        None
    ));
}

/// An expected text holds a frontend refusal to it on every field, and it must be said by an
/// error: a warning or another error saying something else does not count.
#[test]
fn a_compile_rejection_text_holds_a_frontend_refusal_on_every_field() {
    let refused = frontend_error(
        &["call_data(0) is not supported"],
        "A program's inputs and return are read as bytes, so the data bus is not supported",
        "unused variable",
    );
    let warned = frontend_error(
        &["break is only allowed in unconstrained functions"],
        "",
        "the data bus is not supported here",
    );
    for field in FieldId::ALL {
        assert!(frontend_rejection_expected(
            field,
            &refused,
            Some(DATA_BUS_REFUSAL)
        ));
        assert!(
            !frontend_rejection_expected(field, &warned, Some(DATA_BUS_REFUSAL)),
            "a warning saying the text does not make the refusal expected"
        );
    }
}

/// A Mavros refusal with an expected text is held to it. Without one, a statically false
/// assertion is an expected failure, and a lowering refusal is an unsupported program.
#[test]
fn a_mavros_refusal_is_expected_only_as_its_fixture_says() {
    use mavros_compiler::compiler::{diagnostic::Diagnostic, ssa::SourceLocation};

    let refusal = |message: &str| {
        DriverError::LoweringRefused(vec![Diagnostic::error(
            message,
            SourceLocation::synthetic("fixture"),
        )])
    };
    let refused = refusal("the `Field` literal 2^64 does not fit the field");
    let assertion = DriverError::AssertConstantFailed(vec![SourceLocation::synthetic("fixture")]);

    assert!(!mavros_rejection_expected(&refused, None));
    assert!(mavros_rejection_expected(
        &refused,
        Some("does not fit the field")
    ));
    assert!(!mavros_rejection_expected(&refused, Some("something else")));
    assert!(mavros_rejection_expected(&assertion, None));
    assert!(mavros_rejection_expected(
        &assertion,
        Some("value may depend on witness data")
    ));
    assert!(!mavros_rejection_expected(
        &assertion,
        Some("something else")
    ));
}

/// An expected-error file makes its fixture a compile rejection of the file's text, and an
/// empty one is no expectation at all.
#[test]
fn an_expected_error_file_names_a_compile_rejection() {
    let tmp = tempfile::tempdir().unwrap();
    for (name, text) in [("named", "break is only allowed\n"), ("blank", " \n")] {
        let dir = tmp.path().join(name);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Nargo.toml"),
            format!("[package]\nname = \"{name}\"\ntype = \"bin\"\nauthors = []\n"),
        )
        .unwrap();
        fs::write(dir.join("src/main.nr"), "fn main() {}\n").unwrap();
        fs::write(dir.join(EXPECTED_ERROR_FILE), text).unwrap();
    }
    let entries = collect_test_dirs(tmp.path(), "local/", TestExpectation::ExecutionFailure);
    let expectation = |name: &str| {
        entries
            .iter()
            .find(|entry| entry.display_name == format!("local/{name}"))
            .unwrap()
            .expectation
    };
    assert_eq!(
        expectation("named"),
        TestExpectation::CompileRejection("break is only allowed")
    );
    assert_eq!(expectation("blank"), TestExpectation::ExecutionFailure);
}

#[test]
fn workspace_ignore_matches_whole_fixtures_or_individual_members() {
    let tmp = tempfile::tempdir().unwrap();
    write_discovery_workspace(tmp.path(), "workspace");
    write_discovery_workspace(tmp.path(), "workspace_extra");
    let entries = collect_test_dirs(tmp.path(), "tests/", TestExpectation::ExecutionSuccess);
    for ignored in ["workspace", "tests/workspace", "/tests/workspace/"] {
        assert_eq!(
            entries
                .iter()
                .filter(|e| is_ignored_test(e, &[ignored]))
                .count(),
            2
        );
    }
    for ignored in ["workspace/crates/a", "tests/workspace/crates/a"] {
        let ignored_entries: Vec<_> = entries
            .iter()
            .filter(|e| is_ignored_test(e, &[ignored]))
            .collect();
        assert_eq!(ignored_entries.len(), 1);
        assert_eq!(ignored_entries[0].display_name, "tests/workspace/crates/a");
    }
    for ignored in ["work", "space", "", "/"] {
        assert!(!entries.iter().any(|e| is_ignored_test(e, &[ignored])));
    }
}

#[test]
fn only_keeps_the_tests_it_names() {
    let args: Vec<String> = ["runner", "--only", "a", "--jobs", "2", "--only", "b"]
        .map(String::from)
        .to_vec();
    assert_eq!(parse_only_args(&args), ["a", "b"]);
    assert!(parse_only_args(&args[..1]).is_empty());

    let tmp = tempfile::tempdir().unwrap();
    write_discovery_workspace(tmp.path(), "workspace");
    write_discovery_workspace(tmp.path(), "workspace_extra");
    let discover = || collect_test_dirs(tmp.path(), "tests/", TestExpectation::ExecutionSuccess);
    let names = |entries: &[TestEntry]| {
        entries
            .iter()
            .map(|e| e.display_name.clone())
            .collect::<Vec<_>>()
    };

    let mut entries = discover();
    let all = names(&entries);
    select_tests(&mut entries, &[]);
    assert_eq!(names(&entries), all);

    let mut entries = discover();
    select_tests(&mut entries, &["workspace/crates/a".to_string()]);
    assert_eq!(names(&entries), ["tests/workspace/crates/a"]);

    let mut entries = discover();
    select_tests(
        &mut entries,
        &[
            "workspace_extra".to_string(),
            "workspace/crates/b".to_string(),
        ],
    );
    assert_eq!(
        names(&entries),
        [
            "tests/workspace/crates/b",
            "tests/workspace_extra/crates/a",
            "tests/workspace_extra/crates/b"
        ]
    );
}

#[test]
#[should_panic(expected = "--only work: no test has this name")]
fn only_refuses_a_name_that_names_no_test() {
    let tmp = tempfile::tempdir().unwrap();
    write_discovery_workspace(tmp.path(), "workspace");
    let mut entries = collect_test_dirs(tmp.path(), "tests/", TestExpectation::ExecutionSuccess);
    select_tests(&mut entries, &["work".to_string()]);
}

#[test]
fn discovery_keeps_tests_whose_directory_cannot_be_resolved() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("missing");
    let entries = discover_test_packages(
        missing.clone(),
        "tests/missing".into(),
        TestExpectation::ExecutionSuccess,
    );
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].path, missing);
    assert_eq!(entries[0].display_name, "tests/missing");
    assert!(is_ignored_test(&entries[0], &["missing"]));
}

#[test]
fn workspace_discovery_accepts_members_outside_the_test_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let external = write_discovery_workspace(tmp.path(), "external");
    let root = tmp.path().join("suite/workspace");
    fs::create_dir_all(&root).unwrap();
    let member = fs::canonicalize(external.join("crates/a")).unwrap();
    fs::write(
        root.join("Nargo.toml"),
        format!("[workspace]\nmembers = ['{}']\n", member.display()),
    )
    .unwrap();
    let entries = collect_test_dirs(
        &tmp.path().join("suite"),
        "tests/",
        TestExpectation::ExecutionSuccess,
    );
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].path, member);
    assert!(entries[0].display_name.contains(member.to_str().unwrap()));
    assert!(is_ignored_test(&entries[0], &["workspace"]));
}

#[test]
fn execution_success_uses_raw_statuses() {
    let result = parse_child_output(
        "ok",
        FieldId::Bn254,
        TestExpectation::ExecutionSuccess,
        &lines(&["START:COMPILED", "END:COMPILED:ok"]),
    );

    assert_eq!(result.steps["COMPILED"], Status::Pass);
    assert_eq!(result.steps["R1CS"], Status::Skip);
}

#[test]
fn parses_executable_and_debug_sidecar_sizes() {
    let result = parse_child_output(
        "sizes",
        FieldId::Bn254,
        TestExpectation::ExecutionSuccess,
        &lines(&[
            "START:COMPILE",
            "END:COMPILE:ok:128:456",
            "START:WASM_COMPILE",
            "END:WASM_COMPILE:ok:789:1234",
        ]),
    );

    assert_eq!(result.binary_bytes, Some(128));
    assert_eq!(result.vm_debug_bytes, Some(456));
    assert_eq!(result.wasm_bytes, Some(789));
    assert_eq!(result.wasm_debug_bytes, Some(1234));

    let markdown = render_markdown(&[result]);
    let mut rendered_lines = markdown.lines();
    assert_eq!(
        markdown_cells(rendered_lines.next().unwrap()),
        STATUS_COLUMNS
    );
    rendered_lines.next();
    let row = markdown_cells(rendered_lines.next().unwrap());
    assert_eq!(row.len(), STATUS_COLUMNS.len());
    // Bytecode / VM-debug / WASM / WASM-debug sizes, immediately after the Cols column.
    assert_eq!(&row[5..9], ["128", "456", "789", "1234"]);
}

#[test]
fn legacy_status_rows_are_normalized_for_baseline_comparisons() {
    // A baseline predating the debug-sidecar columns. Its stage columns must still resolve by
    // name, and the size columns it lacks read as `None`, so it can be compared against a
    // current-format run across the schema transition.
    const LEGACY_STATUS_COLUMNS: &[&str] = &[
        "Test",
        "Compiled",
        "R1CS",
        "Rows",
        "Cols",
        "Bytecode Size",
        "WASM Size",
        "Compile",
        "Witgen Run VM",
        "Witgen Correct",
        "Witgen No Leak",
        "AD Run VM",
        "AD Correct",
        "AD No Leak",
        "WASM Compile",
        "Witgen WASM Run",
        "Witgen WASM Correct",
        "Witgen WASM No Leak",
        "AD WASM Run",
        "AD WASM Correct",
        "AD WASM No Leak",
    ];

    let mut status = tempfile::NamedTempFile::new().unwrap();
    writeln!(status, "| {} |", LEGACY_STATUS_COLUMNS.join(" | ")).unwrap();
    writeln!(
        status,
        "| {} |",
        vec!["---"; LEGACY_STATUS_COLUMNS.len()].join(" | ")
    )
    .unwrap();
    writeln!(
        status,
        "| example | ✅ | ✅ | 10 | 20 | 30 | 40 | ✅ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ✅ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ |"
    )
    .unwrap();

    let table = parse_status_table(status.path());
    validate_layout(&table, status.path());
    assert_eq!(table.rows.len(), 1);
    let row = &table.rows[0];
    assert_eq!(row.size_bytes, Some(30));
    assert_eq!(row.vm_debug_size_bytes, None);
    assert_eq!(row.wasm_size_bytes, Some(40));
    assert_eq!(row.wasm_debug_size_bytes, None);
    assert_eq!(table.cell(row, "Compile"), Some("✅"));
    assert_eq!(table.cell(row, "WASM Compile"), Some("✅"));
}

/// The expected refusal passes `COMPILED` and preempts every later stage.
#[test]
fn a_compile_rejection_passes_when_compilation_refuses_the_program() {
    let result = parse_child_output(
        "refused",
        FieldId::Bn254,
        TestExpectation::CompileRejection(DATA_BUS_REFUSAL),
        &lines(&["START:COMPILED", "END:COMPILED:reject"]),
    );

    assert_eq!(result.steps["COMPILED"], Status::Pass);
    for key in STEP_KEYS.iter().filter(|key| **key != "COMPILED") {
        assert_eq!(result.steps[*key], Status::NotApplicable, "{key}");
    }
}

/// A program that compiles has lost the refusal: `COMPILED` fails, whatever the later stages
/// do, and an unexpected compile failure fails too.
#[test]
fn a_compile_rejection_fails_when_the_program_compiles_or_fails_otherwise() {
    let compiled = parse_child_output(
        "refused",
        FieldId::Bn254,
        TestExpectation::CompileRejection(DATA_BUS_REFUSAL),
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:ok:10:20",
        ]),
    );
    assert_eq!(compiled.steps["COMPILED"], Status::Fail);
    assert_eq!(compiled.steps["R1CS"], Status::Pass);

    let failed = parse_child_output(
        "refused",
        FieldId::Bn254,
        TestExpectation::CompileRejection(DATA_BUS_REFUSAL),
        &lines(&["START:COMPILED", "END:COMPILED:fail"]),
    );
    assert_eq!(failed.steps["COMPILED"], Status::Fail);
}

#[test]
fn execution_failure_passes_when_witgen_runs_fail() {
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:WITGEN_RUN",
            "END:WITGEN_RUN:fail",
            "START:WITGEN_WASM_RUN",
            "END:WITGEN_WASM_RUN:fail",
        ]),
    );

    assert_eq!(result.steps["COMPILED"], Status::Pass);
    assert_eq!(result.steps["WITGEN_RUN"], Status::Pass);
    assert_eq!(result.steps["WITGEN_CORRECT"], Status::NotApplicable);
    assert_eq!(result.steps["WITGEN_WASM_RUN"], Status::Pass);
    assert_eq!(result.steps["WITGEN_WASM_CORRECT"], Status::NotApplicable);
}

#[test]
fn execution_failure_reports_native_ad_steps_as_not_applicable() {
    // The child skips the native AD pipeline for expected-failure tests, so
    // no native AD START/END markers are emitted; those columns must read
    // N/A, not ➖.
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:WITGEN_RUN",
            "END:WITGEN_RUN:fail",
        ]),
    );

    for key in ["AD_RUN", "AD_CORRECT", "AD_NOLEAK"] {
        assert_eq!(result.steps[key], Status::NotApplicable, "{key}");
    }
}

#[test]
fn execution_failure_uses_raw_ad_wasm_statuses() {
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:AD_WASM_RUN",
            "END:AD_WASM_RUN:ok",
            "START:AD_WASM_CORRECT",
            "END:AD_WASM_CORRECT:ok",
            "START:AD_WASM_NOLEAK",
            "END:AD_WASM_NOLEAK:ok",
        ]),
    );

    assert_eq!(result.steps["AD_WASM_RUN"], Status::Pass);
    assert_eq!(result.steps["AD_WASM_CORRECT"], Status::Pass);
    assert_eq!(result.steps["AD_WASM_NOLEAK"], Status::Pass);
}

#[test]
fn execution_failure_passes_when_r1cs_rejects_program() {
    // A statically-unsatisfiable program is rejected during R1CS generation. The clean
    // rejection is the expected failure, so R1CS reads ✅. Every later stage is preempted
    // by that rejection and must read N/A — not ➖ Skip — so it neither counts as a failure
    // nor dilutes the success rate (whose denominator counts every non-N/A cell).
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:reject",
        ]),
    );

    assert_eq!(result.steps["COMPILED"], Status::Pass);
    assert_eq!(result.steps["R1CS"], Status::Pass);
    for key in [
        "COMPILE",
        "WITGEN_RUN",
        "WITGEN_CORRECT",
        "WITGEN_NOLEAK",
        "WASM_COMPILE",
        "WITGEN_WASM_RUN",
        "AD_WASM_RUN",
    ] {
        assert_eq!(result.steps[key], Status::NotApplicable, "{key}");
    }
}

#[test]
fn execution_failure_passes_when_noir_frontend_rejects_program() {
    // The Noir frontend itself can reject a program that will never execute (e.g. the
    // comptime bit-shift overflow in `comptime_bitshift_failure`). That clean rejection at
    // COMPILED is the expected failure: COMPILED reads ✅ and every later stage — which
    // never ran — reads N/A rather than dragging the success rate down.
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&["START:COMPILED", "END:COMPILED:reject"]),
    );

    assert_eq!(result.steps["COMPILED"], Status::Pass);
    for key in [
        "R1CS",
        "COMPILE",
        "WITGEN_RUN",
        "WASM_COMPILE",
        "WITGEN_WASM_RUN",
        "AD_WASM_RUN",
    ] {
        assert_eq!(result.steps[key], Status::NotApplicable, "{key}");
    }
}

#[test]
fn execution_failure_does_not_accept_plain_r1cs_failure() {
    // Only a clean rejection counts. A plain R1CS `fail` (some other error) or a crash is a
    // real problem and must not be silently turned green by the expected-failure flag.
    let failed = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:fail",
        ]),
    );
    assert_eq!(failed.steps["R1CS"], Status::Fail);

    let crashed = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&["START:COMPILED", "END:COMPILED:ok", "START:R1CS"]),
    );
    assert_eq!(crashed.steps["R1CS"], Status::Crash);
}

#[test]
fn execution_success_treats_r1cs_rejection_as_failure() {
    // A program that is supposed to execute should never be rejected as unsatisfiable.
    let result = parse_child_output(
        "ok",
        FieldId::Bn254,
        TestExpectation::ExecutionSuccess,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:reject",
        ]),
    );
    assert_eq!(result.steps["R1CS"], Status::Fail);
}

#[test]
fn execution_failure_fails_when_witgen_runs_succeed() {
    let result = parse_child_output(
        "exec_fail",
        FieldId::Bn254,
        TestExpectation::ExecutionFailure,
        &lines(&[
            "START:WITGEN_RUN",
            "END:WITGEN_RUN:ok",
            "START:WITGEN_WASM_RUN",
            "END:WITGEN_WASM_RUN:ok",
        ]),
    );

    assert_eq!(result.steps["WITGEN_RUN"], Status::Fail);
    assert_eq!(result.steps["WITGEN_WASM_RUN"], Status::Fail);
}

#[test]
fn r1cs_line_parses_rows_and_cols() {
    let result = parse_child_output(
        "ok",
        FieldId::Bn254,
        TestExpectation::ExecutionSuccess,
        &lines(&["START:R1CS", "END:R1CS:ok:100:50"]),
    );
    assert_eq!(result.rows, Some(100));
    assert_eq!(result.cols, Some(50));
    // `END:R1CS` never carries the analysis breakdown; that arrives (opt-in) on a separate line.
    assert_eq!(result.analysis_stats, None);
}

/// A generic INFO line is invisible to the stage parser; the opt-in `INFO:R1CS_ANALYSIS` line
/// is captured for stdout echoing but likewise does not affect stage parsing.
#[test]
fn info_lines_are_ignored_but_analysis_is_captured() {
    let result = parse_child_output(
        "ok",
        FieldId::Bn254,
        TestExpectation::ExecutionSuccess,
        &lines(&[
            "START:R1CS",
            "INFO:SOMETHING:noise",
            "INFO:R1CS_ANALYSIS:algebraic_rows=10 removable_rows=2 rounds=3",
            "END:R1CS:ok:10:5",
        ]),
    );
    assert_eq!(result.steps["R1CS"], Status::Pass);
    assert_eq!(result.rows, Some(10));
    assert_eq!(
        result.analysis_stats.as_deref(),
        Some("algebraic_rows=10 removable_rows=2 rounds=3")
    );
}

/// A report of `(test, field, stage cell)` rows, every stage of a row holding its cell.
fn status_rows(rows: &[(&str, &str, &str)]) -> String {
    let mut report = format!(
        "| {} |\n| {} |\n",
        STATUS_COLUMNS.join(" | "),
        vec!["---"; STATUS_COLUMNS.len()].join(" | "),
    );
    for &(name, field, stage_cell) in rows {
        let row: Vec<_> = STATUS_COLUMNS
            .iter()
            .map(|column| match *column {
                "Test" => name,
                "Field" => field,
                "Rows"
                | "Cols"
                | "Bytecode Size"
                | "VM Debug Sidecar Size"
                | "WASM Size"
                | "WASM Debug Sidecar Size" => "-",
                _ => stage_cell,
            })
            .collect();
        report.push_str(&format!("| {} |\n", row.join(" | ")));
    }
    report
}

fn single_row_status(name: &str, stage_cell: &str) -> String {
    status_rows(&[(name, "bn254", stage_cell)])
}

#[test]
fn only_failing_selects_the_tests_failing_on_a_selected_field() {
    let args = lines(&["test-runner", "--only-failing", "STATUS.md"]);
    assert_eq!(
        parse_only_failing_arg(&args),
        Some(PathBuf::from("STATUS.md"))
    );
    assert_eq!(parse_only_failing_arg(&lines(&["test-runner"])), None);

    let table = parse_status_content(&status_rows(&[
        ("passes", "bn254", "✅"),
        ("passes", "goldilocks", "N/A"),
        ("fails_on_goldilocks", "bn254", "✅"),
        ("fails_on_goldilocks", "goldilocks", "❌"),
        ("crashes_on_bn254", "bn254", "💥"),
        ("crashes_on_bn254", "goldilocks", "✅"),
        ("ignored", "bn254", "➖"),
        ("ignored", "goldilocks", "➖"),
    ]));
    let failing = |fields: &[FieldId]| {
        let mut names: Vec<_> = failing_tests(&table, fields).into_iter().collect();
        names.sort();
        names
    };
    assert_eq!(failing(&[FieldId::Goldilocks]), ["fails_on_goldilocks"]);
    assert_eq!(failing(&[FieldId::Bn254]), ["crashes_on_bn254"]);
    assert_eq!(
        failing(&FieldId::ALL),
        ["crashes_on_bn254", "fails_on_goldilocks"]
    );
}

#[test]
fn regression_check_excludes_intentionally_ignored_rows() {
    let baseline = tempfile::NamedTempFile::new().unwrap();
    let current = tempfile::NamedTempFile::new().unwrap();
    fs::write(
        baseline.path(),
        single_row_status("noir/test/ignored", "✅"),
    )
    .unwrap();
    fs::write(current.path(), single_row_status("noir/test/ignored", "➖")).unwrap();

    assert_eq!(check_regression(baseline.path(), current.path()), 0);

    let table = parse_status_table(current.path());
    assert!(row_is_ignored(&table, &table.rows[0]));
}

/// Current-format table: columns resolve by name.
#[test]
fn status_table_parses_by_header_name() {
    let table = parse_status_content(
        "| Test | Compiled | R1CS | Rows | Cols | Bytecode Size | WASM Size | Compile |\n\
         |------|----------|------|------|------|---------------|-----------|---------|\n\
         | a/b | ✅ | ✅ | 100 | 50 | 2488 | 186940 | ✅ |\n\
         | c/d | ✅ | ✅ | 10 | 5 | 100 | 200 | ✅ |\n",
    );
    assert_eq!(table.rows.len(), 2);
    let row = &table.rows[0];
    assert_eq!(row.name, "a/b");
    assert_eq!(row.rows, Some(100));
    assert_eq!(row.cols, Some(50));
    assert_eq!(row.size_bytes, Some(2488));
    assert_eq!(table.cell(row, "R1CS"), Some("✅"));
}

/// A baseline that still carries the now-removed `Shrink` column must parse fine: unknown
/// columns are resolved by name and simply ignored, so `--check-regression`/`--check-growth`
/// keep working against pre-transition baselines.
#[test]
fn status_table_tolerates_extra_shrink_column() {
    let table = parse_status_content(
        "| Test | Compiled | R1CS | Rows | Cols | Shrink | Bytecode Size | WASM Size | Compile |\n\
         |------|----------|------|------|------|--------|---------------|-----------|---------|\n\
         | a/b | ✅ | ❌ | 100 | 50 | 8.0% | 2488 | 186940 | ✅ |\n",
    );
    let row = &table.rows[0];
    assert_eq!(row.rows, Some(100));
    assert_eq!(row.size_bytes, Some(2488));
    assert_eq!(table.cell(row, "R1CS"), Some("❌"));
    // The retired column is no longer part of `ParsedRow`, but by-name access still finds its
    // raw cell when a legacy baseline provides it.
    assert_eq!(table.cell(row, "Shrink"), Some("8.0%"));
}

/// Rendered output must round-trip through the parser with columns intact.
#[test]
fn render_markdown_round_trips_through_parser() {
    let steps: HashMap<String, Status> = STEP_KEYS
        .iter()
        .map(|&key| (key.to_string(), Status::Pass))
        .collect();
    let results = vec![TestResult {
        name: "suite/case".to_string(),
        field: FieldId::Bn254,
        steps,
        rows: Some(200),
        cols: Some(80),
        analysis_stats: None,
        binary_bytes: Some(1234),
        vm_debug_bytes: None,
        wasm_bytes: None,
        wasm_debug_bytes: None,
    }];
    let md = render_markdown(&results);
    let table = parse_status_content(&md);
    for name in REGRESSION_COLS {
        assert!(table.columns.contains_key(*name), "{name} missing");
    }
    let row = &table.rows[0];
    assert_eq!(row.name, "suite/case");
    assert_eq!(row.rows, Some(200));
    assert_eq!(row.wasm_size_bytes, None);
    assert_eq!(table.cell(row, "AD WASM No Leak"), Some("✅"));
}

/// A growth report with one field, a sentence, and a table of `rows` rows.
fn growth_report(rows: usize) -> GrowthReport {
    let mut report = GrowthReport::default();
    report
        .blocks
        .push(ReportBlock::Heading("bn254".to_string()));
    report.text("**bn254 success rate on test cases: 100.0%**\n\n");
    push_change_table(
        &mut report,
        "WASM Size (bytes) grew",
        &(0..rows)
            .map(|row| format!("| noir_tests/test_{row} | 100 | 140 | +40 (+40.0%) |"))
            .collect::<Vec<_>>(),
    );
    report
}

/// The report's list rows, in order, wherever they are.
fn table_rows(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| line.starts_with("| noir_tests/"))
        .collect()
}

#[test]
fn a_growth_report_that_fits_is_one_unnumbered_comment() {
    let report = growth_report(5);
    let whole = report.render();
    assert_eq!(report.into_comments(GROWTH_COMMENT_BYTES), vec![whole]);
}

/// Splitting loses nothing: every row arrives once, in order, and each comment is a well-formed
/// piece of the report under the limit.
#[test]
fn a_growth_report_too_long_for_one_comment_is_split_without_losing_a_row() {
    let limit = 2_000;
    let report = growth_report(100);
    let whole = report.render();
    let comments = report.into_comments(limit);

    assert!(comments.len() > 1, "{} comment(s)", comments.len());
    let rows: Vec<&str> = comments
        .iter()
        .flat_map(|comment| table_rows(comment))
        .collect();
    assert_eq!(rows, table_rows(&whole));
    for (index, comment) in comments.iter().enumerate() {
        assert!(
            comment.len() <= limit,
            "comment {index} is {} bytes",
            comment.len()
        );
        assert!(comment.starts_with(&format!(
            "_Growth report, part {} of {}._\n\n",
            index + 1,
            comments.len()
        )));
        assert_eq!(
            comment.matches("<details>").count(),
            comment.matches("</details>").count()
        );
    }
    // A comment that continues the table reopens its section, summary and header.
    let last = comments.last().unwrap();
    assert!(last.contains("## bn254 (continued)\n\n<details>"));
    assert!(
        last.contains("<summary><b>WASM Size (bytes) grew (100 test(s)), continued</b></summary>")
    );
    assert!(
        last.contains("| Test | Before | After | Change |\n|------|--------|-------|--------|\n")
    );
}

/// A refusal anywhere but `COMPILED` is not the expected one, a crash at `COMPILED` stays a
/// crash, and a later stage keeps its raw status.
#[test]
fn a_compile_rejection_scores_other_outcomes_by_what_ran() {
    let expectation = TestExpectation::CompileRejection(DATA_BUS_REFUSAL);
    let refused_late = parse_child_output(
        "refused",
        FieldId::Bn254,
        expectation,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:reject",
        ]),
    );
    assert_eq!(refused_late.steps["COMPILED"], Status::Fail);
    assert_eq!(refused_late.steps["R1CS"], Status::Fail);

    let crashed = parse_child_output(
        "refused",
        FieldId::Bn254,
        expectation,
        &lines(&["START:COMPILED"]),
    );
    assert_eq!(crashed.steps["COMPILED"], Status::Crash);

    let ran = parse_child_output(
        "refused",
        FieldId::Bn254,
        expectation,
        &lines(&[
            "START:COMPILED",
            "END:COMPILED:ok",
            "START:R1CS",
            "END:R1CS:ok:10:20",
            "START:COMPILE",
            "END:COMPILE:ok:80:40",
            "START:WITGEN_RUN",
            "END:WITGEN_RUN:input-error",
        ]),
    );
    assert_eq!(ran.steps["COMPILED"], Status::Fail);
    assert_eq!(ran.steps["WITGEN_RUN"], Status::Fail);
}

/// `--expected-error` takes the next argument as the text.
#[test]
fn the_expected_error_is_the_argument_after_its_flag() {
    let args = lines(&[
        "--expect-failure",
        "--expected-error",
        "two words",
        "--field",
    ]);
    assert_eq!(parse_expected_error_arg(&args), Some("two words"));
    assert_eq!(
        parse_expected_error_arg(&lines(&["--expect-failure"])),
        None
    );
}

#[test]
#[should_panic(expected = "--expected-error requires the error's text")]
fn an_expected_error_flag_without_its_text_is_refused() {
    parse_expected_error_arg(&lines(&["--expected-error"]));
}

/// A full run takes each of its flags, with a value where one needs it.
#[test]
fn a_full_run_takes_its_flags() {
    validate_parent_args(&lines(&[
        "runner",
        "--field",
        "bn254",
        "--output",
        "partial.md",
        "--jobs",
        "4",
        "--only",
        "a",
        "--analyze-r1cs",
        "--skip-wasm",
    ]));
    validate_parent_args(&lines(&["runner"]));
}

/// A full run writes `STATUS.md` by default, so a mistyped flag, a flag missing its value, or a
/// mode given too few arguments stops it before it starts.
#[test]
fn a_full_run_refuses_what_it_does_not_take() {
    for args in [
        &["runner", "--onyl", "a"][..],
        &["runner", "--only=a", "--output", "partial.md"],
        &["runner", "--check-regression", "baseline.md"],
        &["runner", "--check-growth", "baseline.md"],
        &["runner", "--output"],
        &["runner", "--only", "a", "--jobs"],
    ] {
        let refused = std::panic::catch_unwind(|| validate_parent_args(&lines(args)));
        assert!(refused.is_err(), "{args:?} was taken");
    }
}

#[test]
#[should_panic(expected = "--output requires a path")]
fn an_output_flag_without_its_path_is_refused() {
    parse_output_arg(&lines(&["runner", "--only", "a", "--output"]));
}

fn entry_named(name: &str, expectation: TestExpectation) -> TestEntry {
    TestEntry {
        path: PathBuf::from(name),
        fixture_name: name.to_string(),
        display_name: name.to_string(),
        expectation,
    }
}

/// A field override replaces the entry's expectation on its field only, and the entry's
/// expectation, an override from the field-agnostic table included, holds elsewhere.
#[test]
fn a_field_override_takes_precedence_on_its_field() {
    let overrides = [
        ("a", FieldId::Goldilocks, TestExpectation::ExecutionFailure),
        ("b", FieldId::Bn254, TestExpectation::ReturnMismatch),
    ];
    let a = entry_named("a", TestExpectation::CompileRejection(DATA_BUS_REFUSAL));
    assert_eq!(
        expectation_in(&overrides, &a, FieldId::Goldilocks),
        TestExpectation::ExecutionFailure
    );
    assert_eq!(
        expectation_in(&overrides, &a, FieldId::Bn254),
        TestExpectation::CompileRejection(DATA_BUS_REFUSAL)
    );
    let b = entry_named("b", TestExpectation::ExecutionSuccess);
    assert_eq!(
        expectation_in(&overrides, &b, FieldId::Bn254),
        TestExpectation::ReturnMismatch
    );
    assert_eq!(
        expectation_in(&overrides, &b, FieldId::Goldilocks),
        TestExpectation::ExecutionSuccess
    );
    let c = entry_named("c", TestExpectation::ExecutionSuccess);
    for field in FieldId::ALL {
        assert_eq!(
            expectation_in(&overrides, &c, field),
            TestExpectation::ExecutionSuccess
        );
    }
}

#[test]
fn overrides_naming_discovered_tests_once_are_accepted() {
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    validate_overrides(
        &entries,
        &[("a", TestExpectation::ExecutionFailure)],
        &[("a", FieldId::Goldilocks, TestExpectation::ExecutionFailure)],
        true,
    );
}

#[test]
#[should_panic(expected = "the expectation override for `gone` names no test")]
fn an_override_naming_no_test_is_refused() {
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    validate_overrides(
        &entries,
        &[("gone", TestExpectation::ExecutionFailure)],
        &[],
        true,
    );
}

/// Without Noir's programs, an override naming one is left unchecked; one naming a local fixture
/// is still checked.
#[test]
fn only_overrides_of_noir_programs_wait_for_them() {
    let entries = [entry_named("local", TestExpectation::ExecutionSuccess)];
    let noir = ("noir/test_programs/gone", TestExpectation::ExecutionFailure);
    validate_overrides(&entries, &[noir], &[], false);
    let refused = std::panic::catch_unwind(|| {
        validate_overrides(
            &entries,
            &[("gone", TestExpectation::ExecutionFailure)],
            &[],
            false,
        )
    });
    assert!(refused.is_err());
}

/// An override would silently replace the error a fixture's `expected_error.txt` names.
#[test]
#[should_panic(expected = "`a` has an expectation override and an expected_error.txt")]
fn an_override_of_a_fixture_naming_its_error_is_refused() {
    let entries = [entry_named("a", TestExpectation::CompileRejection("text"))];
    validate_overrides(
        &entries,
        &[],
        &[("a", FieldId::Goldilocks, TestExpectation::ExecutionFailure)],
        true,
    );
}

#[test]
#[should_panic(expected = "`a` has two expectation overrides on goldilocks")]
fn a_test_overridden_twice_on_one_field_is_refused() {
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    let twice = ("a", FieldId::Goldilocks, TestExpectation::ExecutionFailure);
    validate_overrides(&entries, &[], &[twice, twice], true);
}

/// A test that compiled at the baseline and is now refused as expected is a warning, even when
/// its stages score as handled and nothing grew. A test that compiles but fails at R1CS, or
/// whose expected failure is caught there, is not refused.
#[test]
fn a_test_newly_refused_is_a_growth_warning() {
    let result = |rows: Option<usize>, r1cs: Status| {
        let steps = STEP_KEYS
            .iter()
            .map(|&key| {
                let status = match key {
                    "COMPILED" => Status::Pass,
                    "R1CS" => r1cs,
                    _ if rows.is_some() => Status::Pass,
                    _ => Status::NotApplicable,
                };
                (key.to_string(), status)
            })
            .collect();
        TestResult {
            name: "suite/case".to_string(),
            field: FieldId::Bn254,
            steps,
            rows,
            cols: rows,
            analysis_stats: None,
            binary_bytes: None,
            vm_debug_bytes: None,
            wasm_bytes: None,
            wasm_debug_bytes: None,
        }
    };
    let baseline = parse_status_content(&render_markdown(&[result(Some(10), Status::Pass)]));
    let growth_against = |current: TestResult| {
        let current = parse_status_content(&render_markdown(&[current]));
        let mut report = GrowthReport::default();
        check_growth_for_field(&baseline, &current, "bn254", &mut report);
        report.render()
    };
    const WARNING: &str = "compiled at the baseline and are now refused";

    let text = growth_against(result(None, Status::NotApplicable));
    assert!(text.contains(WARNING), "{text}");
    assert!(text.contains("suite/case"), "{text}");
    for r1cs in [Status::Fail, Status::Pass] {
        let text = growth_against(result(None, r1cs));
        assert!(!text.contains(WARNING), "R1CS {r1cs:?}: {text}");
    }
}

// ── TEMPORARY: expected failures ──────────────────────────────────────

#[test]
fn expected_failures_parse_from_their_lines() {
    let failures = parse_expected_failures(
        "# Known Goldilocks gaps.\n\
         \n\
         noir_tests/a [goldilocks]: no embedded curve\n  \
         noir/test_programs/execution_success/b[bn254]:  uses [u8; 32]: too wide  \n",
    );
    let failure = |test: &str, field, reason: &str| ExpectedFailure {
        test: test.to_string(),
        field,
        reason: reason.to_string(),
    };
    assert_eq!(
        failures,
        Ok(vec![
            failure("noir_tests/a", FieldId::Goldilocks, "no embedded curve"),
            failure(
                "noir/test_programs/execution_success/b",
                FieldId::Bn254,
                "uses [u8; 32]: too wide"
            ),
        ])
    );

    const FORM: &str = "expected `<test> [<field>]: <reason>`";
    for (content, error) in [
        ("noir_tests/a: no field", format!("line 1: {FORM}")),
        (
            "# c\nnoir_tests/a [goldilocks] no colon",
            format!("line 2: {FORM}"),
        ),
        ("[goldilocks]: no test", format!("line 1: {FORM}")),
        (
            "noir_tests/a [bls12]: reason",
            "line 1: unknown field `bls12`; expected one of: bn254, goldilocks".to_string(),
        ),
        (
            "noir_tests/a [bn254]:",
            "line 1: the reason \"\" cannot fill a report cell".to_string(),
        ),
        (
            "noir_tests/a [bn254]: a | b",
            "line 1: the reason \"a | b\" cannot fill a report cell".to_string(),
        ),
        (
            "noir_tests/a [bn254]: ✅",
            "line 1: the reason \"✅\" cannot fill a report cell".to_string(),
        ),
    ] {
        assert_eq!(parse_expected_failures(content), Err(error), "{content}");
    }
}

#[test]
fn a_missing_expected_failures_file_lists_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(EXPECTED_FAILURES_FILE);
    assert_eq!(load_expected_failures(&path), []);
    fs::write(&path, "noir_tests/a [goldilocks]: no embedded curve\n").unwrap();
    assert_eq!(load_expected_failures(&path).len(), 1);
}

#[test]
fn an_expected_failure_holds_on_its_field_only() {
    let failures =
        parse_expected_failures("a [goldilocks]: no embedded curve\nb [bn254]: other\n").unwrap();
    let entries = [
        entry_named("a", TestExpectation::ExecutionSuccess),
        entry_named("b", TestExpectation::ExecutionSuccess),
    ];
    validate_expected_failures(&entries, &failures, true);
    let on = |entry: &TestEntry, field| expected_failure_on(&failures, entry, field);
    assert_eq!(
        on(&entries[0], FieldId::Goldilocks),
        Some("no embedded curve")
    );
    assert_eq!(on(&entries[0], FieldId::Bn254), None);
    assert_eq!(on(&entries[1], FieldId::Bn254), Some("other"));
    assert_eq!(on(&entries[1], FieldId::Goldilocks), None);
}

#[test]
#[should_panic(expected = "the expected failure `gone` names no test")]
fn an_expected_failure_naming_no_test_is_refused() {
    let failures = parse_expected_failures("gone [goldilocks]: reason").unwrap();
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    validate_expected_failures(&entries, &failures, true);
}

#[test]
#[should_panic(expected = "`a` is listed as an expected failure twice on goldilocks")]
fn a_test_expected_to_fail_twice_on_one_field_is_refused() {
    let failures =
        parse_expected_failures("a [goldilocks]: reason\na [bn254]: reason\na [goldilocks]: other")
            .unwrap();
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    validate_expected_failures(&entries, &failures, true);
}

#[test]
fn only_expected_failures_of_noir_programs_wait_for_them() {
    let failures = parse_expected_failures("noir/test_programs/x [goldilocks]: reason").unwrap();
    let entries = [entry_named("a", TestExpectation::ExecutionSuccess)];
    validate_expected_failures(&entries, &failures, false);
}

/// The reason fills the first stage cell, every other stage is N/A, and the row counts as a success
/// wherever a report is read back.
#[test]
fn an_expected_failure_is_reported_as_a_success_stating_its_reason() {
    const REASON: &str = "no embedded curve";
    let results = [
        ignored_test_result("case", FieldId::Bn254),
        expected_failure_result("case", FieldId::Goldilocks, REASON),
    ];
    assert_eq!(success_counts(&results, FieldId::Goldilocks), (16, 16));

    let report = render_markdown(&results[1..]);
    let table = parse_status_content(&report);
    let row = &table.rows[0];
    for column in REGRESSION_COLS {
        let expected = if *column == EXPECTED_FAILURE_COLUMN {
            REASON
        } else {
            "N/A"
        };
        assert_eq!(table.cell(row, column), Some(expected), "{column}");
    }
    assert!(!row_is_ignored(&table, row));
    assert!(failing_tests(&table, &FieldId::ALL).is_empty());
    assert!(
        report.contains("goldilocks success rate: 100.0%"),
        "{report}"
    );

    // A stage that passed at the baseline has not regressed by becoming an expected failure.
    let dir = tempfile::tempdir().unwrap();
    let baseline = dir.path().join("baseline.md");
    let current = dir.path().join("current.md");
    fs::write(&baseline, status_rows(&[("case", "goldilocks", "✅")])).unwrap();
    fs::write(&current, &report).unwrap();
    assert_eq!(check_regression(&baseline, &current), 0);

    // Merging the field reports keeps the reason.
    let bn254 = status_rows(&[("case", "bn254", "✅")]);
    let merged = merge_status_reports(&[bn254, report]).unwrap();
    let table = parse_status_content(&merged);
    assert_eq!(
        table.cell(&table.rows[1], EXPECTED_FAILURE_COLUMN),
        Some(REASON)
    );
    assert_eq!(table.cell(&table.rows[1], "R1CS"), Some("N/A"));
    // A reason belongs to its column alone.
    let stray = status_rows(&[("case", "goldilocks", REASON)]);
    let bn254 = status_rows(&[("case", "bn254", "✅")]);
    assert!(merge_status_reports(&[bn254, stray]).is_err());
}

// ── Temporary directories ─────────────────────────────────────────────

/// A fake `/proc` entry: process `pid` with `environment`.
fn write_process(proc_root: &Path, pid: u32, environment: &[String]) {
    let dir = proc_root.join(pid.to_string());
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("environ"), environment.join("\0") + "\0").unwrap();
}

/// A nix temporary directory goes unless a live process has its temporary directory in it, or is
/// the `nix develop` that started from it. Nothing else in the root is touched.
#[test]
fn only_the_nix_temp_dirs_no_live_process_uses_are_removed() {
    let root = tempfile::tempdir().unwrap();
    let proc_root = tempfile::tempdir().unwrap();
    let in_root = |name: &str| root.path().join(name);
    for dir in [
        "nix-shell.used/.tmpabc",
        "nix-shell.holds_a_used_shell/nix-shell.nested",
        "nix-shell.stale/.tmpabc",
        "nix-develop-41-7",
        "nix-develop-42-7",
        "mavros-test-runner-abc",
    ] {
        fs::create_dir_all(in_root(dir)).unwrap();
    }
    fs::write(in_root("nix-shell.stale/.tmpabc/program.ll"), "ir").unwrap();
    fs::write(in_root("nix-file"), "").unwrap();
    std::os::unix::fs::symlink(in_root("mavros-test-runner-abc"), in_root("nix-link")).unwrap();

    write_process(
        proc_root.path(),
        41,
        &[
            "HOME=/home/user".to_string(),
            format!("TMPDIR={}", in_root("nix-shell.used").display()),
        ],
    );
    write_process(
        proc_root.path(),
        43,
        &[format!(
            "TMP={}/",
            in_root("nix-shell.holds_a_used_shell/nix-shell.nested").display()
        )],
    );
    // What `/proc` lists besides processes is not one.
    fs::write(proc_root.path().join("meminfo"), "").unwrap();

    let live = LiveProcesses::read(proc_root.path()).unwrap();
    assert_eq!(remove_unused_nix_temp_dirs(root.path(), &live), 2);
    let mut left: Vec<_> = fs::read_dir(root.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            "mavros-test-runner-abc",
            "nix-develop-41-7",
            "nix-file",
            "nix-link",
            "nix-shell.holds_a_used_shell",
            "nix-shell.used",
        ]
    );
}

/// Without a listing of the live processes no directory can be told to be unused.
#[test]
fn nothing_is_swept_where_the_live_processes_are_not_listed() {
    let empty = tempfile::tempdir().unwrap();
    assert!(LiveProcesses::read(empty.path()).is_none());
    assert!(LiveProcesses::read(&empty.path().join("absent")).is_none());
}

/// The real listing holds this process, with the temporary directory its environment names.
#[cfg(target_os = "linux")]
#[test]
fn the_process_listing_holds_this_process() {
    let live = LiveProcesses::read(Path::new(PROC_ROOT)).unwrap();
    assert!(live.uses(Path::new(&format!(
        "/tmp/nix-develop-{}-1",
        std::process::id()
    ))));
    if let Some(dir) = env::var_os("TMPDIR").filter(|dir| !dir.is_empty()) {
        assert!(live.uses(Path::new(&dir)));
    }
}

// ── Skipping the WASM stages ──────────────────────────────────────────

#[test]
fn the_skip_wasm_option_reaches_the_child() {
    for options in [
        ChildOptions::default(),
        ChildOptions {
            analyze: false,
            skip_wasm: true,
        },
        ChildOptions {
            analyze: true,
            skip_wasm: true,
        },
    ] {
        let args: Vec<String> = std::iter::once("runner".to_string())
            .chain(
                child_args(
                    Path::new("suite/fixture"),
                    FieldId::Goldilocks,
                    TestExpectation::ExecutionSuccess,
                    options,
                )
                .iter()
                .map(|arg| arg.to_string_lossy().into_owned()),
            )
            .collect();
        assert_eq!(ChildArgs::parse(&args).unwrap().options, options);
    }
}

/// A child that leaves the WASM stages out starts none of them, which would count against the
/// test. Marked as skipped they read N/A, and a test that passes its native stages scores in full.
#[test]
fn skipped_wasm_stages_read_not_applicable() {
    let native: Vec<String> = STEP_KEYS
        .iter()
        .filter(|key| !WASM_STEP_KEYS.contains(key))
        .flat_map(|key| [format!("START:{key}"), format!("END:{key}:ok")])
        .collect();
    let run = || {
        parse_child_output(
            "case",
            FieldId::Goldilocks,
            TestExpectation::ExecutionSuccess,
            &native,
        )
    };
    assert_eq!(success_counts(&[run()], FieldId::Goldilocks), (9, 16));

    let mut skipped = run();
    mark_wasm_skipped(&mut skipped);
    for key in STEP_KEYS {
        let expected = if WASM_STEP_KEYS.contains(key) {
            Status::NotApplicable
        } else {
            Status::Pass
        };
        assert_eq!(skipped.steps[*key], expected, "{key}");
    }
    let report = render_markdown(&[skipped]);
    let table = parse_status_content(&report);
    assert_eq!(table.cell(&table.rows[0], "WASM Compile"), Some("N/A"));
    assert_eq!(table.cell(&table.rows[0], "AD No Leak"), Some("✅"));
    assert!(failing_tests(&table, &FieldId::ALL).is_empty());
    assert!(
        report.contains("goldilocks success rate: 100.0%"),
        "{report}"
    );
}

// ── The compile benchmark ─────────────────────────────────────────────

/// A child's lines for a run in which each phase took `micros`, up to but not including `stop`.
fn bench_lines(micros: u128, stop: Option<&str>) -> Vec<String> {
    let mut lines: Vec<String> = BENCH_PHASES
        .iter()
        .take_while(|phase| Some(**phase) != stop)
        .map(|phase| format!("BENCH:t_{phase}={micros}"))
        .collect();
    if stop.is_none() {
        lines.extend(["BENCH:rows=7", "BENCH:nnz_a=9", "BENCH:done=1"].map(str::to_string));
        lines.push(format!("BENCH:t_witgen={micros}"));
        lines.push("BENCH:witgen=ok".to_string());
    }
    lines
}

/// A row has the header's columns, and holds each phase's shortest time among the runs.
#[test]
fn a_benchmark_row_holds_the_shortest_time_of_each_phase() {
    let header = bench_header();
    let cell = |row: &[String], column: &str| {
        row[header.iter().position(|name| name == column).unwrap()].clone()
    };
    let runs = [
        BenchRun::parse(&bench_lines(30, None), false),
        BenchRun::parse(&bench_lines(10, None), false),
        BenchRun::parse(&bench_lines(20, None), false),
    ];
    let row = bench_row("suite/case", FieldId::Goldilocks, &runs);
    assert_eq!(row.len(), header.len());
    for (column, value) in [
        ("test", "suite/case"),
        ("field", "goldilocks"),
        ("status", "ok"),
        ("failed_phase", ""),
        ("runs", "3"),
        ("t_frontend_us", "10"),
        ("t_total_us", "70"),
        ("witgen", "ok"),
        ("t_witgen_us", "10"),
        ("rows", "7"),
        ("nnz_a", "9"),
        ("cols", ""),
    ] {
        assert_eq!(cell(&row, column), value, "{column}");
    }
}

/// A run that did not finish names the phase it stopped in, and keeps the times before it.
#[test]
fn a_benchmark_row_names_the_phase_that_did_not_finish() {
    let header = bench_header();
    let cell = |row: &[String], column: &str| {
        row[header.iter().position(|name| name == column).unwrap()].clone()
    };
    let mut failed = bench_lines(5, Some("r1cs"));
    failed.extend(["BENCH:failed=r1cs", "BENCH:error=UnsatisfiableProgram"].map(str::to_string));
    let crashed = bench_lines(5, Some("monomorphize"));
    for (lines, timed_out, status, phase, error) in [
        (&failed, false, "fail", "r1cs", "UnsatisfiableProgram"),
        (&crashed, false, "crash", "monomorphize", ""),
        (&crashed, true, "timeout", "monomorphize", ""),
    ] {
        let row = bench_row(
            "suite/case",
            FieldId::Bn254,
            &[BenchRun::parse(lines, timed_out)],
        );
        assert_eq!(row.len(), header.len());
        assert_eq!(cell(&row, "status"), status);
        assert_eq!(cell(&row, "failed_phase"), phase, "{status}");
        assert_eq!(cell(&row, "error"), error, "{status}");
        assert_eq!(cell(&row, "t_project_us"), "5", "{status}");
        assert_eq!(cell(&row, "t_total_us"), "", "{status}");
        assert_eq!(cell(&row, "witgen"), "", "{status}");
    }
}

/// Witness generation has an outcome of its own, which leaves the compilation `ok`.
#[test]
fn a_benchmark_row_tells_witness_generation_from_the_compilation() {
    let header = bench_header();
    let cell = |row: &[String], column: &str| {
        row[header.iter().position(|name| name == column).unwrap()].clone()
    };
    let compiled: Vec<String> = bench_lines(5, None)
        .into_iter()
        .filter(|line| !line.contains("witgen"))
        .collect();
    let with = |line: &str| {
        let mut lines = compiled.clone();
        lines.push(line.to_string());
        lines
    };
    for (lines, timed_out, witgen) in [
        (with("BENCH:witgen=fail"), false, "fail"),
        (with("BENCH:witgen=no_inputs"), false, "no_inputs"),
        (compiled.clone(), false, "crash"),
        (compiled.clone(), true, "timeout"),
    ] {
        let row = bench_row(
            "suite/case",
            FieldId::Bn254,
            &[BenchRun::parse(&lines, timed_out)],
        );
        assert_eq!(cell(&row, "status"), "ok", "{witgen}");
        assert_eq!(cell(&row, "t_total_us"), "35", "{witgen}");
        assert_eq!(cell(&row, "witgen"), witgen);
        assert_eq!(cell(&row, "t_witgen_us"), "", "{witgen}");
    }
}

#[test]
fn the_benchmark_takes_its_flags() {
    let args = lines(&[
        "test-runner",
        "--bench",
        "table.csv",
        "--field",
        "goldilocks",
        "--only",
        "sha256",
        "--runs",
        "5",
    ]);
    assert_eq!(
        BenchArgs::parse(&args),
        BenchArgs {
            output: PathBuf::from("table.csv"),
            fields: vec![FieldId::Goldilocks],
            only: vec!["sha256".to_string()],
            runs: 5,
            timeout: std::time::Duration::from_secs(1800),
        }
    );
    let defaults = BenchArgs::parse(&lines(&["test-runner", "--bench", "table.csv"]));
    assert_eq!(defaults.fields, FieldId::ALL);
    assert_eq!(defaults.runs, 3);
}
