//! What each corpus test is expected to do, and the overrides that say so.

use super::*;

pub(crate) const DEFAULT_IGNORED_TESTS: &[&str] = &[
    // Passing an intrinsic such as `std::as_witness` as a function value is unsupported.
    "regression_10156",
    // `func_1` recurses without ever decrementing `ctx_limit`, so it never terminates. The witgen
    // VM has no recursion/step/memory guard (frames are heap-allocated per call in `Frame::push`),
    // so running it grows memory without bound. Depending on the compiled circuit shape it either
    // SIGSEGVs fast (alloc returns null → unchecked deref) or thrashes for hours before the OOM
    // killer fires — the latter froze CI for 6h. Skip until the VM gains an execution budget.
    "brillig_mem_layout_regression",
];

/// Expectations that hold on every field, for fixtures whose directory gives the wrong one. A local
/// fixture the compiler refuses with a known text takes an `expected_error.txt` instead, and an
/// expectation that holds on one field goes in [`FIELD_EXPECTATION_OVERRIDES`]. A
/// [`TestExpectation::CompileRejection`] text is matched against the error's diagnostics.
pub(crate) const TEST_EXPECTATION_OVERRIDES: &[(&str, TestExpectation)] = &[
    // This upstream fixture has mixed outcomes: a asserts 1 == 2, while b asserts 1 != 0.
    (
        "noir/test_programs/execution_failure/workspace_fail/crates/b",
        TestExpectation::ExecutionSuccess,
    ),
    // These fixtures deliberately exercise host-side validation rather than a VM trap.
    (
        "noir_failure_tests/prover_file_missing",
        TestExpectation::InputFailure,
    ),
    (
        "noir_failure_tests/prover_missing_param",
        TestExpectation::InputFailure,
    ),
    (
        "noir_failure_tests/return_wrong_value",
        TestExpectation::ReturnMismatch,
    ),
    // Freiwire programs given a `return` other than the one they compute.
    (
        "freiwire_failure_tests/add_xor_wrong_return",
        TestExpectation::ReturnMismatch,
    ),
    (
        "freiwire_failure_tests/blake2s_32_wrong_digest",
        TestExpectation::ReturnMismatch,
    ),
];

/// The fixtures using the data bus, which the frontend refuses on every function with
/// [`DATA_BUS_REFUSAL`], whatever the field.
pub(crate) const DATA_BUS_FIXTURES: &[&str] = &[
    "noir/test_programs/execution_success/databus",
    "noir/test_programs/execution_success/databus_composite_calldata",
    "noir/test_programs/execution_success/databus_two_calldata",
    "noir/test_programs/execution_success/databus_two_calldata_simple",
    "noir/test_programs/execution_success/regression_7143",
    "noir/test_programs/execution_success/regression_7612",
    "noir/test_programs/execution_success/regression_claude_1124",
    "noir/test_programs/execution_failure/regression_databus_out_of_bounds",
];

/// The frontend's note refusing the data bus.
pub(crate) const DATA_BUS_REFUSAL: &str = "the data bus is not supported";

/// The frontend's refusal of `Field::from` on an unsigned integer type the standard library has
/// no impl for, as it has none for a type wider than a field element holds injectively.
pub(crate) const WIDE_FIELD_FROM_REFUSAL: &str = "No matching impl found for `Field: From<u";

/// The start of the frontend's refusal of an `as` from `Field`; the target type follows it. An
/// `as` to `Field` is refused with the two types the other way round, which this does not match.
pub(crate) const CAST_OUT_OF_FIELD_REFUSAL: &str = "Cannot cast `Field` as `";

/// Every field-agnostic override: [`TEST_EXPECTATION_OVERRIDES`] and the data-bus fixtures.
pub(crate) fn test_expectation_overrides() -> impl Iterator<Item = (&'static str, TestExpectation)>
{
    TEST_EXPECTATION_OVERRIDES.iter().copied().chain(
        DATA_BUS_FIXTURES
            .iter()
            .map(|name| (*name, TestExpectation::CompileRejection(DATA_BUS_REFUSAL))),
    )
}

/// Expectations that hold on one field only. Each overrides the entry's expectation on its field.
pub(crate) const FIELD_EXPECTATION_OVERRIDES: &[(&str, FieldId, TestExpectation)] = &[
    // `u64::unsafe_from(0 - 1)` depends on the field, and the fixture's `return` holds bn254's
    // value.
    (
        "noir/test_programs/execution_success/cast_regression_7776",
        FieldId::Goldilocks,
        TestExpectation::ReturnMismatch,
    ),
    // These return a constant sized to the field, as a `u128` or as bytes, and each fixture's
    // `return` holds bn254's value.
    (
        "noir/test_programs/execution_success/regression_10180",
        FieldId::Goldilocks,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_10180",
        FieldId::Bls12381,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_8755",
        FieldId::Goldilocks,
        TestExpectation::ReturnMismatch,
    ),
    // These return the bytes of `-1`, which depend on the field, and each fixture's `return` holds
    // bn254's value.
    (
        "noir/test_programs/execution_success/regression_9208",
        FieldId::Goldilocks,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_9303",
        FieldId::Goldilocks,
        TestExpectation::ReturnMismatch,
    ),
    // These call `Field::from` on a `u64` or `u128`, which Goldilocks cannot hold injectively.
    (
        "noir/test_programs/execution_success/regression_8519",
        FieldId::Goldilocks,
        TestExpectation::CompileRejection(WIDE_FIELD_FROM_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/regression_brillig_const_fold_self_dedup",
        FieldId::Goldilocks,
        TestExpectation::CompileRejection(WIDE_FIELD_FROM_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/regression_struct_array_conditional",
        FieldId::Goldilocks,
        TestExpectation::CompileRejection(WIDE_FIELD_FROM_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/unsafe_range_constraint",
        FieldId::Goldilocks,
        TestExpectation::CompileRejection(WIDE_FIELD_FROM_REFUSAL),
    ),
    // These depend on an external library that uses `as` between `Field` and an integer: `poseidon`
    // for Noir's programs, and for `passport_08` also `noir-bignum`, `noir_rsa`, `sha256`, `sha1`
    // and `sha512`. On Goldilocks they fail regardless, on the libraries' bn254 constants.
    (
        "noir_tests/passport_08_complete_age_check",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/bench_2_to_17",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/no_predicates_numeric_generic_poseidon",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/poseidon_bn254_hash_width_3",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/poseidonsponge_x5_254",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/regression_5252",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/regression_5615",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    (
        "noir/test_programs/execution_success/uhashmap",
        FieldId::Bn254,
        TestExpectation::CompileRejection(CAST_OUT_OF_FIELD_REFUSAL),
    ),
    // These return a value computed from a negative `Field`, and the fixture's `return` holds
    // bn254's value.
    (
        "noir/test_programs/execution_success/cast_regression_7776",
        FieldId::Bls12381,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_8755",
        FieldId::Bls12381,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_9208",
        FieldId::Bls12381,
        TestExpectation::ReturnMismatch,
    ),
    (
        "noir/test_programs/execution_success/regression_9303",
        FieldId::Bls12381,
        TestExpectation::ReturnMismatch,
    ),
    // This asserts that a negated `Field` cast to `u128` has bn254's value.
    (
        "noir/test_programs/execution_success/regression_8519",
        FieldId::Bls12381,
        TestExpectation::WitgenTrap,
    ),
    // The `#[field(bls12_381)]` variant of `foo` returns 3, which the input of 3 does not exceed.
    (
        "noir/test_programs/execution_success/field_attribute",
        FieldId::Bls12381,
        TestExpectation::WitgenTrap,
    ),
    // This assumes bn254's modulus, so R1CS generation proves it unsatisfiable on every other
    // field.
    (
        "noir/test_programs/execution_success/modulus",
        FieldId::Goldilocks,
        TestExpectation::ExecutionFailure,
    ),
    (
        "noir/test_programs/execution_success/modulus",
        FieldId::Bls12381,
        TestExpectation::ExecutionFailure,
    ),
    // This has a variant for bn254 and one off it written for Goldilocks, which R1CS generation
    // proves unsatisfiable on BLS12-381.
    (
        "noir/test_programs/execution_success/to_bytes_integration",
        FieldId::Bls12381,
        TestExpectation::ExecutionFailure,
    ),
    // This compares a power of 2 with its value on bn254 or on Goldilocks, so its assertion fails
    // on BLS12-381.
    (
        "noir_tests/power",
        FieldId::Bls12381,
        TestExpectation::WitgenTrap,
    ),
];

/// The fixture file naming the error the compiler refuses the fixture with, which makes the
/// fixture's expectation a [`TestExpectation::CompileRejection`] of that text.
pub(crate) const EXPECTED_ERROR_FILE: &str = "expected_error.txt";

/// The text of the [`EXPECTED_ERROR_FILE`] in the package at `root`, if it has a nonempty one. It
/// lives as long as the run, as a [`TestExpectation`] holds it.
pub(crate) fn expected_error_of(root: &Path) -> Option<&'static str> {
    let text = fs::read_to_string(root.join(EXPECTED_ERROR_FILE)).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| &*Box::leak(text.to_string().into_boxed_str()))
}

/// Whether `error` says `text`: in one of its diagnostics, where it has them, or in its rendering
/// otherwise. A frontend rendering also holds warnings and source lines, either of which could
/// contain the text by chance, so an error with diagnostics is held to them.
pub(crate) fn error_says(error: &DriverError, text: &str) -> bool {
    match error {
        DriverError::NoirCompilerError { diagnostics, .. } => diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|diagnostic| {
                std::iter::once(diagnostic.message.as_str())
                    .chain(
                        diagnostic
                            .secondaries
                            .iter()
                            .map(|label| label.message.as_str()),
                    )
                    .chain(diagnostic.notes.iter().map(String::as_str))
                    .any(|said| said.contains(text))
            }),
        DriverError::LoweringRefused(diagnostics)
        | DriverError::UnsatisfiableProgram(diagnostics) => {
            diagnostics.iter().any(|diagnostic| diagnostic.says(text))
        }
        other => other.to_string().contains(text),
    }
}

/// Whether the frontend's refusal `error` of a fixture on `field` is the one the fixture expects.
/// A fixture with an `expected` text ([`TestExpectation::CompileRejection`]) is held to that text
/// on every field. On any other fixture a frontend refusal counts on bn254 only: off bn254 it can
/// mean a missing builtin.
pub(crate) fn frontend_rejection_expected(
    field: FieldId,
    error: &DriverError,
    expected: Option<&str>,
) -> bool {
    match expected {
        Some(expected) => error_says(error, expected),
        None => field == FieldId::Bn254,
    }
}

/// Whether Mavros' compile-time refusal `error` of a fixture is the one the fixture expects. With
/// an `expected` text it is held to that text. Without one, a statically false assertion is an
/// expected failure, while a lowering refusal means a program Mavros does not support.
pub(crate) fn mavros_rejection_expected(error: &DriverError, expected: Option<&str>) -> bool {
    match expected {
        Some(expected) => error_says(error, expected),
        None => !matches!(error, DriverError::LoweringRefused(_)),
    }
}

/// The expectation for `entry` on `field`.
pub(crate) fn expectation_on(entry: &TestEntry, field: FieldId) -> TestExpectation {
    expectation_in(FIELD_EXPECTATION_OVERRIDES, entry, field)
}

/// The expectation for `entry` on `field`, where `overrides` gives the field-specific ones.
pub(crate) fn expectation_in(
    overrides: &[(&str, FieldId, TestExpectation)],
    entry: &TestEntry,
    field: FieldId,
) -> TestExpectation {
    overrides
        .iter()
        .find(|(name, on, _)| *name == entry.display_name && *on == field)
        .map_or(entry.expectation, |(_, _, expectation)| *expectation)
}

/// Every override names a discovered test, and none is given twice or given to a fixture that
/// names its expected error itself. An override naming one of Noir's programs is checked only
/// when `noir_programs_found`, since every one would look stale without them.
///
/// # Panics
///
/// On an override naming no test in `entries`, as a renamed or deleted fixture leaves, on a name
/// given twice in the same table, or on an override of a fixture with an [`EXPECTED_ERROR_FILE`],
/// which the override would silently replace.
pub(crate) fn validate_overrides(
    entries: &[TestEntry],
    overrides: &[(&str, TestExpectation)],
    field_overrides: &[(&str, FieldId, TestExpectation)],
    noir_programs_found: bool,
) {
    let names = overrides.iter().map(|(name, _)| (*name, None)).chain(
        field_overrides
            .iter()
            .map(|(name, field, _)| (*name, Some(*field))),
    );
    let mut seen = HashSet::default();
    for (name, field) in names {
        assert!(
            seen.insert((name, field)),
            "`{name}` has two expectation overrides{}",
            field.map_or(String::new(), |field| format!(" on {}", field.name()))
        );
        if !noir_programs_found && name.starts_with("noir/") {
            continue;
        }
        let entry = entries
            .iter()
            .find(|entry| entry.display_name == name)
            .unwrap_or_else(|| panic!("the expectation override for `{name}` names no test"));
        assert!(
            !matches!(entry.expectation, TestExpectation::CompileRejection(_)),
            "`{name}` has an expectation override and an {EXPECTED_ERROR_FILE}"
        );
    }
}

/// Applies the field-agnostic overrides; [`expectation_on`] applies the per-field ones.
pub(crate) fn apply_test_expectation_overrides(entries: &mut [TestEntry]) {
    for entry in entries {
        if let Some((_, expectation)) =
            test_expectation_overrides().find(|(name, _)| *name == entry.display_name)
        {
            entry.expectation = expectation;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TestExpectation {
    ExecutionSuccess,
    ExecutionFailure,
    /// Witness generation traps, cleanly: a crash of the VM or of the host is still a crash. For a
    /// fixture expected to succeed on one field that traps on another, where
    /// [`TestExpectation::ExecutionFailure`] would also take a crash as its failure.
    WitgenTrap,
    InputFailure,
    ReturnMismatch,
    /// The compiler refuses the program before R1CS generation (the `COMPILED` stage), in the
    /// frontend or in a Mavros refusal, with an error saying the text.
    CompileRejection(&'static str),
}
