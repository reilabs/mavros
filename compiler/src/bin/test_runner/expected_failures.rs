//! TEMPORARY: tests listed as expected to fail on a field. The run reports each as a success
//! stating the listed reason, without running it, so the reason is never checked.

use super::*;

/// The file listing the expected failures, in the directory the run starts in. A run without it
/// has none.
pub(crate) const EXPECTED_FAILURES_FILE: &str = "expected_failures.txt";

/// The stage whose cell states an expected failure's reason, and its column in the report.
pub(crate) const EXPECTED_FAILURE_STEP: &str = "COMPILED";
pub(crate) const EXPECTED_FAILURE_COLUMN: &str = "Compiled";

/// What a stage cell reads other than a reason.
const STATUS_CELLS: &[&str] = &["✅", "❌", "💥", "➖", "N/A", "🚫"];

/// A test expected to fail on a field, for a reason the report states in place of its stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExpectedFailure {
    /// The test's name, as the report's `Test` column gives it.
    pub(crate) test: String,
    pub(crate) field: FieldId,
    pub(crate) reason: String,
}

/// The expected failures `content` lists, one per line as `<test> [<field>]: <reason>`. Blank
/// lines and lines starting with `#` are skipped.
///
/// # Errors
///
/// On a line of another form, an unknown field, or a reason a report cell cannot hold: an empty
/// one, one with a `|`, or one that reads as a stage's status.
pub(crate) fn parse_expected_failures(content: &str) -> Result<Vec<ExpectedFailure>, String> {
    content
        .lines()
        .enumerate()
        .map(|(index, line)| (index + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(|(number, line)| {
            parse_expected_failure(line).map_err(|error| format!("line {number}: {error}"))
        })
        .collect()
}

fn parse_expected_failure(line: &str) -> Result<ExpectedFailure, String> {
    const FORM: &str = "expected `<test> [<field>]: <reason>`";
    let (test, rest) = line.split_once('[').ok_or(FORM)?;
    let (field, reason) = rest.split_once("]:").ok_or(FORM)?;
    let (test, reason) = (test.trim(), reason.trim());
    if test.is_empty() {
        return Err(FORM.into());
    }
    let field: FieldId = field.trim().parse().map_err(|error| format!("{error}"))?;
    if reason.is_empty() || reason.contains('|') || !cell_is_expected_failure(reason) {
        return Err(format!("the reason {reason:?} cannot fill a report cell"));
    }
    Ok(ExpectedFailure {
        test: test.to_string(),
        field,
        reason: reason.to_string(),
    })
}

/// The expected failures the file at `path` lists, or none if there is no such file.
///
/// # Panics
///
/// If the file cannot be read, or [`parse_expected_failures`] refuses it.
pub(crate) fn load_expected_failures(path: &Path) -> Vec<ExpectedFailure> {
    match fs::read_to_string(path) {
        Ok(content) => parse_expected_failures(&content)
            .unwrap_or_else(|error| panic!("{}, {error}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => panic!("Cannot read {}: {error}", path.display()),
    }
}

/// Every expected failure names a discovered test, and none is listed twice on a field. One naming
/// one of Noir's programs is checked only when `noir_programs_found`, as [`validate_overrides`]
/// does.
///
/// # Panics
///
/// On an expected failure naming no test in `entries`, or listed twice on a field.
pub(crate) fn validate_expected_failures(
    entries: &[TestEntry],
    failures: &[ExpectedFailure],
    noir_programs_found: bool,
) {
    let mut seen = HashSet::default();
    for ExpectedFailure { test, field, .. } in failures {
        assert!(
            seen.insert((test.as_str(), *field)),
            "`{test}` is listed as an expected failure twice on {}",
            field.name()
        );
        if !noir_programs_found && test.starts_with("noir/") {
            continue;
        }
        assert!(
            entries.iter().any(|entry| entry.display_name == *test),
            "the expected failure `{test}` names no test"
        );
    }
}

/// The reason `entry` is expected to fail on `field`, if `failures` lists it.
pub(crate) fn expected_failure_on<'a>(
    failures: &'a [ExpectedFailure],
    entry: &TestEntry,
    field: FieldId,
) -> Option<&'a str> {
    failures
        .iter()
        .find(|failure| failure.test == entry.display_name && failure.field == field)
        .map(|failure| failure.reason.as_str())
}

/// The status stating `reason`, which lives as long as the run, as a [`Status`] holds it.
pub(crate) fn expected_failure_status(reason: &str) -> Status {
    Status::ExpectedFailure(Box::leak(reason.to_string().into_boxed_str()))
}

/// The result of a test expected to fail: [`EXPECTED_FAILURE_STEP`] states `reason`, and every
/// other stage is N/A.
pub(crate) fn expected_failure_result(name: &str, field: FieldId, reason: &str) -> TestResult {
    let steps = STEP_KEYS
        .iter()
        .map(|&key| {
            let status = if key == EXPECTED_FAILURE_STEP {
                expected_failure_status(reason)
            } else {
                Status::NotApplicable
            };
            (key.to_string(), status)
        })
        .collect();
    TestResult {
        steps,
        ..ignored_test_result(name, field)
    }
}

/// Whether a stage cell states an expected failure's reason rather than a status.
pub(crate) fn cell_is_expected_failure(cell: &str) -> bool {
    !STATUS_CELLS.contains(&cell)
}
