#!/usr/bin/env bash
# Collects the size of every freiwire test on both fields into a markdown report, next to the Noir
# blake2s test for comparison with `freiwire_tests/blake2s_32`.
#
#     scripts/freiwire-stats.sh <report.md> [jobs]
#
# Correctness is the corpus jobs' business: this only reports numbers, and fails only when the test
# runner cannot run at all.
set -euo pipefail

cd "$(dirname "$0")/.."

report=${1:?usage: freiwire-stats.sh <report.md> [jobs]}
jobs=${2:-4}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

only=(--only noir_tests/blake2s)
for dir in freiwire_tests/*/ freiwire_failure_tests/*/; do
    only+=(--only "${dir%/}")
done

cargo run --release --bin test-runner -- "${only[@]}" --output "$work/status.md" --jobs "$jobs"

# The test runner's table, cut down to the size columns, by name rather than position.
awk -F' *\\| *' '
    NR == 1 {
        for (i = 2; i < NF; i++) column[$i] = i
        split("Test|Field|Compiled|Witgen Correct|Rows|Cols|Bytecode Size|WASM Size", keep, "|")
        line = "|"; rule = "|"
        for (k = 1; k in keep; k++) { line = line " " keep[k] " |"; rule = rule " --- |" }
        print line; print rule
        next
    }
    /^\| [a-z]/ {
        line = "|"
        for (k = 1; k in keep; k++) line = line " " $(column[keep[k]]) " |"
        print line
    }
' "$work/status.md" >"$work/table.md"

{
    echo "## Freiwire stats"
    echo
    echo "Rows and columns of the R1CS, and the witness generator's size in bytes, per test and field."
    echo "\`noir_tests/blake2s\` is the Noir program to compare \`freiwire_tests/blake2s_32\` with."
    echo
    cat "$work/table.md"
} >"$report"
