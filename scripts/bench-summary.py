#!/usr/bin/env python3
"""Summarises a `test-runner --bench` table: Goldilocks against BN254, test by test.

Usage: scripts/bench-summary.py [TABLE.csv] [--top N] [--floor-ms MS] > summary.md

Only the tests that compile on both fields are compared. A ratio is Goldilocks over BN254, and is
left out of a metric's distribution where either side is zero; the totals count every test.
"""

import argparse
import csv
import math
import statistics
import sys
from collections import Counter

BASE, OTHER = "bn254", "goldilocks"
ELEMENT_BYTES = {"bn254": 32, "goldilocks": 8}
PHASES = [
    "project",
    "frontend",
    "struct_access",
    "monomorphize",
    "spill_witness",
    "r1cs",
    "bytecode",
]
# Phase groups: the cost every program pays, the Mavros passes, and everything after the frontend.
GROUPS = {
    "fixed (project + frontend)": ["project", "frontend"],
    "passes (struct_access .. spill_witness)": ["struct_access", "monomorphize", "spill_witness"],
    "backend (passes + r1cs + bytecode)": PHASES[2:],
}
BACKEND = "backend (passes + r1cs + bytecode)"
# Buckets of a test by its BN254 row count: (label, exclusive upper bound).
BUCKETS = [("under 1,000", 1_000), ("1,000 to 99,999", 100_000), ("100,000 and over", math.inf)]


def metrics(row):
    """The numbers compared for one `ok` row, by name, in report order."""
    n = lambda column: int(row[column])
    time = {phase: n(f"t_{phase}_us") for phase in PHASES}
    out = {"time: total": n("t_total_us")}
    for name, phases in GROUPS.items():
        out[f"time: {name}"] = sum(time[phase] for phase in phases)
    for phase in PHASES:
        out[f"time: {phase}"] = time[phase]
    for column in ["rows", "rows_algebraic", "rows_tables", "rows_lookups"]:
        out[column] = n(column)
    for column in [
        "cols",
        "cols_algebraic",
        "cols_multiplicities",
        "cols_challenges",
        "cols_tables",
        "cols_lookups",
    ]:
        out[column] = n(column)
    out["witness bytes (cols x element size)"] = n("cols") * ELEMENT_BYTES[row["field"]]
    out["nnz (A + B + C)"] = n("nnz_a") + n("nnz_b") + n("nnz_c")
    for column in ["nnz_a", "nnz_b", "nnz_c", "bytecode_bytes"]:
        out[column] = n(column)
    return out


def quantile(ordered, q):
    """The `q` quantile of an ordered list, interpolated."""
    position = q * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def times(ratio):
    return f"{ratio:.2f}x"


def short(test):
    return test.replace("noir/test_programs/", "")


def ratio_row(name, pairs):
    """One line of a ratio table for the metric `name` over `pairs` of (test, base, other)."""
    base_total = sum(pair[1][name] for pair in pairs)
    other_total = sum(pair[2][name] for pair in pairs)
    total = times(other_total / base_total) if base_total else "-"
    ratios = sorted(
        (other[name] / base[name], test)
        for test, base, other in pairs
        if base[name] > 0 and other[name] > 0
    )
    if not ratios:
        return [name, 0, "-", "-", "-", "-", "-", "-", total]
    values = [ratio for ratio, _ in ratios]
    return [
        name,
        len(values),
        times(statistics.median(values)),
        times(statistics.geometric_mean(values)),
        times(quantile(values, 0.1)),
        times(quantile(values, 0.9)),
        times(values[0]),
        f"{times(values[-1])} ({short(ratios[-1][1])})",
        total,
    ]


def number(value):
    """A count or a time for a table: three decimals below ten, one above, none where whole."""
    text = f"{value:,.3f}" if abs(value) < 10 else f"{value:,.1f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def median(samples):
    return statistics.median(value for value, _ in samples), None


def brief(label, samples, unit, pick):
    """A line of `pick` (`median` or `max`) of each field's `samples` of (value, test)."""
    cells = [label]
    for field in (BASE, OTHER):
        value, test = pick(samples[field])
        text = number(value / unit)
        cells.append(f"{text} (`{short(test)}`)" if test else text)
    return cells


RATIO_HEADER = ["Metric", "Tests", "Median", "Geomean", "P10", "P90", "Min", "Max", "Total"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", nargs="?", default="BENCH-compile.csv")
    parser.add_argument("--top", type=int, default=15, help="rows in each ranking")
    parser.add_argument(
        "--floor-ms",
        type=float,
        default=20.0,
        help="least BN254 backend time for a test to enter a time ranking",
    )
    args = parser.parse_args()

    with open(args.table, newline="") as file:
        rows = list(csv.DictReader(file))
    by_key = {(row["test"], row["field"]): row for row in rows}
    tests = sorted({row["test"] for row in rows})
    status = lambda test, field: by_key[(test, field)]["status"] if (test, field) in by_key else "-"

    print(f"# Compile benchmark: {OTHER} against {BASE}\n")
    print(f"Source: `{args.table}`, {len(rows)} rows, {len(tests)} tests.\n")

    # ── Coverage ──────────────────────────────────────────────────────
    print("## Coverage\n")
    outcomes = Counter((status(test, BASE), status(test, OTHER)) for test in tests)
    print(
        table(
            [f"{BASE} status", f"{OTHER} status", "Tests"],
            [[base, other, count] for (base, other), count in sorted(outcomes.items())],
        )
    )
    pairs = [
        (test, metrics(by_key[(test, BASE)]), metrics(by_key[(test, OTHER)]))
        for test in tests
        if status(test, BASE) == "ok" and status(test, OTHER) == "ok"
    ]
    print(f"Compared below: the {len(pairs)} tests that compile on both fields.\n")
    # ── The comparison in brief ───────────────────────────────────────
    print("## In brief\n")

    def of(name):
        """Each field's samples of the metric `name` over the compared tests."""
        return {
            field: [(pair[index][name], pair[0]) for pair in pairs]
            for index, field in [(1, BASE), (2, OTHER)]
        }

    nnz = "nnz (A + B + C)"
    print(
        table(
            ["", BASE, OTHER],
            [
                brief("Compile time, median (ms)", of("time: total"), 1e3, median),
                brief("Compile time, max (ms)", of("time: total"), 1e3, max),
                brief("Rows, median", of("rows"), 1, median),
                brief("Rows, max", of("rows"), 1, max),
                brief("Columns, median", of("cols"), 1, median),
                brief("Columns, max", of("cols"), 1, max),
                brief("Non-zeros of A + B + C, median", of(nnz), 1, median),
                brief("Non-zeros of A + B + C, max", of(nnz), 1, max),
            ],
        )
    )

    # ── Witness generation ────────────────────────────────────────────
    if "t_witgen_us" in rows[0]:
        print("## Witness generation\n")
        witgen = lambda test, field: by_key[(test, field)]["witgen"]
        ran = [
            test for test, _, _ in pairs if witgen(test, BASE) == "ok" == witgen(test, OTHER)
        ]
        print(
            f"Over the {len(ran)} compared tests whose witness generation succeeds on both "
            "fields, on the inputs of each test's `Prover.toml`.\n"
        )
        samples = {
            field: [(int(by_key[(test, field)]["t_witgen_us"]), test) for test in ran]
            for field in (BASE, OTHER)
        }
        print(
            table(
                ["", BASE, OTHER],
                [
                    brief("Witgen time, median (ms)", samples, 1e3, median),
                    brief("Witgen time, max (ms)", samples, 1e3, max),
                ],
            )
        )
        outcomes = Counter((witgen(test, BASE), witgen(test, OTHER)) for test, _, _ in pairs)
        print(
            table(
                [f"{BASE} witgen", f"{OTHER} witgen", "Tests"],
                [[base, other, count] for (base, other), count in sorted(outcomes.items())],
            )
        )

    single = [
        (row["test"], row["field"])
        for row in rows
        if row["status"] == "ok" and row["runs"] == "1"
    ]
    if single:
        print(f"Compiled once only, so their times are a single sample ({len(single)}):\n")
        for test, field in single:
            print(f"- `{short(test)}` on {field}")
        print()

    # ── Ratios over the whole set ─────────────────────────────────────
    print("## Ratios over all compared tests\n")
    print(
        "Per-test ratio distributions, and `Total` as the ratio of the sums, which the largest "
        "programs decide.\n"
    )
    names = list(pairs[0][1])
    print(table(RATIO_HEADER, [ratio_row(name, pairs) for name in names]))

    # ── By size ───────────────────────────────────────────────────────
    print(f"## By program size ({BASE} rows)\n")
    bucketed = []
    low = 0
    for label, high in BUCKETS:
        bucketed.append((label, [p for p in pairs if low <= p[1]["rows"] < high]))
        low = high
    headline = [
        "time: total",
        f"time: {BACKEND}",
        "time: r1cs",
        "rows",
        "cols",
        "witness bytes (cols x element size)",
        "nnz (A + B + C)",
        "bytecode_bytes",
    ]
    for label, bucket in bucketed:
        print(f"### {label}: {len(bucket)} tests\n")
        if bucket:
            print(table(RATIO_HEADER, [ratio_row(name, bucket) for name in headline]))

    # ── Absolute totals and time per row ──────────────────────────────
    print("## Totals and backend time per row\n")
    lines = []
    for label, bucket in bucketed + [("all", pairs)]:
        for index, field in [(1, BASE), (2, OTHER)]:
            total = sum(pair[index]["time: total"] for pair in bucket)
            backend = sum(pair[index][f"time: {BACKEND}"] for pair in bucket)
            row_count = sum(pair[index]["rows"] for pair in bucket)
            lines.append(
                [
                    label,
                    field,
                    len(bucket),
                    f"{total / 1e6:.1f}",
                    f"{backend / 1e6:.1f}",
                    f"{row_count:,}",
                    f"{backend / row_count:.2f}" if row_count else "-",
                ]
            )
    print(
        table(
            ["Size", "Field", "Tests", "Total s", "Backend s", "Rows", "Backend us per row"], lines
        )
    )

    # ── Where the time goes ───────────────────────────────────────────
    print("## Time by phase, summed over the compared tests\n")
    sums = {
        field: {phase: sum(pair[index][f"time: {phase}"] for pair in pairs) for phase in PHASES}
        for index, field in [(1, BASE), (2, OTHER)]
    }
    lines = []
    for phase in PHASES:
        base, other = sums[BASE][phase], sums[OTHER][phase]
        lines.append(
            [
                phase,
                f"{base / 1e6:.1f}",
                f"{100 * base / sum(sums[BASE].values()):.1f}%",
                f"{other / 1e6:.1f}",
                f"{100 * other / sum(sums[OTHER].values()):.1f}%",
                times(other / base),
            ]
        )
    print(table(["Phase", f"{BASE} s", "Share", f"{OTHER} s", "Share", "Ratio"], lines))

    # ── LogUp repetitions ─────────────────────────────────────────────
    print("## LogUp repetitions\n")
    repetitions = Counter(
        (by_key[(test, BASE)]["logup_repetitions"], by_key[(test, OTHER)]["logup_repetitions"])
        for test, _, _ in pairs
    )
    print(
        table(
            [f"{BASE}", f"{OTHER}", "Tests"],
            [[base, other, count] for (base, other), count in sorted(repetitions.items())],
        )
    )

    # ── Rankings ──────────────────────────────────────────────────────
    def ranking(title, name, candidates, key, reverse=True):
        print(f"### {title}\n")
        chosen = sorted(candidates, key=key, reverse=reverse)[: args.top]
        unit = 1e3 if name.startswith("time") else 1
        number = (lambda v: f"{v / unit:,.1f}") if unit != 1 else (lambda v: f"{v:,}")
        print(
            table(
                ["Test", f"{BASE}", f"{OTHER}", "Ratio"],
                [
                    [
                        f"`{short(test)}`",
                        number(base[name]),
                        number(other[name]),
                        times(other[name] / base[name]),
                    ]
                    for test, base, other in chosen
                ],
            )
        )

    print("## Rankings\n")
    with_rows = [p for p in pairs if p[1]["rows"] > 0 and p[2]["rows"] > 0]
    ratio_of = lambda name: lambda pair: pair[2][name] / pair[1][name]
    ranking("Largest row growth", "rows", with_rows, ratio_of("rows"))
    ranking("Largest row reduction", "rows", with_rows, ratio_of("rows"), reverse=False)
    ranking(
        "Most rows added",
        "rows",
        with_rows,
        lambda pair: pair[2]["rows"] - pair[1]["rows"],
    )
    backend = f"time: {BACKEND}"
    timed = [p for p in pairs if p[1][backend] >= args.floor_ms * 1e3 and p[2][backend] > 0]
    print(
        f"Time rankings take the {len(timed)} tests whose {BASE} backend time is at least "
        f"{args.floor_ms:g} ms; times are in ms.\n"
    )
    ranking("Largest backend slowdown", backend, timed, ratio_of(backend))
    ranking("Largest backend speedup", backend, timed, ratio_of(backend), reverse=False)
    ranking(
        "Most backend time added",
        backend,
        timed,
        lambda pair: pair[2][backend] - pair[1][backend],
    )


if __name__ == "__main__":
    sys.exit(main())
