#!/usr/bin/env python3
"""Measures the non-native field arithmetic behind ECDSA on the current working tree.

Builds the test runner, runs a fixed set of programs through its native stages on each field, and
writes `<out-dir>/<label>.md` with:

- rows, columns and bytecode of one ECDSA verification per backend,
- the marginal rows of one field operation and of one curve addition step,
- timings of the ECDSA programs, which are noisy and kept apart from the rest.

Use one label per compiler and stdlib state, so that the files of two states can be diffed:

    python3 scripts/measure-bignum.py <label>

The programs are generated under `target/bignum-measure`. Each runner child is stopped where the
WASM stages start, and killed if it passes `MAX_RSS_GIB` or `MAX_SECONDS`.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "target/debug/test-runner"
WORK = REPO / "target/bignum-measure"

NATIVE_STAGES = [
    "COMPILED", "R1CS", "COMPILE", "WITGEN_RUN", "WITGEN_CORRECT", "WITGEN_NOLEAK", "AD_RUN",
    "AD_CORRECT", "AD_NOLEAK",
]
MAX_RSS_GIB = 5
MAX_SECONDS = 150

# The limbed fields of `vendor/bignum.nr` are gated to BN254.
LIMBED_FIELDS = ["bn254"]

# What each backend's secp256k1 base field is called, for the chains.
FQ = {
    "limbed": "std::mavros::vendor::bignum::fields::Secp256k1_Fq",
    "wide": "std::mavros::vendor::bignum_wide::Secp256k1_Fq",
}

# Sizes of the two chains a marginal cost is taken between. They put the programs at the size of
# an ECDSA verification, because the price of a range check depends on the program's size.
OPERATION_SIZES = (1000, 1200)
STEP_SIZES = (330, 405)

# The generator of secp256k1 and its double: two points with distinct x-coordinates.
POINT_G = (
    "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
    "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8",
)
POINT_2G = (
    "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5",
    "1ae168fea63dc339a3c58419466ceaeef7f632653266d0e1236431a950cfe52a",
)

# -- Programs -------------------------------------------------------------------------------------

# `__FQ__` is the backend's field type, `__K__` the chain's length, `__STEP__` one operation.
OPERATION_CHAIN = """use std::mavros::vendor::bignum::BigNum;
use __FQ__;

global K: u32 = __K__;

fn main(a: [u8; 32], b: [u8; 32]) {
    let mut x = Secp256k1_Fq::from_be_bytes(a);
    let b = Secp256k1_Fq::from_be_bytes(b);
    for _ in 0..K {
        __STEP__
    }
    assert(x != Secp256k1_Fq::zero());
}
"""

OPERATIONS = {
    "mul": ("`x = x * b`", ["limbed", "wide"], "x = x * b;"),
    "chk": (
        "a hinted product pinned by `evaluate_quadratic_expression`, as the curve gadgets do",
        ["limbed", "wide"],
        """// Safety: the hint is constrained right below.
        let r = unsafe { x.__mul(b) };
        r.validate_in_range();
        Secp256k1_Fq::evaluate_quadratic_expression([[x]], [[false]], [[b]], [[false]], [r], [true]);
        x = r;""",
    ),
    "add": ("`x = x + b`", ["wide"], "x = x + b;"),
    "sub": ("`x = x - b`", ["wide"], "x = x - b;"),
}

# `incomplete_add_with_hint` of `vendor/bigcurve.nr`, as it is.
STEP_GADGET = """use std::mavros::vendor::bignum::BigNum;
use __FQ__;

global K: u32 = __K__;

unconstrained fn add_hint(
    x1: Secp256k1_Fq,
    y1: Secp256k1_Fq,
    x2: Secp256k1_Fq,
    y2: Secp256k1_Fq,
) -> (Secp256k1_Fq, Secp256k1_Fq, Secp256k1_Fq) {
    let lambda = y2.__sub(y1).__mul(x2.__sub(x1).__invmod());
    let x3 = lambda.__mul(lambda).__sub(x1).__sub(x2);
    let y3 = lambda.__mul(x1.__sub(x3)).__sub(y1);
    (lambda, x3, y3)
}

fn main(a: [u8; 32], b: [u8; 32], c: [u8; 32], d: [u8; 32]) {
    let mut x1 = Secp256k1_Fq::from_be_bytes(a);
    let mut y1 = Secp256k1_Fq::from_be_bytes(b);
    let x2 = Secp256k1_Fq::from_be_bytes(c);
    let y2 = Secp256k1_Fq::from_be_bytes(d);
    for _ in 0..K {
        // Safety: constrained right below.
        let (lambda, x3, y3) = unsafe { add_hint(x1, y1, x2, y2) };
        x3.validate_in_range();
        y3.validate_in_range();
        lambda.validate_in_range();
        x1.assert_is_not_equal(x2);
        Secp256k1_Fq::evaluate_quadratic_expression(
            [[lambda]], [[false]], [[x2, x1]], [[false, true]], [y2, y1], [true, false],
        );
        Secp256k1_Fq::evaluate_quadratic_expression(
            [[lambda]], [[false]], [[lambda]], [[false]], [x3, x2, x1], [true, true, true],
        );
        Secp256k1_Fq::evaluate_quadratic_expression(
            [[lambda]], [[false]], [[x3, x1]], [[false, true]], [y3, y1], [false, false],
        );
        x1 = x3;
        y1 = y3;
    }
    assert(x1 != Secp256k1_Fq::zero());
    assert(y1 != Secp256k1_Fq::zero());
}
"""

# Only the slope is hinted; `x3` and `y3` come out of the type's `*` and `-`.
#
# Not measured on the limbed fields: 330 steps there take 11.7 GiB and 5 minutes in R1CS.
STEP_OPERATORS = """use std::mavros::vendor::bignum::BigNum;
use __FQ__;

global K: u32 = __K__;

unconstrained fn lambda_hint(
    x1: Secp256k1_Fq,
    y1: Secp256k1_Fq,
    x2: Secp256k1_Fq,
    y2: Secp256k1_Fq,
) -> Secp256k1_Fq {
    y2.__sub(y1).__mul(x2.__sub(x1).__invmod())
}

fn main(a: [u8; 32], b: [u8; 32], c: [u8; 32], d: [u8; 32]) {
    let mut x1 = Secp256k1_Fq::from_be_bytes(a);
    let mut y1 = Secp256k1_Fq::from_be_bytes(b);
    let x2 = Secp256k1_Fq::from_be_bytes(c);
    let y2 = Secp256k1_Fq::from_be_bytes(d);
    for _ in 0..K {
        // Safety: constrained right below.
        let lambda = unsafe { lambda_hint(x1, y1, x2, y2) };
        lambda.validate_in_range();
        x1.assert_is_not_equal(x2);
        assert(lambda * (x2 - x1) == y2 - y1);
        let x3 = lambda * lambda - x1 - x2;
        let y3 = lambda * (x1 - x3) - y1;
        x1 = x3;
        y1 = y3;
    }
    assert(x1 != Secp256k1_Fq::zero());
    assert(y1 != Secp256k1_Fq::zero());
}
"""

# The same on raw `u256`: products in the shape `((a as u512) * (b as u512)) % (p as u512)`, one
# reduction per sum, and `==` on reduced values.
STEP_FUSED = """use std::mavros::vendor::bignum_wide::fns::from_be_bytes;

global K: u32 = __K__;
global P: u256 = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f;

fn mulmod(a: u256, b: u256) -> u256 {
    (((a as u512) * (b as u512)) % (P as u512)) as u256
}

// `a - b`, for `a` and `b` below `P`.
fn sub(a: u256, b: u256) -> u256 {
    (((a as u272) + (P as u272) - (b as u272)) % (P as u272)) as u256
}

// `a - b - c`, for all three below `P`.
fn sub2(a: u256, b: u256, c: u256) -> u256 {
    (((a as u272) + 2 * (P as u272) - (b as u272) - (c as u272)) % (P as u272)) as u256
}

unconstrained fn invert(val: u256) -> u256 {
    let mut result: u256 = 1;
    let mut base = val;
    let mut exponent: u256 = P - 2;
    for _ in 0..256 {
        if exponent & 1 == 1 {
            result = mulmod(result, base);
        }
        base = mulmod(base, base);
        exponent = exponent >> 1;
    }
    result
}

unconstrained fn lambda_hint(x1: u256, y1: u256, x2: u256, y2: u256) -> u256 {
    mulmod(sub(y2, y1), invert(sub(x2, x1)))
}

fn main(a: [u8; 32], b: [u8; 32], c: [u8; 32], d: [u8; 32]) {
    let mut x1 = from_be_bytes(a);
    let mut y1 = from_be_bytes(b);
    let x2 = from_be_bytes(c);
    let y2 = from_be_bytes(d);
    assert((x1 < P) & (y1 < P) & (x2 < P) & (y2 < P));
    for _ in 0..K {
        // Safety: constrained right below.
        let lambda = unsafe { lambda_hint(x1, y1, x2, y2) };
        assert(x1 != x2);
        assert(mulmod(lambda, sub(x2, x1)) == sub(y2, y1));
        let x3 = sub2(mulmod(lambda, lambda), x1, x2);
        let y3 = sub(mulmod(lambda, sub(x1, x3)), y1);
        x1 = x3;
        y1 = y3;
    }
    assert(x1 != 0);
    assert(y1 != 0);
}
"""

STEPS = {
    "gadget": (
        "`incomplete_add_with_hint` of `vendor/bigcurve.nr`: three hinted values, three checks",
        ["limbed", "wide"],
        STEP_GADGET,
    ),
    "operators": (
        "only the slope hinted, `x3` and `y3` from the type's `*` and `-`",
        ["wide"],
        STEP_OPERATORS,
    ),
    "fused": (
        "the same on raw `u256` with products as `((a as u512) * (b as u512)) % p`",
        ["u256"],
        STEP_FUSED,
    ),
}

CURVES = ["secp256k1", "secp256r1"]
ECDSA_BACKENDS = {
    "std": "`std::ecdsa_*::verify_signature`, with the backend the stdlib selects",
    "limbed": "`verify_ecdsa` on the 120-bit limbs of `vendor/bignum.nr`",
    "wide": "`verify_ecdsa` on the `u256` elements of `vendor/bignum_wide.nr`",
}


def ecdsa_source(curve, backend):
    """The stdlib's ECDSA wrapper for `curve`, as a program with its backend fixed."""
    name = curve.capitalize()
    param = f"SECP256{curve[-2:]}_PARAM"
    if backend == "limbed":
        imports = [
            f"std::mavros::vendor::bigcurve::curves::{curve}::{{{param}, {name}}}",
            f"std::mavros::vendor::bignum::fields::{{{name}_Fq, {name}_Fr}}",
        ]
    else:
        imports = [
            f"std::mavros::vendor::bignum_wide::curves::{curve}::{{{param}, {name}}}",
            f"std::mavros::vendor::bignum_wide::{{{name}_Fq, {name}_Fr}}",
        ]
    wrapper = (REPO / f"mavros_stdlib/replacements/ecdsa_{curve}.nr").read_text()
    marker = "/// Pure-Noir implementation"
    if marker not in wrapper:
        sys.exit(f"ecdsa_{curve}.nr no longer has the `{marker}` line this script cuts at")
    uses = "".join(f"use {path};\n" for path in imports)
    return f"""use std::mavros::replacements::ecdsa::verify_ecdsa;
use std::mavros::vendor::bignum::BigNum;
{uses}
fn main(hashed_message: [u8; 32], pub_key_x: [u8; 32], pub_key_y: [u8; 32], signature: [u8; 64]) {{
    assert(ecdsa_{curve}(pub_key_x, pub_key_y, signature, hashed_message, true));
}}

{wrapper[wrapper.index(marker):]}"""


def write_package(name, source, prover):
    package = WORK / "pkgs" / name
    (package / "src").mkdir(parents=True)
    (package / "Nargo.toml").write_text(
        f'[package]\nname = "{name}"\ntype = "bin"\nauthors = [""]\n\n[dependencies]\n'
    )
    (package / "src/main.nr").write_text(source)
    (package / "Prover.toml").write_text(prover)
    return package


def byte_array(hex_string):
    return str(list(bytes.fromhex(hex_string)))


def programs(fields, runs):
    """Every program to run, as `(key, package path, fields, runs)`."""
    limbed = [field for field in fields if field in LIMBED_FIELDS]
    fields_of = {"std": fields, "limbed": limbed, "wide": fields, "u256": fields}
    result = []

    for curve in CURVES:
        test = REPO / f"noir_tests/ecdsa_{curve}_constrained"
        result.append((("ecdsa", curve, "std"), test, fields, runs))
        for backend in ("limbed", "wide"):
            package = write_package(
                f"ecdsa_{curve}_{backend}",
                ecdsa_source(curve, backend),
                (test / "Prover.toml").read_text(),
            )
            result.append((("ecdsa", curve, backend), package, fields_of[backend], runs))

    operands = f"a = {byte_array(POINT_2G[0])}\nb = {byte_array(POINT_2G[1])}\n"
    points = operands + f"c = {byte_array(POINT_G[0])}\nd = {byte_array(POINT_G[1])}\n"
    for operation, (_, backends, step) in OPERATIONS.items():
        for backend in backends:
            for size in OPERATION_SIZES:
                source = (
                    OPERATION_CHAIN.replace("__STEP__", step)
                    .replace("__FQ__", FQ[backend])
                    .replace("__K__", str(size))
                )
                package = write_package(f"{operation}_{backend}_{size}", source, operands)
                result.append((("operation", operation, backend, size), package, fields_of[backend], 1))
    for form, (_, backends, template) in STEPS.items():
        for backend in backends:
            for size in STEP_SIZES:
                source = template.replace("__FQ__", FQ.get(backend, "")).replace("__K__", str(size))
                package = write_package(f"step_{form}_{backend}_{size}", source, points)
                result.append((("step", form, backend, size), package, fields_of[backend], 1))
    return result


# -- Running --------------------------------------------------------------------------------------


def run_child(package, field):
    """One runner child up to its WASM stages: stage outcomes and times, sizes, peak memory."""
    environment = dict(os.environ, TMPDIR=str(WORK / "tmp"))
    with open(WORK / "tmp/stderr.txt", "w+") as stderr:
        child = subprocess.Popen(
            [str(RUNNER), "--run-single", str(package), "--field", field],
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            env=environment,
            cwd=REPO,
        )
        started = time.monotonic()
        result = {"stages": {}, "times": {}}

        def watchdog():
            page_kib = os.sysconf("SC_PAGE_SIZE") // 1024
            while child.poll() is None:
                try:
                    rss_kib = int(Path(f"/proc/{child.pid}/statm").read_text().split()[1]) * page_kib
                except (OSError, ValueError, IndexError):
                    return
                elapsed = time.monotonic() - started
                if rss_kib > MAX_RSS_GIB * 1024 * 1024 or elapsed > MAX_SECONDS:
                    result["killed"] = f"killed at {rss_kib // 1024} MiB, {elapsed:.0f} s"
                    child.kill()
                    return
                time.sleep(0.5)

        threading.Thread(target=watchdog, daemon=True).start()

        stage_started = {}
        for line in child.stdout:
            now = time.monotonic()
            parts = line.strip().split(":")
            if parts[0] == "START":
                if parts[1] == "WASM_COMPILE":
                    child.kill()
                    break
                stage_started[parts[1]] = now
            elif parts[0] == "END" and len(parts) >= 3:
                stage, outcome = parts[1], parts[2]
                result["stages"][stage] = outcome
                result["times"][stage] = now - stage_started.get(stage, started)
                if stage == "R1CS" and outcome == "ok":
                    result["rows"], result["cols"] = int(parts[3]), int(parts[4])
                if stage == "COMPILE" and outcome == "ok":
                    result["bytecode"] = int(parts[3])
        child.stdout.close()
        _, _, usage = os.wait4(child.pid, 0)
        result["rss_mib"] = usage.ru_maxrss // 1024
        stderr.seek(0)
        result["stderr"] = stderr.read()
    return result


def status(result):
    if "killed" in result:
        return result["killed"]
    failed = [f"{stage}:{outcome}" for stage, outcome in result["stages"].items() if outcome != "ok"]
    if failed:
        return ", ".join(failed)
    missing = [stage for stage in NATIVE_STAGES if stage not in result["stages"]]
    return f"no {missing[0]}" if missing else "ok"


def measure(package, field, runs):
    """`runs` children of one program, folded: sizes once, the least time of each stage."""
    children = [run_child(package, field) for _ in range(runs)]
    first = children[0]
    folded = {
        "status": status(first),
        "rows": first.get("rows"),
        "cols": first.get("cols"),
        "bytecode": first.get("bytecode"),
        "rss_mib": max(child["rss_mib"] for child in children),
        "times": {
            stage: min(child["times"][stage] for child in children if stage in child["times"])
            for stage in first["times"]
        },
    }
    for child in children[1:]:
        if status(child) != folded["status"] or any(
            child.get(size) != first.get(size) for size in ("rows", "cols", "bytecode")
        ):
            folded["status"] = "differs between runs"
    if folded["status"] != "ok":
        print(first["stderr"][-2000:], file=sys.stderr)
    return folded


# -- Report ---------------------------------------------------------------------------------------


def wrap(text, bullet=False):
    """`text` as a paragraph or a list item, wrapped the way `dprint check` wants it."""
    return textwrap.fill(
        text,
        width=100,
        initial_indent="- " if bullet else "",
        subsequent_indent="  " if bullet else "",
        break_long_words=False,
        break_on_hyphens=False,
    )


def table(headers, rows, numeric):
    """A Markdown table with padded cells; the columns from `numeric` on are right-aligned."""
    cells = [headers] + rows
    widths = [max(3, *(len(row[i]) for row in cells)) for i in range(len(headers))]

    def line(row):
        padded = [
            cell.rjust(width) if i >= numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(row, widths))
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [
        "-" * (width - 1) + ":" if i >= numeric else "-" * width for i, width in enumerate(widths)
    ]
    return "\n".join([line(headers), "| " + " | ".join(rule) + " |"] + [line(row) for row in rows])


def number(value):
    return "-" if value is None else str(value)


def marginal(low, high, key, sizes):
    if low is None or high is None or low[key] is None or high[key] is None:
        return "-"
    return f"{(high[key] - low[key]) / (sizes[1] - sizes[0]):.1f}"


def git(*arguments):
    return subprocess.run(
        ["git", *arguments], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()


def tree_state():
    lines = [f"- Commit: `{git('rev-parse', '--short', 'HEAD')}` on `{git('branch', '--show-current')}`"]
    merged = git("rev-parse", "-q", "--verify", "--short", "MERGE_HEAD")
    if merged:
        name = git(
            "name-rev", "--name-only", "--refs=refs/remotes/*", "--exclude=*/HEAD", "MERGE_HEAD"
        )
        lines.append(f"- Merged in, uncommitted: `{merged}` (`{name.removeprefix('remotes/')}`)")
    else:
        changed = git("status", "--porcelain", "--untracked-files=no").splitlines()
        if changed:
            lines.append(f"- Tracked files with uncommitted changes: {len(changed)}")
            lines += [f"  - `{entry[3:]}`" for entry in changed[:20]]
    return lines


def chain_section(results, fields, kinds, sizes, what):
    rows = []
    for kind, (_, backends, _) in kinds.items():
        for backend in backends:
            for field in fields:
                low = results.get((what, kind, backend, sizes[0], field))
                high = results.get((what, kind, backend, sizes[1], field))
                if low is None and high is None:
                    continue
                states = {result["status"] for result in (low, high) if result is not None}
                rows.append([
                    kind,
                    backend,
                    field,
                    "ok" if states == {"ok"} else "; ".join(sorted(states - {"ok"})),
                    number(low and low["rows"]),
                    number(high and high["rows"]),
                    marginal(low, high, "rows", sizes),
                    marginal(low, high, "cols", sizes),
                ])
    headers = [
        what.capitalize(), "Backend", "Field", "Native stages", f"Rows at {sizes[0]}",
        f"Rows at {sizes[1]}", "Rows each", "Columns each",
    ]
    legend = [wrap(f"`{kind}`: {description}", True) for kind, (description, _, _) in kinds.items()]
    return legend + ["", table(headers, rows, 4)]


def report(label, fields, runs, results):
    lines = [f"# Bignum and ECDSA measurements: {label}", ""]
    lines += tree_state()
    lines += [
        "- Runner: test profile, native stages only",
        "- Written by `scripts/measure-bignum.py`",
        "",
        "## One ECDSA verification",
        "",
    ]
    lines += [
        wrap(f"`{backend}`: {description}", True)
        for backend, description in ECDSA_BACKENDS.items()
    ]
    rows, timings = [], []
    for curve in CURVES:
        for backend in ECDSA_BACKENDS:
            for field in fields:
                result = results.get(("ecdsa", curve, backend, field))
                if result is None:
                    continue
                rows.append([
                    curve, backend, field, result["status"], number(result["rows"]),
                    number(result["cols"]), number(result["bytecode"]),
                ])
                times = result["times"]
                compiled = [times.get(stage) for stage in ("COMPILED", "R1CS", "COMPILE")]
                timings.append([
                    curve,
                    backend,
                    field,
                    "-" if None in compiled else f"{sum(compiled):.2f}",
                    f"{times['WITGEN_RUN']:.2f}" if "WITGEN_RUN" in times else "-",
                    f"{times['AD_RUN']:.2f}" if "AD_RUN" in times else "-",
                    str(result["rss_mib"]),
                ])
    headers = ["Curve", "Backend", "Field", "Native stages", "Rows", "Columns", "Bytecode"]
    lines += ["", table(headers, rows, 4), ""]

    lines += [
        "## One field operation",
        "",
        wrap(
            f"A chain of operations on secp256k1's base field, at {OPERATION_SIZES[0]} and "
            f"{OPERATION_SIZES[1]} of them. One operation costs the difference divided by "
            f"{OPERATION_SIZES[1] - OPERATION_SIZES[0]}."
        ),
        "",
    ]
    lines += chain_section(results, fields, OPERATIONS, OPERATION_SIZES, "operation")
    lines += [
        "",
        "## One curve addition step",
        "",
        wrap(
            f"A chain of incomplete additions on secp256k1, at {STEP_SIZES[0]} and "
            f"{STEP_SIZES[1]} of them. One step costs the difference divided by "
            f"{STEP_SIZES[1] - STEP_SIZES[0]}."
        ),
        "",
    ]
    lines += chain_section(results, fields, STEPS, STEP_SIZES, "step")
    lines += [
        "",
        "## Timings of the ECDSA programs",
        "",
        wrap(
            f"Seconds, the least of {runs} runs, and the peak resident memory. These vary between "
            "runs of one state by a quarter or so, unlike everything above."
        ),
        "",
    ]
    headers = ["Curve", "Backend", "Field", "Compile", "Witgen", "AD", "Peak MiB"]
    lines += [table(headers, timings, 3), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("label", help="names the state measured, and the report file")
    parser.add_argument("--fields", default="bn254,goldilocks", help="comma-separated")
    parser.add_argument("--runs", type=int, default=3, help="runs of each ECDSA program")
    parser.add_argument("--out-dir", default=str(REPO / "measurements/bignum"))
    parser.add_argument("--build-jobs", type=int, help="`-j` of the runner's cargo build")
    parser.add_argument("--no-build", action="store_true", help="use the runner as built")
    arguments = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", arguments.label):
        sys.exit("the label may hold letters, digits and `._+-` only")
    fields = arguments.fields.split(",")

    # As the Makefile does: everything below runs inside the dev shell.
    if not os.environ.get("IN_NIX_SHELL"):
        if shutil.which("nix") is None:
            sys.exit("run this inside the dev shell: nix develop --command python3 " + sys.argv[0])
        os.execvp("nix", ["nix", "develop", "--command", sys.executable, *sys.argv])

    if not arguments.no_build:
        jobs = ["-j", str(arguments.build_jobs)] if arguments.build_jobs else []
        subprocess.run(
            ["cargo", "build", "--profile", "test", "--bin", "test-runner", *jobs],
            cwd=REPO,
            check=True,
        )

    shutil.rmtree(WORK, ignore_errors=True)
    (WORK / "tmp").mkdir(parents=True)
    results = {}
    for key, package, program_fields, program_runs in programs(fields, arguments.runs):
        for field in program_fields:
            result = measure(package, field, program_runs)
            results[(*key, field)] = result
            print(
                f"{package.name} {field}: {result['status']}, {number(result['rows'])} rows",
                flush=True,
            )
    shutil.rmtree(WORK / "tmp")

    output = Path(arguments.out_dir) / f"{arguments.label}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report(arguments.label, fields, arguments.runs, results))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
