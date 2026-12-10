//! Freiwire's total `bv…` operations, at the corners where they differ from the checked ones:
//! division and remainder by zero, `MIN / -1`, and shifts by the width or more. The fixtures in
//! `freiwire_tests/` use none of these, and a wrong value there is a silently wrong circuit.
//!
//! The expected values are Lean's `BitVec` semantics, which Freigen's operations are.

use std::fs;

use mavros_artifacts::{Bn254, Goldilocks, InputValueOrdered, MavrosField};
use mavros_compiler::{api, compiler::codegen::CodeGenOptions, driver::Driver};
use mavros_int_semantics::IntBits;

/// `(op a b)` on 8-bit operands, as unsigned patterns, and Lean's result.
const CASES: &[(&str, u8, u8, u8)] = &[
    ("bvAdd", 200, 100, 44),
    ("bvSub", 3, 5, 254),
    ("bvMul", 16, 17, 16),
    ("bvUDiv", 7, 0, 0),
    ("bvUMod", 7, 0, 7),
    // -128 / -1 wraps to -128.
    ("bvSDiv", 128, 255, 128),
    ("bvSDiv", 249, 0, 0),
    // The remainder takes the dividend's sign, the modulus the divisor's.
    ("bvSRem", 249, 2, 255),
    ("bvSRem", 249, 0, 249),
    ("bvSMod", 249, 2, 1),
    ("bvSMod", 7, 254, 255),
    ("bvSMod", 249, 0, 249),
    ("bvShl", 3, 7, 128),
    ("bvShl", 1, 8, 0),
    ("bvUShr", 128, 7, 1),
    ("bvUShr", 128, 8, 0),
    ("bvSShr", 128, 200, 255),
    ("bvSShr", 64, 9, 0),
];

/// A program asserting that its input is `(op a b)`.
fn program(op: &str, a: u8, b: u8) -> String {
    format!(
        "(program
  (main constraint (v0 (wint 8)) unit
    (let v1 (int 8) (lit {a}))
    (let v2 (int 8) (lit {b}))
    (let v3 (int 8) ({op} v1 v2))
    (let v4 (wint 8) (op (toWitness 8) v3))
    (let v5 (prod (wint 8) (wint 8)) (pair v0 v4))
    (let v6 unit (op (assertEq 8) v5))
    (ret v6)))"
    )
}

/// Whether the program for `(op a b)` accepts `input`.
fn accepts<F: MavrosField>(op: &str, a: u8, b: u8, input: u8) -> bool {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("program.sexp");
    fs::write(&path, program(op, a, b)).unwrap();
    let mut driver = Driver::from_freiwire(&path, F::CONFIG, false).unwrap();
    driver.lower_freiwire().unwrap();
    driver.spill_witness().unwrap();
    let r1cs = driver.generate_r1cs::<F>().unwrap();
    let mut binary = driver
        .compile_bytecode(CodeGenOptions {
            check_constraints: true,
            include_debug_info: false,
        })
        .unwrap();
    let input = InputValueOrdered::Int(IntBits::from_u128(8, u128::from(input)));
    api::run_witgen_from_binary(&mut binary, &r1cs, &[input], None)
        .is_ok_and(|result| api::check_witgen(&r1cs, &result))
}

fn check<F: MavrosField>() {
    for &(op, a, b, expected) in CASES {
        assert!(
            accepts::<F>(op, a, b, expected),
            "({op} {a} {b}) refuses {expected}"
        );
        let other = expected.wrapping_add(1);
        assert!(
            !accepts::<F>(op, a, b, other),
            "({op} {a} {b}) accepts {other}"
        );
    }
}

#[test]
fn bn254() {
    check::<Bn254>();
}

#[test]
fn goldilocks() {
    check::<Goldilocks>();
}
