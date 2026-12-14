mod common;

use mavros_artifacts::{Bn254, FieldConfig, Goldilocks, MavrosField};
use mavros_compiler::{abi_helpers, api, compiler::codegen::CodeGenOptions, driver::Error};

/// Exercise source parsing, monomorphization, input decoding, witness generation and R1CS.
/// Check a declared return as well so a missing high limb cannot pass unnoticed.
fn check(source: &str, inputs: &str) {
    let dir = common::noir_project(source);
    if source.contains("match ") {
        let manifest = dir.path().join("Nargo.toml");
        let contents = std::fs::read_to_string(&manifest).unwrap();
        std::fs::write(
            manifest,
            contents + "compiler_unstable_features = ['enums']\n",
        )
        .unwrap();
    }
    let (mut driver, r1cs) = api::compile_to_r1cs::<Bn254>(dir.path().to_path_buf(), false)
        .unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let mut binary = api::compile_bytecode(
        &mut driver,
        CodeGenOptions {
            check_constraints: true,
            ..Default::default()
        },
    )
    .unwrap();
    std::fs::write(dir.path().join("Prover.toml"), inputs).unwrap();
    let (params, declared_return) = api::read_prover_inputs(dir.path(), driver.abi()).unwrap();
    let result = api::run_witgen_from_binary(&mut binary, &r1cs, &params, None).unwrap();
    assert!(api::check_witgen(&r1cs, &result));
    abi_helpers::check_witness_manifest(
        &driver.witness_manifest(&r1cs).unwrap(),
        &params,
        Some(&declared_return.expect("the inputs declare a return")),
        &result.out_wit_pre_comm,
    )
    .unwrap();
}

fn check_both_modes(source: &str, inputs: &str) {
    check(source, inputs);
    check(&source.replace("fn main", "unconstrained fn main"), inputs);
}

#[test]
fn wide_arithmetic_from_source() {
    check_both_modes(
        include_str!("../../noir_tests/bigint_arithmetic/src/main.nr"),
        include_str!("../../noir_tests/bigint_arithmetic/Prover.toml"),
    );
}

#[test]
fn arithmetic_and_casts_at_multiple_limb_widths() {
    for (source, inputs) in [
        (
            include_str!("../../noir_tests/bigint_arithmetic_u64/src/main.nr"),
            include_str!("../../noir_tests/bigint_arithmetic_u64/Prover.toml"),
        ),
        (
            include_str!("../../noir_tests/bigint_arithmetic_u256/src/main.nr"),
            include_str!("../../noir_tests/bigint_arithmetic_u256/Prover.toml"),
        ),
        (
            include_str!("../../noir_tests/bigint_arithmetic_u384/src/main.nr"),
            include_str!("../../noir_tests/bigint_arithmetic_u384/Prover.toml"),
        ),
    ] {
        check_both_modes(source, inputs);
    }
}

#[test]
fn wide_signed_arithmetic_from_source() {
    check_both_modes(
        r#"fn main(x: i64) -> pub [i64; 3] {
            let high: i256 = 1 << 200;
            let negative: i256 = -0x100000000000000000000000000000000000000000000000000;
            assert(negative == -high);
            let value = negative + (x as i256);
            assert(value < 0);
            let product = value * -3;
            assert(product / -3 == value);
            [(value >> 200) as i64, ((value as i512) >> 256) as i64,
             (value + high) as i64]
        }"#,
        "x = 9\nreturn = ['-1', '-1', 9]",
    );
}

#[test]
fn generic_wide_integers_in_arrays_and_vectors() {
    check_both_modes(
        include_str!("../../noir_tests/bigint_sequences/src/main.nr"),
        include_str!("../../noir_tests/bigint_sequences/Prover.toml"),
    );
}

#[test]
fn wide_abi_from_source() {
    check_both_modes(
        include_str!("../../noir_tests/bigint_abi/src/main.nr"),
        include_str!("../../noir_tests/bigint_abi/Prover.toml"),
    );
    // Keep the original no-carry case alongside the fixture's cross-limb carry.
    check_both_modes(
        include_str!("../../noir_tests/bigint_abi/src/main.nr"),
        r#"a = ["7", "4503599627370496"]
b = ["9", "4294967296"]
return = ["16", "4503603922337792"]"#,
    );
}

#[test]
fn field_identity_casts_preserve_the_top_field_bit() {
    let top: num_bigint::BigUint =
        "21888242871839275222246405745257275088548364400416034343698204186575808495616"
            .parse()
            .unwrap();
    let bytes = common::le_bytes(&top, 32);
    check_both_modes(
        "fn main(x: [u8; 32]) -> pub [u8; 32] {
            let x = Field::from_le_bytes_checked(x);
            (x as Field).to_le_bytes()
        }",
        &format!("x = {bytes}\nreturn = {bytes}"),
    );
}

#[test]
fn constant_field_expressions_can_be_cast_to_wide_integers() {
    check_both_modes(
        r#"use std::convert::UnsafeFrom;
        fn main(x: u64) -> pub [u64; 3] {
            let constant: Field = 1 + 2;
            let literal = (1 as u512) << 300;
            let computed = u512::unsafe_from(constant) << 300;
            let negative: Field = -1;
            let top = u512::unsafe_from(negative) >> 253;
            [((literal >> 300) as u64) + x,
             ((computed >> 300) as u64) + x, top as u64]
        }"#,
        "x = 4\nreturn = [5, 7, 1]",
    );
}

#[test]
fn field_casts_to_wide_integers_preserve_the_canonical_value() {
    for target in ["u254", "u256", "i512"] {
        for decimal in [
            "0",
            "14474011154664524427946373126085988481658748083205070504932198000989141204993",
            "21888242871839275222246405745257275088548364400416034343698204186575808495616",
        ] {
            let value: num_bigint::BigUint = decimal.parse().unwrap();
            let mask = (num_bigint::BigUint::from(1u8) << 128) - 1u8;
            let low = &value & &mask;
            let high = &value >> 128;
            check_both_modes(
                &format!(
                    "use std::convert::UnsafeFrom;
                    fn main(x: [u8; 32]) -> pub [u128; 2] {{
                        let wide = {target}::unsafe_from(Field::from_le_bytes_checked(x));
                        [wide as u128, (wide >> 128) as u128]
                    }}"
                ),
                &format!(
                    "x = {}\nreturn = ['{low}', '{high}']",
                    common::le_bytes(&value, 32)
                ),
            );
        }
    }
}

/// Where a differential program casts a `Field`.
#[derive(Clone, Copy, Debug)]
enum CastLane {
    Witnessed,
    Unconstrained,
    Constant,
}

/// A program asserting `{ty}::unsafe_from(x)` in `lanes` against what Noir's comptime interpreter
/// answers for `offset + x`.
fn field_cast_differential(
    ty: &str,
    values: &[num_bigint::BigUint],
    offset: u8,
    lanes: &[CastLane],
) -> (String, String) {
    let count = values.len();
    let literal = |value: &num_bigint::BigUint| format!("0x{}", value.to_str_radix(16));
    let interpreted = values
        .iter()
        .map(|value| format!("interpreted({})", literal(value)))
        .collect::<Vec<_>>()
        .join(", ");
    let body = lanes
        .iter()
        .map(|lane| match lane {
            CastLane::Witnessed => {
                format!("for i in 0..{count} {{ assert({ty}::unsafe_from(xs[i]) == wants[i]); }}")
            }
            CastLane::Unconstrained => format!(
                "for i in 0..{count} {{
                    let answer = unsafe {{ unconstrained_cast(xs[i]) }};
                    assert(answer == wants[i]);
                }}"
            ),
            CastLane::Constant => values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    format!(
                        "{{ let constant: Field = {}; \
                         assert({ty}::unsafe_from(constant) == wants[{index}]); }}",
                        literal(value)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"),
        })
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!(
        "use std::convert::UnsafeFrom;
        comptime fn interpreted(x: Field) -> {ty} {{ {ty}::unsafe_from({offset} + x) }}
        unconstrained fn unconstrained_cast(x: Field) -> {ty} {{ {ty}::unsafe_from(x) }}
        fn main(xs: [[u8; 32]; {count}]) -> pub u8 {{
            let xs = xs.map(|x| Field::from_le_bytes_checked(x));
            let wants: [{ty}; {count}] = comptime {{ [{interpreted}] }};
            {body}
            1
        }}"
    );
    let inputs = values
        .iter()
        .map(|value| common::le_bytes(value, 32))
        .collect::<Vec<_>>()
        .join(", ");
    (source, format!("xs = [{inputs}]\nreturn = '1'"))
}

/// `source` is refused where its lane asserts: at compile time for a constant, by witness
/// generation or the constraints otherwise.
fn assert_cast_refused<F: MavrosField>(lane: CastLane, source: &str, inputs: &str) {
    let dir = common::noir_project(source);
    let compiled = api::compile_to_r1cs::<F>(dir.path().to_path_buf(), false);
    if let CastLane::Constant = lane {
        let error = compiled.err().unwrap_or_else(|| panic!("{source}"));
        assert!(
            matches!(error.downcast_ref(), Some(Error::UnsatisfiableProgram(_))),
            "{source}: {error:?}"
        );
        return;
    }
    let (mut driver, r1cs) = compiled.unwrap_or_else(|error| panic!("{source}: {error:?}"));
    let mut binary = api::compile_bytecode(
        &mut driver,
        CodeGenOptions {
            check_constraints: true,
            ..Default::default()
        },
    )
    .unwrap();
    std::fs::write(dir.path().join("Prover.toml"), inputs).unwrap();
    let (params, _) = api::read_prover_inputs(dir.path(), driver.abi()).unwrap();
    let result = api::run_witgen_from_binary(&mut binary, &r1cs, &params, None);
    assert!(
        result.is_err() || !api::check_witgen(&r1cs, &result.unwrap()),
        "{source}"
    );
}

/// `T::unsafe_from(x)` on a `Field` answers what Noir's comptime interpreter answers, around each
/// width's boundary and the top of the field, at widths on both sides of the field's and in both
/// signs.
#[test]
fn field_casts_agree_with_noirs_comptime_interpreter() {
    const LANES: [CastLane; 3] = [
        CastLane::Witnessed,
        CastLane::Unconstrained,
        CastLane::Constant,
    ];
    let modulus: num_bigint::BigUint =
        "21888242871839275222246405745257275088548364400416034343698204186575808495617"
            .parse()
            .unwrap();
    let one = num_bigint::BigUint::from(1u8);
    let values = [
        num_bigint::BigUint::ZERO,
        one.clone(),
        255u8.into(),
        256u16.into(),
        300u16.into(),
        (&one << 64u32) + 5u8,
        (&one << 128u32) + 7u8,
        (&one << 200u32) + 0x1234u16,
        &modulus - 1u8,
        &modulus - 2u8,
        &modulus - 256u16,
        (&modulus - 1u8) >> 1u32,
        (&modulus + 1u8) >> 1u32,
    ];
    for ty in [
        "u8", "u16", "u32", "u64", "u128", "u200", "u253", "u254", "u255", "u256", "u300", "i8",
        "i16", "i32", "i64", "i128", "i200", "i254", "i256",
    ] {
        let (source, inputs) = field_cast_differential(ty, &values, 0, &LANES);
        check(&source, &inputs);
    }

    // The interpreter's answers reach each lane's assertions.
    for ty in ["u8", "i64", "u256"] {
        for lane in LANES {
            let (source, inputs) = field_cast_differential(ty, &values, 1, &[lane]);
            assert_cast_refused::<Bn254>(lane, &source, &inputs);
        }
    }
}

#[test]
fn wide_match_literals_and_signed_literals_keep_their_value() {
    check(
        r#"use std::convert::UnsafeFrom;
        fn main(x: [u8; 32], n: i64) -> pub [u64; 2] {
            let x = Field::from_le_bytes_checked(x);
            let tag = match u200::unsafe_from(x) {
                0x1000000000000000000000000000000000000000000000 => 7,
                _ => 9,
            };
            assert(n == -42);
            assert((-7 as Field) + 7 == 0);
            [tag, (n as u64)]
        }"#,
        &format!(
            "x = {}\nn = '-42'\nreturn = [7, '18446744073709551574']",
            common::le_bytes(&(num_bigint::BigUint::from(1u8) << 180u32), 32)
        ),
    );
}

#[test]
fn the_maximum_width_and_nonstandard_signed_width_reach_source_lowering() {
    check(
        r#"fn main(n: i64) -> pub [u64; 2] {
            let n = n as i33;
            let high: u16384 = 1 << 16383;
            assert(high >> 16383 == 1);
            let low: u3 = 7;
            assert(low == 7);
            [(high >> 16383) as u64, ((n + 1) as i64) as u64]
        }"#,
        "n = '-2'\nreturn = [1, '18446744073709551615']",
    );
}

#[test]
fn wide_arithmetic_still_rejects_overflow_and_zero_divisors() {
    // A one-bit top limb is checked by a Boolean constraint. Wider top limbs can stop in
    // the VM's lookup machinery before we can independently check the invalid witness.
    // Invalid inputs omit the declared return so rejection cannot come from a return mismatch.
    for (body, valid, invalid) in [
        (
            "let max: u257 = !0; let result = max + (x as u257);",
            "x = 0\nreturn = ['340282366920938463463374607431768211455', '340282366920938463463374607431768211455', 1]",
            "x = 1",
        ),
        (
            "let high: u257 = 1 << 256; let divisor = (x as u257) << 256; let result = high / divisor;",
            "x = 1\nreturn = [1, 0, 0]",
            "x = 0",
        ),
    ] {
        let dir = common::noir_project(&format!(
            "fn main(x: u64) -> pub [u128; 3] {{ {body}
                [result as u128, (result >> 128) as u128, (result >> 256) as u128]
            }}"
        ));
        let (mut driver, r1cs) =
            api::compile_to_r1cs::<Bn254>(dir.path().to_path_buf(), false).unwrap();
        let binary = api::compile_bytecode(
            &mut driver,
            CodeGenOptions {
                check_constraints: false,
                ..Default::default()
            },
        )
        .unwrap();
        let manifest = driver.witness_manifest(&r1cs).unwrap();
        for (input, accepted) in [(valid, true), (invalid, false)] {
            std::fs::write(dir.path().join("Prover.toml"), input).unwrap();
            let (params, declared_return) =
                api::read_prover_inputs(dir.path(), driver.abi()).unwrap();
            // Require witness generation to finish with honest-prover checks disabled:
            // a VM trap would not demonstrate that the constraints reject the witness.
            let result = api::run_witgen_from_binary(&mut binary.clone(), &r1cs, &params, None)
                .unwrap_or_else(|error| panic!("{body}: {input}: {error:?}"));
            let witness = [
                result.out_wit_pre_comm.as_slice(),
                result.out_wit_post_comm.as_slice(),
            ]
            .concat();
            assert_eq!(
                r1cs.unsatisfied_constraint(&witness).is_none(),
                accepted,
                "{body}: {input}"
            );
            if accepted {
                assert!(api::check_witgen(&r1cs, &result));
                abi_helpers::check_witness_manifest(
                    &manifest,
                    &params,
                    Some(&declared_return.expect("valid inputs declare a return")),
                    &result.out_wit_pre_comm,
                )
                .unwrap_or_else(|error| panic!("{body}: {input}: {error}"));
            }
        }
    }
}

#[test]
fn wide_abi_checks_input_ranges_and_declared_returns() {
    let dir = common::noir_project(include_str!("../../noir_tests/bigint_abi/src/main.nr"));
    let (mut driver, r1cs) =
        api::compile_to_r1cs::<Bn254>(dir.path().to_path_buf(), false).unwrap();
    let mut binary = api::compile_bytecode(
        &mut driver,
        CodeGenOptions {
            check_constraints: false,
            ..Default::default()
        },
    )
    .unwrap();
    // A wrong return differing only above bit 128 is refused twice: the host's declared-return
    // check names the high limb's column, and a witness forged with that limb breaks a
    // constraint. The circuit computes the true return, so the honest witness itself holds.
    let correct_high = 1u128 << 52;
    let wrong_high = 2u128 << 52;
    std::fs::write(
        dir.path().join("Prover.toml"),
        format!("a = [16, '{correct_high}']\nb = [0, 0]\nreturn = [16, '{wrong_high}']"),
    )
    .unwrap();
    let (params, declared_return) = api::read_prover_inputs(dir.path(), driver.abi()).unwrap();
    let result = api::run_witgen_from_binary(&mut binary, &r1cs, &params, None)
        .expect("unchecked witness generation must complete");
    assert!(api::check_witgen(&r1cs, &result));
    let manifest = driver.witness_manifest(&r1cs).unwrap();
    let high_column = manifest.returns.unwrap().column_start.unwrap() + 1;
    let error = abi_helpers::check_witness_manifest(
        &manifest,
        &params,
        declared_return.as_ref(),
        &result.out_wit_pre_comm,
    )
    .expect_err("wrong high return limb must fail the declared-return check");
    assert!(
        error.contains("declared return") && error.contains(&format!("witness[{high_column}]")),
        "{error}"
    );
    let mut forged = [
        result.out_wit_pre_comm.as_slice(),
        result.out_wit_post_comm.as_slice(),
    ]
    .concat();
    forged[high_column] = Bn254::from(wrong_high);
    assert!(
        r1cs.unsatisfied_constraint(&forged).is_some(),
        "wrong high return limb must violate R1CS"
    );

    let out_of_range = num_bigint::BigUint::from(1u8) << 128;
    std::fs::write(
        dir.path().join("Prover.toml"),
        format!("a = ['{out_of_range}', 0]\nb = [0, 0]\nreturn = [0, 0]"),
    )
    .unwrap();
    assert!(api::read_prover_inputs::<Bn254>(dir.path(), driver.abi()).is_err());
}

/// Each refusal is matched by the diagnostic the rule under test emits, so that a program that
/// fails for some other reason, a typo say, does not pass for the rule.
#[test]
fn frontend_rejects_widths_outside_the_language() {
    for (source, expected) in [
        (
            "fn main(x: u64) { let _: u16385 = x as u16385; }",
            "`u16385` is not a supported integer type",
        ),
        (
            "fn main(x: u64) { let _: u1 = x as u1; }",
            "`u1` has been removed, use `bool` instead",
        ),
        // These errors arise only after the generic width is bound in monomorphization.
        (
            "fn bad<let N: u32>() -> u<N> { 0 } fn main() { assert(bad::<16385>() == 0); }",
            "`u16385` is not a supported integer type",
        ),
        (
            "fn bad<let N: u32>() -> u<N> { 256 } fn main() { assert(bad::<8>() == 0); }",
            "Integer literal does not fit its type",
        ),
    ] {
        common::assert_frontend_refused(FieldConfig::bn254(), source, expected);
    }
}

/// An entry-point integer of any width up to `widest_injective_int_bits` crosses in one element on
/// bn254, whether or not the circuit backend lowers that width.
#[test]
fn entry_integers_of_any_width_up_to_the_field_cross() {
    let source = "fn main(x: u24, y: i33, z: [u200; 2], w: pub u253) -> pub u200 {
            assert(x + 1 == 16777215);
            assert(y - 1 == -4294967296);
            assert(w != 0);
            z[0] + z[1]
        }";
    check_both_modes(
        source,
        "x = 16777214\ny = -4294967295\nw = 3\n\
         z = ['0x80000000000000000000000000000000000000000000000000', 1]\n\
         return = '0x80000000000000000000000000000000000000000000000001'",
    );
    let compiled = common::compile::<Bn254>(source);
    let manifest = compiled.driver.witness_manifest(&compiled.r1cs).unwrap();
    let widths: Vec<_> = manifest
        .parameters
        .iter()
        .map(|param| param.width)
        .collect();
    assert_eq!(widths, [1, 1, 2, 1], "one element per integer");
    assert_eq!(manifest.returns.unwrap().len, 1);
}

/// An entry-point return wider than one element carries is published as its limbs, computed from a
/// parameter or built from constants, and is checked against the `return` the inputs declare.
#[test]
fn entry_returns_wider_than_an_element_cross_as_limbs() {
    // Past the modulus, with limbs that differ, so a limb out of place shows.
    let past_the_modulus = "0x8000000000000000000000000000000400000000000000000000000000000005";
    for (source, inputs) in [
        (
            "fn main(x: u256) -> pub u256 { x }".to_string(),
            format!("x = '{past_the_modulus}'\nreturn = '{past_the_modulus}'"),
        ),
        (
            format!("fn main() -> pub u256 {{ {past_the_modulus} }}"),
            format!("return = '{past_the_modulus}'"),
        ),
        (
            "fn main(x: i300) -> pub (u8, [i300; 2]) { (7, [x, -x]) }".to_string(),
            "x = -5\nreturn = [7, [-5, 5]]".to_string(),
        ),
    ] {
        check_both_modes(&source, &inputs);
    }
}

/// The frontend refuses `as` between `Field` and an integer, in both directions and on both fields,
/// whatever the integer's type.
#[test]
fn frontend_refuses_a_cast_between_field_and_an_integer() {
    for field in [FieldConfig::bn254(), FieldConfig::goldilocks()] {
        for (source, expected) in [
            (
                "fn main() { let _ = 2u8 as Field; }",
                "Cannot cast `u8` as `Field`",
            ),
            (
                "fn main(x: i8) { let _ = x as Field; }",
                "Cannot cast `i8` as `Field`",
            ),
            (
                "fn main() { let x: u256 = 5; let _ = x as Field; }",
                "Cannot cast `u256` as `Field`",
            ),
            (
                "fn cast<let N: u32>(x: u<N>) -> Field { x as Field } \
                 fn main() { let _ = cast::<8>(5); }",
                "Cannot cast `u<N>` as `Field`",
            ),
            (
                "fn main(x: u8) { let _ = Field::from(x) as u8; }",
                "Cannot cast `Field` as `u8`",
            ),
            (
                "fn main(x: u8) { let _ = Field::from(x) as i256; }",
                "Cannot cast `Field` as `i256`",
            ),
        ] {
            common::assert_frontend_refused(field, source, expected);
        }
    }
}

/// `Field::from` takes the integer types the standard library gives it on the configured field:
/// `u8`, `u16` and `u32` on both, `u64` and `u128` on bn254 alone. Any other integer type is a
/// missing impl: a signed one, and `u200`, though bn254 holds each of its values.
#[test]
fn field_from_takes_only_the_types_with_an_impl_on_the_field() {
    let source = |typ: &str| format!("fn main(x: {typ}) {{ let _ = Field::from(x); }}");
    let missing = |typ: &str| format!("No matching impl found for `Field: From<{typ}>`");
    for (field, types) in [
        (FieldConfig::bn254(), &["u200", "i8"][..]),
        (FieldConfig::goldilocks(), &["u64", "u128", "u200", "i8"]),
    ] {
        for typ in types {
            common::assert_frontend_refused(field, &source(typ), &missing(typ));
        }
    }

    // Each integer type's largest value, which a conversion that drops or sign-extends a bit
    // changes, and both values of a `bool`.
    common::check_every_field(
        "fn main(a: u8, b: u16, c: u32, d: bool, e: bool) -> pub [bool; 5] {
            [Field::from(a) == 255, Field::from(b) == 65535, Field::from(c) == 4294967295,
             Field::from(d) == 1, Field::from(e) == 0]
        }",
        "a = 255\nb = 65535\nc = 4294967295\nd = true\ne = false\n\
         return = [true, true, true, true, true]",
    );
    common::check::<Bn254>(
        "fn main(a: u64, b: u128) -> pub [bool; 2] {
            [Field::from(a) == 18446744073709551615,
             Field::from(b) == 340282366920938463463374607431768211455]
        }",
        "a = '18446744073709551615'\nb = '340282366920938463463374607431768211455'\n\
         return = [true, true]",
    );
}

/// Twice bn254's modulus plus five, which is five in the field.
const FIVE_PAST_BN254: &str =
    "43776485743678550444492811490514550177096728800832068687396408373151616991239";
/// Twice Goldilocks' modulus plus five, which is five in the field.
const FIVE_PAST_GOLDILOCKS: &str = "36893488138829168647";

/// `Field::unsafe_from` reduces an integer past the modulus, witnessed or constant, and reads a
/// signed one as its bit pattern. Out of the field, `unsafe_from` keeps the element's low bits.
#[test]
fn unsafe_from_wraps_across_the_field_boundary() {
    check_unsafe_from_wraps::<Bn254>(FIVE_PAST_BN254);
    check_unsafe_from_wraps::<Goldilocks>(FIVE_PAST_GOLDILOCKS);
}

fn check_unsafe_from_wraps<F: MavrosField>(five_past: &str) {
    let source = |past: &str| {
        format!(
            "use std::convert::UnsafeFrom;
            fn main(x: u300, n: i8) -> pub (u8, i8) {{
                let reduced = Field::unsafe_from(x);
                assert(reduced == 5);
                let constant: u300 = {past};
                assert(Field::unsafe_from(constant) == 5);
                assert(Field::unsafe_from(n) == 255);
                (u8::unsafe_from(reduced + 255), i8::unsafe_from(reduced + 123))
            }}"
        )
    };
    common::check::<F>(
        &source(five_past),
        &format!("x = '{five_past}'\nn = -1\nreturn = [4, -128]"),
    );

    // Each assertion is reached: a value next to the one it holds for is refused.
    let six_past = (five_past.parse::<num_bigint::BigUint>().unwrap() + 1u8).to_string();
    assert_cast_refused::<F>(CastLane::Constant, &source(&six_past), "");
    let program = source(five_past);
    for (x, n) in [(six_past.as_str(), -1), (five_past, -2)] {
        assert_cast_refused::<F>(
            CastLane::Witnessed,
            &program,
            &format!("x = '{x}'\nn = {n}"),
        );
    }
}

/// `try_from` is `None` for a value its target cannot hold and `Some` for one it can, into the
/// field and out of it.
#[test]
fn try_from_is_none_only_where_the_value_does_not_fit() {
    const SOURCE: &str = "use std::convert::TryFrom;
        fn main(x: u300, y: u300) -> pub [bool; 4] {
            let element = Field::try_from(y);
            [
                Field::try_from(x).is_none(),
                element.is_some(),
                u8::try_from(element.unwrap()).is_none(),
                u16::try_from(element.unwrap()) == Option::some(300),
            ]
        }";
    // `x` is past the modulus of either field.
    let inputs = format!("x = '{FIVE_PAST_BN254}'\ny = 300\nreturn = [true, true, true, true]");
    common::check::<Bn254>(SOURCE, &inputs);
    common::check::<Goldilocks>(SOURCE, &inputs);
}

/// A signed `try_from` is `None` for a negative integer into the field, and out of it for an
/// element past the type's largest value: 128 for an `i8`, where 127 is `Some`.
#[test]
fn signed_try_from_is_none_below_zero_and_past_the_types_largest_value() {
    common::check_every_field(
        "use std::convert::TryFrom;
        fn main(n: i8, m: i8, y: u8) -> pub [bool; 4] {
            let element = Field::from(y);
            [
                Field::try_from(n).is_none(),
                Field::try_from(m) == Option::some(127),
                i8::try_from(element).is_none(),
                i8::try_from(element - 1) == Option::some(127),
            ]
        }",
        "n = -1\nm = 127\ny = 128\nreturn = [true, true, true, true]",
    );
}

/// A `u64` is the narrowest type Goldilocks does not hold: `p + 5` reduces to five and does not
/// fit, and `p - 1` fits.
#[test]
fn a_u64_past_the_goldilocks_modulus_reduces_and_does_not_fit() {
    common::check::<Goldilocks>(
        "use std::convert::{TryFrom, UnsafeFrom};
        fn main(x: u64, y: u64) -> pub [bool; 3] {
            [
                Field::unsafe_from(x) == 5,
                Field::try_from(x).is_none(),
                Field::try_from(y) == Option::some(-1),
            ]
        }",
        "x = '18446744069414584326'\ny = '18446744069414584320'\nreturn = [true, true, true]",
    );
}

/// Returned errors keep all source diagnostics even after the project and its files are gone.
#[test]
fn frontend_errors_render_all_source_diagnostics() {
    use mavros_compiler::{
        Project,
        driver::{Driver, Error},
    };

    let dir = common::noir_project("fn main() {\n    let a: bool = 1;\n    let b: bool = 2;\n}");
    let mut driver = Driver::new(Project::new(dir.path().to_path_buf()).unwrap(), false);
    let error = driver.run_noir_compiler(FieldConfig::bn254()).unwrap_err();
    let Error::NoirCompilerError { diagnostics, .. } = &error else {
        panic!("expected Noir diagnostics: {error}");
    };
    assert!(diagnostics.len() >= 2, "{diagnostics:?}");
    drop(driver);
    drop(dir);
    let rendered = error.to_string();
    for diagnostic in diagnostics {
        assert!(rendered.contains(&diagnostic.message), "{rendered}");
    }
    for snippet in [
        "let a: bool = 1;",
        "let b: bool = 2;",
        "src/main.nr:2:",
        "src/main.nr:3:",
    ] {
        assert!(rendered.contains(snippet), "missing {snippet}: {rendered}");
    }
}
