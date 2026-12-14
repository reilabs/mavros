mod common;

use mavros_artifacts::{Bls12_381, Bn254, Goldilocks, MavrosField};

use mavros_compiler::{
    api,
    compiler::{
        passes::{shared::MIN_LOOPED_RUN, wide_witness_ints::int_limb_widths},
        util::biguint_of_limbs,
    },
};
use num_bigint::BigInt;

fn pow2(bits: usize) -> BigInt {
    BigInt::from(1u8) << bits
}

#[test]
fn wide_parameters_cross_as_limbs_on_every_field() {
    // On bn254 and BLS12-381, `x`, `y`, `p.1` and `s.hi` cross as limbs, every one with a value
    // past the modulus. On Goldilocks every integer but `p.0` and `s.lo` does.
    let main = "struct S { lo: u8, hi: u260 }
        fn main(x: pub u256, y: [i300; 2], z: pub u128, p: (u8, u512), s: S) -> pub u32 {
            assert(y[0] == -y[1]);
            assert(x + (z as u256) == 0xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff);
            ((x >> 248) as u32) + ((p.1 >> 504) as u32) + (p.0 as u32) + ((y[1] >> 290) as u32)
                + ((s.hi >> 252) as u32) + (s.lo as u32)
        }";
    let inputs = format!(
        "x = '{}'\ny = ['{}', '{}']\nz = 5\np = [7, '{}']\nreturn = 1030\n[s]\nlo = 1\nhi = '{}'",
        pow2(256) - 6u8,
        -(pow2(299) - 1u8),
        pow2(299) - 1u8,
        pow2(511) + 3u8,
        pow2(259),
    );
    common::check_every_field(main, &inputs);
}

/// A wide parameter read at a witness index goes through the array lookup, limb by limb.
#[test]
fn a_wide_parameter_array_is_read_at_a_witness_index() {
    let main = "fn main(xs: [u256; 3], i: u32) -> pub u32 { (xs[i] >> 224) as u32 }";
    let inputs = format!(
        "xs = [1, '{}', 3]\ni = 1\nreturn = 4294967295",
        pow2(256) - 1u8
    );
    common::check_every_field(main, &inputs);
}

/// Goldilocks holds no `u64` in one element: a `u64` past its modulus crosses as limbs.
#[test]
fn a_u64_past_the_goldilocks_modulus_crosses() {
    common::check::<Goldilocks>(
        "fn main(a: u64, b: pub u64) -> pub u32 { ((a + b) >> 40) as u32 }",
        "a = '18446744073709551000'\nb = 615\nreturn = 16777215",
    );
}

/// Each wide parameter and return takes one column per limb, and the manifest names them.
#[test]
fn the_manifest_gives_a_wide_integer_one_column_per_limb() {
    fn widths<F: MavrosField>() -> (Vec<usize>, usize) {
        let compiled = common::compile::<F>(
            "fn main(x: u256, y: pub [u128; 2], z: u8) -> pub (u8, u256) {
                (z + (y[1] as u8), x)
            }",
        );
        let manifest = compiled.driver.witness_manifest(&compiled.r1cs).unwrap();
        let params = manifest
            .parameters
            .iter()
            .map(|param| param.columns)
            .collect();
        (params, manifest.returns.unwrap().len)
    }
    // bn254 and BLS12-381 hold a `u128` in one element and cut wider integers into 64-bit limbs.
    // Goldilocks cuts into 16-bit limbs.
    assert_eq!(widths::<Bn254>(), (vec![4, 2, 1], 5));
    assert_eq!(widths::<Goldilocks>(), (vec![16, 16, 1], 17));
    assert_eq!(widths::<Bls12_381>(), (vec![4, 2, 1], 5));
}

/// An unused wide parameter keeps its limb columns for its range check
#[test]
fn an_unused_wide_parameter_keeps_its_columns() {
    let main = "fn main(x: u256, y: u8) -> pub u8 { y }";
    fn columns<F: MavrosField>(main: &str) -> Vec<(usize, Option<usize>)> {
        let compiled = common::compile::<F>(main);
        let manifest = compiled.driver.witness_manifest(&compiled.r1cs).unwrap();
        manifest
            .parameters
            .iter()
            .map(|param| (param.columns, param.column_start))
            .collect()
    }
    assert_eq!(columns::<Bn254>(main), [(4, Some(1)), (1, Some(5))]);
    assert_eq!(columns::<Goldilocks>(main), [(16, Some(1)), (1, Some(17))]);
    assert_eq!(columns::<Bls12_381>(main), [(4, Some(1)), (1, Some(5))]);
    common::check_every_field(
        main,
        &format!("x = '{}'\ny = 7\nreturn = 7", pow2(256) - 1u8),
    );
}

/// A wide return is published as its limbs, from a parameter, a constant or arithmetic, wherever
/// it sits in the type. The `return` the inputs declare is the plain integer.
#[test]
fn wide_returns_are_published_as_limbs_on_every_field() {
    // On Goldilocks the `u64` is wide too, and `z + 1` is past its modulus.
    let main = "fn main(x: u256, y: pub i300, z: u64) -> pub (u256, [i300; 2], u512, u8, u64) {
            (x + 1, [y, -y], 0xff << 504, 3, z + 1)
        }";
    let goldilocks = biguint_of_limbs(Goldilocks::CONFIG.modulus_limbs());
    // `x + 1` is past bn254's modulus, and its limbs differ, so a limb out of place shows.
    let x = pow2(255) + pow2(130) + 4u8;
    let inputs = format!(
        "x = '{x}'\ny = '{}'\nz = '{}'\nreturn = ['{}', ['{}', '{}'], '{}', 3, '{}']",
        -(pow2(299) - 1u8),
        &goldilocks + 3u8,
        &x + 1u8,
        -(pow2(299) - 1u8),
        pow2(299) - 1u8,
        pow2(512) - pow2(504),
        &goldilocks + 4u8,
    );
    common::check_every_field(main, &inputs);
}

/// A return's limbs tell `v` from `v + p`, which one column holding its residue would not.
#[test]
fn a_wide_return_is_not_taken_for_its_residue() {
    fn check<F: MavrosField>(typ: &str) {
        let modulus = biguint_of_limbs(F::CONFIG.modulus_limbs());
        for mode in ["", "unconstrained "] {
            let mut compiled =
                common::compile::<F>(&format!("{mode}fn main(x: {typ}) -> pub {typ} {{ x }}"));
            let (params, declared_return) = compiled.inputs("x = 5\nreturn = 5");
            compiled.run(&params, declared_return.as_ref()).unwrap();
            let (params, declared_return) =
                compiled.inputs(&format!("x = 5\nreturn = '{}'", &modulus + 5u8));
            let error = compiled
                .run(&params, declared_return.as_ref())
                .expect_err("a declared return of 5 + p is refused");
            assert!(error.starts_with("declared return"), "{}: {error}", F::ID);
        }
    }
    check::<Bn254>("u256");
    check::<Goldilocks>("u64");
    check::<Bls12_381>("u256");
}

/// A returned array of `MIN_LOOPED_RUN` or more elements is bound in a counted loop, nested arrays
/// in nested loops. Its elements, wide limbs and tuple fields included, take the return's columns in
/// order, and every column is held to its element: a witness with any one of them off by one breaks
/// a constraint.
fn a_looped_return_is_published_in_order_and_bound<F: MavrosField>() {
    let main =
        "fn main(x: u8, y: u256) -> pub ([u8; 6], [[u16; 4]; 4], [u256; 4], [(u8, u32); 4]) {
            let mut a = [0; 6];
            for i in 0..6 { a[i] = x + i as u8; }
            let mut b = [[0; 4]; 4];
            for i in 0..4 { for j in 0..4 { b[i][j] = (x as u16) * 16 + (i * 4 + j) as u16; } }
            let mut c = [0; 4];
            for i in 0..4 { c[i] = y + i as u256; }
            let mut d = [(0, 0); 4];
            for i in 0..4 { d[i] = (x + i as u8, (x as u32) << (8 * i)); }
            (a, b, c, d)
        }";
    let (x, y) = (7u32, pow2(255) + pow2(130) + 4u8);
    let a: Vec<_> = (0..6).map(|i| (x + i).to_string()).collect();
    let b: Vec<_> = (0..4)
        .map(|i| {
            let row: Vec<_> = (0..4).map(|j| (x * 16 + i * 4 + j).to_string()).collect();
            format!("[{}]", row.join(", "))
        })
        .collect();
    let c: Vec<_> = (0..4u8).map(|i| format!("'{}'", &y + i)).collect();
    let d: Vec<_> = (0..4)
        .map(|i| format!("[{}, {}]", x + i, x << (8 * i)))
        .collect();
    let declared = |a: &[String]| {
        format!(
            "x = {x}\ny = '{y}'\nreturn = [[{}], [{}], [{}], [{}]]",
            a.join(", "),
            b.join(", "),
            c.join(", "),
            d.join(", ")
        )
    };
    let mut swapped = a.clone();
    swapped.swap(2, 3);
    let width = 6 + 16 + 4 * int_limb_widths(256, F::CONFIG).len() + 8;

    for mode in ["", "unconstrained "] {
        let source = main.replace("fn main", &format!("{mode}fn main"));
        let mut compiled = common::compile::<F>(&source);
        let (params, declared_return) = compiled.inputs(&declared(&a));
        compiled
            .run(&params, declared_return.as_ref())
            .unwrap_or_else(|error| panic!("{source}: {error}"));
        let (_, out_of_order) = compiled.inputs(&declared(&swapped));
        let error = compiled
            .run(&params, out_of_order.as_ref())
            .expect_err("two elements of the return swapped");
        assert!(error.starts_with("declared return"), "{}: {error}", F::ID);

        let result =
            api::run_witgen_from_binary(&mut compiled.binary, &compiled.r1cs, &params, None)
                .unwrap();
        let witness = [
            result.out_wit_pre_comm.as_slice(),
            result.out_wit_post_comm.as_slice(),
        ]
        .concat();
        assert!(compiled.r1cs.unsatisfied_constraint(&witness).is_none());
        let start = compiled
            .driver
            .entry_columns()
            .and_then(|columns| columns.returns)
            .expect("the return has columns");
        for column in start..start + width {
            let mut forged = witness.clone();
            forged[column] += F::ONE;
            assert!(
                compiled.r1cs.unsatisfied_constraint(&forged).is_some(),
                "{:?} {mode}: return column {} of {width} is not bound",
                F::ID,
                column - start
            );
        }
    }
}

#[test]
fn a_looped_return_is_published_in_order_and_bound_on_bn254() {
    a_looped_return_is_published_in_order_and_bound::<Bn254>();
}

#[test]
fn a_looped_return_is_published_in_order_and_bound_on_goldilocks() {
    a_looped_return_is_published_in_order_and_bound::<Goldilocks>();
}

#[test]
fn a_looped_return_is_published_in_order_and_bound_on_bls12_381() {
    a_looped_return_is_published_in_order_and_bound::<Bls12_381>();
}

/// A constant wide return is published as its constant limbs, and each of its columns is held to
/// its limb: a witness with any one of them off by one breaks a constraint. On Goldilocks the
/// `u64` is wide too.
fn a_constant_wide_return_is_bound<F: MavrosField>() {
    let main = "fn main(x: u8) -> pub (u8, u512, u64) { (x, 0xff << 504, 0xffffffffffffffff) }";
    let inputs = format!(
        "x = 3\nreturn = [3, '{}', '{}']",
        pow2(512) - pow2(504),
        u64::MAX
    );
    let width = 1 + int_limb_widths(512, F::CONFIG).len() + int_limb_widths(64, F::CONFIG).len();
    for source in common::in_both_modes(main) {
        let mut compiled = common::compile::<F>(&source);
        let (params, declared_return) = compiled.inputs(&inputs);
        compiled
            .run(&params, declared_return.as_ref())
            .unwrap_or_else(|error| panic!("{source}: {error}"));
        let result =
            api::run_witgen_from_binary(&mut compiled.binary, &compiled.r1cs, &params, None)
                .unwrap();
        let witness = [
            result.out_wit_pre_comm.as_slice(),
            result.out_wit_post_comm.as_slice(),
        ]
        .concat();
        let start = compiled
            .driver
            .entry_columns()
            .and_then(|columns| columns.returns)
            .expect("the return has columns");
        for column in start..start + width {
            let mut forged = witness.clone();
            forged[column] += F::ONE;
            assert!(
                compiled.r1cs.unsatisfied_constraint(&forged).is_some(),
                "{:?} {source}: return column {} of {width} is not bound",
                F::ID,
                column - start
            );
        }
    }
}

#[test]
fn a_constant_wide_return_is_bound_on_bn254() {
    a_constant_wide_return_is_bound::<Bn254>();
}

#[test]
fn a_constant_wide_return_is_bound_on_goldilocks() {
    a_constant_wide_return_is_bound::<Goldilocks>();
}

#[test]
fn a_constant_wide_return_is_bound_on_bls12_381() {
    a_constant_wide_return_is_bound::<Bls12_381>();
}

/// A returned array of `MIN_LOOPED_RUN` or more elements is bound in a loop, so a longer one adds
/// no code to the entry point.
#[test]
fn a_long_returned_array_is_bound_in_a_loop() {
    let words = |len: usize| {
        common::compile::<Bn254>(&format!(
            "fn main(x: u8) -> pub [u8; {len}] {{ [x; {len}] }}"
        ))
        .binary
        .len()
    };
    let (short, long) = (words(MIN_LOOPED_RUN), words(64));
    assert!(
        long.abs_diff(short) < 64,
        "{short} words for {MIN_LOOPED_RUN} elements, {long} for 64"
    );
}

/// A looped return of zero-width elements takes no columns.
#[test]
fn a_looped_return_of_zero_width_elements_takes_no_columns() {
    common::check_every_field(
        "struct Empty {}
        fn main(x: u8) -> pub [Empty; 4] { let _ = x; [Empty {}; 4] }",
        "x = 1\nreturn = [{}, {}, {}, {}]",
    );
    common::check_every_field(
        "fn main(x: u8) -> pub [[u8; 0]; 4] { let _ = x; [[]; 4] }",
        "x = 1\nreturn = [[], [], [], []]",
    );
}
