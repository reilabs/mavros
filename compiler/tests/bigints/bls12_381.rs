//! BLS12-381 programs built directly as SSA, compiled to a BLS12-381 R1CS, VM bytecode and WASM,
//! run on the VM, and checked against the field and integer model.
//!
//! The scalar field is one bit wider than the bn254 one, so an element carries 254-bit integers
//! injectively where a bn254 element carries 253. The single-element sum, ordering, product,
//! division and right shift reach one bit further, and these tests sit on both sides of those
//! switches. Every program here also passes the harness' AD check, on each lane it has.

use mavros_artifacts::{Bls12_381, FieldConfig, InputValueOrdered, MavrosField};
use mavros_compiler::compiler::passes::shared::limbs::witness_limb_bits;
use mavros_compiler::compiler::ssa::{
    ValueId,
    hlssa::{
        BinaryArithOpKind, CmpKind, Endianness, Radix, Type,
        builder::{HLBlockEmitter, HLEmitter as _},
    },
};
use mavros_compiler::compiler::util::biguint_of_limbs;
use mavros_int_semantics::{CmpOp, IntBits, IntOp, corners};
use num_bigint::BigUint;

use crate::{
    Limbed, Rhs, check_limbed_grid,
    harness::{BinaryOpOracle, Compiled, HarnessField, Verdict, input_block, main_program},
    limb_shift_amounts, wide_corner_pairs,
};

// HELPERS
// ================================================================================================

/// The modulus `r`.
fn modulus() -> BigUint {
    biguint_of_limbs(Bls12_381::CONFIG.modulus_limbs())
}

fn input(value: Bls12_381) -> InputValueOrdered<Bls12_381> {
    InputValueOrdered::Field(value)
}

/// Values at the boundaries the field's reductions branch on.
fn operands() -> Vec<Bls12_381> {
    let r = modulus();
    let one = BigUint::from(1u8);
    [
        BigUint::ZERO,
        one.clone(),
        BigUint::from(2u8),
        BigUint::from(3u8),
        (&one << 64u32) - 1u8,
        &one << 128u32,
        &one << 254u32,
        (&r - 1u8) / 2u8,
        (&r + 1u8) / 2u8,
        &r - 2u8,
        &r - 1u8,
    ]
    .iter()
    .map(Bls12_381::of_biguint)
    .collect()
}

/// Compiles `main(params...) -> returns...` over BLS12-381.
fn compile(
    params: &[Type],
    returns: &[Type],
    body: impl FnOnce(&mut HLBlockEmitter<'_>, &[ValueId]) -> Vec<ValueId>,
) -> Compiled<Bls12_381> {
    let ssa = main_program(FieldConfig::bls12_381(), params, returns, body);
    Compiled::compile(ssa).unwrap_or_else(|error| panic!("a BLS12-381 program failed: {error}"))
}

/// The verdicts on `inputs` of the VM and of the WASM module, in that order.
fn on_both_lanes(
    compiled: &Compiled<Bls12_381>,
    inputs: &[InputValueOrdered<Bls12_381>],
) -> [Verdict<Bls12_381>; 2] {
    [
        compiled.run(inputs),
        compiled.run_wasm(inputs).expect("the WASM lane builds"),
    ]
}

/// Asserts that both lanes accept `inputs` with `expected` as the declared return, and that both
/// refuse `wrong` at the return check. This shows the return is constrained.
fn assert_returns(
    what: &str,
    compiled: &Compiled<Bls12_381>,
    inputs: &[InputValueOrdered<Bls12_381>],
    expected: Bls12_381,
    wrong: Bls12_381,
) {
    let mut block = inputs.to_vec();
    block.push(input(expected));
    for verdict in on_both_lanes(compiled, &block) {
        assert!(verdict.is_accepted(), "{what}: {verdict:?}");
    }

    *block.last_mut().unwrap() = input(wrong);
    for verdict in on_both_lanes(compiled, &block) {
        assert!(
            matches!(verdict, Verdict::ReturnMismatch { .. }),
            "{what}: a wrong return gave {verdict:?}"
        );
    }
}

/// Sweeps `kind` at `bits` over the wide corner pairs, which add the limb boundaries, and checks
/// the declared return is constrained.
fn sweep(kind: BinaryArithOpKind, bits: usize) {
    let op = IntOp::from(kind);
    let oracle = BinaryOpOracle::<Bls12_381>::compile(kind, bits).unwrap_or_else(|error| {
        panic!("{kind:?} at {bits} bits failed to compile on BLS12-381: {error}")
    });
    let pairs = wide_corner_pairs(op, bits);
    for (lhs, rhs) in &pairs {
        if let Err(disagreement) = oracle.check(lhs, rhs) {
            panic!("BLS12-381: {disagreement}");
        }
    }
    let accepted = pairs
        .iter()
        .find(|(lhs, rhs)| mavros_int_semantics::eval(op, lhs, rhs).value().is_some())
        .expect("the model accepts a corner pair");
    if let Err(unconstrained) = oracle.check_a_wrong_answer_is_refused(&accepted.0, &accepted.1) {
        panic!("BLS12-381: {unconstrained}");
    }
}

// FIELD ARITHMETIC
// ================================================================================================

/// Both field casts of a pure value agree with the model at every corner. The widths sit either
/// side of each host lane width, around the 255-bit field and its 254-bit injective width, around
/// the 256-bit four-limb packing, and far past them all.
#[test]
fn pure_field_casts_agree_with_the_model_on_bls12_381() {
    let widths = [
        1usize, 63, 64, 65, 127, 128, 129, 253, 254, 255, 256, 257, 1000, 16384,
    ];
    let compiled = Compiled::<Bls12_381>::compile(crate::pure_field_casts_program(
        FieldConfig::bls12_381(),
        &widths,
    ))
    .unwrap_or_else(|error| panic!("a pure field cast does not compile: {error}"));
    for verdict in on_both_lanes(&compiled, &crate::unconstrained_inputs::<Bls12_381>(0)) {
        assert!(verdict.is_accepted(), "{verdict:?}");
    }
}

/// A pure element's bit window reads its canonical integer.
#[test]
fn pure_field_bit_windows_read_the_canonical_integer_on_bls12_381() {
    let field = FieldConfig::bls12_381();
    for window in crate::pure_field_windows(field) {
        let compiled =
            Compiled::<Bls12_381>::compile(crate::pure_field_window_program(field, window))
                .unwrap_or_else(|error| panic!("the window {window:?} does not compile: {error}"));
        let inputs = crate::unconstrained_inputs::<Bls12_381>(0);
        for verdict in on_both_lanes(&compiled, &inputs) {
            assert!(verdict.is_accepted(), "{window:?}: {verdict:?}");
        }
    }
}

/// `a op b` on witnessed field operands agrees with the field at every boundary pair, and a zero
/// divisor is refused.
#[test]
fn field_arithmetic_agrees_with_the_field() {
    type Model = fn(Bls12_381, Bls12_381) -> Option<Bls12_381>;
    let cases: [(BinaryArithOpKind, Model); 4] = [
        (BinaryArithOpKind::UAdd, |a, b| Some(a + b)),
        (BinaryArithOpKind::USub, |a, b| Some(a - b)),
        (BinaryArithOpKind::UMul, |a, b| Some(a * b)),
        (BinaryArithOpKind::UDiv, |a, b| {
            b.inverse().map(|inverse| a * inverse)
        }),
    ];
    for (kind, model) in cases {
        let compiled = compile(&[Type::field(), Type::field()], &[Type::field()], |e, p| {
            vec![e.bin(kind, p[0], p[1])]
        });
        for &a in &operands() {
            for &b in &operands() {
                match model(a, b) {
                    Some(expected) => assert_returns(
                        &format!("{kind:?}({a}, {b}) = {expected}"),
                        &compiled,
                        &[input(a), input(b)],
                        expected,
                        expected + Bls12_381::ONE,
                    ),
                    None => {
                        // The VM refuses with a trap. The WASM lane produces a witness that the
                        // constraints refuse.
                        let inputs = [input(a), input(b), input(Bls12_381::ZERO)];
                        let [vm, wasm] = on_both_lanes(&compiled, &inputs);
                        assert!(vm.is_refusal(), "{kind:?}({a}, {b}): {vm:?}");
                        assert!(wasm.rejects(), "{kind:?}({a}, {b}), WASM: {wasm:?}");
                    }
                }
            }
        }
    }
}

/// A constant expression evaluates modulo `r`. Since `r < 2^255 < 2r`, `(r - 1)·(r - 1) + 2^254·2`
/// is `1 + (2^255 - r)`, and dividing it by 3 multiplies by `3^-1`.
#[test]
fn field_constants_fold_modulo_the_bls12_381_prime() {
    let r = modulus();
    let top = Bls12_381::of_biguint(&(&r - 1u8));
    let high = Bls12_381::of_biguint(&(BigUint::from(1u8) << 254u32));
    let compiled = compile(&[], &[Type::field()], |e, _| {
        let top = e.field_const(top);
        let square = e.umul(top, top);
        let high = e.field_const(high);
        let two = e.field_const(2u64);
        let wrap = e.umul(high, two);
        let sum = e.uadd(square, wrap);
        let three = e.field_const(3u64);
        vec![e.udiv(sum, three)]
    });
    let wrapped = (BigUint::from(1u8) << 255u32) - &r;
    let expected = (Bls12_381::ONE + Bls12_381::of_biguint(&wrapped))
        * Bls12_381::from(3u64).inverse().unwrap();
    assert_returns(
        "((r - 1)^2 + 2^255) / 3",
        &compiled,
        &[],
        expected,
        expected + Bls12_381::ONE,
    );
}

// INTEGER ARITHMETIC
// ================================================================================================

/// The unsigned sum and difference either side of the widest sum that one element holds. Two
/// 253-bit operands sum below `2^254 < r`. At 254 bits the operands still fit and the sum does not,
/// so the carry chain runs. bn254 switches one bit earlier.
#[test]
fn a_sum_or_difference_agrees_with_the_model_where_the_element_runs_out() {
    for bits in [252usize, 253, 254] {
        for kind in [BinaryArithOpKind::UAdd, BinaryArithOpKind::USub] {
            sweep(kind, bits);
        }
    }
}

/// Products, quotients and remainders either side of the last single-cell width. Two 127-bit
/// operands give a quotient check below `r`, so 127 bits take the single cell, where bn254 takes
/// the limbed lowering. At 128 bits the signed kinds take the limbed lowering, and the unsigned
/// kinds take the two-limb schoolbook, which `single_cell_product_fits` admits at exactly two host
/// limbs.
#[test]
fn products_and_quotients_agree_with_the_model_where_the_single_cell_ends() {
    use BinaryArithOpKind::{SDiv, SMul, SRem, UDiv, UMul, URem};
    for bits in [126usize, 127, 128] {
        for kind in [UMul, SMul, UDiv, SDiv, URem, SRem] {
            sweep(kind, bits);
        }
    }
}

/// Shifts at the widest width an element carries (254 bits) and one bit below it. A wider operand
/// crosses `main` as limbs, which [`limbed_operations_agree_with_the_model_past_one_element`]
/// covers.
#[test]
fn a_shift_agrees_with_the_model_at_the_widest_element() {
    for bits in [253usize, 254] {
        for kind in [BinaryArithOpKind::UShl, BinaryArithOpKind::UShr] {
            sweep(kind, bits);
        }
    }
}

/// Shifts either side of where the single cell stops taking them. 127 is the widest left and right
/// shift the single cell takes, where bn254 takes right shifts only up to 126. At 128 bits both
/// shifts are limb-wise.
#[test]
fn a_shift_agrees_with_the_model_either_side_of_the_single_cell() {
    for bits in [126usize, 127, 128] {
        for kind in [
            BinaryArithOpKind::UShl,
            BinaryArithOpKind::UShr,
            BinaryArithOpKind::SShr,
        ] {
            sweep(kind, bits);
        }
    }
}

/// The integer comparisons agree with the model at every corner pair, on both sides of the switch
/// from a single-element comparison (253 bits) to the carry chain (254 bits).
#[test]
fn integer_comparisons_agree_with_the_model_on_bls12_381() {
    for (kind, op) in [
        (CmpKind::ULt, CmpOp::ULt),
        (CmpKind::SLt, CmpOp::SLt),
        (CmpKind::Eq, CmpOp::Eq),
    ] {
        for bits in [253, 254] {
            let compiled = compile(
                &[Type::int(bits), Type::int(bits)],
                &[Type::int(1)],
                |e, p| vec![e.cmp(p[0], p[1], kind)],
            );
            let values = corners::wide_values(bits);
            for lhs in &values {
                for rhs in &values {
                    let holds = lhs.compare(op, rhs);
                    assert_returns(
                        &format!("{kind:?}({lhs:?}, {rhs:?}) at {bits} bits"),
                        &compiled,
                        &input_block::<Bls12_381>(&[lhs, rhs]),
                        Bls12_381::from(holds),
                        Bls12_381::from(!holds),
                    );
                }
            }
        }
    }
}

/// The limbed lowerings one bit past the element, on both lanes. A 255-bit value is four 64-bit
/// limbs whose top limb is 63 bits wide. The corners sit either side of the lowest limb boundary,
/// at the top limb boundary, and at the extremes.
#[test]
fn limbed_operations_agree_with_the_model_past_one_element() {
    let bits = 255;
    let limb = witness_limb_bits(FieldConfig::bls12_381());
    let one = IntBits::from_u128(bits, 1);
    let top_limb = (bits - 1) / limb * limb;
    let values = [
        IntBits::zero(bits),
        one.clone(),
        IntBits::all_ones(limb).cast(bits),
        one.shifted_left(limb),
        one.shifted_left(top_limb),
        IntBits::all_ones(bits),
    ];
    for limbed in [
        Limbed::Sum,
        Limbed::Difference,
        Limbed::Ordering,
        Limbed::SignedOrdering,
    ] {
        check_limbed_grid::<Bls12_381>(limbed, bits, &values, &values, Rhs::Witnessed);
    }
    let amounts = limb_shift_amounts(bits, limb);
    for limbed in [Limbed::ShiftLeft, Limbed::ShiftRight] {
        check_limbed_grid::<Bls12_381>(limbed, bits, &values, &amounts, Rhs::Witnessed);
    }
}

// DECOMPOSITIONS
// ================================================================================================

/// The bit of `value`'s canonical integer at `position`.
fn bit_of(value: Bls12_381, position: usize) -> u64 {
    (value.value()[position / 64] >> (position % 64)) & 1
}

/// A witnessed field element decomposes into the 255 bits of its integer, in either order. The
/// decomposition is raw, so the caller checks that it is canonical.
#[test]
fn a_field_element_decomposes_into_its_255_bits() {
    for endianness in [Endianness::Little, Endianness::Big] {
        let compiled = compile(&[Type::field()], &[Type::int(1).array_of(255)], |e, p| {
            vec![e.to_bits(p[0], endianness, 255)]
        });
        for &a in &operands() {
            let bit = |index: usize| {
                let position = match endianness {
                    Endianness::Little => index,
                    Endianness::Big => 254 - index,
                };
                Bls12_381::from(bit_of(a, position))
            };
            let mut block = vec![input(a)];
            block.extend((0..255).map(|index| input(bit(index))));
            for verdict in on_both_lanes(&compiled, &block) {
                assert!(
                    verdict.is_accepted(),
                    "{a} to {endianness:?} bits: {verdict:?}"
                );
            }

            let mut wrong = block.clone();
            wrong[1] = input(Bls12_381::ONE - bit(0));
            for verdict in on_both_lanes(&compiled, &wrong) {
                assert!(
                    !verdict.is_accepted(),
                    "{a} to {endianness:?} bits accepted a flipped first bit: {verdict:?}"
                );
            }
        }
    }
}

/// A witnessed field element decomposes into the 32 bytes of its integer, in either order.
#[test]
fn a_field_element_decomposes_into_its_32_bytes() {
    for endianness in [Endianness::Little, Endianness::Big] {
        let compiled = compile(&[Type::field()], &[Type::int(8).array_of(32)], |e, p| {
            vec![e.to_radix(p[0], Radix::Bytes, endianness, 32)]
        });
        for &a in &operands() {
            let byte = |index: usize| {
                let position = match endianness {
                    Endianness::Little => index,
                    Endianness::Big => 31 - index,
                };
                (a.value()[position / 8] >> (8 * (position % 8))) & 0xFF
            };
            let mut block = vec![input(a)];
            block.extend((0..32).map(|index| input(Bls12_381::from(byte(index)))));
            for verdict in on_both_lanes(&compiled, &block) {
                assert!(
                    verdict.is_accepted(),
                    "{a} to {endianness:?} bytes: {verdict:?}"
                );
            }

            let mut wrong = block.clone();
            wrong[1] = input(Bls12_381::from(byte(0) ^ 1));
            for verdict in on_both_lanes(&compiled, &wrong) {
                assert!(
                    !verdict.is_accepted(),
                    "{a} to {endianness:?} bytes accepted a wrong first byte: {verdict:?}"
                );
            }
        }
    }
}

/// An element has 255 bits in 32 bytes. A witnessed decomposition into more digits holds the
/// element's own and zeroes past them, in either order, and the zeroes are constrained. 32 bytes
/// hold 256 bits, so the byte decomposition is first padded at 33.
#[test]
fn a_decomposition_wider_than_the_element_is_zero_padded_on_bls12_381() {
    // (bytes rather than bits, digits)
    for (bytes, digits) in [(false, 256usize), (false, 300), (true, 33), (true, 40)] {
        let digit_bits = if bytes { 8 } else { 1 };
        for endianness in [Endianness::Little, Endianness::Big] {
            let compiled = compile(
                &[Type::field()],
                &[Type::int(digit_bits).array_of(digits)],
                |e, p| {
                    vec![if bytes {
                        e.to_radix(p[0], Radix::Bytes, endianness, digits)
                    } else {
                        e.to_bits(p[0], endianness, digits)
                    }]
                },
            );
            let what = format!(
                "{digits} {endianness:?} {}",
                if bytes { "bytes" } else { "bits" }
            );
            // The digit past the element's own that is furthest from them.
            let padding = match endianness {
                Endianness::Little => digits - 1,
                Endianness::Big => 0,
            };
            for &a in &operands() {
                let digit = |index: usize| {
                    let position = match endianness {
                        Endianness::Little => index,
                        Endianness::Big => digits - 1 - index,
                    };
                    let shift = digit_bits * position;
                    let own = if shift < 256 {
                        (a.value()[shift / 64] >> (shift % 64)) & ((1u64 << digit_bits) - 1)
                    } else {
                        0
                    };
                    Bls12_381::from(own)
                };
                let mut block = vec![input(a)];
                block.extend((0..digits).map(|index| input(digit(index))));
                for verdict in on_both_lanes(&compiled, &block) {
                    assert!(verdict.is_accepted(), "{a} to {what}: {verdict:?}");
                }

                let mut wrong = block.clone();
                wrong[1 + padding] = input(Bls12_381::ONE);
                for verdict in on_both_lanes(&compiled, &wrong) {
                    assert!(
                        !verdict.is_accepted(),
                        "{a} to {what} accepted a set digit past the element: {verdict:?}"
                    );
                }
            }
        }
    }
}
