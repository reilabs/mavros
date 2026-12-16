//! When an integer `Add`, `Sub` or `Mul` overflows, and the checks that reject it.
//!
//! Noir rejects an overflowing `+`, `-` or `*` in both constrained and unconstrained code
//! (`eval_constant_binary_op`, and the `add_overflow_check` that `brillig_gen` emits). Every Mavros
//! backend wraps on overflow: the VM masks the result, LLVM's `add` has no `nsw`, and
//! `hlssa_to_r1cs` folds with `wrapping_add`. Without these checks, R1CS and witness generation
//! would agree on the same wrong answer, and nothing downstream would catch it.
//!
//! These checks are for pure operands, which reach no constraint. `LowerWitnessIntegerArithOps`
//! handles witness operands: it computes the result in the field and range-checks it to the width,
//! which rejects the same executions through a constraint.

use mavros_int_semantics::IntBits;

use crate::compiler::{
    analysis::value_range_analysis::ValueRange,
    ssa::{
        ValueId,
        hlssa::{
            ArithGroup, BinaryArithOpKind, CastTarget, CmpKind, OpCode, Type, TypeExpr,
            builder::HLEmitter,
        },
    },
};

/// The width at which an `Add`, `Sub` or `Mul` on `lhs_type` is performed, or `None` for a type
/// whose arithmetic cannot overflow.
///
/// `Field` gives `None`, since field arithmetic is defined modulo the prime. A `Field` division by
/// zero still fails, so [`super::divmod_guard::divmod_can_fail`] does accept `Field`.
pub fn overflow_operand_bits(lhs_type: &Type) -> Option<usize> {
    match lhs_type.strip_witness().expr {
        TypeExpr::Int(bits) => Some(bits),
        _ => None,
    }
}

/// Whether the range domain proves that the operation stays inside its width, so the check that
/// [`emit_overflow_cond`] builds can be left out.
///
/// It computes the interval of the exact result and asks whether all of it fits the width: in
/// `[0, 2^bits)` for an unsigned operation, and in `[−2^(bits−1), 2^(bits−1))` for a signed one.
/// Interval arithmetic is exact here, since the extremes of `Add`, `Sub` and `Mul` over a box of
/// operands lie at its corners. A ⊥ range answers `false`, as in every other `proves_*` query.
///
/// Leaving out a check relies on the `WriteWitness` hint range that
/// [`super::divmod_guard::divmod_provably_defined`] describes. Every caller has established that
/// both operands are pure, which limits that reliance. Pure operands in constrained code are
/// compile-time constants, and in unconstrained code the check is a runtime assert that no
/// constraint depends on.
pub fn overflow_provably_impossible(
    lhs: &ValueRange,
    rhs: &ValueRange,
    group: ArithGroup,
    bits: usize,
    signed: bool,
) -> bool {
    let (l, r) = if signed {
        (lhs.signed(), rhs.signed())
    } else {
        (lhs.unsigned(), rhs.unsigned())
    };

    let exact = match group {
        ArithGroup::Add => l.add(r),
        ArithGroup::Sub => l.sub(r),
        ArithGroup::Mul => l.mul(r),
        // Keep the check for any other group.
        _ => return false,
    };

    if signed {
        exact.proves_fits_in_signed_bits(bits)
    } else {
        exact.proves_fits_in_unsigned_bits(bits)
    }
}

/// Emits a `u1` that is `1` exactly when `lhs op rhs` overflows the width `bits`.
///
/// `wrapped` is the wrapped result of the operation. `Add` and `Sub` need it, and `Mul` ignores it.
///
/// # Panics
///
/// If `wrapped` is `None` for an `Add` or a `Sub`.
pub fn emit_overflow_cond(
    emitter: &mut impl HLEmitter,
    kind: BinaryArithOpKind,
    lhs: ValueId,
    rhs: ValueId,
    wrapped: Option<ValueId>,
    bits: usize,
) -> ValueId {
    let signed = kind.is_signed();

    match (signed, kind.group()) {
        (_, group @ (ArithGroup::Add | ArithGroup::Sub)) => {
            let wrapped = wrapped.expect(
                "ICE: an add/sub overflow check reads the wrapped result, which the caller must emit first",
            );
            if signed {
                signed_add_sub_overflow(emitter, group, lhs, rhs, wrapped, bits)
            } else {
                unsigned_add_sub_overflow(emitter, group, lhs, wrapped)
            }
        }
        (false, ArithGroup::Mul) => unsigned_mul_overflow(emitter, lhs, rhs, bits),
        (true, ArithGroup::Mul) => signed_mul_overflow(emitter, lhs, rhs, bits),
        (_, group) => ice_unreachable!("overflow condition for a non-arithmetic group: {group:?}"),
    }
}

/// Emits `assert(!overflows(lhs, rhs))`, the unguarded form of the check.
///
/// The caller emits the operation and passes its result as `wrapped`.
///
/// # Panics
///
/// As [`emit_overflow_cond`] does, on a `None` `wrapped` for an `Add` or a `Sub`.
pub fn emit_no_overflow_assert(
    emitter: &mut impl HLEmitter,
    kind: BinaryArithOpKind,
    lhs: ValueId,
    rhs: ValueId,
    wrapped: Option<ValueId>,
    bits: usize,
) {
    let overflow = emit_overflow_cond(emitter, kind, lhs, rhs, wrapped, bits);
    let zero_u1 = emitter.int_const(IntBits::zero(1));
    emitter.emit(OpCode::AssertCmp {
        kind: CmpKind::Eq,
        lhs: overflow,
        rhs: zero_u1,
    });
}

/// The unsigned add and subtract overflow test.
///
/// A wrapped sum is less than `lhs` exactly when the addition overflows, and a wrapped difference
/// is greater than `lhs` exactly when the subtraction borrows. One comparison works at every width,
/// since `wrapped` is already masked to it.
fn unsigned_add_sub_overflow(
    emitter: &mut impl HLEmitter,
    group: ArithGroup,
    lhs: ValueId,
    wrapped: ValueId,
) -> ValueId {
    match group {
        ArithGroup::Add => emitter.ult(wrapped, lhs),
        ArithGroup::Sub => emitter.ult(lhs, wrapped),
        other => ice_unreachable!("unsigned add/sub overflow for {other:?}"),
    }
}

/// The signed add and subtract overflow test, which reads only sign bits.
///
/// A two's-complement sum overflows exactly when the operands have the same sign and the result's
/// sign differs from `lhs`'s. A difference overflows exactly when the operands' signs differ and
/// the result's sign differs from `lhs`'s. Both values are emitted, and DCE or SCS removes the one
/// the operation does not use.
fn signed_add_sub_overflow(
    emitter: &mut impl HLEmitter,
    group: ArithGroup,
    lhs: ValueId,
    rhs: ValueId,
    wrapped: ValueId,
    bits: usize,
) -> ValueId {
    let sign_l = sign_bit(emitter, lhs, bits);
    let sign_r = sign_bit(emitter, rhs, bits);
    let sign_result = sign_bit(emitter, wrapped, bits);

    let signs_differ = emitter.xor(sign_l, sign_r);
    let signs_same = emitter.not(signs_differ);
    let sign_l_xor_result = emitter.xor(sign_l, sign_result);

    match group {
        ArithGroup::Add => emitter.and(signs_same, sign_l_xor_result),
        ArithGroup::Sub => emitter.and(signs_differ, sign_l_xor_result),
        other => ice_unreachable!("signed add/sub overflow for {other:?}"),
    }
}

/// The unsigned multiply overflow test, with one division and no branch.
///
/// It tests `MAX / rhs < lhs`, with a zero `rhs` replaced by `1` through
/// [`substitute_one_for_zero`]. A branch on `rhs` would add blocks at every multiply. With divisor
/// `1` the test is `MAX < lhs`, which is always false, so no `rhs != 0` term is needed. This relies
/// on [`mul_overflows_nonzero`] using exactly `MAX` as its numerator.
fn unsigned_mul_overflow(
    emitter: &mut impl HLEmitter,
    lhs: ValueId,
    rhs: ValueId,
    bits: usize,
) -> ValueId {
    let safe_rhs = substitute_one_for_zero(emitter, rhs, bits);
    mul_overflows_nonzero(emitter, lhs, safe_rhs, bits)
}

/// `value | (value == 0)`, which is `value`, or `1` when `value` is zero.
///
/// It uses no `Select`, for the reason [`abs_as_u`] gives.
fn substitute_one_for_zero(emitter: &mut impl HLEmitter, value: ValueId, bits: usize) -> ValueId {
    let zero = emitter.int_const(IntBits::zero(bits));
    let is_zero = emitter.eq(value, zero);
    let bump = emitter.cast_to(CastTarget::Int(bits), is_zero);
    emitter.or(value, bump)
}

/// `MAX / rhs < lhs`: the unsigned multiply overflow test for a nonzero `rhs`.
///
/// Both [`unsigned_mul_overflow`] and `LowerPureGuards`' guarded lowering use it, the latter on the
/// arm where `rhs != 0`, so both lowerings share one predicate. `MAX / rhs` rounds down, so it is
/// the largest `lhs` whose product fits.
///
/// The numerator must be exactly `MAX`, which [`unsigned_mul_overflow`] relies on. `MAX` is
/// [`IntBits::all_ones`] at the operand width. A host-word constant would limit the check to 128
/// bits, while both pure backends multiply at any width.
pub fn mul_overflows_nonzero(
    emitter: &mut impl HLEmitter,
    lhs: ValueId,
    rhs: ValueId,
    bits: usize,
) -> ValueId {
    let max = emitter.int_const(IntBits::all_ones(bits));
    let limit = emitter.udiv(max, rhs);
    emitter.ult(limit, lhs)
}

/// The signed multiply overflow test, with no branch for the reason that [`unsigned_mul_overflow`]
/// gives.
///
/// The product's sign is `sign(lhs) ^ sign(rhs)`, which is known before the product. The signed
/// range is asymmetric, since `−2^(bits−1)` fits and `2^(bits−1)` does not, so the bound on the
/// product's magnitude depends on that sign.
///
/// A zero `|rhs|` is replaced by `1`, as in [`unsigned_mul_overflow`]. `rhs` is then zero, so the
/// product has the sign of `lhs`, and the bound `MAX_S + sign(lhs)` is the largest magnitude a
/// value of that sign can have: `MAX_S` for a non-negative `lhs` and `2^(bits−1)` for a negative
/// one. The test `bound / 1 < |lhs|` is then false for every `lhs`, which is correct for a product
/// with zero.
fn signed_mul_overflow(
    emitter: &mut impl HLEmitter,
    lhs: ValueId,
    rhs: ValueId,
    bits: usize,
) -> ValueId {
    let operands = signed_mul_operands(emitter, lhs, rhs, bits);
    let safe_abs_rhs = substitute_one_for_zero(emitter, operands.abs_rhs, bits);
    signed_mul_magnitude_overflows(
        emitter,
        operands.abs_lhs,
        safe_abs_rhs,
        operands.result_sign,
        bits,
    )
}

/// The operands of a signed multiply, in the form [`signed_mul_magnitude_overflows`] takes.
pub struct SignedMulOperands {
    /// `|lhs|`, as an unsigned integer of the operand width.
    pub abs_lhs: ValueId,

    /// `|rhs|`, as an unsigned integer of the operand width.
    pub abs_rhs: ValueId,

    /// The sign of the product, as a `u1`.
    pub result_sign: ValueId,
}

/// Splits the operands of a signed multiply into their magnitudes and the sign of the product.
pub fn signed_mul_operands(
    emitter: &mut impl HLEmitter,
    lhs: ValueId,
    rhs: ValueId,
    bits: usize,
) -> SignedMulOperands {
    let sign_lhs = sign_bit(emitter, lhs, bits);
    let sign_rhs = sign_bit(emitter, rhs, bits);
    let result_sign = emitter.xor(sign_lhs, sign_rhs);
    let abs_lhs = abs_as_u(emitter, lhs, sign_lhs, bits);
    let abs_rhs = abs_as_u(emitter, rhs, sign_rhs, bits);

    SignedMulOperands {
        abs_lhs,
        abs_rhs,
        result_sign,
    }
}

/// `(MAX_S + result_sign) / |rhs| < |lhs|`: the signed multiply overflow test for a nonzero
/// `|rhs|`.
///
/// It is the signed form of [`mul_overflows_nonzero`], and `LowerPureGuards` shares it in the same
/// way. A negative product can have a magnitude one larger than a positive one, so a
/// `result_sign` of `1` raises the bound from `2^(bits−1) − 1` to `2^(bits−1)`. The magnitudes are
/// compared with unsigned opcodes.
pub fn signed_mul_magnitude_overflows(
    emitter: &mut impl HLEmitter,
    abs_lhs: ValueId,
    abs_rhs: ValueId,
    result_sign: ValueId,
    bits: usize,
) -> ValueId {
    let positive_max = emitter.int_const(IntBits::from_signed(bits, &IntBits::signed_max(bits)));
    let result_sign = emitter.cast_to(CastTarget::Int(bits), result_sign);
    let max_magnitude = emitter.uadd(positive_max, result_sign);
    let limit = emitter.udiv(max_magnitude, abs_rhs);

    emitter.ult(limit, abs_lhs)
}

/// The value's sign bit, as a `u1`.
pub fn sign_bit(emitter: &mut impl HLEmitter, value: ValueId, bits: usize) -> ValueId {
    let sign = emitter.bit_range(value, bits - 1, 1);
    emitter.cast_to(CastTarget::Int(1), sign)
}

/// The magnitude of `value`, as an unsigned integer of the same width. `sign_u1` is the sign bit
/// of `value`.
///
/// It computes `(value ^ mask) + sign`, where `mask` is the sign bit copied across the width. That
/// is `!value + 1` for a negative value, and `value` otherwise. For `INT_MIN` it gives
/// `2^(bits−1)`, which fits when read unsigned. The addition cannot overflow, since `!value` is at
/// most `2^(bits−1) − 1` for a negative value.
///
/// It uses only integer operations at the operand width, so it holds at every width. It uses no
/// `Select`, because it also runs in unconstrained functions, and nothing lowers a select in the AD
/// program's copy of those functions.
pub fn abs_as_u(
    emitter: &mut impl HLEmitter,
    value: ValueId,
    sign_u1: ValueId,
    bits: usize,
) -> ValueId {
    let top = emitter.int_const(IntBits::from_u128(bits, (bits - 1) as u128));
    let mask = emitter.bin(BinaryArithOpKind::SShr, value, top);
    let complemented = emitter.xor(value, mask);
    let sign = emitter.cast_to(CastTarget::Int(bits), sign_u1);
    emitter.uadd(complemented, sign)
}

// TESTS
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::analysis::value_range_analysis::{Interval, Width};
    use mavros_artifacts::FieldConfig;

    fn u_range(bits: usize, lo: i64, hi: i64) -> ValueRange {
        ValueRange::from_unsigned(Width::Bits(bits), Interval::closed(lo, hi))
    }

    fn s_range(bits: usize, lo: i64, hi: i64) -> ValueRange {
        ValueRange::from_signed(Width::Bits(bits), Interval::closed(lo, hi))
    }

    #[test]
    fn an_unsigned_sum_discharges_exactly_at_the_top_of_the_width() {
        // 200 + 55 == 255 fits a `u8`; one more does not.
        assert!(overflow_provably_impossible(
            &u_range(8, 200, 200),
            &u_range(8, 0, 55),
            ArithGroup::Add,
            8,
            false
        ));
        assert!(!overflow_provably_impossible(
            &u_range(8, 200, 200),
            &u_range(8, 0, 56),
            ArithGroup::Add,
            8,
            false
        ));
    }

    #[test]
    fn an_unsigned_difference_needs_the_left_operand_to_dominate() {
        assert!(overflow_provably_impossible(
            &u_range(8, 10, 20),
            &u_range(8, 0, 10),
            ArithGroup::Sub,
            8,
            false
        ));
        // The ranges overlap, so `lhs - rhs` can borrow.
        assert!(!overflow_provably_impossible(
            &u_range(8, 10, 20),
            &u_range(8, 0, 11),
            ArithGroup::Sub,
            8,
            false
        ));
    }

    #[test]
    fn a_product_is_bounded_by_the_endpoint_hull() {
        assert!(overflow_provably_impossible(
            &u_range(8, 0, 15),
            &u_range(8, 0, 17),
            ArithGroup::Mul,
            8,
            false
        ));
        assert!(!overflow_provably_impossible(
            &u_range(8, 0, 16),
            &u_range(8, 0, 16),
            ArithGroup::Mul,
            8,
            false
        ));
    }

    #[test]
    fn the_sign_parameter_decides_which_question_is_asked() {
        // The same pair of operands is a legal `u8` sum and an overflowing `i8` one: 100 + 100 is
        // 200, which fits `[0, 256)` and does not fit `[-128, 128)`.
        let hundred = u_range(8, 100, 100);
        assert!(overflow_provably_impossible(
            &hundred,
            &hundred,
            ArithGroup::Add,
            8,
            false
        ));

        let hundred_s = s_range(8, 100, 100);
        assert!(!overflow_provably_impossible(
            &hundred_s,
            &hundred_s,
            ArithGroup::Add,
            8,
            true
        ));
    }

    #[test]
    fn a_signed_difference_can_overflow_downwards() {
        // `-100 - 100` is -200, below `i8`'s floor, so this is the mirror of the case above and
        // shows the discharge is not merely testing magnitude.
        assert!(!overflow_provably_impossible(
            &s_range(8, -100, -100),
            &s_range(8, 100, 100),
            ArithGroup::Sub,
            8,
            true
        ));
        assert!(overflow_provably_impossible(
            &s_range(8, -100, -100),
            &s_range(8, 0, 28),
            ArithGroup::Sub,
            8,
            true
        ));
    }

    #[test]
    fn bottom_never_discharges_the_check() {
        // ⊥ is derived _from_ the constraints the check is part of, so reading it as "cannot
        // overflow" is circular. See the proof-strength predicates in `value_range_analysis`.
        let bottom = ValueRange::empty(Width::Bits(8));
        let small = u_range(8, 0, 1);
        for group in [ArithGroup::Add, ArithGroup::Sub, ArithGroup::Mul] {
            assert!(!overflow_provably_impossible(
                &bottom, &small, group, 8, false
            ));
            assert!(!overflow_provably_impossible(
                &small, &bottom, group, 8, false
            ));
        }
    }

    #[test]
    fn an_unbounded_operand_never_discharges_the_check() {
        // `Width::NonScalar` is what a value with no range information gets, and its interval is
        // top. An unbounded endpoint must not be read as a bound.
        let unknown = ValueRange::full(Width::NonScalar);
        let small = u_range(8, 0, 1);
        assert!(!overflow_provably_impossible(
            &unknown,
            &small,
            ArithGroup::Add,
            8,
            false
        ));
    }

    #[test]
    fn a_group_without_an_overflow_condition_is_never_discharged() {
        // `overflow_operand_bits` and the calling arms keep these away, but answering "provably
        // impossible" for a group this does not understand would silently delete a check if the two
        // ever drifted apart. The operands here are ones that _would_ discharge an add.
        let small = u_range(8, 0, 1);
        for group in [
            ArithGroup::Div,
            ArithGroup::Rem,
            ArithGroup::Shl,
            ArithGroup::Shr,
            ArithGroup::And,
            ArithGroup::Or,
            ArithGroup::Xor,
        ] {
            assert!(!overflow_provably_impossible(
                &small, &small, group, 8, false
            ));
        }
    }

    /// Build a block emitter over a throwaway function and hand it to `body`.
    fn with_emitter(
        body: impl FnOnce(&mut crate::compiler::ssa::hlssa::builder::HLBlockEmitter<'_>),
    ) {
        use crate::compiler::ssa::hlssa::{HLSSA, builder::HLSSABuilder};

        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        let mut sb = HLSSABuilder::new(&mut ssa);
        sb.modify_function(main_id, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            body(&mut e);
            e.terminate_return(vec![]);
        });
    }

    #[test]
    #[should_panic(expected = "which the caller must emit first")]
    fn an_add_check_without_the_sum_is_a_compiler_bug() {
        // The add/sub test compares against the operation's result, so it cannot be built without
        // it. Rebuilding the sum here would emit a second copy of an operation the caller owns, so
        // `None` is refused.
        with_emitter(|e| {
            let a = e.int_const(IntBits::one(8));
            let b = e.int_const(IntBits::from_u128(8, 2));
            emit_overflow_cond(e, BinaryArithOpKind::UAdd, a, b, None, 8);
        });
    }

    #[test]
    fn a_multiply_check_needs_no_sum() {
        // The other half of the same contract: a multiply's test is built from the operands alone.
        with_emitter(|e| {
            let a = e.int_const(IntBits::one(8));
            let b = e.int_const(IntBits::from_u128(8, 2));
            emit_overflow_cond(e, BinaryArithOpKind::UMul, a, b, None, 8);
        });
    }

    #[test]
    fn only_an_integer_operand_can_overflow() {
        assert_eq!(overflow_operand_bits(&Type::int(32)), Some(32));
        // Field arithmetic wraps rather than failing, so there is nothing to reject.
        assert_eq!(overflow_operand_bits(&Type::field()), None);
        assert_eq!(
            overflow_operand_bits(&Type::function_returning(vec![Type::field()])),
            None
        );
    }
}

/// The discharge predicate's conformance relation to the normative model in `mavros-int-semantics`.
///
/// [`overflow_provably_impossible`] **deletes** a check, so its mistakes are silent: it would
/// accept a program Noir rejects. The relation is one-sided:
///
/// > if `overflow_provably_impossible(L, R, ..)` then for every `a ∈ γ(L)` and `b ∈ γ(R)`,
/// > [`eval`](mavros_int_semantics::eval) does not reject `a op b`.
///
/// Declining to discharge is always safe. γ is over **both** readings: a `ValueRange` denotes the
/// patterns its unsigned and signed intervals both admit.
#[cfg(test)]
mod int_semantics_conformance {
    use super::*;
    use crate::compiler::analysis::value_range_analysis::{Interval, Width};
    use mavros_int_semantics::{self as semantics, IntBits, IntOp, Outcome, corners};
    use num_bigint::BigInt;

    /// Whether a bit pattern is in γ of a range: admitted by both readings.
    fn in_gamma(range: &ValueRange, bits: usize, v: u128) -> bool {
        range.unsigned().contains(&BigInt::from(v))
            && range
                .signed()
                .contains(&IntBits::from_u128(bits, v).to_signed())
    }

    /// Every bit pattern a range denotes, at a width small enough to enumerate.
    fn gamma(range: &ValueRange, bits: usize) -> Vec<u128> {
        (0..=semantics::mask(bits))
            .filter(|v| in_gamma(range, bits, *v))
            .collect()
    }

    /// The ranges each operand is swept over at `bits`: the whole width, the end singletons, runs
    /// at each boundary and across the sign, and two entered through the signed reading.
    fn input_ranges(bits: usize) -> Vec<ValueRange> {
        let width = Width::Bits(bits);
        let top = semantics::mask(bits);
        let half = top / 2;
        let closed = |lo: u128, hi: u128| {
            ValueRange::from_unsigned(width, Interval::closed(BigInt::from(lo), BigInt::from(hi)))
        };
        let signed = |lo: i64, hi: i64| {
            ValueRange::from_signed(width, Interval::closed(BigInt::from(lo), BigInt::from(hi)))
        };

        vec![
            ValueRange::full(width),
            closed(0, 0),
            closed(top, top),
            closed(0, top.min(3)),
            closed(1, top.min(5)),
            closed(half, top.min(half + 3)),
            closed(half.saturating_sub(2), top.min(half + 2)),
            signed(-1, 1),
            signed(-3, 3),
        ]
    }

    /// Discharging a check never deletes a rejection the model requires.
    #[test]
    fn a_discharged_check_is_one_no_input_could_have_failed() {
        let mut discharged = 0usize;

        for bits in corners::EXHAUSTIVE_WIDTHS {
            for group in [ArithGroup::Add, ArithGroup::Sub, ArithGroup::Mul] {
                for signed in [false, true] {
                    let op = IntOp::from(BinaryArithOpKind::checked_with_sign(group, signed));
                    for l in &input_ranges(bits) {
                        for r in &input_ranges(bits) {
                            if !overflow_provably_impossible(l, r, group, bits, signed) {
                                continue;
                            }
                            discharged += 1;

                            for a in gamma(l, bits) {
                                for b in gamma(r, bits) {
                                    let outcome = semantics::eval(
                                        op,
                                        &IntBits::from_u128(bits, a),
                                        &IntBits::from_u128(bits, b),
                                    );
                                    assert!(
                                        !matches!(outcome, Outcome::Rejected(_)),
                                        "{op:?} at {bits} bits discharged the check \
                                         for {l:?} and {r:?}, but {a:#x} {b:#x} is {outcome:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // A predicate that discharged nothing would satisfy every assertion above and elide no
        // check at all, so the count is part of the test rather than a diagnostic.
        assert!(
            discharged > 100,
            "the sweep only reached {discharged} discharged checks"
        );
    }
}
