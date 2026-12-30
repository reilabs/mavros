use crate::compiler::{
    analysis::types::FunctionTypeInfo,
    ssa::{
        ValueId,
        hlssa::{BinaryArithOpKind, CastTarget, OpCode, builder::HLEmitter},
    },
};

use super::{
    super::types::limb_widths,
    CarryOut, Operands, Rewriter,
    identity::{AnswerShape, Bounded, Factor, IntegerRange, Limb, LimbLayout},
    lower::exceeds_single_cell_product,
    modular_expression::{ModularExpression, quotient_fits},
    sign::Sign,
    terms::{Reads, Terms},
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::{BigInt, BigUint};

/// A bound on an unsigned operand, which its limbs' ranges keep non-negative.
pub(super) fn unsigned_bound(bound: BigInt) -> BigUint {
    bound
        .to_biguint()
        .unwrap_or_else(|| ice_unreachable!("an unsigned operand is bounded by {bound}"))
}

/// The most a term whose largest value is `bound` adds to a sum.
pub(super) fn positive_part(bound: BigInt) -> BigUint {
    bound.to_biguint().unwrap_or_default()
}

/// What decides both answers of a division: dividend, divisor, guard, whether it is signed, and
/// whether its deferred operands are read as combinations.
pub(super) type Division = (ValueId, ValueId, Option<ValueId>, bool, bool);

/// The dividend's terms and the divisor's factor of `opkind` at `bits`.
/// Returns [`None`] where no identity can represent it.
pub(super) fn division_terms<F: Bounded>(
    opkind: BinaryArithOpKind,
    bits: usize,
    dividend: ValueId,
    divisor: ValueId,
    reads: &mut impl Reads<F>,
) -> Option<(Terms<F>, F)> {
    if !matches!(opkind, BinaryArithOpKind::UDiv | BinaryArithOpKind::URem) {
        return None;
    }
    let terms = match reads.deferred_terms(dividend) {
        Some(terms) => terms,
        None => Terms {
            products: Vec::new(),
            linear: vec![reads.canonical(dividend)?],
        },
    };
    let modulus = reads.canonical(divisor)?;
    if opkind == BinaryArithOpKind::UDiv && !quotient_fits(bits, &terms, &modulus) {
        return None;
    }
    Some((terms, modulus))
}

/// One answer of a division, as far as it has been built.
#[derive(Clone)]
pub(super) enum Answer {
    /// Limbs as the field elements [`Rewriter::deliver`] takes.
    Built(Vec<ValueId>),

    /// A signed answer's magnitude as limbs, each with whether it is witnessed, and its sign, which
    /// [`Rewriter::answer`] negates the magnitude by the first time it is asked for.
    Signed(Vec<(ValueId, bool)>, Sign),
}

// THE DIVISION
// ================================================================================================

impl Rewriter<'_, '_> {
    /// An unsigned division or remainder whose product the single cell cannot hold; returns `true`
    /// if `op` was one and was lowered.
    ///
    /// The quotient `q` and remainder `r` are witnessed as limbs from a pure-side division and
    /// pinned by `q·d + r − n == 0` and `r < d`. The first is one [`ModularExpression`] identity
    /// over the dividend's terms; the second is the carry chain with its top borrow forced out,
    /// which a zero divisor cannot pass. Together they admit exactly the Euclidean pair.
    ///
    /// Under a guard, the pure side divides zero by one where the guard is off, so `q`, `r` and
    /// everything the identity builds from them are zero there: its checks hold whatever the
    /// untaken branch left behind, and only `q·d + r == n` and `r < d` are guarded. The answer is
    /// those zeros, range-checked like any limb, so it needs no select. A value divided by itself,
    /// `d / d`, witnesses nothing: its answers are the constants one and zero, so where the guard
    /// is off they are selected to zero instead.
    pub(super) fn lower_division(&mut self, op: &OpCode) -> bool {
        let Some(Operands {
            bits,
            lhs: dividend,
            rhs: divisor,
        }) = divided(op, self.types, self.field())
        else {
            return false;
        };
        let (guard, inner) = self.split_guard(op);
        let OpCode::BinaryArithOp { kind, result, .. } = inner else {
            ice_unreachable!("`divided` matches only a binary operation");
        };

        let widths = limb_widths(bits, self.limb_bits());
        let signed = kind.is_signed();
        let combinations = self.deferment_info.accepts(*result);
        let key = (dividend, divisor, guard, signed, combinations);
        let (mut quotient, mut remainder) = match self.divisions.remove(&key) {
            Some(answers) => answers,
            // `d / d` is one and `d % d` zero under either reading, wherever `d` is not zero.
            None if dividend == divisor => {
                let (q, r) = self.divide_by_itself(divisor, bits, &widths, guard);
                (Answer::Built(q), Answer::Built(r))
            }
            None if signed => self.divide_signed(*result, dividend, divisor, bits, &widths, guard),
            None => {
                let (terms, m) = division_terms(
                    *kind,
                    bits,
                    dividend,
                    divisor,
                    &mut self.reads(combinations),
                )
                .unwrap_or_else(|| ice!("an unsigned division lowers to an identity"));
                let wide = ModularExpression::of(&terms, false).quotient_bits(bits);
                let pure_dividend = self.pure_widened(dividend, wide);
                let pure_divisor = self.pure_widened(divisor, wide);
                let (q, r) = self.divide(
                    *result,
                    bits,
                    &terms,
                    &m,
                    pure_dividend,
                    pure_divisor,
                    guard,
                );
                // `q` is as wide as the sum; where a quotient is answered, its limbs above the
                // result's are constant zeros, as the quotient fits.
                let q = self.limb_fields_of(&q);
                let q = q[..widths.len()].to_vec();
                (Answer::Built(q), Answer::Built(self.limb_fields_of(&r)))
            }
        };
        let wanted = match kind {
            BinaryArithOpKind::UDiv | BinaryArithOpKind::SDiv => &mut quotient,
            BinaryArithOpKind::URem | BinaryArithOpKind::SRem => &mut remainder,
            _ => ice_unreachable!("`divided` matches only a division or a remainder"),
        };
        let answer = self.answer(wanted, &widths, guard);
        self.divisions.insert(key, (quotient, remainder));
        // A signed answer negates the magnitude by a chain checked only under the guard, so where
        // the guard is off the answer is selected to zero, as `d / d`'s is.
        let selected = if dividend == divisor || signed {
            guard
        } else {
            None
        };
        self.deliver(*result, answer, &widths, bits, selected);
        true
    }

    /// `answer`'s limbs as the field elements [`Self::deliver`] takes, negating a signed one by
    /// its sign under `guard` and keeping what that builds for the next time it is asked for.
    fn answer(
        &mut self,
        answer: &mut Answer,
        widths: &[usize],
        guard: Option<ValueId>,
    ) -> Vec<ValueId> {
        match answer {
            Answer::Built(limbs) => limbs.clone(),
            Answer::Signed(magnitude, sign) => {
                let negated = self.negate_if(magnitude.clone(), widths, *sign, guard);
                let limbs = self.limb_fields(negated);
                *answer = Answer::Built(limbs.clone());
                limbs
            }
        }
    }

    /// A [`Factor`]'s limbs as field elements.
    pub(super) fn limb_fields_of(&mut self, factor: &Factor) -> Vec<ValueId> {
        factor
            .limbs
            .iter()
            .map(|limb| self.limb_field(limb))
            .collect()
    }

    /// `lhs < rhs` where `guard` holds: the carry chain with its top borrow forced out, which a
    /// zero `rhs` cannot pass. Both are cut at `widths`.
    ///
    /// It reads only the limbs either side can reach, as above them both are zero.
    pub(super) fn constrain_below(
        &mut self,
        lhs: &Factor,
        rhs: &Factor,
        widths: &[usize],
        guard: Option<ValueId>,
    ) {
        let reached = (0..widths.len())
            .rev()
            .find(|index| {
                !lhs.bounds.ranges[*index].is_zero() || !rhs.bounds.ranges[*index].is_zero()
            })
            .map_or(1, |top| top + 1);
        let lhs_limbs = self.chain_limbs_of(lhs, reached);
        let rhs_limbs = self.chain_limbs_of(rhs, reached);
        self.carry_chain_over(
            true,
            &lhs_limbs,
            &rhs_limbs,
            widths[..reached].to_vec(),
            CarryOut::One,
            guard,
        );
    }

    /// `d / d` and `d % d`, which are one and zero wherever `d` is not zero, so only that is
    /// checked: `0 < d`, the chain with its top borrow forced out.
    fn divide_by_itself(
        &mut self,
        divisor: ValueId,
        bits: usize,
        widths: &[usize],
        guard: Option<ValueId>,
    ) -> (Vec<ValueId>, Vec<ValueId>) {
        let divisor = self.chain_limbs(divisor, bits, widths.len());
        let zero: Vec<(ValueId, bool)> = widths
            .iter()
            .map(|width| (self.int_const(IntBits::zero(*width)), false))
            .collect();
        self.carry_chain_over(true, &zero, &divisor, widths.to_vec(), CarryOut::One, guard);

        let (zero, one) = (
            self.field_const(self.field().zero()),
            self.field_const(self.field().one()),
        );
        let mut quotient = vec![zero; widths.len()];
        quotient[0] = one;
        (quotient, vec![zero; widths.len()])
    }

    /// A pure `bits`-wide `hint` witnessed as limbs at `widths`, each range-checked no wider than
    /// `max` allows for it. A limb `max` does not reach is a constant zero, which drops out of the
    /// identity's polynomial. Only the caller's constraints tie the limbs to anything.
    pub(super) fn witness_hinted(
        &mut self,
        hint: ValueId,
        bits: usize,
        widths: &[usize],
        max: &BigUint,
    ) -> Factor {
        let layout = LimbLayout::new(bits, self.limb_bits());
        let ranges = IntegerRange::below(max, layout);
        let mut limbs = Vec::with_capacity(widths.len());
        for (index, (width, range)) in widths.iter().zip(&ranges).enumerate() {
            let checked = range.max.bits() as usize;
            if checked == 0 {
                limbs.push(Limb::Constant(IntBits::zero(*width)));
                continue;
            }
            let (limb, _) = self.witness_limb(hint, bits, index, *width, checked);
            limbs.push(Limb::Value(limb));
        }
        Factor::new(layout, limbs, true, None).with_ranges(ranges)
    }

    /// A pure `hint` witnessed as `answer` says: cut as its layout and checked below its bound.
    pub(super) fn witness_answer(&mut self, hint: ValueId, answer: &AnswerShape) -> Factor {
        let bits = answer.layout.bits;
        let widths = limb_widths(bits, answer.layout.low_limb_bits);
        self.witness_hinted(hint, bits, &widths, &answer.max)
    }

    /// A value as one pure integer at its own width, which is what the pure side divides.
    pub(super) fn pure_whole(&mut self, value: ValueId) -> ValueId {
        if !self.is_witness(value) {
            return value;
        }
        let bits = self.width_of(value);
        // A deferred value's pure value was computed when it was deferred.
        if let Some(deferred) = self.combinations.get(&value) {
            return deferred.pure;
        }
        match self.wide_width(value) {
            Some(_) => {
                let limbs = self.pure_limbs_at(value, bits, bits);
                self.recombine_pure(&limbs, bits)
            }
            None => self.cast(value, CastTarget::ValueOf),
        }
    }

    /// A limb of a [`Factor`] as a field element.
    pub(super) fn limb_field(&mut self, limb: &Limb) -> ValueId {
        match limb {
            Limb::Value(limb) => self.cast(*limb, CastTarget::Field),
            // A witness limb is never wider than the host word, so its pattern is one host limb.
            Limb::Constant(pattern) => self.field_const(self.field().constant(pattern.limbs()[0])),
            Limb::Combination(limb, _) => *limb,
        }
    }

    /// The low `count` limbs of a [`Factor`] as the carry chain reads them.
    pub(super) fn chain_limbs_of(&mut self, factor: &Factor, count: usize) -> Vec<(ValueId, bool)> {
        factor.limbs[..count]
            .iter()
            .map(|limb| match limb {
                Limb::Value(limb) => (*limb, factor.is_witnessed),
                Limb::Constant(pattern) => (self.int_const(pattern.clone()), false),
                Limb::Combination(..) => {
                    ice_unreachable!("the carry chain reads only limbs within their width")
                }
            })
            .collect()
    }
}

/// The division the representation lowers, if `op` is one: a division or remainder under either
/// reading, guarded or not, with a witnessed operand, past [`single_cell_product_fits`], where the
/// single-cell lowering's `q·d + r` could wrap the modulus.
pub(in super::super) fn divided(
    op: &OpCode,
    types: &FunctionTypeInfo,
    field: FieldConfig,
) -> Option<Operands> {
    exceeds_single_cell_product(
        op,
        types,
        field,
        &[
            BinaryArithOpKind::UDiv,
            BinaryArithOpKind::URem,
            BinaryArithOpKind::SDiv,
            BinaryArithOpKind::SRem,
        ],
    )
}
