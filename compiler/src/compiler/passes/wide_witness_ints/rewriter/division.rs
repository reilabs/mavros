use crate::compiler::{
    analysis::types::FunctionTypeInfo,
    passes::shared::divmod_guard::nonzero_hint_divisor,
    ssa::{
        ValueId,
        hlssa::{BinaryArithOpKind, CastTarget, OpCode, builder::HLEmitter},
    },
};

use super::{
    super::types::limb_widths,
    CarryOut, Operands, Rewriter,
    identity::{
        ChainLayout, Factor, IdentityTemplate, Limb, LimbLayout, LimbRange, Polarity, Target, Term,
    },
    lower::exceeds_single_cell_product,
    sign::Sign,
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

/// A bound on an unsigned operand, which its limbs' ranges keep non-negative.
pub(super) fn unsigned_bound(bound: BigInt) -> BigUint {
    bound
        .to_biguint()
        .unwrap_or_else(|| ice_unreachable!("an unsigned operand is bounded by {bound}"))
}

/// What decides both answers of a division: dividend, divisor, guard, and whether it is signed.
pub(super) type Division = (ValueId, ValueId, Option<ValueId>, bool);

/// `q·d + r − n = 0`.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct EuclideanDivision;

impl IdentityTemplate for EuclideanDivision {
    /// `q`, `d`, `r` and `n`.
    type Factors<'a> = (&'a Factor, &'a Factor, &'a Factor, &'a Factor);

    fn terms<'a>((q, d, r, n): Self::Factors<'a>) -> (Vec<Term<'a>>, Option<Target>) {
        let terms = vec![
            Term {
                polarity: Polarity::Positive,
                lhs: q,
                rhs: Some(d),
                gated: false,
            },
            Term {
                polarity: Polarity::Positive,
                lhs: r,
                rhs: None,
                gated: false,
            },
            Term {
                polarity: Polarity::Negative,
                lhs: n,
                rhs: None,
                gated: true,
            },
        ];
        (terms, Some(Target::Zero(n.layout)))
    }

    fn largest_layout(
        self,
        bits: usize,
        limb_bits: usize,
        injective: usize,
    ) -> Option<ChainLayout> {
        let full = Factor::full(LimbLayout::new(bits, limb_bits));
        let identity = Self::instantiate(injective, (&full, &full, &full, &full))?;
        Some(identity.into_layout())
    }
}

impl EuclideanDivision {
    /// Whether the field can hold the division of a dividend whose limbs are in the ranges of `dividend`
    ///  by a divisor whose limbs are in the ranges of `divisor`.
    pub(super) fn admits(
        layout: LimbLayout,
        injective: usize,
        dividend: Vec<LimbRange>,
        divisor: Vec<LimbRange>,
    ) -> bool {
        let n = Factor::full(layout).with_ranges(dividend);
        let d = Factor::full(layout).with_ranges(divisor);
        let (quotient_max, remainder_max) = division_bounds(&n, &d);
        let q = Factor::full(layout).with_ranges(LimbRange::below(&quotient_max, layout));
        let r = Factor::full(layout).with_ranges(LimbRange::below(&remainder_max, layout));
        Self::instantiate(injective, (&q, &d, &r, &n)).is_some()
    }
}

/// The largest quotient and remainder of `n / d`: `q <= n / d` and `r < d`.
fn division_bounds(n: &Factor, d: &Factor) -> (BigUint, BigUint) {
    let dividend_max = unsigned_bound(n.largest());
    let divisor_max = unsigned_bound(d.largest());
    let divisor_min = unsigned_bound(d.smallest()).max(BigUint::one());
    let quotient_max = &dividend_max / divisor_min;
    let remainder_max = if divisor_max.is_zero() {
        BigUint::zero()
    } else {
        (&divisor_max - 1u8).min(dividend_max)
    };
    (quotient_max, remainder_max)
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
    /// pinned by `q·d + r - n == 0` and `r < d`. The first is one [`EuclideanDivision`] identity, with
    /// `r` and the dividend as linear terms; the second is the carry chain
    /// with its top borrow forced out, which a zero divisor cannot pass. Together they admit
    /// exactly the Euclidean pair.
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
        let key = (dividend, divisor, guard, signed);
        let (mut quotient, mut remainder) = match self.divisions.remove(&key) {
            Some(answers) => answers,
            // `d / d` is one and `d % d` zero under either reading, wherever `d` is not zero.
            None if dividend == divisor => {
                let (q, r) = self.divide_by_itself(divisor, bits, &widths, guard);
                (Answer::Built(q), Answer::Built(r))
            }
            None if signed => self.divide_signed(dividend, divisor, bits, &widths, guard),
            None => {
                let combinations = self.deferment_info.accepts(*result);
                let (q, r) = self.divide(dividend, divisor, bits, &widths, guard, combinations);
                (Answer::Built(q), Answer::Built(r))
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

    /// The quotient and the remainder of `dividend / divisor`, each as its limbs' field elements.
    fn divide(
        &mut self,
        dividend: ValueId,
        divisor: ValueId,
        bits: usize,
        widths: &[usize],
        guard: Option<ValueId>,
        combinations: bool,
    ) -> (Vec<ValueId>, Vec<ValueId>) {
        let n = self.operand_factor(dividend, bits, combinations);
        let d = self.operand_factor(divisor, bits, combinations);
        let pure_dividend = self.pure_whole(dividend, bits);
        let pure_divisor = self.pure_whole(divisor, bits);
        let (q, r) = self.divide_factors(&n, &d, pure_dividend, pure_divisor, bits, widths, guard);
        let quotient = q.limbs.iter().map(|limb| self.limb_field(limb)).collect();
        let remainder = r.limbs.iter().map(|limb| self.limb_field(limb)).collect();
        (quotient, remainder)
    }

    /// The quotient and the remainder of `n / d` as limbs, witnessed from the pure side's
    /// `pure_dividend / pure_divisor`, the operands' whole values there.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn divide_factors(
        &mut self,
        n: &Factor,
        d: &Factor,
        mut pure_dividend: ValueId,
        mut pure_divisor: ValueId,
        bits: usize,
        widths: &[usize],
        guard: Option<ValueId>,
    ) -> (Factor, Factor) {
        let (quotient_max, remainder_max) = division_bounds(n, d);
        if let Some(condition) = guard {
            let condition = self.pure_of(condition, self.is_witness(condition));
            let zero = self.int_const(IntBits::zero(bits));
            let one = self.int_const(IntBits::one(bits));
            pure_dividend = self.select(condition, pure_dividend, zero);
            pure_divisor = self.select(condition, pure_divisor, one);
        }
        let pure_divisor = nonzero_hint_divisor(self, pure_divisor, bits);
        let quotient_hint = self.bin(BinaryArithOpKind::UDiv, pure_dividend, pure_divisor);
        let remainder_hint = self.bin(BinaryArithOpKind::URem, pure_dividend, pure_divisor);
        let q = self.witness_hinted(quotient_hint, bits, widths, &quotient_max);
        let r = self.witness_hinted(remainder_hint, bits, widths, &remainder_max);

        let identity = self.identity(EuclideanDivision, (&q, d, &r, n));
        self.lower_identity(&identity, guard);
        self.constrain_below(&r, d, widths, guard);
        (q, r)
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
            .find(|index| !lhs.ranges[*index].is_zero() || !rhs.ranges[*index].is_zero())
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
        let ranges = LimbRange::below(max, layout);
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

    /// A value as one pure integer of `bits`, which is what the pure side divides.
    pub(super) fn pure_whole(&mut self, value: ValueId, bits: usize) -> ValueId {
        if !self.is_witness(value) {
            return value;
        }
        if let Some(ranges) = self.deferment_info.deferred_ranges(value) {
            let ranges = ranges.to_vec();
            let limbs = self.combinations[&value].clone();
            let shadows: Vec<ValueId> = limbs
                .into_iter()
                .zip(&ranges)
                .map(|((limb, witnessed), range)| {
                    let pure = self.pure_of(limb, witnessed);
                    self.signed_shadow(pure, range, bits)
                })
                .collect();
            return self.recombine_pure(&shadows, bits);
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
