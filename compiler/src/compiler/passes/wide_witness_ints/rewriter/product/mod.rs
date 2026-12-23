//! Products too wide for one field element, lowered to limbs and checked by a
//! [`PolynomialIdentity`](super::identity::PolynomialIdentity).

use super::division::unsigned_bound;
use super::identity::{
    ChainLayout, Factor, IdentityTemplate, LimbLayout, LimbRange, Polarity, Target, Term,
};
use super::lower::exceeds_single_cell_product;
use super::{Operands, Rewriter};
use crate::compiler::{
    analysis::types::FunctionTypeInfo,
    passes::wide_witness_ints::types::limb_widths,
    ssa::{
        ValueId,
        hlssa::{BinaryArithOpKind, OpCode},
    },
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::BigUint;

#[cfg(test)]
pub(crate) use tests::division_carries;
#[cfg(test)]
mod tests;

impl Rewriter<'_, '_> {
    /// Lowers a product the single cell cannot hold. Returns whether `op` was one and was lowered.
    ///
    /// An unsigned product is witnessed at the configured limb and checked by the polynomial
    /// identity. A signed one is handed to [`Self::lower_signed_product`].
    pub(super) fn lower_product(&mut self, op: &OpCode) -> bool {
        let Some(Operands { bits, lhs, rhs }) = multiplied(op, self.types, self.field()) else {
            return false;
        };
        let (guard, inner) = self.split_guard(op);
        let OpCode::BinaryArithOp { kind, result, .. } = inner else {
            ice_unreachable!("`multiplied` matches only a binary operation");
        };
        if *kind == BinaryArithOpKind::SMul {
            self.lower_signed_product(*result, lhs, rhs, bits, guard);
            return true;
        }

        let widths = limb_widths(bits, self.limb_bits());
        let combinations = self.deferment_info.accepts(*result);
        let lhs = self.operand_factor(lhs, bits, combinations);
        let rhs = self.operand_factor(rhs, bits, combinations);
        let answer = self.witnessed_product(&lhs, &rhs, bits, guard);
        self.deliver(*result, answer, &widths, bits, guard);
        true
    }

    /// `lhs·rhs`, witnessed as the limbs of [`answer_layout`] and zero above them: one limb per
    /// width of `bits`.
    pub(super) fn witnessed_product(
        &mut self,
        lhs: &Factor,
        rhs: &Factor,
        bits: usize,
        guard: Option<ValueId>,
    ) -> Vec<ValueId> {
        let max = unsigned_bound(lhs.largest()) * unsigned_bound(rhs.largest());
        let degree = lhs.degree().zip(rhs.degree()).map_or(0, |(a, b)| a + b);
        let layout = answer_layout(bits, self.limb_bits(), &max, degree);
        let identity = self.identity(UnsignedProduct, (lhs, rhs, Target::Witnessed(layout)));
        let mut answer = self.lower_identity(&identity, guard);
        let zero = self.field_const(self.field().zero());
        answer.resize(limb_widths(bits, self.limb_bits()).len(), zero);
        answer
    }
}

/// How a witnessed answer of at most `max` is cut.
fn answer_layout(bits: usize, limb_bits: usize, max: &BigUint, degree: usize) -> LimbLayout {
    let needed = (max.bits() as usize)
        .max(degree * limb_bits + 1)
        .max(limb_bits + 1);
    LimbLayout::new(needed.min(bits), limb_bits)
}

/// `a·b = c`, solving for `c`.
#[derive(Clone, Copy, Debug)]
pub(super) struct UnsignedProduct;

impl IdentityTemplate for UnsignedProduct {
    /// `a`, `b`, and `c`.
    type Factors<'a> = (&'a Factor, &'a Factor, Target<'a>);

    fn terms<'a>((a, b, c): Self::Factors<'a>) -> (Vec<Term<'a>>, Option<Target<'a>>) {
        let product = Term {
            polarity: Polarity::Positive,
            lhs: a,
            rhs: Some(b),
            gated: true,
        };
        (vec![product], Some(c))
    }

    fn largest_layout(
        self,
        bits: usize,
        limb_bits: usize,
        injective: usize,
    ) -> Option<ChainLayout> {
        let layout = LimbLayout::new(bits, limb_bits);
        let full = Factor::full(layout);
        let identity = Self::instantiate(injective, (&full, &full, Target::Witnessed(layout)))?;
        Some(identity.into_layout())
    }
}

impl UnsignedProduct {
    /// Whether the field holds the product of operands whose limbs take `lhs` and `rhs`.
    ///
    /// Narrower ranges only shrink the columns and carries, as does a narrower answer, so the
    /// lowering, whose ranges are these or narrower, holds it too.
    pub(super) fn admits(
        layout: LimbLayout,
        injective: usize,
        lhs: Vec<LimbRange>,
        rhs: Vec<LimbRange>,
    ) -> bool {
        let lhs = Factor::full(layout).with_ranges(lhs);
        let rhs = Factor::full(layout).with_ranges(rhs);
        Self::instantiate(injective, (&lhs, &rhs, Target::Witnessed(layout))).is_some()
    }

    /// One, cut as `layout`. A twin is `a·1 = c`, which is linear in the witnesses.
    pub(super) fn one(layout: LimbLayout) -> Factor {
        Factor::constant(layout, &IntBits::one(layout.bits))
    }
}

/// The product the representation lowers, if `op` is one: a multiplication under either reading,
/// guarded or not, with a witnessed operand, at a width the single cell does not take.
pub(in super::super) fn multiplied(
    op: &OpCode,
    types: &FunctionTypeInfo,
    field: FieldConfig,
) -> Option<Operands> {
    exceeds_single_cell_product(
        op,
        types,
        field,
        &[BinaryArithOpKind::UMul, BinaryArithOpKind::SMul],
    )
}
