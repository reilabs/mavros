//! Products too wide for one field element, lowered to limbs and checked by a
//! [`PolynomialIdentity`](super::identity::PolynomialIdentity): the one-term
//! [`Combination`](super::combination::Combination).

use super::identity::{Bounded, Polarity};
use super::lower::exceeds_single_cell_product;
use super::terms::{Reads, Terms};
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
        let terms = product_terms(lhs, rhs, &mut self.reads(combinations))
            .unwrap_or_else(|| ice!("the analysis admitted the product over these operands"));
        let answer = self.witnessed_combination(&terms, bits, guard);
        self.deliver(*result, answer, &widths, bits, guard);
        true
    }
}

/// The one term of `lhs·rhs`, read through `reads`; or [`None`] where an operand is held with
/// products, which no factor carries.
pub(super) fn product_terms<F: Bounded>(
    lhs: ValueId,
    rhs: ValueId,
    reads: &mut impl Reads<F>,
) -> Option<Terms<F>> {
    let product = (
        Polarity::Positive,
        reads.as_factor(lhs)?,
        reads.as_factor(rhs)?,
    );
    Some(Terms {
        products: vec![product],
        linear: vec![],
    })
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
