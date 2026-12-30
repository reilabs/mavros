//! What a consumer reads its operands as.
use super::{
    Rewriter,
    identity::{Bounded, Factor, Polarity},
};
use crate::compiler::ssa::ValueId;

/// The terms of `Σ ±aᵢ·bᵢ + Σ cⱼ`.
pub(super) struct Terms<F = Factor> {
    pub(super) products: Vec<(Polarity, F, F)>,
    pub(super) linear: Vec<F>,
}

impl<F> Terms<F> {
    /// The products and the linear terms by reference.
    pub(super) fn refs(&self) -> (Vec<(Polarity, &F, &F)>, Vec<&F>) {
        let products = (self.products.iter())
            .map(|(sign, a, b)| (*sign, a, b))
            .collect();
        (products, self.linear.iter().collect())
    }
}

/// How a consumer's operands are read.
pub(super) trait Reads<F: Bounded> {
    /// The terms of `value` where it is deferred.
    fn deferred_terms(&mut self, value: ValueId) -> Option<Terms<F>>;

    /// `value` as its canonical limbs.
    /// Returns [`None`] for a deferred value.
    fn canonical(&mut self, value: ValueId) -> Option<F>;

    /// `value` as one factor of an identity:
    /// It's canonical representation or its linear part where it is deferred.
    /// Returns [`None`] for a deferred value held with products, which cannot be represented in an identity.
    fn as_factor(&mut self, value: ValueId) -> Option<F> {
        match self.deferred_terms(value) {
            None => self.canonical(value),
            Some(terms) if terms.products.is_empty() => terms.linear.into_iter().next(),
            Some(_) => None,
        }
    }
}

/// How the rewriter reads a consumer's operands. Where `as_combinations`, a deferred operand is
/// read as its terms; otherwise every operand is read as canonical limbs.
pub(super) struct FactorReader<'r, 'a, 'e> {
    rewriter: &'r mut Rewriter<'a, 'e>,
    as_combinations: bool,
}

impl<'a, 'e> Rewriter<'a, 'e> {
    /// This rewriter reading operands, as combinations where `combinations`.
    pub(super) fn reads(&mut self, combinations: bool) -> FactorReader<'_, 'a, 'e> {
        FactorReader {
            rewriter: self,
            as_combinations: combinations,
        }
    }
}

impl FactorReader<'_, '_, '_> {
    /// An operand of a product, which is linear by construction.
    fn product_operand(&mut self, value: ValueId) -> Factor {
        self.as_factor(value)
            .unwrap_or_else(|| ice_unreachable!("a product's operands are linear"))
    }
}

impl Reads<Factor> for FactorReader<'_, '_, '_> {
    fn canonical(&mut self, value: ValueId) -> Option<Factor> {
        let info = self.rewriter.deferment_info;
        if self.as_combinations && info.shape(value).is_some() {
            return None;
        }
        let factor = self.rewriter.factor(value);
        if !self.as_combinations {
            return Some(factor);
        }
        let bits = self.rewriter.width_of(value);
        Some(match info.canonical_ranges(value, bits) {
            Some(known) => factor.with_ranges(known),
            None => factor,
        })
    }

    fn deferred_terms(&mut self, value: ValueId) -> Option<Terms<Factor>> {
        if !self.as_combinations {
            return None;
        }
        let shape = self.rewriter.deferment_info.shape(value)?;
        let products = (shape.products.iter())
            .map(|&(sign, lhs, rhs)| (sign, self.product_operand(lhs), self.product_operand(rhs)))
            .collect();
        let linear = (self.rewriter).combination_factor(value, shape.linear_limb_ranges.clone());
        Some(Terms {
            products,
            linear: vec![linear],
        })
    }
}
