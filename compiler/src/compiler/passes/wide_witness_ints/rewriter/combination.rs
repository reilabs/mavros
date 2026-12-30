//! Sums of products and linear terms constrained to equal claimed sum.
use super::Rewriter;
use super::division::{positive_part, unsigned_bound};
use super::identity::{
    Bounded, Bounds, ChainLayout, Factor, IdentityTemplate, LimbLayout, Polarity,
    PolynomialIdentity, Target, Term,
};
use super::terms::Terms;
use crate::compiler::{passes::wide_witness_ints::types::limb_widths, ssa::ValueId};
use num_bigint::BigUint;

/// `Σ ±aᵢ·bᵢ + Σ cⱼ = t`, solving for `t`, with `products` products and `linear` linear terms.
#[derive(Clone, Copy, Debug)]
pub(super) struct Combination {
    products: usize,
    linear: usize,
}

impl IdentityTemplate for Combination {
    /// `±aᵢ·bᵢ`, `cⱼ`, and `t`.
    type Factors<'a, F: 'a> = (&'a [(Polarity, &'a F, &'a F)], &'a [&'a F], Target);

    fn terms<'a, F: Bounded>(
        (products, linear, t): Self::Factors<'a, F>,
    ) -> (Vec<Term<'a, F>>, Target) {
        let products = products.iter().map(|&(polarity, a, b)| Term {
            polarity,
            lhs: a,
            rhs: Some(b),
            gated: true,
        });
        let linear = linear.iter().map(|&c| Term {
            polarity: Polarity::Positive,
            lhs: c,
            rhs: None,
            gated: true,
        });
        (products.chain(linear).collect(), t)
    }

    fn largest_layout(
        self,
        bits: usize,
        limb_bits: usize,
        injective: usize,
    ) -> Option<ChainLayout> {
        let layout = LimbLayout::new(bits, limb_bits);
        let full = || Bounds::full(layout);
        let terms = Terms {
            products: (0..self.products)
                .map(|_| (Polarity::Positive, full(), full()))
                .collect(),
            linear: (0..self.linear).map(|_| full()).collect(),
        };
        Self::over_ranges(injective, layout, &terms)
    }
}

impl Combination {
    /// `a·b = t`: one product and nothing else.
    pub(super) fn product() -> Self {
        Combination {
            products: 1,
            linear: 0,
        }
    }

    /// The shape of the combination of `terms`.
    fn of<F>(terms: &Terms<F>) -> Self {
        Combination {
            products: terms.products.len(),
            linear: terms.linear.len(),
        }
    }

    /// How `t` is cut, for operands cut as `layout`: what the added terms reach, as a subtracted
    /// one only lowers the sum, at the degree of every term.
    fn answer_layout<F: Bounded>(terms: &Terms<F>, layout: LimbLayout) -> LimbLayout {
        let limb_bits = layout.low_limb_bits;
        let max: BigUint = (terms.products.iter())
            .filter(|(polarity, ..)| *polarity == Polarity::Positive)
            .map(|(_, a, b)| {
                unsigned_bound(a.bounds().largest()) * unsigned_bound(b.bounds().largest())
            })
            .chain((terms.linear.iter()).map(|c| positive_part(c.bounds().largest())))
            .sum();
        let degree = (terms.products.iter())
            .map(|(_, a, b)| {
                (a.bounds().degree().zip(b.bounds().degree())).map_or(0, |(a, b)| a + b)
            })
            .chain((terms.linear.iter()).map(|c| c.bounds().degree().unwrap_or(0)))
            .max()
            .unwrap_or(0);
        let needed = (max.bits() as usize)
            .max(degree * limb_bits + 1)
            .max(limb_bits + 1);
        LimbLayout::new(needed.min(layout.bits), limb_bits)
    }

    /// The layout of the identity over these operands.
    /// Returns [`None`] where the field cannot hold it.
    fn over_ranges(
        injective: usize,
        layout: LimbLayout,
        terms: &Terms<Bounds>,
    ) -> Option<ChainLayout> {
        let answer = Self::answer_layout(terms, layout);
        let (products, linear) = terms.refs();
        Self::instantiate(injective, (&products, &linear, Target::Witnessed(answer)))
            .map(PolynomialIdentity::into_layout)
    }

    /// Whether the field holds the combination of `terms`, with the answer cut as `answer`.
    pub(super) fn admits(answer: LimbLayout, injective: usize, terms: &Terms<Bounds>) -> bool {
        Self::over_ranges(injective, answer, terms).is_some()
    }
}

impl Rewriter<'_, '_> {
    /// `Σ ±aᵢ·bᵢ + Σ cⱼ`, given as witnessed limbs, one per width of `bits`, under `guard`.
    pub(super) fn witnessed_combination(
        &mut self,
        terms: &Terms<Factor>,
        bits: usize,
        guard: Option<ValueId>,
    ) -> Vec<ValueId> {
        let layout = LimbLayout::new(bits, self.limb_bits());
        let answer_layout = Combination::answer_layout(terms, layout);
        let (products, linear) = terms.refs();
        let identity = self.identity(
            Combination::of(terms),
            (&products, &linear, Target::Witnessed(answer_layout)),
        );
        let mut limbs = self.lower_identity(&identity, guard);
        let zero = self.field_const(self.field().zero());
        limbs.resize(limb_widths(bits, self.limb_bits()).len(), zero);
        limbs
    }
}
