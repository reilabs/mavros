use std::{fmt::Debug, iter::once};

use crate::compiler::ssa::ValueId;
use num_traits::{One, Signed, Zero};

use mavros_int_semantics::IntBits;
use num_bigint::{BigInt, BigUint};

mod lower;

/// An identity as the limb config judges it.
pub(in super::super) trait IdentityShape: Debug + Sync {
    /// Whether the identity holds over operands of `bits`, cut into limbs of `limb_bits`.
    fn does_identity_hold(&self, bits: usize, limb_bits: usize, injective: usize) -> bool;
}

/// Every identity is judged by laying out its own terms, over full-range factors.
impl<T: IdentityTemplate> IdentityShape for T {
    fn does_identity_hold(&self, bits: usize, limb_bits: usize, injective: usize) -> bool {
        self.largest_layout(bits, limb_bits, injective).is_some()
    }
}

/// An identity the lowering builds.
pub(super) trait IdentityTemplate: Copy + Debug + Sync {
    /// What it is built from: the factors known before it is lowered, and the [`Target`] it is
    /// held to.
    type Factors<'a>;

    /// Its terms over `factors`, and the target they are held to.
    fn terms<'a>(factors: Self::Factors<'a>) -> (Vec<Term<'a>>, Option<Target<'a>>);

    /// Its layout at its largest, or [`None`] where the field cannot hold it.
    fn largest_layout(self, bits: usize, limb_bits: usize, injective: usize)
    -> Option<ChainLayout>;

    /// The identity this lays out over `factors`; or [`None`] where the field cannot hold it.
    fn instantiate<'a>(
        injective: usize,
        factors: Self::Factors<'a>,
    ) -> Option<PolynomialIdentity<'a>> {
        let (terms, target) = Self::terms(factors);
        let layout = chain_layout(&terms, target, injective)?;
        let degree = degree_of(&terms, target, layout.num_committed_carries);
        Some(PolynomialIdentity {
            terms,
            target,
            layout,
            degree,
        })
    }
}

/// The degree of the identity polynomial: the largest of its summands.
///
/// A factor's known-zero limbs are zero coefficients, so they lower its degree, and with it the
/// number of points `F` is evaluated at.
fn degree_of(
    terms: &[Term<'_>],
    target: Option<Target<'_>>,
    num_committed_carries: usize,
) -> usize {
    let target = match target {
        Some(Target::Witnessed(layout)) => layout.num_limbs().checked_sub(1),
        Some(Target::Given(given)) => given.degree(),
        None => None,
    };
    let carries = (num_committed_carries > 0).then_some(num_committed_carries);
    terms
        .iter()
        .filter_map(Term::degree)
        .chain(target)
        .chain(carries)
        .max()
        .unwrap_or(0)
}

#[derive(Clone)]
/// The polynomial representation of a wide integer identity.
/// The equivalent of `F(X)` in [this scheme](https://xn--2-umb.com/26/dependent-r1cs/#integer-embedding)
pub(super) struct PolynomialIdentity<'a> {
    /// The terms the identity sums, each of the form `±A(X)·B(X)` or `A(X)` of polynomial factors.
    /// Each of these factors represents one wide integer.
    pub(super) terms: Vec<Term<'a>>,

    /// What a polynomial identity solves for: e.g C(x) when the identity of the `A(x)B(x) - C(x) = 0`;
    /// or [`None`] where every term of the polynomial is given, and the identity can be of any shape.
    pub(super) target: Option<Target<'a>>,

    /// How the carry chain is represented in R1CS.
    layout: ChainLayout,

    /// The degree of `F` over these terms, at most the layout's.
    degree: usize,
}

impl PolynomialIdentity<'_> {
    /// The columns the carry chain writes a witness from: a carry out of each committed one, and
    /// a target limb from each of a witnessed target's.
    pub(super) fn carry_chain_len(&self) -> usize {
        let target_limbs = match self.target {
            Some(Target::Witnessed(answer)) => answer.num_limbs(),
            Some(Target::Given(_)) | None => 0,
        };
        self.num_committed_carries().max(target_limbs)
    }

    /// The degree of the `F` polynomial.
    pub(super) fn degree(&self) -> usize {
        self.degree
    }

    /// The blocks `0..t` in order.
    pub(super) fn blocks(&self) -> &[Block] {
        &self.layout.blocks
    }

    /// The number of carries that are actually witnessed. `k - 1` for a checked identity, or the
    /// degree its shape is laid out for otherwise. That is the full width's, as the blocks are
    /// planned from the shape alone, so [`PolynomialIdentity::degree`] lowers only a checked one.
    pub(super) fn num_committed_carries(&self) -> usize {
        self.layout.num_committed_carries
    }

    pub(super) fn carry_offset_bits(&self) -> Option<usize> {
        self.layout.carry_offset_bits
    }

    pub(super) fn hint_bits(&self) -> usize {
        self.layout.hint_bits
    }

    /// How its carry chain is laid out, outliving the factors it was built over.
    pub(super) fn into_layout(self) -> ChainLayout {
        self.layout
    }
}

/// One term of an identity.
#[derive(Clone, Copy)]
pub(super) struct Term<'a> {
    /// The sign of the term in the identity: positive or negative
    pub(super) polarity: Polarity,
    /// Compulsory polynomial factor in the term.
    pub(super) lhs: &'a Factor,
    /// The second factor of a quadratic term: `B(X)` in `A(X)·B(X)`; or [`None`] for a linear term.
    pub(super) rhs: Option<&'a Factor>,
    /// The term should be zeroed out when the [`PolynomialIdentity`] it belongs to is run under a guard
    /// and the guard is false.
    ///
    /// Some terms may be supplied as zero by design when the guard is false,
    /// so no need to add extra operations to zero them out.
    pub(super) gated: bool,
}

impl Term<'_> {
    /// Whether the term is a product of two witnessed factors.
    pub(super) fn is_witness_product(&self) -> bool {
        self.lhs.is_witnessed && self.rhs.is_some_and(|rhs| rhs.is_witnessed)
    }

    /// The degree of the term's polynomial, the sum of its factors' degrees; or [`None`] where a
    /// factor is zero, and so is the term.
    fn degree(&self) -> Option<usize> {
        let lhs = self.lhs.degree()?;
        match self.rhs {
            Some(rhs) => Some(lhs + rhs.degree()?),
            None => Some(lhs),
        }
    }
    /// Its factors: `A`, and `B` where it is a product.
    fn factors(&self) -> impl Iterator<Item = &Factor> {
        once(self.lhs).chain(self.rhs)
    }

    /// The degree of its polynomial at full range, every limb counted.
    fn full_degree(&self) -> usize {
        self.factors()
            .map(|factor| factor.layout.num_limbs() - 1)
            .sum()
    }
}

/// Whether a term of an identity is added or subtracted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Polarity {
    Positive,
    Negative,
}

impl Polarity {
    pub(super) fn flipped(self) -> Self {
        match self {
            Polarity::Positive => Polarity::Negative,
            Polarity::Negative => Polarity::Positive,
        }
    }
}

/// What a checked polynomial is held to: a value it witnesses, or a given factor.
#[derive(Clone, Copy)]
pub(super) enum Target<'a> {
    /// A value the carry chain witnesses.
    Witnessed(LimbLayout),

    /// A given factor, held to the columns by the polynomial.
    Given(&'a Factor),
}

impl Target<'_> {
    /// How the value the identity is held to is cut into limbs.
    fn layout(&self) -> LimbLayout {
        match *self {
            Target::Witnessed(layout) => layout,
            Target::Given(factor) => factor.layout,
        }
    }
}

/// How an integer of `bits` is cut into limbs of `limb_bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct LimbLayout {
    /// The width of the whole integer.
    pub(super) bits: usize,

    /// The width of every limb but the top one.
    pub(super) low_limb_bits: usize,
}

impl LimbLayout {
    pub(in super::super) fn new(bits: usize, low_limb_bits: usize) -> Self {
        LimbLayout {
            bits,
            low_limb_bits,
        }
    }

    /// The number of limbs.
    pub(super) fn num_limbs(self) -> usize {
        self.bits.div_ceil(self.low_limb_bits)
    }

    /// The place of `limb`: the power of two it is scaled by.
    fn place(self, limb: usize) -> usize {
        limb * self.low_limb_bits
    }

    /// The width of `limb`: `limb_bits`, or what is left of `bits` for the top one.
    fn width(self, limb: usize) -> usize {
        (self.bits - self.place(limb)).min(self.low_limb_bits)
    }
}

/// One operand of an identity, limb by limb: the coefficients of its polynomial.
pub(super) struct Factor {
    /// How the operand is cut into limbs.
    pub(super) layout: LimbLayout,

    /// Each limb, at its place in `layout`.
    pub(super) limbs: Vec<Limb>,

    /// Whether the operand is witnessed, which decides how the hints of its [`Limb::Value`]s are
    /// read. A witnessed operand can still have known limbs, which are [`Limb::Constant`]s.
    pub(super) is_witnessed: bool,

    /// The values each limb can take: what its width holds, or a constant limb's value.
    pub(super) ranges: Vec<LimbRange>,

    /// `L = 2^(w−1)` for a signed factor where `w` is the top limb width.
    pub(super) signed_offset: Option<BigUint>,
}

impl Factor {
    /// `limbs`, cut as `layout`, as a factor.
    pub(super) fn new(
        layout: LimbLayout,
        limbs: Vec<Limb>,
        is_witnessed: bool,
        signed_offset: Option<BigUint>,
    ) -> Self {
        if limbs.len() != layout.num_limbs() {
            ice_unreachable!(
                "a factor of {} limbs cut as {layout:?}, which has {}",
                limbs.len(),
                layout.num_limbs()
            );
        }
        let ranges = limbs
            .iter()
            .enumerate()
            .map(|(index, limb)| match limb {
                Limb::Constant(pattern) => LimbRange::point(BigInt::from(BigUint::from(pattern))),
                Limb::Value(_) | Limb::Combination(..) => LimbRange::full(layout.width(index)),
            })
            .collect();
        Factor {
            layout,
            limbs,
            is_witnessed,
            ranges,
            signed_offset,
        }
    }

    /// A full-range witnessed factor cut as `layout`.
    pub(super) fn full(layout: LimbLayout) -> Self {
        let limbs = (0..layout.num_limbs())
            .map(|_| Limb::Value(ValueId(0)))
            .collect();
        Factor::new(layout, limbs, true, None)
    }

    /// A constant `pattern` cut as `layout`.
    pub(super) fn constant(layout: LimbLayout, pattern: &IntBits) -> Self {
        let limbs = (0..layout.num_limbs())
            .map(|index| {
                Limb::Constant(pattern.bit_range(layout.place(index), layout.width(index)))
            })
            .collect();
        Factor::new(layout, limbs, false, None)
    }

    /// Set each limb in `ranges`.
    pub(super) fn with_ranges(self, ranges: Vec<LimbRange>) -> Self {
        Factor { ranges, ..self }
    }

    /// `L` where `limb` is the top limb and the factor is signed.
    pub(super) fn top_offset(&self, limb: usize) -> Option<&BigUint> {
        self.signed_offset
            .as_ref()
            .filter(|_| limb + 1 == self.limbs.len())
    }

    /// Whether coefficient `limb` is zero by construction: its limb's range is zero and is not
    /// offset.
    pub(super) fn vanishes(&self, limb: usize) -> bool {
        self.ranges[limb].is_zero() && self.top_offset(limb).is_none()
    }

    /// The degree of the factor's polynomial
    pub(super) fn degree(&self) -> Option<usize> {
        (0..self.limbs.len())
            .rev()
            .find(|limb| !self.vanishes(*limb))
    }

    /// The largest value the whole operand can take, from its limbs' ranges at their places.
    pub(super) fn largest(&self) -> BigInt {
        self.ranges
            .iter()
            .enumerate()
            .map(|(index, range)| &range.max << self.layout.place(index))
            .sum()
    }

    /// The smallest value the whole operand can take, from its limbs' ranges at their places.
    pub(super) fn smallest(&self) -> BigInt {
        self.ranges
            .iter()
            .enumerate()
            .map(|(index, range)| &range.min << self.layout.place(index))
            .sum()
    }

    /// The range of each coefficient of its polynomial
    fn coefficient_ranges(&self) -> Vec<LimbRange> {
        self.ranges
            .iter()
            .enumerate()
            .map(|(limb, range)| match self.top_offset(limb) {
                Some(offset) => range.plus(&LimbRange::point(-BigInt::from(offset.clone()))),
                None => range.clone(),
            })
            .collect()
    }
}

/// The values one limb of a [`Factor`] can take, `min..=max`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LimbRange {
    pub(super) min: BigInt,
    pub(super) max: BigInt,
}

impl LimbRange {
    /// What a limb range-checked to `width` holds.
    pub(super) fn full(width: usize) -> Self {
        LimbRange {
            min: BigInt::zero(),
            max: (BigInt::one() << width) - 1,
        }
    }

    // Given to `max` value of the whole integer its `layout`, get the range for each limb.
    pub(super) fn below(max: &BigUint, layout: LimbLayout) -> Vec<Self> {
        (0..layout.num_limbs())
            .map(|limb| {
                let reached = (max >> layout.place(limb)).bits() as usize;
                LimbRange::full(reached.min(layout.width(limb)))
            })
            .collect()
    }

    /// A range containing a single `value`.
    pub(super) fn point(value: BigInt) -> Self {
        LimbRange {
            min: value.clone(),
            max: value,
        }
    }

    /// Whether the limb is zero.
    pub(super) fn is_zero(&self) -> bool {
        self.min.is_zero() && self.max.is_zero()
    }

    /// The range of a sum of two limb ranges.
    pub(super) fn plus(&self, other: &Self) -> Self {
        LimbRange {
            min: &self.min + &other.min,
            max: &self.max + &other.max,
        }
    }

    /// The range of a product of two limb ranges.
    fn times(&self, other: &Self) -> Self {
        let corners = [
            &self.min * &other.min,
            &self.min * &other.max,
            &self.max * &other.min,
            &self.max * &other.max,
        ];
        LimbRange {
            min: corners.iter().min().expect("four corners").clone(),
            max: corners.iter().max().expect("four corners").clone(),
        }
    }

    /// The range of its values with a given polarity.
    /// i.e unchanged if positive, negated if negative.
    pub(super) fn with_polarity(&self, polarity: Polarity) -> Self {
        match polarity {
            Polarity::Positive => self.clone(),
            Polarity::Negative => LimbRange {
                min: -&self.max,
                max: -&self.min,
            },
        }
    }

    /// The largest magnitude a value in it has.
    fn magnitude(&self) -> BigUint {
        self.min.magnitude().max(self.max.magnitude()).clone()
    }
}

/// The range of each column of `Σ ±terms − C`, where `C` is `target`.
fn column_ranges(terms: &[Term<'_>], target: Option<Target<'_>>) -> Vec<LimbRange> {
    let mut columns: Vec<LimbRange> = Vec::new();
    let mut add = |column: usize, range: LimbRange| {
        if columns.len() <= column {
            columns.resize(column + 1, LimbRange::point(BigInt::zero()));
        }
        columns[column] = columns[column].plus(&range);
    };

    let one = vec![LimbRange::point(BigInt::one())];
    for term in terms {
        let rhs = term.rhs.map_or(one.clone(), Factor::coefficient_ranges);
        for (i, a) in term.lhs.coefficient_ranges().iter().enumerate() {
            for (j, b) in rhs.iter().enumerate() {
                add(i + j, a.times(b).with_polarity(term.polarity));
            }
        }
    }
    let answer = match target {
        Some(Target::Witnessed(layout)) => (0..layout.num_limbs())
            .map(|limb| LimbRange::full(layout.width(limb)))
            .collect(),
        Some(Target::Given(given)) => given.coefficient_ranges(),
        None => Vec::new(),
    };
    for (column, limb) in answer.into_iter().enumerate() {
        add(column, limb.with_polarity(Polarity::Negative));
    }
    columns
}

/// The range of the carry out of each of `columns`, `h_c = (v_c + h_{c−1}) / 2^limb_bits`.
fn carry_ranges(columns: &[LimbRange], limb_bits: usize) -> Vec<LimbRange> {
    let mut carry = LimbRange::point(BigInt::zero());
    columns
        .iter()
        .map(|column| {
            let running = column.plus(&carry);
            carry = LimbRange {
                min: -(-running.min >> limb_bits),
                max: running.max >> limb_bits,
            };
            carry.clone()
        })
        .collect()
}

/// One limb of a [`Factor`].
pub(super) enum Limb {
    /// A value, witnessed or pure as the operand is.
    Value(ValueId),

    /// A limb of a constant operand, interned only where the lowering reads it.
    Constant(IntBits),

    /// A field combination of other limbs, and whether it is witnessed.
    Combination(ValueId, bool),
}

/// How an identity is cut into blocks.
#[derive(Clone)]
pub(super) struct ChainLayout {
    /// The carries the chain commits.
    num_committed_carries: usize,

    /// The blocks `0..t`.
    blocks: Vec<Block>,

    /// `Some(c)` when a carry can be negative; carries are then witnessed raised by `2^c`.
    carry_offset_bits: Option<usize>,

    /// The integer width the pure side computes at.
    hint_bits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// One block of columns
/// Carries between columns in the block cancel; they are witnessed but not range-checked.
pub(super) struct Block {
    /// Index of first column in the block.
    /// `a` in the notation of [this scheme](https://xn--2-umb.com/26/dependent-r1cs/#integer-embedding)
    pub(super) first: usize,
    /// Index of last column in the block.
    /// `b` in the notation of [this scheme](https://xn--2-umb.com/26/dependent-r1cs/#integer-embedding)
    pub(super) last: usize,
    /// Number of bits allowed to be carried out of the block. [`None`] where the block ends at
    /// the top column, which carries nothing out.
    pub(super) carry_bits: Option<usize>,
}

/// The layout of the identity of `terms` held to `target`; or [`None`] where it is inadmissible.
fn chain_layout(
    terms: &[Term<'_>],
    target: Option<Target<'_>>,
    injective: usize,
) -> Option<ChainLayout> {
    let params = check_params(terms, target, injective)?;
    let degree = degree(terms);
    if params.t > degree + 1 {
        return None;
    }
    let num_committed_carries = match target {
        Some(target) => target.layout().num_limbs() - 1,
        None => degree,
    };
    let certified = params.t;
    let group_size = params.group_size.max(1);
    let blocks = (0..certified)
        .step_by(group_size)
        .map(|first| {
            let last = (first + group_size).min(certified) - 1;
            Block {
                first,
                last,
                carry_bits: (last < num_committed_carries).then_some(params.carry_check_bits),
            }
        })
        .collect();
    Some(ChainLayout {
        num_committed_carries,
        blocks,
        carry_offset_bits: params.carry_offset_bits,
        hint_bits: params.hint_bits,
    })
}

/// What an identity is checked with, from [`check_params`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckParams {
    /// The width each carry at a block boundary is range-checked at.
    carry_check_bits: usize,

    /// `Some(c)` when a carry can be negative, which is then witnessed raised by `2^c`.
    carry_offset_bits: Option<usize>,

    /// `g`: the columns per block.
    group_size: usize,

    /// `t`: the number of low columns the identity soundly constrains, `F(β) ≡ 0 (mod β^t)`.
    /// For a checked identity `t` = `k`.
    t: usize,

    /// The integer width the pure side computes at.
    hint_bits: usize,
}

/// What the identity of `terms` held to `target` is checked with.
fn check_params(
    terms: &[Term<'_>],
    target: Option<Target<'_>>,
    injective_integer_width: usize,
) -> Option<CheckParams> {
    let limb_bits = terms
        .first()
        .expect("an identity has a term")
        .lhs
        .layout
        .low_limb_bits;
    let mut layouts = terms
        .iter()
        .flat_map(Term::factors)
        .map(|factor| factor.layout)
        .chain(target.map(|target| target.layout()));
    if !layouts.all(|layout| layout.low_limb_bits == limb_bits && layout.num_limbs() >= 2) {
        ice_unreachable!(
            "polynomial evaluation expects every factor in multiple limbs at one limb width"
        );
    }

    let columns = column_ranges(terms, target);
    let max_polynomial_value: BigUint = columns
        .iter()
        .enumerate()
        .map(|(column, range)| range.magnitude() << (column * limb_bits))
        .sum();

    let t = (max_polynomial_value.bits() as usize)
        .saturating_sub(injective_integer_width)
        .div_ceil(limb_bits);

    let carries = carry_ranges(&columns, limb_bits);
    let max_carry = carries
        .iter()
        .map(LimbRange::magnitude)
        .max()
        .unwrap_or_default();
    // Every carry is checked at one bit at least.
    let carry_bits = (max_carry.bits() as usize).max(1);
    let has_negative_carries = carries.iter().any(|carry| carry.min.is_negative());
    // The pure side reads each coefficient as a two's complement integer of `hint_bits`.
    let coefficient_bits = terms
        .iter()
        .flat_map(Term::factors)
        .flat_map(Factor::coefficient_ranges)
        .map(|range| range.magnitude().bits() as usize + 1)
        .max()
        .unwrap_or(0);
    let (carry_check_bits, carry_offset_bits, sign_bits) = if has_negative_carries {
        (carry_bits + 1, Some(carry_bits), 1)
    } else {
        (carry_bits, None, 0)
    };

    if let Some(target) = target {
        let group_size = injective_integer_width.checked_sub(carry_check_bits)? / limb_bits;
        (group_size > 0).then_some(CheckParams {
            carry_check_bits,
            carry_offset_bits,
            group_size,
            t: target.layout().num_limbs(),
            hint_bits: (limb_bits + carry_bits.max(limb_bits + 1) + sign_bits)
                .max(coefficient_bits),
        })
    } else {
        let group_size = injective_integer_width.saturating_sub(carry_check_bits) / limb_bits;
        (t == 0 || group_size > 0).then_some(CheckParams {
            carry_check_bits,
            carry_offset_bits,
            group_size,
            t,
            hint_bits: (limb_bits + carry_bits.max(limb_bits) + sign_bits).max(coefficient_bits),
        })
    }
}

/// The degree of `F`: that of its highest term.
fn degree(terms: &[Term<'_>]) -> usize {
    terms
        .iter()
        .map(Term::full_degree)
        .max()
        .expect("an identity has a term")
}

#[cfg(test)]
mod tests {
    use super::{Factor, IdentityTemplate, Limb, LimbLayout, PolynomialIdentity, Target};
    use crate::compiler::{
        passes::{
            shared::limbs::{widest_injective_int_bits, witness_limb_bits},
            wide_witness_ints::{
                rewriter::{
                    division::EuclideanDivision, modular_expression::ModularExpression,
                    product::UnsignedProduct, sign::SignedProduct,
                },
                test_utils::FIELDS,
            },
        },
        ssa::ValueId,
    };
    use mavros_int_semantics::IntBits;

    /// Every block of every identity, at every width, groups no more columns
    /// than one element can sum together with the carry, and certifies no more than `F` has,
    /// also where a one-limb factor lowers its degree.
    #[test]
    fn every_block_of_an_identity_fits_an_element_with_its_carry() {
        for field in FIELDS {
            let id = field.id();
            let injective = widest_injective_int_bits(field);
            let h = witness_limb_bits(field);
            for bits in [h + 1, 2 * h, 3 * h - 1, 320, 1000, 16384] {
                let limbs = LimbLayout::new(bits, h);
                let full = Factor::full(limbs);
                let quotient = Factor::full(LimbLayout::new(2 * bits, h));
                let one_limb = one_limb(limbs);
                for (first, factors) in [(&full, "full"), (&one_limb, "one-limb")] {
                    let product = [(first, &full)];
                    let identities = [
                        (
                            UnsignedProduct::instantiate(
                                injective,
                                (first, &full, Target::Witnessed(limbs)),
                            ),
                            "UnsignedProduct",
                        ),
                        (
                            SignedProduct::instantiate(injective, (first, &full, &full)),
                            "SignedProduct",
                        ),
                        (
                            EuclideanDivision::instantiate(injective, (first, &full, &full, &full)),
                            "EuclideanDivision",
                        ),
                        (
                            ModularExpression::instantiate(
                                injective,
                                (&product, &[], &quotient, &full, &full),
                            ),
                            "ModularExpression",
                        ),
                    ];
                    for (identity, shape) in identities {
                        check_blocks(
                            identity,
                            injective,
                            limbs,
                            &format!("{id:?} int{bits} {shape} over a {factors} first factor"),
                        );
                    }
                }
            }
        }
    }

    /// A witnessed factor cut as `layout` whose limbs above the lowest are known zeros.
    fn one_limb(layout: LimbLayout) -> Factor {
        let limbs = std::iter::once(Limb::Value(ValueId(0)))
            .chain(
                (1..layout.num_limbs())
                    .map(|limb| Limb::Constant(IntBits::zero(layout.width(limb)))),
            )
            .collect();
        Factor::new(layout, limbs, true, None)
    }

    /// Check the block invariants.
    fn check_blocks(
        identity: Option<PolynomialIdentity>,
        injective: usize,
        limbs: LimbLayout,
        what: &str,
    ) {
        let identity = identity.unwrap_or_else(|| panic!("{what}: the field holds the identity"));
        let is_checked = identity.target.is_some();
        let limb_bits = limbs.low_limb_bits;
        let mut next = 0;
        for block in identity.blocks() {
            assert_eq!(
                block.first, next,
                "{what}: blocks are contiguous from column 0"
            );
            assert!(block.last >= block.first, "{what}: no block is empty");
            next = block.last + 1;
            assert_eq!(
                block.carry_bits.is_some(),
                block.last < identity.num_committed_carries(),
                "{what}: block {block:?} checks its carry exactly where one is committed"
            );
            if let Some(carry_bits) = block.carry_bits {
                let columns = block.last - block.first + 1;
                assert!(
                    columns * limb_bits + carry_bits <= injective,
                    "{what}: block {block:?} of {columns} columns with a {carry_bits}-bit carry \
                     exceeds the {injective}-bit injective width"
                );
            }
        }
        if is_checked {
            assert_eq!(
                next,
                limbs.num_limbs(),
                "{what}: a checked identity certifies every column"
            );
        }
        assert!(
            next <= identity.degree() + 1,
            "{what}: no more columns certified than F has"
        );
    }
}
