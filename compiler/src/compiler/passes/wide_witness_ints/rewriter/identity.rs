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
    type Factors<'a, F: 'a>;

    /// Its terms over `factors`, and the target they are held to.
    fn terms<'a, F: Bounded>(factors: Self::Factors<'a, F>) -> (Vec<Term<'a, F>>, Target);

    /// Its layout at its largest, or [`None`] where the field cannot hold it.
    fn largest_layout(self, bits: usize, limb_bits: usize, injective: usize)
    -> Option<ChainLayout>;

    /// The identity this lays out over `factors`; or [`None`] where the field cannot hold it.
    fn instantiate<'a, F: Bounded>(
        injective: usize,
        factors: Self::Factors<'a, F>,
    ) -> Option<PolynomialIdentity<'a, F>> {
        let (terms, target) = Self::terms(factors);
        let layout = chain_layout(&terms, target, injective)?;
        Some(PolynomialIdentity {
            terms,
            target,
            layout,
        })
    }
}

/// The polynomial representation of a wide integer identity.
/// The equivalent of `F(X)` in [this scheme](https://xn--2-umb.com/26/dependent-r1cs/#integer-embedding)
pub(super) struct PolynomialIdentity<'a, F = Factor> {
    /// The terms the identity sums, each of the form `±A(X)·B(X)` or `A(X)` of polynomial factors.
    /// Each of these factors represents one wide integer.
    pub(super) terms: Vec<Term<'a, F>>,

    /// What a polynomial identity solves for: e.g C(x) when the identity of the `A(x)B(x) - C(x) = 0`;
    /// or [`Target::Integers`] where every term of the polynomial is given, and the identity can be
    /// of any shape.
    pub(super) target: Target,

    /// How the carry chain is represented in R1CS.
    layout: ChainLayout,
}

impl<F> PolynomialIdentity<'_, F> {
    /// The columns the carry chain writes a witness from: a carry out of each committed one, and
    /// a target limb from each of a witnessed target's.
    pub(super) fn carry_chain_len(&self) -> usize {
        let target_limbs = match self.target {
            Target::Witnessed(answer) => answer.num_limbs(),
            Target::Zero(_) | Target::Integers => 0,
        };
        self.num_committed_carries().max(target_limbs)
    }

    /// The degree of the checked polynomial `F − (β − X)·H`, which is evaluated at `degree + 1`
    /// points.
    pub(super) fn degree(&self) -> usize {
        self.layout.degree
    }

    /// The blocks `0..t` in order.
    pub(super) fn blocks(&self) -> &[Block] {
        &self.layout.blocks
    }

    /// The number of carries that are actually witnessed: `k - 1` for a checked identity, or the
    /// degree of `F` otherwise, with its factors' known-zero limbs left out.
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

/// One term of an identity, over operands of any [`Bounded`] `F`.
pub(super) struct Term<'a, F = Factor> {
    /// The sign of the term in the identity: positive or negative
    pub(super) polarity: Polarity,
    /// Compulsory polynomial factor in the term.
    pub(super) lhs: &'a F,
    /// The second factor of a quadratic term: `B(X)` in `A(X)·B(X)`; or [`None`] for a linear term.
    pub(super) rhs: Option<&'a F>,
    /// The term should be zeroed out when the [`PolynomialIdentity`] it belongs to is run under a guard
    /// and the guard is false.
    ///
    /// Some terms may be supplied as zero by design when the guard is false,
    /// so no need to add extra operations to zero them out.
    pub(super) gated: bool,
}

impl<F> Clone for Term<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for Term<'_, F> {}

impl<F> Term<'_, F> {
    /// Its factors: `A`, and `B` where it is a product.
    fn factors(&self) -> impl Iterator<Item = &F> {
        once(self.lhs).chain(self.rhs)
    }
}

impl Term<'_, Factor> {
    /// Whether the term is a product of two witnessed factors.
    pub(super) fn is_witness_product(&self) -> bool {
        self.lhs.is_witnessed && self.rhs.is_some_and(|rhs| rhs.is_witnessed)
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

/// What a polynomial identity is held to.
#[derive(Clone, Copy)]
pub(super) enum Target {
    /// The low limbs of the terms' sum, which the carry chain witnesses.
    Witnessed(LimbLayout),

    /// The terms sum to zero within the layout.
    Zero(LimbLayout),

    /// The terms sum to zero over the integers.
    Integers,
}

impl Target {
    /// How the value the identity is held to is cut into limbs; [`None`] for
    /// [`Target::Integers`].
    fn layout(&self) -> Option<LimbLayout> {
        match *self {
            Target::Witnessed(layout) | Target::Zero(layout) => Some(layout),
            Target::Integers => None,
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

/// One operand of an identity as its layout judges it: how it is cut, and what each limb can
/// hold. The ranges of the coefficients of its polynomial.
pub(super) struct Bounds {
    /// How the operand is cut into limbs.
    pub(super) layout: LimbLayout,

    /// The values each limb can take: what its width holds, or a constant limb's value.
    pub(super) ranges: Vec<IntegerRange>,

    /// `L = 2^(w−1)` for a signed factor where `w` is the top limb width.
    pub(super) signed_offset: Option<BigUint>,
}

/// What an identity's layout reads of an operand.
pub(super) trait Bounded {
    fn bounds(&self) -> &Bounds;
}

impl Bounded for Bounds {
    fn bounds(&self) -> &Bounds {
        self
    }
}

impl Bounded for Factor {
    fn bounds(&self) -> &Bounds {
        &self.bounds
    }
}

impl Bounds {
    /// Limbs cut as `layout`, each within its range.
    pub(super) fn new(layout: LimbLayout, ranges: Vec<IntegerRange>) -> Self {
        if ranges.len() != layout.num_limbs() {
            ice_unreachable!(
                "an operand of {} limbs cut as {layout:?}, which has {}",
                ranges.len(),
                layout.num_limbs()
            );
        }
        Bounds {
            layout,
            ranges,
            signed_offset: None,
        }
    }

    /// Every limb holding all of its width.
    pub(super) fn full(layout: LimbLayout) -> Self {
        let ranges = (0..layout.num_limbs())
            .map(|index| IntegerRange::full(layout.width(index)))
            .collect();
        Bounds::new(layout, ranges)
    }

    /// A constant `pattern` cut as `layout`.
    pub(super) fn constant(layout: LimbLayout, pattern: &IntBits) -> Self {
        let ranges = (0..layout.num_limbs())
            .map(|index| {
                let limb = pattern.bit_range(layout.place(index), layout.width(index));
                IntegerRange::point(BigInt::from(BigUint::from(&limb)))
            })
            .collect();
        Bounds::new(layout, ranges)
    }

    /// Set each limb in `ranges`.
    pub(super) fn with_ranges(self, ranges: Vec<IntegerRange>) -> Self {
        Bounds { ranges, ..self }
    }

    /// `L` where `limb` is the top limb and the factor is signed.
    pub(super) fn top_offset(&self, limb: usize) -> Option<&BigUint> {
        self.signed_offset
            .as_ref()
            .filter(|_| limb + 1 == self.ranges.len())
    }

    /// Whether coefficient `limb` is zero by construction: its limb's range is zero and is not
    /// offset.
    pub(super) fn vanishes(&self, limb: usize) -> bool {
        self.ranges[limb].is_zero() && self.top_offset(limb).is_none()
    }

    /// The degree of the operand's polynomial
    pub(super) fn degree(&self) -> Option<usize> {
        (0..self.ranges.len())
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
    fn coefficient_ranges(&self) -> Vec<IntegerRange> {
        self.ranges
            .iter()
            .enumerate()
            .map(|(limb, range)| match self.top_offset(limb) {
                Some(offset) => range.plus(&IntegerRange::point(-BigInt::from(offset.clone()))),
                None => range.clone(),
            })
            .collect()
    }
}

/// One operand of an identity, limb by limb.
pub(super) struct Factor {
    /// How the operand is cut, and what each limb can hold.
    pub(super) bounds: Bounds,

    /// Each limb, at its place in the layout.
    pub(super) limbs: Vec<Limb>,

    /// Whether the operand is witnessed.
    pub(super) is_witnessed: bool,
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
                Limb::Constant(pattern) => {
                    IntegerRange::point(BigInt::from(BigUint::from(pattern)))
                }
                Limb::Value(_) | Limb::Combination(..) => IntegerRange::full(layout.width(index)),
            })
            .collect();
        Factor {
            bounds: Bounds {
                layout,
                ranges,
                signed_offset,
            },
            limbs,
            is_witnessed,
        }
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
    pub(super) fn with_ranges(self, ranges: Vec<IntegerRange>) -> Self {
        Factor {
            bounds: self.bounds.with_ranges(ranges),
            ..self
        }
    }
}

/// The shape of answer provided as an hint. It's limb layout and maximum possible value.
pub(super) struct AnswerShape {
    pub(super) layout: LimbLayout,
    pub(super) max: BigUint,
}

impl AnswerShape {
    /// The range each limb is checked to.
    pub(super) fn ranges(&self) -> Vec<IntegerRange> {
        IntegerRange::below(&self.max, self.layout)
    }

    /// The answer's bounds.
    pub(super) fn bounds(&self) -> Bounds {
        Bounds::new(self.layout, self.ranges())
    }
}

/// A range of integers, `min..=max`: the values a limb, a column, a carry or a whole integer
/// can take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct IntegerRange {
    pub(super) min: BigInt,
    pub(super) max: BigInt,
}

impl IntegerRange {
    /// What a limb range-checked to `width` holds.
    pub(super) fn full(width: usize) -> Self {
        IntegerRange {
            min: BigInt::zero(),
            max: (BigInt::one() << width) - 1,
        }
    }

    /// The range of each limb of a value cut as `layout` that is at most `max`.
    pub(super) fn below(max: &BigUint, layout: LimbLayout) -> Vec<Self> {
        (0..layout.num_limbs())
            .map(|limb| {
                let reached = (max >> layout.place(limb)).bits() as usize;
                IntegerRange::full(reached.min(layout.width(limb)))
            })
            .collect()
    }

    /// The range of each limb of a value cut as `layout` whose whole, which is not negative, lies
    /// in `whole`: its limbs where `whole` is one value, and [`Self::below`] its largest otherwise.
    pub(super) fn within(whole: &Self, layout: LimbLayout) -> Vec<Self> {
        let max = whole.max.magnitude();
        if whole.min != whole.max {
            return Self::below(max, layout);
        }
        (0..layout.num_limbs())
            .map(|limb| {
                let mask = (BigUint::one() << layout.width(limb)) - 1u8;
                IntegerRange::point(BigInt::from((max >> layout.place(limb)) & mask))
            })
            .collect()
    }

    /// The range of each limb of the product of polynomials whose coefficients lie in `lhs`
    /// and `rhs`.
    /// Returns [`None`] where the product cannot be verified to be represented in `num_product_limbs` limbs.
    pub(super) fn product(
        lhs_ranges: &[Self],
        rhs_ranges: &[Self],
        num_product_limbs: usize,
    ) -> Option<Vec<Self>> {
        let mut columns = vec![IntegerRange::point(BigInt::zero()); num_product_limbs];
        for (i, a) in lhs_ranges.iter().enumerate().filter(|(_, a)| !a.is_zero()) {
            for (j, b) in rhs_ranges.iter().enumerate().filter(|(_, b)| !b.is_zero()) {
                let column = columns.get_mut(i + j)?;
                *column = column.plus(&a.times(b));
            }
        }
        Some(columns)
    }

    /// A range containing a single `value`.
    pub(super) fn point(value: BigInt) -> Self {
        IntegerRange {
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
        IntegerRange {
            min: &self.min + &other.min,
            max: &self.max + &other.max,
        }
    }

    /// The range of a product of two limb ranges.
    pub(super) fn times(&self, other: &Self) -> Self {
        let corners = [
            &self.min * &other.min,
            &self.min * &other.max,
            &self.max * &other.min,
            &self.max * &other.max,
        ];
        IntegerRange {
            min: corners.iter().min().expect("four corners").clone(),
            max: corners.iter().max().expect("four corners").clone(),
        }
    }

    /// The range of its values with a given polarity.
    /// i.e unchanged if positive, negated if negative.
    pub(super) fn with_polarity(&self, polarity: Polarity) -> Self {
        match polarity {
            Polarity::Positive => self.clone(),
            Polarity::Negative => IntegerRange {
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

/// The range of each column of `F = Σ ±terms − C`, where `C` is `target`, up to its highest that
/// can be nonzero. Every count an identity is laid out with is read from these ranges.
fn column_ranges<F: Bounded>(terms: &[Term<'_, F>], target: Target) -> Vec<IntegerRange> {
    let mut columns: Vec<IntegerRange> = Vec::new();
    let mut add = |column: usize, range: IntegerRange| {
        if columns.len() <= column {
            columns.resize(column + 1, IntegerRange::point(BigInt::zero()));
        }
        columns[column] = columns[column].plus(&range);
    };

    let one = vec![IntegerRange::point(BigInt::one())];
    for term in terms {
        let rhs = (term.rhs).map_or(one.clone(), |rhs| rhs.bounds().coefficient_ranges());
        for (i, a) in term.lhs.bounds().coefficient_ranges().iter().enumerate() {
            for (j, b) in rhs.iter().enumerate() {
                add(i + j, a.times(b).with_polarity(term.polarity));
            }
        }
    }
    let answer = match target {
        Target::Witnessed(layout) => (0..layout.num_limbs())
            .map(|limb| IntegerRange::full(layout.width(limb)))
            .collect(),
        Target::Zero(_) | Target::Integers => Vec::new(),
    };
    for (column, limb) in answer.into_iter().enumerate() {
        add(column, limb.with_polarity(Polarity::Negative));
    }
    while columns.last().is_some_and(IntegerRange::is_zero) {
        columns.pop();
    }
    columns
}

/// The range of the carry out of each of `columns`, `h_c = (v_c + h_{c−1}) / 2^limb_bits`.
fn carry_ranges(columns: &[IntegerRange], limb_bits: usize) -> Vec<IntegerRange> {
    let mut carry = IntegerRange::point(BigInt::zero());
    columns
        .iter()
        .map(|column| {
            let running = column.plus(&carry);
            carry = IntegerRange {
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
    /// The degree of `F − (β − X)·H`.
    degree: usize,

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
fn chain_layout<F: Bounded>(
    terms: &[Term<'_, F>],
    target: Target,
    injective: usize,
) -> Option<ChainLayout> {
    let column_ranges = column_ranges(terms, target);
    let params = check_params(terms, target, &column_ranges, injective)?;
    let identity_degree = column_ranges.len().saturating_sub(1);
    let num_committed_carries = match target.layout() {
        Some(layout) => layout.num_limbs() - 1,
        None => identity_degree,
    };
    let degree = identity_degree.max(num_committed_carries);
    let certified = params.t.min(degree + 1);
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
        degree,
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
fn check_params<F: Bounded>(
    terms: &[Term<'_, F>],
    target: Target,
    columns: &[IntegerRange],
    injective_integer_width: usize,
) -> Option<CheckParams> {
    let limb_bits = terms
        .first()
        .expect("an identity has a term")
        .lhs
        .bounds()
        .layout
        .low_limb_bits;
    let mut layouts = terms
        .iter()
        .flat_map(Term::factors)
        .map(|factor| factor.bounds().layout)
        .chain(target.layout());
    if !layouts.all(|layout| layout.low_limb_bits == limb_bits && layout.num_limbs() >= 2) {
        ice_unreachable!(
            "polynomial evaluation expects every factor in multiple limbs at one limb width"
        );
    }

    let max_polynomial_value: BigUint = columns
        .iter()
        .enumerate()
        .map(|(column, range)| range.magnitude() << (column * limb_bits))
        .sum();

    let t = (max_polynomial_value.bits() as usize)
        .saturating_sub(injective_integer_width)
        .div_ceil(limb_bits);

    let carries = carry_ranges(columns, limb_bits);
    let max_carry = carries
        .iter()
        .map(IntegerRange::magnitude)
        .max()
        .unwrap_or_default();
    // Every carry is checked at one bit at least.
    let carry_bits = (max_carry.bits() as usize).max(1);
    let has_negative_carries = carries.iter().any(|carry| carry.min.is_negative());
    // The pure side reads each coefficient as a two's complement integer of `hint_bits`.
    let coefficient_bits = terms
        .iter()
        .flat_map(Term::factors)
        .flat_map(|factor| factor.bounds().coefficient_ranges())
        .map(|range| range.magnitude().bits() as usize + 1)
        .max()
        .unwrap_or(0);
    let (carry_check_bits, carry_offset_bits, sign_bits) = if has_negative_carries {
        (carry_bits + 1, Some(carry_bits), 1)
    } else {
        (carry_bits, None, 0)
    };

    if let Some(layout) = target.layout() {
        let group_size = injective_integer_width.checked_sub(carry_check_bits)? / limb_bits;
        (group_size > 0).then_some(CheckParams {
            carry_check_bits,
            carry_offset_bits,
            group_size,
            t: layout.num_limbs(),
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

#[cfg(test)]
mod tests {
    use super::{
        Bounds, IdentityTemplate, IntegerRange, LimbLayout, Polarity, PolynomialIdentity, Target,
    };
    use crate::compiler::passes::{
        shared::limbs::{widest_injective_int_bits, witness_limb_bits},
        wide_witness_ints::{
            rewriter::{
                combination::Combination, modular_expression::ModularExpression,
                sign::SignedProduct,
            },
            test_utils::FIELDS,
        },
    };
    use num_bigint::BigInt;
    use num_traits::Zero;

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
                let full = Bounds::full(limbs);
                let quotient = Bounds::full(LimbLayout::new(2 * bits, h));
                let one_limb = one_limb(limbs);
                for (first, factors) in [(&full, "full"), (&one_limb, "one-limb")] {
                    let product = [(Polarity::Positive, first, &full)];
                    let linear = [&full];
                    let no_linear: [&Bounds; 0] = [];
                    let identities = [
                        (
                            Combination::instantiate(
                                injective,
                                (&product, &no_linear, Target::Witnessed(limbs)),
                            ),
                            "Product",
                        ),
                        (
                            SignedProduct::instantiate(injective, (first, &full, &full)),
                            "SignedProduct",
                        ),
                        (
                            ModularExpression::instantiate(
                                injective,
                                (&[], &linear, first, &full, &full),
                            ),
                            "EuclideanDivision",
                        ),
                        (
                            ModularExpression::instantiate(
                                injective,
                                (&product, &[], &quotient, &full, &full),
                            ),
                            "ModularExpression",
                        ),
                        (
                            Combination::instantiate(
                                injective,
                                (&product, &linear, Target::Witnessed(limbs)),
                            ),
                            "Combination",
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

    /// An operand cut as `layout` whose limbs above the lowest are known zeros.
    fn one_limb(layout: LimbLayout) -> Bounds {
        let ranges = std::iter::once(IntegerRange::full(layout.width(0)))
            .chain((1..layout.num_limbs()).map(|_| IntegerRange::point(BigInt::zero())))
            .collect();
        Bounds::new(layout, ranges)
    }

    /// Check the block invariants.
    fn check_blocks(
        identity: Option<PolynomialIdentity<'_, Bounds>>,
        injective: usize,
        limbs: LimbLayout,
        what: &str,
    ) {
        let identity = identity.unwrap_or_else(|| panic!("{what}: the field holds the identity"));
        let is_checked = !matches!(identity.target, Target::Integers);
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
