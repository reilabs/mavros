use super::{
    Rewriter,
    division::{positive_part, unsigned_bound},
    identity::{
        AnswerShape, Bounded, Bounds, ChainLayout, Factor, IdentityTemplate, LimbLayout, Polarity,
        PolynomialIdentity, Target, Term,
    },
    lower::unguarded,
    shape::Uses,
    terms::{Reads, Terms},
};
use crate::{
    collections::HashSet,
    compiler::{
        analysis::types::FunctionTypeInfo,
        passes::{
            shared::{divmod_guard::nonzero_hint_divisor, limbs::witness_limb_bits},
            wide_witness_ints::types::limb_widths,
        },
        ssa::{
            Instruction, ValueId,
            hlssa::{
                BinaryArithOpKind, CastTarget, CmpKind, Constant, HLSSA, OpCode, builder::HLEmitter,
            },
        },
    },
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// `q·m + r − Σ ±aᵢ·bᵢ − Σ cⱼ = 0`: a sum of signed products and linear terms reduced by a modulus
/// in one identity, with `products` products and `linear` linear terms.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct ModularExpression {
    pub(in super::super) products: usize,
    pub(in super::super) linear: usize,
    pub(in super::super) remainder_is_zero: bool,
}

impl ModularExpression {
    /// `n = q·m + r`
    pub(in super::super) const EUCLIDEAN: Self = ModularExpression {
        products: 0,
        linear: 1,
        remainder_is_zero: false,
    };

    /// The shape of the expression over `terms`.
    pub(super) fn of<F>(terms: &Terms<F>, remainder_is_zero: bool) -> Self {
        ModularExpression {
            products: terms.products.len(),
            linear: terms.linear.len(),
            remainder_is_zero,
        }
    }

    /// The width of `q`.
    pub(super) fn quotient_bits(self, bits: usize) -> usize {
        let max = (BigUint::one() << bits) - 1u8;
        let max_total = &max * &max * self.products + max.clone() * self.linear;
        (max_total.bits() as usize).max(1)
    }
}

impl IdentityTemplate for ModularExpression {
    /// The `±aᵢ·bᵢ`, the `cⱼ`, `q`, `m` and `r`.
    type Factors<'a, F: 'a> = (
        &'a [(Polarity, &'a F, &'a F)],
        &'a [&'a F],
        &'a F,
        &'a F,
        &'a F,
    );

    /// The summands are gated, so they are zero where the guard is off, as `q` and `r` are hinted
    /// to be.
    fn terms<'a, F: Bounded>(
        (products, linear, q, m, r): Self::Factors<'a, F>,
    ) -> (Vec<Term<'a, F>>, Target) {
        let target = match (products, linear) {
            ([], [n]) => Target::Zero(n.bounds().layout),
            _ => Target::Integers,
        };
        let products = products.iter().map(|&(polarity, a, b)| Term {
            polarity: polarity.flipped(),
            lhs: a,
            rhs: Some(b),
            gated: true,
        });
        let linear = linear.iter().map(|&c| Term {
            polarity: Polarity::Negative,
            lhs: c,
            rhs: None,
            gated: true,
        });
        let reduction = [
            Term {
                polarity: Polarity::Positive,
                lhs: q,
                rhs: Some(m),
                gated: false,
            },
            Term {
                polarity: Polarity::Positive,
                lhs: r,
                rhs: None,
                gated: false,
            },
        ];
        (products.chain(linear).chain(reduction).collect(), target)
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
        self.over_ranges(injective, layout, &terms, &full())
    }
}

impl ModularExpression {
    /// The shape of `q`, and `r` when `r` is not zero.
    fn answer_shapes<F: Bounded>(
        self,
        layout: LimbLayout,
        terms: &Terms<F>,
        m: &F,
    ) -> (AnswerShape, Option<AnswerShape>) {
        let (q_max, r_max) = quotient_and_remainder_max(terms, m);
        let q_bits = self.quotient_bits(layout.bits);
        let q_shape = AnswerShape {
            layout: LimbLayout::new(q_bits, layout.low_limb_bits),
            max: q_max,
        };
        let r_shape = (!self.remainder_is_zero).then_some(AnswerShape { layout, max: r_max });
        (q_shape, r_shape)
    }

    /// The layout of the identity over operands of the given ranges.
    /// Returns [`None`] where the field cannot hold it.
    fn over_ranges(
        self,
        injective: usize,
        layout: LimbLayout,
        terms: &Terms<Bounds>,
        m: &Bounds,
    ) -> Option<ChainLayout> {
        let zero = || Bounds::constant(layout, &IntBits::zero(layout.bits));
        let (q_shape, r_shape) = self.answer_shapes(layout, terms, m);
        let q = q_shape.bounds();
        let r = r_shape.map_or_else(zero, |remainder| remainder.bounds());
        let (products, linear) = terms.refs();
        Self::instantiate(injective, (&products, &linear, &q, m, &r))
            .map(PolynomialIdentity::into_layout)
    }

    /// Whether the field holds the modular expression of `terms` reduced by `modulus`, with the
    /// remainder cut as `layout`.
    pub(super) fn admits(
        layout: LimbLayout,
        injective: usize,
        terms: &Terms<Bounds>,
        modulus: &Bounds,
        remainder_is_zero: bool,
    ) -> bool {
        Self::of(terms, remainder_is_zero)
            .over_ranges(injective, layout, terms, modulus)
            .is_some()
    }
}

/// The terms of the modular expression over `products`, `linear` and `modulus`.
/// Returns [`None`] where an operand cannot be read as the identity needs it.
pub(super) fn modular_terms<F: Bounded>(
    products: &[(ValueId, ValueId)],
    linear: &[ValueId],
    modulus: ValueId,
    reads: &mut impl Reads<F>,
) -> Option<(Terms<F>, F)> {
    let products = (products.iter())
        .map(|&(lhs, rhs)| {
            Some((
                Polarity::Positive,
                reads.as_factor(lhs)?,
                reads.as_factor(rhs)?,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    let linear = (linear.iter())
        .map(|&value| reads.as_factor(value))
        .collect::<Option<Vec<_>>>()?;
    let modulus = reads.canonical(modulus)?;
    Some((Terms { products, linear }, modulus))
}

impl Rewriter<'_, '_> {
    /// A modular expression with a witnessed operand; returns `true` if `op` was one and was
    /// lowered.
    ///
    /// The quotient `q` of the sum by `m`, as wide as the sum can be, and the remainder `r` are
    /// witnessed as limbs from a pure-side division at that width, and pinned by
    /// `q·m + r − Σ aᵢ·bᵢ − Σ cⱼ == 0` and `r < m`, the latter refusing a zero modulus. Together
    /// they admit exactly the Euclidean pair, and the answer is `r`.
    ///
    /// Under a guard, the pure side divides zero by one where the guard is off, so `q`, `r` and
    /// the identity's columns are zero there, and its checks hold whatever the untaken branch left
    /// in the operands once the summands are gated. Only the carries' range checks and `r < m` are
    /// guarded. The answer is `r`, zero there already, so it needs no select.
    pub(super) fn lower_modular_expression(&mut self, op: &OpCode) -> bool {
        let Some((bits, shape)) = modular_expression(op, self.types, self.field()) else {
            return false;
        };
        let (guard, inner) = self.split_guard(op);
        let OpCode::ModularExpression {
            result,
            products: product_values,
            linear: linear_values,
            modulus,
        } = inner
        else {
            ice_unreachable!("`modular_expression` matches only a modular expression");
        };

        let combinations = self.deferment_info.accepts(*result);
        let (terms, m) = modular_terms(
            product_values,
            linear_values,
            *modulus,
            &mut self.reads(combinations),
        )
        .unwrap_or_else(|| ice!("the analysis admitted the expression over these operands"));
        let wide = shape.quotient_bits(bits);
        let pure_sum = self.pure_sum(product_values, linear_values, wide);
        let pure_modulus = self.pure_widened(*modulus, wide);
        let (_, r) = self.divide(*result, bits, &terms, &m, pure_sum, pure_modulus, guard);
        let answer = r.limbs.iter().map(|limb| self.limb_field(limb)).collect();
        let widths = limb_widths(bits, self.limb_bits());
        self.deliver(*result, answer, &widths, bits, None);
        true
    }

    /// `Σ aᵢ·bᵢ + Σ cⱼ` on the pure side at `wide`, from the operands' whole values.
    pub(super) fn pure_sum(
        &mut self,
        products: &[(ValueId, ValueId)],
        linear: &[ValueId],
        wide: usize,
    ) -> ValueId {
        let mut total = self.int_const(IntBits::zero(wide));
        for &(lhs, rhs) in products {
            let pure_lhs = self.pure_widened(lhs, wide);
            let pure_rhs = self.pure_widened(rhs, wide);
            let product = self.bin(BinaryArithOpKind::UMul, pure_lhs, pure_rhs);
            total = self.bin(BinaryArithOpKind::UAdd, total, product);
        }
        for &value in linear {
            let pure = self.pure_widened(value, wide);
            total = self.bin(BinaryArithOpKind::UAdd, total, pure);
        }
        total
    }

    /// Return `q` and `r` of `Σ ±aᵢ·bᵢ + Σ cⱼ = q·m + r`.
    ///
    /// `q` and `r` are witnessed from a pure-side division, and pinned by the identity and
    /// `r < m`, which rejects a zero modulus. When `result` is only ever asserted to be zero
    /// and `m` is a known compile-time non-zero constant, `r` is not witnessed and we check that `m`
    /// directly divides the sum.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn divide(
        &mut self,
        result: ValueId,
        bits: usize,
        terms: &Terms<Factor>,
        m: &Factor,
        mut pure_sum: ValueId,
        mut pure_modulus: ValueId,
        guard: Option<ValueId>,
    ) -> (Factor, Factor) {
        let remainder_is_zero = self.deferment_info.is_zero_remainder(result);
        let shape = ModularExpression::of(terms, remainder_is_zero);
        let widths = limb_widths(bits, self.limb_bits());
        let layout = LimbLayout::new(bits, self.limb_bits());
        let (quotient, remainder) = shape.answer_shapes(layout, terms, m);
        let wide = quotient.layout.bits;
        if let Some(condition) = guard {
            let condition = self.pure_of(condition, self.is_witness(condition));
            let zero = self.int_const(IntBits::zero(wide));
            let one = self.int_const(IntBits::one(wide));
            pure_sum = self.select(condition, pure_sum, zero);
            pure_modulus = self.select(condition, pure_modulus, one);
        }
        let pure_modulus = nonzero_hint_divisor(self, pure_modulus, wide);
        let quotient_hint = self.bin(BinaryArithOpKind::UDiv, pure_sum, pure_modulus);
        let q = self.witness_answer(quotient_hint, &quotient);
        let r = match &remainder {
            None => Factor::constant(layout, &IntBits::zero(bits)),
            Some(remainder) => {
                let hint = self.bin(BinaryArithOpKind::URem, pure_sum, pure_modulus);
                let hint = if wide == bits {
                    hint
                } else {
                    self.cast(hint, CastTarget::Int(bits))
                };
                self.witness_answer(hint, remainder)
            }
        };

        let (products, linear) = terms.refs();
        let identity = self.identity(shape, (&products, &linear, &q, m, &r));
        self.lower_identity(&identity, guard);
        if !shape.remainder_is_zero {
            self.constrain_below(&r, m, &widths, guard);
        }
        (q, r)
    }

    /// `value` on the pure side, widened to `wide` where it is narrower.
    pub(super) fn pure_widened(&mut self, value: ValueId, wide: usize) -> ValueId {
        let pure = self.pure_whole(value);
        if self.width_of(value) == wide {
            return pure;
        }
        self.cast(pure, CastTarget::Int(wide))
    }
}

/// The largest quotient and remainder of the sum of `terms` by `m`, from the factors' bounds.
fn quotient_and_remainder_max<F: Bounded>(terms: &Terms<F>, m: &F) -> (BigUint, BigUint) {
    let total_max: BigUint = (terms.products.iter())
        .filter(|(polarity, ..)| *polarity == Polarity::Positive)
        .map(|(_, a, b)| {
            unsigned_bound(a.bounds().largest()) * unsigned_bound(b.bounds().largest())
        })
        .chain((terms.linear.iter()).map(|c| positive_part(c.bounds().largest())))
        .sum();
    let m = m.bounds();
    let modulus_max = unsigned_bound(m.largest());
    let quotient_max = &total_max / unsigned_bound(m.smallest()).max(BigUint::one());
    let remainder_max = if modulus_max.is_zero() {
        BigUint::zero()
    } else {
        (modulus_max - 1u8).min(total_max)
    };
    (quotient_max, remainder_max)
}

/// Whether the quotient of the sum of `terms` by `m` fits `bits`, from the factors' bounds.
pub(super) fn quotient_fits<F: Bounded>(bits: usize, terms: &Terms<F>, m: &F) -> bool {
    quotient_and_remainder_max(terms, m).0.bits() as usize <= bits
}

/// The remainders of reduction by a non-zero constant whose uses assert that the are zero.
pub(super) fn zero_remainders(ssa: &HLSSA, uses: &Uses<'_>) -> HashSet<ValueId> {
    (uses.ops.iter())
        .filter(|op| has_constant_modulus(ssa, op))
        .flat_map(|op| op.get_results().copied())
        .filter(|&result| only_asserted_zero(ssa, uses, result))
        .collect()
}

/// Whether `op` is an unguarded reduction by a non-zero constant.
fn has_constant_modulus(ssa: &HLSSA, op: &OpCode) -> bool {
    let modulus = match op {
        OpCode::BinaryArithOp {
            kind: BinaryArithOpKind::URem,
            rhs,
            ..
        } => *rhs,
        OpCode::ModularExpression { modulus, .. } => *modulus,
        _ => return false,
    };
    matches!(
        ssa.get_const(modulus).as_deref(),
        Some(Constant::Int(pattern)) if !pattern.is_zero()
    )
}

/// Whether every use of `value` asserts that it is zero.
fn only_asserted_zero(ssa: &HLSSA, uses: &Uses<'_>, value: ValueId) -> bool {
    let asserts_zero = |op: &OpCode| match op {
        OpCode::AssertCmp {
            kind: CmpKind::Eq,
            lhs,
            rhs,
        } => [*lhs, *rhs].contains(&value) && (is_zero(ssa, *lhs) || is_zero(ssa, *rhs)),
        _ => false,
    };
    uses.any(value)
        && !uses.read_by_a_terminator.contains(&value)
        && (uses.ops_reading(value).iter()).all(|&index| asserts_zero(uses.ops[index]))
}

/// Whether `value` is the integer constant zero.
fn is_zero(ssa: &HLSSA, value: ValueId) -> bool {
    matches!(
        ssa.get_const(value).as_deref(),
        Some(Constant::Int(pattern)) if pattern.is_zero()
    )
}

/// The width and shape of the modular expression the representation lowers, if `op` is one:
/// guarded or not, with a witnessed operand, at a width each of its factors spans more than one
/// limb of.
pub(super) fn modular_expression(
    op: &OpCode,
    types: &FunctionTypeInfo,
    field: FieldConfig,
) -> Option<(usize, ModularExpression)> {
    let OpCode::ModularExpression {
        products,
        linear,
        modulus,
        ..
    } = unguarded(op)
    else {
        return None;
    };
    let bits = types.get_value_type(*modulus).int_width()?;
    let witnessed = products
        .iter()
        .flat_map(|(lhs, rhs)| [lhs, rhs])
        .chain(linear)
        .chain([modulus])
        .any(|value| types.get_value_type(*value).is_witness_of());
    // Not exact, the largest it can be: the lowering may find `r` zero.
    let shape = ModularExpression {
        products: products.len(),
        linear: linear.len(),
        remainder_is_zero: false,
    };
    (witnessed && bits > witness_limb_bits(field)).then_some((bits, shape))
}
