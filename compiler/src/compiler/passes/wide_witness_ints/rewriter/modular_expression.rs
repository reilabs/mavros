use super::{
    Rewriter,
    division::unsigned_bound,
    identity::{
        ChainLayout, Factor, IdentityTemplate, LimbLayout, LimbRange, Polarity, Target, Term,
    },
    lower::unguarded,
};
use crate::compiler::{
    analysis::types::FunctionTypeInfo,
    passes::{
        shared::{divmod_guard::nonzero_hint_divisor, limbs::witness_limb_bits},
        wide_witness_ints::types::limb_widths,
    },
    ssa::{
        ValueId,
        hlssa::{BinaryArithOpKind, CastTarget, OpCode, builder::HLEmitter},
    },
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// `Σ aᵢ·bᵢ + Σ cⱼ − q·m − r = 0`: a sum of products and linear terms reduced by a modulus in one
/// identity, with `products` products and `linear` linear terms.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct ModularExpression {
    pub(in super::super) products: usize,
    pub(in super::super) linear: usize,
}

impl ModularExpression {
    /// The width of `q`.
    fn quotient_bits(self, bits: usize) -> usize {
        let max = (BigUint::one() << bits) - 1u8;
        let max_total = &max * &max * self.products + max.clone() * self.linear;
        (max_total.bits() as usize).max(1)
    }
}

impl IdentityTemplate for ModularExpression {
    /// The `aᵢ·bᵢ`, the `cⱼ`, `q`, `m` and `r`.
    type Factors<'a> = (
        &'a [(&'a Factor, &'a Factor)],
        &'a [&'a Factor],
        &'a Factor,
        &'a Factor,
        &'a Factor,
    );

    /// The summands are gated, so they are zero where the guard is off, as `q` and `r` are hinted
    /// to be.
    fn terms<'a>(
        (products, linear, q, m, r): Self::Factors<'a>,
    ) -> (Vec<Term<'a>>, Option<Target>) {
        let products = products.iter().map(|&(a, b)| Term {
            polarity: Polarity::Positive,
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
        let reduction = [
            Term {
                polarity: Polarity::Negative,
                lhs: q,
                rhs: Some(m),
                gated: false,
            },
            Term {
                polarity: Polarity::Negative,
                lhs: r,
                rhs: None,
                gated: false,
            },
        ];
        (products.chain(linear).chain(reduction).collect(), None)
    }

    fn largest_layout(
        self,
        bits: usize,
        limb_bits: usize,
        injective: usize,
    ) -> Option<ChainLayout> {
        let full = Factor::full(LimbLayout::new(bits, limb_bits));
        let quotient = Factor::full(LimbLayout::new(self.quotient_bits(bits), limb_bits));
        let products = vec![(&full, &full); self.products];
        let linear = vec![&full; self.linear];
        let identity = Self::instantiate(injective, (&products, &linear, &quotient, &full, &full))?;
        Some(identity.into_layout())
    }
}

impl ModularExpression {
    /// Whether the field holds the expression over operands whose limbs lie in these ranges.
    pub(super) fn admits(
        self,
        layout: LimbLayout,
        injective: usize,
        products: Vec<(Vec<LimbRange>, Vec<LimbRange>)>,
        linear: Vec<Vec<LimbRange>>,
        modulus: Vec<LimbRange>,
    ) -> bool {
        let LimbLayout {
            bits,
            low_limb_bits: limb_bits,
        } = layout;
        let factor = |ranges| Factor::full(layout).with_ranges(ranges);
        let products: Vec<(Factor, Factor)> = products
            .into_iter()
            .map(|(lhs, rhs)| (factor(lhs), factor(rhs)))
            .collect();
        let linear: Vec<Factor> = linear.into_iter().map(factor).collect();
        let m = factor(modulus);
        let (quotient_max, remainder_max) = quotient_and_remainder_max(&products, &linear, &m);
        let quotient = LimbLayout::new(self.quotient_bits(bits), limb_bits);
        let q = Factor::full(quotient).with_ranges(LimbRange::below(&quotient_max, quotient));
        let r = factor(LimbRange::below(&remainder_max, layout));
        let product_refs: Vec<(&Factor, &Factor)> = products.iter().map(|(a, b)| (a, b)).collect();
        let linear_refs: Vec<&Factor> = linear.iter().collect();
        Self::instantiate(injective, (&product_refs, &linear_refs, &q, &m, &r)).is_some()
    }
}

impl Rewriter<'_, '_> {
    /// A modular expression with a witnessed operand; returns `true` if `op` was one and was
    /// lowered.
    ///
    /// The quotient `q` of the sum by `m`, as wide as the sum can be, and the remainder `r` are
    /// witnessed as limbs from a pure-side division at that width, and pinned by
    /// `Σ aᵢ·bᵢ + Σ cⱼ − q·m − r == 0` and `r < m`, the latter refusing a zero modulus. Together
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

        let wide = shape.quotient_bits(bits);
        let widths = limb_widths(bits, self.limb_bits());
        let quotient_widths = limb_widths(wide, self.limb_bits());

        let combinations = self.deferment_info.accepts(*result);
        let mut factor = |value| self.operand_factor(value, bits, combinations);
        let products: Vec<(Factor, Factor)> = product_values
            .iter()
            .map(|&(lhs, rhs)| (factor(lhs), factor(rhs)))
            .collect();
        let linear: Vec<Factor> = linear_values.iter().map(|&value| factor(value)).collect();
        let m = factor(*modulus);
        let (quotient_hint, remainder_hint) = self.modular_expression_hints(
            product_values,
            linear_values,
            *modulus,
            bits,
            wide,
            guard,
        );

        let (quotient_max, remainder_max) = quotient_and_remainder_max(&products, &linear, &m);
        let q = self.witness_hinted(quotient_hint, wide, &quotient_widths, &quotient_max);
        let r = self.witness_hinted(remainder_hint, bits, &widths, &remainder_max);

        let product_refs: Vec<(&Factor, &Factor)> = products.iter().map(|(a, b)| (a, b)).collect();
        let linear_refs: Vec<&Factor> = linear.iter().collect();
        let identity = self.identity(shape, (&product_refs, &linear_refs, &q, &m, &r));
        self.lower_identity(&identity, guard);
        self.constrain_below(&r, &m, &widths, guard);

        let answer = r.limbs.iter().map(|limb| self.limb_field(limb)).collect();
        self.deliver(*result, answer, &widths, bits, None);
        true
    }

    /// The pure-side quotient and remainder of the sum by `modulus`, at `wide` and `bits`.
    ///
    /// Under a guard it divides zero by one where the guard is off, so both are zero there. A zero
    /// modulus is hinted as one, which the constraints refuse anyway.
    fn modular_expression_hints(
        &mut self,
        products: &[(ValueId, ValueId)],
        linear: &[ValueId],
        modulus: ValueId,
        bits: usize,
        wide: usize,
        guard: Option<ValueId>,
    ) -> (ValueId, ValueId) {
        let mut summands = vec![];
        for &(lhs, rhs) in products {
            let pure_lhs = self.pure_widened(lhs, bits, wide);
            let pure_rhs = self.pure_widened(rhs, bits, wide);
            summands.push(self.bin(BinaryArithOpKind::UMul, pure_lhs, pure_rhs));
        }
        for &value in linear {
            summands.push(self.pure_widened(value, bits, wide));
        }
        let mut pure_total = match summands.split_first() {
            Some((&first, rest)) => rest.iter().fold(first, |total, &summand| {
                self.bin(BinaryArithOpKind::UAdd, total, summand)
            }),
            None => self.int_const(IntBits::zero(wide)),
        };
        let mut pure_modulus = self.pure_widened(modulus, bits, wide);
        if let Some(condition) = guard {
            let condition = self.pure_of(condition, self.is_witness(condition));
            let zero = self.int_const(IntBits::zero(wide));
            let one = self.int_const(IntBits::one(wide));
            pure_total = self.select(condition, pure_total, zero);
            pure_modulus = self.select(condition, pure_modulus, one);
        }
        let pure_modulus = nonzero_hint_divisor(self, pure_modulus, wide);
        let quotient_hint = self.bin(BinaryArithOpKind::UDiv, pure_total, pure_modulus);
        let remainder_hint = self.bin(BinaryArithOpKind::URem, pure_total, pure_modulus);
        let remainder_hint = self.cast(remainder_hint, CastTarget::Int(bits));
        (quotient_hint, remainder_hint)
    }

    /// `value` of `bits` on the pure side, widened to `wide`.
    fn pure_widened(&mut self, value: ValueId, bits: usize, wide: usize) -> ValueId {
        let pure = self.pure_whole(value, bits);
        self.cast(pure, CastTarget::Int(wide))
    }
}

/// The largest quotient and remainder of the sum by `m`, from the factors' bounds.
fn quotient_and_remainder_max(
    products: &[(Factor, Factor)],
    linear: &[Factor],
    m: &Factor,
) -> (BigUint, BigUint) {
    let total_max: BigUint = products
        .iter()
        .map(|(a, b)| unsigned_bound(a.largest()) * unsigned_bound(b.largest()))
        .chain(linear.iter().map(|c| unsigned_bound(c.largest())))
        .sum();
    let modulus_max = unsigned_bound(m.largest());
    let quotient_max = &total_max / unsigned_bound(m.smallest()).max(BigUint::one());
    let remainder_max = if modulus_max.is_zero() {
        BigUint::zero()
    } else {
        (modulus_max - 1u8).min(total_max)
    };
    (quotient_max, remainder_max)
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
    let shape = ModularExpression {
        products: products.len(),
        linear: linear.len(),
    };
    (witnessed && bits > witness_limb_bits(field)).then_some((bits, shape))
}
