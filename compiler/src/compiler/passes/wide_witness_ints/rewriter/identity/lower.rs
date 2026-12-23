//! Lowers wide integer expressions too wide for one field element, expressed as [`PolynomialIdentity`].
//!
//! Each wide operand `a` is a [`Factor`] whose limbs are the coefficients of a polynomial `A(X)`, with
//! `A(β) = a` at the radix `β = 2^limb_bits`. An identity such as `a·b = c` becomes
//! `F(X) = A(X)·B(X) − C(X)`, which vanishes at `β` exactly when `F(X) = (β − X)·H(X)` for the
//! carry polynomial `H`. We check that `A(X)·B(X) − C(X) = (β − X)·H(X)` at the `deg F + 1`
//! points `0, ±1, ±2, …`.
use super::super::Rewriter;
use super::{
    Factor, IdentityTemplate, Limb, LimbLayout, LimbRange, Polarity, PolynomialIdentity, Target,
    Term,
};
use crate::compiler::{
    analysis::click_cooper::lattice::eval_binary,
    ssa::{
        ValueId,
        hlssa::{
            BinaryArithOpKind, CastTarget, Constant, OpCode, SequenceTargetType, Type,
            builder::HLEmitter,
        },
    },
};
use mavros_int_semantics::IntBits;
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

/// A point a row is checked at.
#[derive(Clone, Copy)]
struct Point {
    magnitude: ValueId,
    negative: bool,
}

/// An identity's polynomials as lowered values.
struct LoweredIdentity<'r> {
    terms_as_felts: &'r [(Vec<ValueId>, Option<Vec<ValueId>>)],
    carries: &'r [ValueId],
    answer: &'r [ValueId],
    guard: Option<ValueId>,
    pure_guard: Option<ValueId>,
}

/// The forms an identity's guard takes.
#[derive(Clone, Copy)]
struct IdentityFlags {
    /// The guard on the range checks and on the pure side's columns. [`None`] for a
    /// [`Target::Given`] identity: its witnesses are already zero where the guard is off, so its
    /// checks hold unguarded.
    range_check_guard: Option<ValueId>,
    /// The guard as a field element, scaling the gated terms and a given target's limbs.
    answer_flag: Option<ValueId>,
}

impl IdentityFlags {
    fn new(
        rewriter: &mut Rewriter<'_, '_>,
        guard: Option<ValueId>,
        target: Option<Target<'_>>,
    ) -> Self {
        Self {
            range_check_guard: guard.filter(|_| !matches!(target, Some(Target::Given(_)))),
            answer_flag: guard.map(|condition| rewriter.cast(condition, CastTarget::Field)),
        }
    }

    /// The range check guard on the pure side at `hint`.
    fn pure_range_check_guard(
        &self,
        rewriter: &mut Rewriter<'_, '_>,
        hint: CastTarget,
    ) -> Option<ValueId> {
        self.range_check_guard.map(|condition| {
            let pure = rewriter.pure_of(condition, rewriter.is_witness(condition));
            rewriter.cast(pure, hint)
        })
    }
}

impl Rewriter<'_, '_> {
    /// The identity `shape` lays out over `factors`.
    ///
    /// [`LimbConfig`](crate::compiler::passes::wide_witness_ints::limb_config::LimbConfig) admitted every identity the program
    /// lowers at this limb, so the field holds it.
    pub(in super::super) fn identity<'f, S: IdentityTemplate>(
        &self,
        shape: S,
        factors: S::Factors<'f>,
    ) -> PolynomialIdentity<'f> {
        S::instantiate(self.injective_bits(), factors).unwrap_or_else(|| {
            ice_unreachable!("the limb config admits every identity it lowers, but not {shape:?}")
        })
    }

    /// An operand of an identity as its limbs at `bits`, with their bounds.
    ///
    /// A constant is cut at compile time, so limbs it does not reach are known zeros and drop out
    /// of the polynomial. A witnessed operand can have known limbs too (above a widened value, emptied by
    /// a constant shift, or known from an earlier gadget); each is taken as its constant, which is
    /// pinned by being one.
    pub(in super::super) fn factor(&mut self, value: ValueId, bits: usize) -> Factor {
        let layout = LimbLayout::new(bits, self.limb_bits());
        if let Some(constant) = self.ssa().get_const(value)
            && let Constant::Int(pattern) = constant.as_ref()
        {
            return Factor::constant(layout, pattern);
        }

        let limbs = self
            .chain_operand(value, bits, layout.num_limbs())
            .into_iter()
            .enumerate()
            .map(|(index, limb)| match self.known(limb) {
                Some(pattern) => Limb::Constant(pattern.cast(layout.width(index))),
                None => Limb::Value(limb),
            })
            .collect();
        Factor::new(layout, limbs, self.is_witness(value), None)
    }

    /// An operand as a [`Factor`]: its field combinations, with the ranges the shape analysis gave
    /// them, where it is deferred and `combinations` says to read them; [`Self::factor`] otherwise,
    /// with its known ranges where the shape analysis admitted the consumer over them.
    pub(in super::super) fn operand_factor(
        &mut self,
        value: ValueId,
        bits: usize,
        combinations: bool,
    ) -> Factor {
        let Some(ranges) = self
            .deferment_info
            .deferred_ranges(value)
            .filter(|_| combinations)
        else {
            let factor = self.factor(value, bits);
            return match self
                .deferment_info
                .canonical_ranges(value)
                .filter(|_| combinations)
            {
                Some(known) => factor.with_ranges(known.to_vec()),
                None => factor,
            };
        };
        let ranges = ranges.to_vec();
        let layout = LimbLayout::new(bits, self.limb_bits());
        let limbs = self.combinations[&value]
            .iter()
            .map(|&(limb, witnessed)| Limb::Combination(limb, witnessed))
            .collect();
        Factor::new(layout, limbs, true, None).with_ranges(ranges)
    }

    /// Witnesses and checks `identity`, returning the answer's limbs. These are empty unless the
    /// target is [`Target::Witnessed`].
    pub(in super::super) fn lower_identity(
        &mut self,
        identity: &PolynomialIdentity<'_>,
        guard: Option<ValueId>,
    ) -> Vec<ValueId> {
        let terms = &identity.terms[..];
        let hint_type = CastTarget::Int(identity.hint_bits());
        let flags = IdentityFlags::new(self, guard, identity.target);
        let pure_range_check_guard = flags.pure_range_check_guard(self, hint_type);

        let (witnessed_answer, carries) =
            self.witness_columns(identity, flags.range_check_guard, pure_range_check_guard);

        let rows_are_linear = !terms.iter().any(Term::is_witness_product);
        let (flag, row_guard) = match rows_are_linear {
            true => (None, guard),
            false => (flags.answer_flag, None),
        };

        let answer_as_felts = self.answer_as_felts(identity.target, &witnessed_answer, flag);

        self.check_block_carries(identity, &carries, flags.range_check_guard);
        let terms_as_felts = self.terms_as_felts(&identity, flag);

        let lowered_identity = LoweredIdentity {
            terms_as_felts: &terms_as_felts,
            carries: &carries,
            answer: &answer_as_felts,
            guard: row_guard,
            pure_guard: pure_range_check_guard,
        };
        self.check_lowered_identity(&lowered_identity, &identity.terms, identity.degree());
        witnessed_answer
    }

    /// Check the identity the `degree + 1` points.
    fn check_lowered_identity(
        &mut self,
        lowered_identity: &LoweredIdentity<'_>,
        terms: &[Term<'_>],
        degree: usize,
    ) {
        let pairs = degree / 2;
        let constant =
            |rewriter: &Self, x: usize| rewriter.field_const(rewriter.field().constant(x as u64));
        let zero = Point {
            magnitude: constant(self, 0),
            negative: false,
        };
        self.check_at_point(zero, terms, lowered_identity);
        if pairs > 0 {
            let one = constant(self, 1);
            self.counted_loop(pairs, vec![(one, Type::field())], |rewriter, _, state| {
                for negative in [false, true] {
                    let point = Point {
                        magnitude: state[0],
                        negative,
                    };
                    rewriter.check_at_point(point, terms, lowered_identity);
                }
                vec![rewriter.bin(BinaryArithOpKind::UAdd, state[0], one)]
            });
        }
        // Add an additional point for polynomials of odd degree.
        if degree % 2 == 1 {
            let last = Point {
                magnitude: constant(self, pairs + 1),
                negative: false,
            };
            self.check_at_point(last, terms, lowered_identity);
        }
    }

    /// What the polynomial's carry chain witnesses, as `(answer limbs, carries)`. The answer's
    /// limbs are solved only for a [`Target::Witnessed`] identity.
    fn witness_columns(
        &mut self,
        identity: &PolynomialIdentity<'_>,
        range_check_guard: Option<ValueId>,
        pure_range_check_guard: Option<ValueId>,
    ) -> (Vec<ValueId>, Vec<ValueId>) {
        let target = identity.target;
        let hint_bits = identity.hint_bits();

        let mut witnessed_answer = Vec::new();
        let mut carries = Vec::with_capacity(identity.num_committed_carries());

        let factors = self.pure_factors(&identity.terms, hint_bits);
        let mut carry_in: Option<ValueId> = None;
        for column in 0..identity.carry_chain_len() {
            let mut running_sum = self.pure_column(&identity.terms, &factors, column, hint_bits);
            // Where the guard is off, every hint is zero, so the guarded checks hold whatever the
            // untaken branch left in the operands.
            if let Some(pure_guard) = pure_range_check_guard {
                running_sum = self.bin(BinaryArithOpKind::SMul, pure_guard, running_sum);
            }
            if let Some(carry) = carry_in {
                running_sum = self.bin(BinaryArithOpKind::SAdd, running_sum, carry);
            }
            if let Some(Target::Witnessed(answer)) = target
                && column < answer.num_limbs()
            {
                let width = answer.width(column);
                let low = self.cast(running_sum, CastTarget::Int(width));
                let low = self.cast(low, CastTarget::Field);
                let written = self.write_witness(low);
                self.push_guarded(
                    range_check_guard,
                    OpCode::Rangecheck {
                        value: written,
                        max_bits: width,
                    },
                );
                witnessed_answer.push(written);
            }
            // The columns past the committed carries only solve answer limbs. Their carries are
            // never witnessed.
            if column >= identity.num_committed_carries() {
                continue;
            }
            let (carry, witnessed_carry) = self.witness_carry(identity, running_sum);
            carries.push(witnessed_carry);
            carry_in = Some(carry);
        }
        (witnessed_answer, carries)
    }

    /// The carry out of a column whose running sum is `running_sum`, as its hint and its witness.
    fn witness_carry(
        &mut self,
        identity: &PolynomialIdentity<'_>,
        running_sum: ValueId,
    ) -> (ValueId, ValueId) {
        match identity.carry_offset_bits() {
            None => {
                let carry = self.shifted_down(running_sum, identity.hint_bits(), self.limb_bits());
                let carry_as_field = self.cast(carry, CastTarget::Field);
                (carry, self.write_witness(carry_as_field))
            }
            Some(offset_bits) => {
                let shift = self.int_const(IntBits::from_u128(
                    identity.hint_bits(),
                    self.limb_bits() as u128,
                ));
                let carry = self.bin(BinaryArithOpKind::SShr, running_sum, shift);
                let offset = self.int_const(IntBits::from_biguint(
                    identity.hint_bits(),
                    &(BigUint::one() << offset_bits),
                ));
                let raised = self.bin(BinaryArithOpKind::SAdd, carry, offset);
                let raised = self.cast(raised, CastTarget::Field);
                let field_offset = self.field_const(self.field().two_pow(offset_bits));
                let lowered = self.bin(BinaryArithOpKind::USub, raised, field_offset);
                (carry, self.write_witness(lowered))
            }
        }
    }

    /// Range check the carry out of each block.
    fn check_block_carries(
        &mut self,
        identity: &PolynomialIdentity<'_>,
        carries: &[ValueId],
        range_check_guard: Option<ValueId>,
    ) {
        let offset = identity
            .carry_offset_bits()
            .map(|offset_bits| self.field_const(self.field().two_pow(offset_bits)));
        for block in identity.blocks() {
            if let Some(carry_bits) = block.carry_bits {
                let carry = carries[block.last];
                let value = match offset {
                    Some(offset) => self.bin(BinaryArithOpKind::UAdd, carry, offset),
                    None => carry,
                };
                self.push_guarded(
                    range_check_guard,
                    OpCode::Rangecheck {
                        value,
                        max_bits: carry_bits,
                    },
                );
            }
        }
    }

    /// The limbs of each term's factors as field elements, with a gated term's left factor scaled
    /// by `flag`.
    fn terms_as_felts(
        &mut self,
        identity: &PolynomialIdentity<'_>,
        flag: Option<ValueId>,
    ) -> Vec<(Vec<ValueId>, Option<Vec<ValueId>>)> {
        let terms = &identity.terms[..];
        let mut fields: Vec<(Vec<ValueId>, Option<Vec<ValueId>>)> = Vec::with_capacity(terms.len());
        for term in terms {
            let lhs = (0..term.lhs.limbs.len())
                .map(|limb| self.factor_limb_constrained(term.lhs, limb))
                .collect();
            let rhs = term.rhs.map(|rhs| {
                (0..rhs.limbs.len())
                    .map(|limb| self.factor_limb_constrained(rhs, limb))
                    .collect()
            });
            fields.push((lhs, rhs));
        }

        if let Some(flag) = flag {
            for (term, (lhs, _)) in terms.iter().zip(&mut fields) {
                if term.gated {
                    for limb in lhs {
                        *limb = self.bin(BinaryArithOpKind::UMul, flag, *limb);
                    }
                }
            }
        }
        fields
    }

    /// The answer's limbs as field elements: the `C` of [`Self::check_at_point`].
    fn answer_as_felts(
        &mut self,
        target: Option<Target<'_>>,
        witnessed_answer_limbs: &[ValueId],
        flag: Option<ValueId>,
    ) -> Vec<ValueId> {
        match target {
            // The identity has no answer term.
            None => Vec::new(),
            // The answer's limbs were witnessed by `witness_columns`.
            Some(Target::Witnessed(_)) => witnessed_answer_limbs.to_vec(),
            // The answer is a given factor, zeroed by the guard where there is one.
            Some(Target::Given(given)) => given
                .limbs
                .iter()
                .map(|limb| {
                    let limb = self.limb_field(limb);
                    match flag {
                        Some(flag) => self.bin(BinaryArithOpKind::UMul, flag, limb),
                        None => limb,
                    }
                })
                .collect(),
        }
    }

    /// The identity's row at `point`: `Σ ±terms − (β − point)·H − C = 0`, where `β` is the radix
    /// `2^limb_bits`, `H` is the carry polynomial and `C` is the answer polynomial, all evaluated
    /// at `point`. One product of witnesses is the row's multiplication. Each further one is
    /// witnessed and pinned by a row of its own. A product with a non-witness factor is linear in
    /// the witness, so it folds into the sum.
    ///
    /// No operation lowered today has more than one product, but the identity, its bounds and its
    /// layout are all built for any number of them, so this lowering is too.
    fn check_at_point(
        &mut self,
        point: Point,
        terms: &[Term<'_>],
        lowered_identity: &LoweredIdentity<'_>,
    ) {
        let LoweredIdentity {
            terms_as_felts,
            carries,
            answer,
            guard,
            pure_guard,
        } = *lowered_identity;
        let mut witness_products = Vec::new();
        let mut linear: Vec<(Polarity, ValueId)> = Vec::new();
        for (term, (lhs, rhs)) in terms.iter().zip(terms_as_felts) {
            let a = self.evaluate_at(lhs, point);
            match (rhs, term.rhs) {
                (Some(rhs), Some(rhs_factor)) => {
                    let b = self.evaluate_at(rhs, point);
                    if term.is_witness_product() {
                        witness_products.push((term, rhs_factor, a, b));
                    } else {
                        let product = self.bin(BinaryArithOpKind::UMul, a, b);
                        linear.push((term.polarity, product));
                    }
                }
                _ => linear.push((term.polarity, a)),
            }
        }

        if !carries.is_empty() {
            let h = self.evaluate_at(carries, point);
            let radix = self.field_const(self.field().two_pow(self.limb_bits()));
            let kind = if point.negative {
                BinaryArithOpKind::UAdd
            } else {
                BinaryArithOpKind::USub
            };
            let scale = self.field_op(kind, radix, point.magnitude);
            let h = self.bin(BinaryArithOpKind::UMul, h, scale);
            linear.push((Polarity::Negative, h));
        }

        if !answer.is_empty() {
            let c = self.evaluate_at(answer, point);
            linear.push((Polarity::Negative, c));
        }

        let row_product = witness_products
            .first()
            .map(|(term, _, a, b)| (term.polarity, *a, *b));

        for (term, rhs, a, b) in witness_products.into_iter().skip(1) {
            // A second product of witnesses has no place in the row: it is witnessed from the pure
            // side and pinned by a row of its own.
            let pure_guard = pure_guard.filter(|_| term.gated);
            let written = self.witness_product_at(point, term.lhs, rhs, pure_guard);
            self.push(OpCode::Constrain { a, b, c: written });
            linear.push((term.polarity, written));
        }

        match row_product {
            None => {
                let sum = self.signed_sum(&linear, &CastTarget::Field);
                let zero = self.field_const(self.field().zero());
                self.constrain_equal(sum, zero, guard);
            }
            Some((polarity, a, b)) => {
                if polarity == Polarity::Positive {
                    for (polarity, _) in &mut linear {
                        *polarity = polarity.flipped();
                    }
                }
                let c = self.signed_sum(&linear, &CastTarget::Field);
                self.push(OpCode::Constrain { a, b, c });
            }
        }
    }

    /// The product of factors `lhs` and `rhs` at `point`, witnessed from the pure side, the left
    /// one scaled by `pure_guard` where there is one.
    fn witness_product_at(
        &mut self,
        point: Point,
        lhs: &Factor,
        rhs: &Factor,
        pure_guard: Option<ValueId>,
    ) -> ValueId {
        let pure_lhs: Vec<_> = (0..lhs.limbs.len())
            .map(|limb| self.factor_limb_pure(lhs, limb, &CastTarget::Field))
            .collect();
        let pure_rhs: Vec<_> = (0..rhs.limbs.len())
            .map(|limb| self.factor_limb_pure(rhs, limb, &CastTarget::Field))
            .collect();
        let mut pure_lhs_at = self.evaluate_at(&pure_lhs, point);
        if let Some(pure_guard) = pure_guard {
            let flag = self.cast(pure_guard, CastTarget::Field);
            pure_lhs_at = self.bin(BinaryArithOpKind::UMul, flag, pure_lhs_at);
        }
        let pure_rhs_at = self.evaluate_at(&pure_rhs, point);
        let product = self.bin(BinaryArithOpKind::UMul, pure_lhs_at, pure_rhs_at);
        self.write_witness(product)
    }

    /// `Σ ±value` as one value of type `target`. The subtracted values come last, so the sum starts
    /// from an added one wherever there is one.
    fn signed_sum(&mut self, terms: &[(Polarity, ValueId)], target: &CastTarget) -> ValueId {
        let zero = |rewriter: &mut Self| match target {
            CastTarget::Field => rewriter.field_const(rewriter.field().zero()),
            CastTarget::Int(bits) => rewriter.int_const(IntBits::zero(*bits)),
            _ => ice_unreachable!("a signed sum is of a field element or an integer"),
        };
        let mut sum: Option<ValueId> = None;
        for wanted in [Polarity::Positive, Polarity::Negative] {
            for (polarity, value) in terms {
                if *polarity != wanted {
                    continue;
                }
                sum = Some(match (sum, wanted) {
                    (None, Polarity::Positive) => *value,
                    (None, Polarity::Negative) => {
                        let zero = zero(self);
                        self.bin(BinaryArithOpKind::USub, zero, *value)
                    }
                    (Some(sum), Polarity::Positive) => {
                        self.bin(BinaryArithOpKind::UAdd, sum, *value)
                    }
                    (Some(sum), Polarity::Negative) => {
                        self.bin(BinaryArithOpKind::USub, sum, *value)
                    }
                });
            }
        }
        sum.unwrap_or_else(|| zero(self))
    }

    /// Each product term's pure limbs at `hint_bits`.
    fn pure_factors(
        &mut self,
        terms: &[Term<'_>],
        hint_bits: usize,
    ) -> Vec<Option<(ValueId, ValueId)>> {
        let hint_type = CastTarget::Int(hint_bits);
        let factor_to_array = |rewriter: &mut Self, factor: &Factor| {
            let limbs = (0..factor.limbs.len())
                .map(|limb| rewriter.factor_limb_pure(factor, limb, &hint_type))
                .collect::<Vec<_>>();
            let len = limbs.len();
            rewriter.mk_seq(limbs, SequenceTargetType::Array(len), Type::int(hint_bits))
        };
        terms
            .iter()
            .map(|term| {
                let rhs = term.rhs?;
                Some((factor_to_array(self, term.lhs), factor_to_array(self, rhs)))
            })
            .collect()
    }

    /// Column `column_idx` of the schoolbook over `terms` on the pure side: the signed sum of
    /// every term that lands in it, as an integer of `hint_bits`.
    fn pure_column(
        &mut self,
        terms: &[Term<'_>],
        factors: &[Option<(ValueId, ValueId)>],
        column_idx: usize,
        hint_bits: usize,
    ) -> ValueId {
        let hint_type = CastTarget::Int(hint_bits);
        let mut values: Vec<(Polarity, ValueId)> = Vec::new();
        for (term, factors) in terms.iter().zip(factors) {
            match (term.rhs, *factors) {
                (Some(rhs_factor), Some((lhs, rhs))) => {
                    let (Some(lhs_degree), Some(rhs_degree)) =
                        (term.lhs.degree(), rhs_factor.degree())
                    else {
                        continue;
                    };
                    let lo = column_idx.saturating_sub(rhs_degree);
                    let hi = column_idx.min(lhs_degree);
                    if hi < lo {
                        continue;
                    }
                    let index = |rewriter: &mut Self, value: usize| {
                        rewriter.int_const(IntBits::from_u128(32, value as u128))
                    };
                    let lo_index = index(self, lo);
                    let rhs_top = index(self, column_idx - lo);
                    let zero = self.int_const(IntBits::zero(hint_bits));
                    let state = vec![(zero, Type::int(hint_bits))];
                    let sum = self.counted_loop(hi + 1 - lo, state, |rewriter, i, state| {
                        let at = rewriter.bin(BinaryArithOpKind::UAdd, lo_index, i);
                        let a = rewriter.array_get(lhs, at);
                        let at = rewriter.bin(BinaryArithOpKind::USub, rhs_top, i);
                        let b = rewriter.array_get(rhs, at);
                        let product = rewriter.bin(BinaryArithOpKind::UMul, a, b);
                        vec![rewriter.bin(BinaryArithOpKind::UAdd, state[0], product)]
                    })[0];
                    values.push((term.polarity, sum));
                }
                (Some(_), None) => {
                    ice_unreachable!("a quadratic term must have its factors as arrays")
                }
                (None, _) => {
                    if column_idx < term.lhs.limbs.len() && !term.lhs.vanishes(column_idx) {
                        let value = self.factor_limb_pure(term.lhs, column_idx, &hint_type);
                        values.push((term.polarity, value));
                    }
                }
            }
        }
        self.signed_sum(&values, &hint_type)
    }

    /// `lhs op rhs`, emitted as a compile-time constant if possible
    pub(in super::super) fn field_op(
        &mut self,
        op: BinaryArithOpKind,
        lhs: ValueId,
        rhs: ValueId,
    ) -> ValueId {
        if let (Some(lhs), Some(rhs)) = (self.ssa().get_const(lhs), self.ssa().get_const(rhs))
            && let Some(folded) = eval_binary(op, &lhs, &rhs, self.field())
        {
            return self.ssa().add_const(folded);
        }
        self.bin(op, lhs, rhs)
    }

    /// `Σ coefficients[i] · point^i`, as `E + |point|·O` or `E − |point|·O` for the even and odd
    /// powers' sums, so that `±x` share `E` and `O`.
    fn evaluate_at(&mut self, coefficients: &[ValueId], point: Point) -> ValueId {
        let zero = Constant::Field(self.field().zero());
        if self.ssa().get_const(point.magnitude).as_deref() == Some(&zero) {
            return coefficients[0];
        }
        let point_squared =
            self.field_op(BinaryArithOpKind::UMul, point.magnitude, point.magnitude);
        let mut parts: [Option<ValueId>; 2] = [None, None];
        for (parity, part) in parts.iter_mut().enumerate() {
            for coefficient in coefficients.iter().skip(parity).step_by(2).rev() {
                *part = Some(match *part {
                    None => *coefficient,
                    Some(sum) => {
                        let raised = self.bin(BinaryArithOpKind::UMul, sum, point_squared);
                        self.bin(BinaryArithOpKind::UAdd, raised, *coefficient)
                    }
                });
            }
        }
        let even = parts[0].expect("a polynomial has at least one coefficient");
        let Some(odd) = parts[1] else {
            return even;
        };
        let odd = self.bin(BinaryArithOpKind::UMul, odd, point.magnitude);
        let kind = if point.negative {
            BinaryArithOpKind::USub
        } else {
            BinaryArithOpKind::UAdd
        };
        self.bin(kind, even, odd)
    }

    /// Limb `limb` of `factor` on the constraining side.
    fn factor_limb_constrained(&mut self, factor: &Factor, limb: usize) -> ValueId {
        let value = self.limb_field(&factor.limbs[limb]);
        self.sub_offset(factor, limb, value, &CastTarget::Field)
    }

    /// Limb `limb` of `factor`'s pure value at the `hint_type`.
    fn factor_limb_pure(
        &mut self,
        factor: &Factor,
        limb: usize,
        hint_type: &CastTarget,
    ) -> ValueId {
        let value = match &factor.limbs[limb] {
            Limb::Value(value) => {
                let pure = self.pure_of(*value, factor.is_witnessed);
                self.cast(pure, hint_type.clone())
            }
            Limb::Constant(pattern) => match hint_type {
                CastTarget::Field => self.limb_const(pattern),
                CastTarget::Int(bits) => self.int_const(pattern.cast(*bits)),
                _ => ice_unreachable!("a pure limb is a field element or an integer"),
            },
            Limb::Combination(value, witnessed) => {
                let pure = self.pure_of(*value, *witnessed);
                match hint_type {
                    CastTarget::Field => pure,
                    CastTarget::Int(bits) => self.signed_shadow(pure, &factor.ranges[limb], *bits),
                    _ => ice_unreachable!("a pure limb is a field element or an integer"),
                }
            }
        };
        self.sub_offset(factor, limb, value, hint_type)
    }

    /// A pure field element standing for an integer in `range`, as that integer in `bits`-wide
    /// two's complement.
    ///
    /// The element is raised by `lift` so that it stands for a non-negative integer, which reads
    /// it as one, and lowered again in the integer.
    fn signed_shadow(&mut self, pure: ValueId, range: &LimbRange, bits: usize) -> ValueId {
        let lift = (-&range.min).max(BigInt::zero());
        let lift = lift.to_biguint().expect("not negative");
        let span = ((&range.max + BigInt::from(lift.clone())).bits() as usize).max(1);
        assert!(
            span <= bits,
            "ICE: a limb ranging over {range:?} has no {bits}-bit two's complement shadow"
        );
        let raised = if lift.is_zero() {
            pure
        } else {
            let lift = self.limb_const(&IntBits::from_biguint(lift.bits() as usize, &lift));
            self.bin(BinaryArithOpKind::UAdd, pure, lift)
        };
        let narrow = self.cast(raised, CastTarget::Int(span));
        let shadow = self.cast(narrow, CastTarget::Int(bits));
        if lift.is_zero() {
            return shadow;
        }
        let lift = self.int_const(IntBits::from_biguint(bits, &lift));
        self.bin(BinaryArithOpKind::USub, shadow, lift)
    }

    /// `value`, limb `limb` of `factor` as `target`, less the limb's offset where it has one.
    ///
    /// A signed factor's top limb is stored raised by `L = 2^(w−1)`, which keeps it non-negative.
    /// Subtracting `L` recovers the signed coefficient.
    fn sub_offset(
        &mut self,
        factor: &Factor,
        limb: usize,
        value: ValueId,
        target: &CastTarget,
    ) -> ValueId {
        let Some(offset) = factor.top_offset(limb) else {
            return value;
        };
        match target {
            CastTarget::Field => {
                let constant =
                    self.limb_const(&IntBits::from_biguint(offset.bits() as usize, offset));
                self.bin(BinaryArithOpKind::USub, value, constant)
            }
            CastTarget::Int(bits) => {
                let constant = self.int_const(IntBits::from_biguint(*bits, offset));
                self.bin(BinaryArithOpKind::SSub, value, constant)
            }
            _ => ice_unreachable!("a limb's offset is taken in a field element or an integer"),
        }
    }
}
