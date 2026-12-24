use super::{
    Operands, Rewriter,
    division::{EuclideanDivision, divided, unsigned_bound},
    identity::{Factor, LimbLayout, LimbRange, Polarity},
    lower::unguarded,
    modular_expression::modular_expression,
    product::{UnsignedProduct, multiplied},
};
use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::types::{FunctionTypeInfo, TypeInfo},
        passes::wide_witness_ints::{
            limb_config::LimbConfig,
            types::{limb_widths, wide_witness_width},
        },
        ssa::{
            BlockId, FunctionId, Instruction, Terminator, ValueId,
            hlssa::{BinaryArithOpKind, CastTarget, Constant, HLFunction, HLSSA, OpCode},
        },
    },
};
use num_bigint::{BigInt, BigUint};
use num_traits::{One, Signed, Zero};

/// Information regarding the deferment of normalising wide integers.
#[derive(Default)]
pub(in super::super) struct DefermentInfo {
    /// The range of each limb of every deferred value, widening and product, as it is held.
    known_ranges: HashMap<ValueId, Vec<LimbRange>>,

    /// The values held as field combinations.
    deferred_vals: HashSet<ValueId>,

    /// The deferred values a use reads as canonical limbs.
    dual_use_vals: HashSet<ValueId>,

    /// Products that have deferred operands.
    deferred_products: HashSet<ValueId>,
}

impl DefermentInfo {
    /// The shapes of `fid`'s values, from its `reachable` blocks in dominance order.
    pub(in super::super) fn of(
        ssa: &HLSSA,
        fid: FunctionId,
        reachable_blocks: &[BlockId],
        type_info: &TypeInfo,
        limb_config: &LimbConfig,
    ) -> Self {
        let function = ssa.get_function(fid);
        let analysis = Analysis {
            ssa,
            types: type_info.get_function(fid),
            limb_config,
        };
        let (mut known_ranges, candidate_vals) =
            analysis.analyse_deferment(function, reachable_blocks);
        let (deferred_vals, canonical, deferred_products) =
            analysis.finalise_deferred(function, reachable_blocks, &known_ranges, &candidate_vals);
        // A candidate left canonical is ranged as its combinations, not as its limbs.
        known_ranges
            .retain(|value, _| deferred_vals.contains(value) || !candidate_vals.contains(value));
        let dual_use_vals = canonical.intersection(&deferred_vals).copied().collect();
        DefermentInfo {
            known_ranges,
            deferred_vals,
            dual_use_vals,
            deferred_products,
        }
    }

    /// The range of each limb of a deferred value, or [`None`] where `value` is not deferred.
    pub(super) fn deferred_ranges(&self, value: ValueId) -> Option<&[LimbRange]> {
        self.ranges(value)
            .filter(|_| self.deferred_vals.contains(&value))
    }

    /// The known range of each limb of a value held only as canonical limbs.
    pub(super) fn canonical_ranges(&self, value: ValueId) -> Option<&[LimbRange]> {
        self.ranges(value)
            .filter(|_| !self.deferred_vals.contains(&value))
    }

    fn ranges(&self, value: ValueId) -> Option<&[LimbRange]> {
        self.known_ranges.get(&value).map(Vec::as_slice)
    }

    /// Whether `consumer` reads its deferred operands as combinations.
    pub(super) fn accepts(&self, consumer: ValueId) -> bool {
        self.deferred_products.contains(&consumer)
    }
}

/// What the analysis reads.
struct Analysis<'s> {
    ssa: &'s HLSSA,
    types: &'s FunctionTypeInfo,
    limb_config: &'s LimbConfig,
}

impl Analysis<'_> {
    /// The range of each limb of every deferred value, every widened one and every product, and
    /// the values whose ranges prove they fit, forward over `reachable_blocks`.
    fn analyse_deferment(
        &self,
        function: &HLFunction,
        reachable_blocks: &[BlockId],
    ) -> (HashMap<ValueId, Vec<LimbRange>>, HashSet<ValueId>) {
        let mut known_ranges = HashMap::default();
        let mut deferred_values = HashSet::default();
        for bid in reachable_blocks {
            for op in function.get_block(*bid).get_instructions() {
                if let Some(result) = self.deferred_result(op, &known_ranges, &deferred_values) {
                    deferred_values.insert(result);
                }
                if let Some((result, limbs)) =
                    self.result_ranges(op, &known_ranges, &deferred_values)
                {
                    known_ranges.insert(result, limbs);
                }
            }
        }
        (known_ranges, deferred_values)
    }

    /// Sort which candidates for deferment stay deferred and which of them become canonical.
    ///
    /// A deferred candidate will be placed in canonical list if it is needed as canonical value, due to
    /// 1) being read from a non-accepting operation
    /// 2) being used as a terminator
    /// 3) being an operand of another candidate that nothing reads as deferred
    /// 4) being the source of a widening cast result that is read as canonical.
    ///
    /// A deferred candidate that is never read as deferred will be removed from the deferred value list.
    fn finalise_deferred(
        &self,
        function: &HLFunction,
        reachable_blocks: &[BlockId],
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
        possibly_deferred_values: &HashSet<ValueId>,
    ) -> (HashSet<ValueId>, HashSet<ValueId>, HashSet<ValueId>) {
        let mut finalised_deferred_values = HashSet::default();
        let mut read_as_deferred = HashSet::default();
        let mut read_as_canonical = HashSet::default();
        let mut deferred_products = HashSet::default();
        for bid in reachable_blocks.iter().rev() {
            let block = function.get_block(*bid);
            let read: Vec<ValueId> = match block.get_terminator() {
                Some(Terminator::Jmp(_, args)) => args.clone(),
                Some(Terminator::JmpIf(condition, ..)) => vec![*condition],
                Some(Terminator::Return(values)) => values.clone(),
                None => vec![],
            };
            read_as_canonical.extend(
                read.into_iter()
                    .filter(|value| possibly_deferred_values.contains(value)),
            );

            for op in block.get_instructions().rev() {
                let inputs: Vec<ValueId> = op
                    .get_inputs()
                    .copied()
                    .filter(|value| possibly_deferred_values.contains(value))
                    .collect();
                if let Some(&result) = op
                    .get_results()
                    .find(|value| possibly_deferred_values.contains(*value))
                {
                    if !read_as_deferred.contains(&result) {
                        read_as_canonical.extend(inputs);
                        continue;
                    }
                    finalised_deferred_values.insert(result);
                    if matches!(op, OpCode::Cast { .. }) && read_as_canonical.contains(&result) {
                        read_as_canonical.extend(inputs.iter().copied());
                    }
                    read_as_deferred.extend(inputs);
                    continue;
                }
                if inputs.is_empty() {
                    continue;
                }
                match self.accepting_operation(op, ranges, possibly_deferred_values) {
                    Some(consumer) => {
                        deferred_products.insert(consumer);
                        read_as_deferred.extend(inputs);
                    }
                    None => read_as_canonical.extend(inputs),
                }
            }
        }

        (
            finalised_deferred_values,
            read_as_canonical,
            deferred_products,
        )
    }

    /// Where `op` is a deferrable sum, difference or widening that is deferred, its result.
    fn deferred_result(
        &self,
        op: &OpCode,
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
        deferred: &HashSet<ValueId>,
    ) -> Option<ValueId> {
        if let Some((result, bits, limbs)) = self.sum_ranges(op, ranges) {
            let layout = self.layout(bits);
            let one = UnsignedProduct::one(layout).ranges;
            let is_deferred = self.fits(&limbs, bits)
                && UnsignedProduct::admits(layout, self.limb_config.injective_bits(), limbs, one);
            return is_deferred.then_some(result);
        }
        let (result, value, ..) = self.widening(op)?;
        deferred.contains(&value).then_some(result)
    }

    /// The range of each limb of `op`'s result, where `op` is a deferred sum or difference, a
    /// widening, or a wide unsigned product.
    fn result_ranges(
        &self,
        op: &OpCode,
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
        deferred: &HashSet<ValueId>,
    ) -> Option<(ValueId, Vec<LimbRange>)> {
        if let Some((result, _, limbs)) = self.sum_ranges(op, ranges) {
            return deferred.contains(&result).then_some((result, limbs));
        }
        if let Some((result, value, source_width, dest_width)) = self.widening(op) {
            let mut limbs = self.ranges_of(ranges, value, source_width);
            limbs.resize(
                self.layout(dest_width).num_limbs(),
                LimbRange::point(BigInt::zero()),
            );
            return Some((result, limbs));
        }
        let Operands { bits, lhs, rhs } = multiplied(op, self.types, self.limb_config.field())?;
        let OpCode::BinaryArithOp {
            kind: BinaryArithOpKind::UMul,
            result,
            ..
        } = unguarded(op)
        else {
            return None;
        };
        self.width_of_wide_value(*result)?;
        let largest =
            |value| unsigned_bound(self.factor(self.ranges_of(ranges, value, bits)).largest());
        let max = (largest(lhs) * largest(rhs)).min((BigUint::one() << bits) - 1u8);
        Some((*result, LimbRange::below(&max, self.layout(bits))))
    }

    /// Where `op` is a wide sum or difference, its result, its width and the ranges of its limbs.
    fn sum_ranges(
        &self,
        op: &OpCode,
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
    ) -> Option<(ValueId, usize, Vec<LimbRange>)> {
        let OpCode::BinaryArithOp {
            kind: kind @ (BinaryArithOpKind::UAdd | BinaryArithOpKind::USub),
            result,
            lhs,
            rhs,
        } = op
        else {
            return None;
        };
        let result_width = self.width_of_wide_value(*result)?;
        let polarity = match kind {
            BinaryArithOpKind::UAdd => Polarity::Positive,
            _ => Polarity::Negative,
        };
        let limbs = self
            .ranges_of(ranges, *lhs, result_width)
            .iter()
            .zip(self.ranges_of(ranges, *rhs, result_width))
            .map(|(lhs, rhs)| lhs.plus(&rhs.with_polarity(polarity)))
            .collect();
        Some((*result, result_width, limbs))
    }

    /// Where `op` widens a wide value, its result, its source, and the widths from and to.
    fn widening(&self, op: &OpCode) -> Option<(ValueId, ValueId, usize, usize)> {
        let OpCode::Cast {
            result,
            value,
            target: CastTarget::Int(_),
        } = op
        else {
            return None;
        };
        let dest_width = self.width_of_wide_value(*result)?;
        let source_width = self
            .width_of_wide_value(*value)
            .filter(|from| *from <= dest_width)?;
        Some((*result, *value, source_width, dest_width))
    }

    /// How a value of `bits` is cut.
    fn layout(&self, bits: usize) -> LimbLayout {
        LimbLayout::new(bits, self.limb_config.limb_bits())
    }

    /// A value whose limbs take `ranges`, as a factor, which sums them.
    fn factor(&self, ranges: Vec<LimbRange>) -> Factor {
        let bits = ranges.len() * self.limb_config.limb_bits();
        Factor::full(self.layout(bits)).with_ranges(ranges)
    }

    /// The consumer's result where `op` is an operation that can be admitted given its operands' known
    /// ranges.
    fn accepting_operation(
        &self,
        op: &OpCode,
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
        candidates: &HashSet<ValueId>,
    ) -> Option<ValueId> {
        let field = self.limb_config.field();
        let injective = self.limb_config.injective_bits();
        let limbs = |value, bits| self.ranges_of(ranges, value, bits);
        if let Some(Operands { bits, lhs, rhs }) = multiplied(op, self.types, field) {
            let OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UMul,
                result,
                ..
            } = unguarded(op)
            else {
                return None;
            };
            let layout = self.layout(bits);
            return UnsignedProduct::admits(layout, injective, limbs(lhs, bits), limbs(rhs, bits))
                .then_some(*result);
        }
        if let Some(Operands { bits, lhs, rhs }) = divided(op, self.types, field) {
            let OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UDiv | BinaryArithOpKind::URem,
                result,
                ..
            } = unguarded(op)
            else {
                return None;
            };
            if candidates.contains(&rhs) {
                return None;
            }
            let layout = self.layout(bits);
            return EuclideanDivision::admits(
                layout,
                injective,
                limbs(lhs, bits),
                limbs(rhs, bits),
            )
            .then_some(*result);
        }
        let (bits, shape) = modular_expression(op, self.types, field)?;
        let OpCode::ModularExpression {
            result,
            products,
            linear,
            modulus,
        } = unguarded(op)
        else {
            ice_unreachable!("`modular_expression` matches only a modular expression");
        };
        if candidates.contains(modulus) {
            return None;
        }
        let products = products
            .iter()
            .map(|&(lhs, rhs)| (limbs(lhs, bits), limbs(rhs, bits)))
            .collect();
        let linear = linear.iter().map(|&value| limbs(value, bits)).collect();
        shape
            .admits(
                self.layout(bits),
                injective,
                products,
                linear,
                limbs(*modulus, bits),
            )
            .then_some(*result)
    }

    /// The width of a value held as limbs.
    fn width_of_wide_value(&self, value: ValueId) -> Option<usize> {
        wide_witness_width(self.types.get_value_type(value), self.limb_config.field())
    }

    /// Whether a value with limbs in `ranges` is in `[0, 2^bits)`.
    fn fits(&self, ranges: &[LimbRange], bits: usize) -> bool {
        let value = self.factor(ranges.to_vec());
        !value.smallest().is_negative() && value.largest() < BigInt::one() << bits
    }

    /// The per-limb ranges of a value.
    fn ranges_of(
        &self,
        ranges: &HashMap<ValueId, Vec<LimbRange>>,
        value: ValueId,
        bits: usize,
    ) -> Vec<LimbRange> {
        match ranges.get(&value) {
            Some(ranges) => ranges.clone(),
            None => self.default_ranges(value, bits),
        }
    }

    /// A value's default per-limb ranges.
    fn default_ranges(&self, value: ValueId, bits: usize) -> Vec<LimbRange> {
        let layout = self.layout(bits);
        match self.ssa.get_const(value).as_deref() {
            Some(Constant::Int(pattern)) => Factor::constant(layout, pattern).ranges,
            _ => Factor::full(layout).ranges,
        }
    }
}

impl Rewriter<'_, '_> {
    /// A deferred sum, difference or widening.
    pub(super) fn lower_deferred(&mut self, op: &OpCode) -> bool {
        let (result, limbs) = match op {
            OpCode::BinaryArithOp {
                kind,
                result,
                lhs,
                rhs,
            } if self.deferment_info.deferred_ranges(*result).is_some() => {
                let bits = self.deferred_width(*result);
                let count = limb_widths(bits, self.limb_bits()).len();
                let lhs = self.combination_limbs(*lhs, bits, count);
                let rhs = self.combination_limbs(*rhs, bits, count);
                let limbs = (lhs.into_iter().zip(rhs))
                    .map(|((lhs, lhs_witnessed), (rhs, rhs_witnessed))| {
                        (
                            self.field_op(*kind, lhs, rhs),
                            lhs_witnessed || rhs_witnessed,
                        )
                    })
                    .collect();
                (*result, limbs)
            }
            OpCode::Cast { result, value, .. }
                if self.deferment_info.deferred_ranges(*result).is_some() =>
            {
                let from = self.deferred_width(*value);
                let to = self.deferred_width(*result);
                let count = limb_widths(from, self.limb_bits()).len();
                let mut limbs = self.combination_limbs(*value, from, count);
                let zero = self.field_const(self.field().zero());
                limbs.resize(limb_widths(to, self.limb_bits()).len(), (zero, false));
                (*result, limbs)
            }
            _ => return false,
        };
        self.combinations.insert(result, limbs);
        if self.deferment_info.dual_use_vals.contains(&result) {
            match op {
                OpCode::Cast {
                    result,
                    value,
                    target,
                } => self.lower_cast(*result, *value, target),
                _ => self.normalise(result),
            }
        }
        true
    }

    fn deferred_width(&self, value: ValueId) -> usize {
        self.wide_width(value)
            .unwrap_or_else(|| ice!("a deferred value is held as limbs"))
    }

    /// The limbs of an operand of a deferred value as field elements, each with whether it is
    /// witnessed.
    fn combination_limbs(
        &mut self,
        value: ValueId,
        bits: usize,
        count: usize,
    ) -> Vec<(ValueId, bool)> {
        if let Some(limbs) = self.combinations.get(&value) {
            return limbs.clone();
        }
        self.chain_limbs(value, bits, count)
            .into_iter()
            .map(|(limb, witnessed)| match self.known(limb) {
                Some(pattern) => (self.limb_const(&pattern), false),
                None => (self.cast(limb, CastTarget::Field), witnessed),
            })
            .collect()
    }

    /// A deferred value's twin: its canonical limbs, witnessed and range-checked, and held to its
    /// combinations by `a·1 = c`.
    fn normalise(&mut self, result: ValueId) {
        let bits = self.deferred_width(result);
        let widths = limb_widths(bits, self.limb_bits());
        let a = self.operand_factor(result, bits, true);
        let one = UnsignedProduct::one(LimbLayout::new(bits, self.limb_bits()));
        let answer = self.witnessed_product(&a, &one, bits, None);
        self.deliver(result, answer, &widths, bits, None);
    }
}

#[cfg(test)]
mod tests {
    use super::DefermentInfo;
    use crate::compiler::{
        analysis::{flow_analysis::FlowAnalysis, types::Types},
        passes::wide_witness_ints::{
            limb_config::LimbConfig,
            test_utils::{
                FIELDS, limbed_widths, program_multiplying_differences, program_reducing_difference,
            },
        },
        ssa::{
            BlockId, Located, SourceLocation,
            hlssa::{
                BinaryArithOpKind, CastTarget, HLSSA, OpCode, Type,
                builder::{HLEmitter, HLSSABuilder},
            },
        },
    };
    use mavros_artifacts::FieldConfig;
    use mavros_int_semantics::IntBits;
    use num_bigint::BigUint;
    use num_traits::One;

    /// The shapes of `main` in `ssa`, at the limb the pass would cut it at.
    fn shapes(ssa: &HLSSA) -> DefermentInfo {
        let flow = FlowAnalysis::run(ssa);
        let types = Types::new().run(ssa, &flow);
        let main = ssa.get_unique_entrypoint_id();
        let reachable: Vec<BlockId> = flow
            .get_function_cfg(main)
            .get_domination_pre_order()
            .collect();
        let limb_config = LimbConfig::of(ssa, &types, &flow, ssa.field().witness_limb_bits());
        DefermentInfo::of(ssa, main, &reachable, &types, &limb_config)
    }

    /// `(c − x)·(c − y)` at `2·half + 1` bits, with `x` and `y` of `half` bits.
    fn differences(field: FieldConfig, c: &BigUint, twin: bool) -> DefermentInfo {
        let half = limbed_widths(field)[0];
        let difference = twin.then_some(c);
        let ssa = program_multiplying_differences(
            field,
            (half, 2 * half + 1),
            c,
            false,
            (None, difference),
        );
        shapes(&ssa)
    }

    /// `2^half − x` cannot borrow, so both differences are deferred and the product reads them.
    #[test]
    fn differences_that_cannot_borrow_are_read_by_their_product() {
        for field in FIELDS {
            let id = field.id();
            let c = BigUint::one() << limbed_widths(field)[0];
            let shapes = differences(field, &c, false);
            assert_eq!(
                shapes.deferred_vals.len(),
                2,
                "{id:?}: both differences deferred"
            );
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the product reads them"
            );
            assert!(
                shapes.dual_use_vals.is_empty(),
                "{id:?}: nothing needs them canonical"
            );
        }
    }

    /// A use that needs a deferred value canonical normalises by pinning to a normal value
    /// lowers as deferred.
    #[test]
    fn a_use_that_needs_canonical_limbs_gives_a_twin() {
        for field in FIELDS {
            let id = field.id();
            let c = BigUint::one() << limbed_widths(field)[0];
            let shapes = differences(field, &c, true);
            assert_eq!(
                shapes.deferred_vals.len(),
                2,
                "{id:?}: both differences deferred"
            );
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the product reads them"
            );
            assert_eq!(shapes.dual_use_vals.len(), 1, "{id:?}: one twin, for `a`");
        }
    }

    /// `(x·y + x)·y`, at a width that holds it, with `x` and `y` of `half` bits widened to it. The
    /// product's bound keeps the sum from overflowing, so the sum is deferred for the second
    /// product to read.
    #[test]
    fn a_sum_of_a_bounded_product_is_deferred() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let bits = 3 * half + 2;
            let mut ssa = HLSSA::with_main(field, "main".to_string());
            let main = ssa.get_unique_entrypoint_id();
            let mut widened_y = None;
            HLSSABuilder::new(&mut ssa).modify_function(main, |builder| {
                builder
                    .function
                    .add_return_type(Type::witness_of(Type::int(bits)));
                let entry = builder.function.get_entry_id();
                let mut emitter = builder
                    .block(entry)
                    .with_source_location(SourceLocation::synthetic("bounded"));
                let [x, y] = [(); 2].map(|_| {
                    let narrow = emitter.add_parameter(Type::witness_of(Type::int(half)));
                    emitter.cast_to(CastTarget::Int(bits), narrow)
                });
                widened_y = Some(y);
                let product = emitter.umul(x, y);
                let sum = emitter.uadd(product, x);
                let result = emitter.umul(sum, y);
                emitter.terminate_return(vec![result]);
            });
            let shapes = shapes(&ssa);
            assert_eq!(shapes.deferred_vals.len(), 1, "{id:?}: the sum is deferred");
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the second product reads it"
            );
            assert!(
                shapes.dual_use_vals.is_empty(),
                "{id:?}: nothing needs it canonical"
            );
            let y = widened_y.expect("built");
            assert!(
                shapes
                    .canonical_ranges(y)
                    .and_then(<[_]>::last)
                    .is_some_and(|limb| limb.is_zero()),
                "{id:?}: the limbs above `y`'s source are zero"
            );
        }
    }

    /// `((x + 2p) − y) % p` cannot borrow, so both sums are deferred and the remainder's division
    /// reads them as its dividend.
    #[test]
    fn a_deferred_dividend_is_read_by_its_division() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let p = (BigUint::one() << half) - 1u8;
            let ssa = program_reducing_difference(field, (half, half + 2), &p, false, None);
            let shapes = shapes(&ssa);
            assert_eq!(shapes.deferred_vals.len(), 2, "{id:?}: both sums deferred");
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the division reads them"
            );
            assert!(
                shapes.dual_use_vals.is_empty(),
                "{id:?}: nothing needs them canonical"
            );
        }
    }

    /// The same division under a guard still reads the deferred sums as its dividend.
    #[test]
    fn a_guarded_division_reads_a_deferred_dividend() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let p = (BigUint::one() << half) - 1u8;
            let mut ssa = program_reducing_difference(field, (half, half + 2), &p, false, None);
            let main = ssa.get_unique_entrypoint_id();
            let condition = ssa.fresh_value();
            let entry = ssa.get_function_mut(main).get_entry_mut();
            entry.push_parameter(condition, Type::witness_of(Type::int(1)));
            let instructions: Vec<_> = entry
                .take_instructions()
                .into_iter()
                .map(|op| match op.as_ref() {
                    OpCode::BinaryArithOp {
                        kind: BinaryArithOpKind::URem,
                        ..
                    } => Located::new(
                        OpCode::Guard {
                            condition,
                            inner: Box::new(op.as_ref().clone()),
                        },
                        op.location().clone(),
                    ),
                    _ => op,
                })
                .collect();
            entry.put_instructions(instructions);
            let shapes = shapes(&ssa);
            assert_eq!(shapes.deferred_vals.len(), 2, "{id:?}: both sums deferred");
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the guarded division reads them"
            );
            assert!(
                shapes.dual_use_vals.is_empty(),
                "{id:?}: nothing needs them canonical"
            );
        }
    }

    /// `mod_expr((c − x)·(c − y) + (c − x); m)` reads both differences as combinations, in its
    /// product and as its linear term.
    #[test]
    fn a_modular_expression_reads_deferred_products_and_linear_terms() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let bits = 2 * half + 2;
            let c = BigUint::one() << half;
            let mut ssa = HLSSA::with_main(field, "main".to_string());
            let main = ssa.get_unique_entrypoint_id();
            HLSSABuilder::new(&mut ssa).modify_function(main, |builder| {
                builder
                    .function
                    .add_return_type(Type::witness_of(Type::int(bits)));
                let entry = builder.function.get_entry_id();
                let mut emitter = builder
                    .block(entry)
                    .with_source_location(SourceLocation::synthetic("expression"));
                let [a, d] = [(); 2].map(|_| {
                    let narrow = emitter.add_parameter(Type::witness_of(Type::int(half)));
                    let wide = emitter.cast_to(CastTarget::Int(bits), narrow);
                    let c = emitter.int_const(IntBits::from_biguint(bits, &c));
                    emitter.usub(c, wide)
                });
                let modulus = emitter.int_const(IntBits::from_biguint(bits, &(&c - 3u8)));
                let result = emitter.fresh_value();
                emitter.emit(OpCode::ModularExpression {
                    result,
                    products: vec![(a, d)],
                    linear: vec![a],
                    modulus,
                });
                emitter.terminate_return(vec![result]);
            });
            let shapes = shapes(&ssa);
            assert_eq!(
                shapes.deferred_vals.len(),
                2,
                "{id:?}: both differences deferred"
            );
            assert_eq!(
                shapes.deferred_products.len(),
                1,
                "{id:?}: the expression reads them"
            );
            assert!(
                shapes.dual_use_vals.is_empty(),
                "{id:?}: nothing needs them canonical"
            );
        }
    }

    /// `4 − x` can borrow, so difference is not deferred and nothing reads combinations.
    #[test]
    fn a_difference_that_can_borrow_is_not_deferred() {
        for field in FIELDS {
            let id = field.id();
            let shapes = differences(field, &BigUint::from(4u8), false);
            assert!(shapes.deferred_vals.is_empty(), "{id:?}: nothing deferred");
            assert!(
                shapes.deferred_products.is_empty(),
                "{id:?}: nothing reads combinations"
            );
        }
    }
}
