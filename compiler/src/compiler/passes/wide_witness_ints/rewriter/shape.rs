use super::{
    Operands,
    combination::Combination,
    division::{divided, division_terms},
    identity::{Bounds, IntegerRange, LimbLayout, Polarity},
    lower::unguarded,
    modular_expression::{ModularExpression, modular_expression, modular_terms, zero_remainders},
    product::{multiplied, product_terms},
    terms::{Reads, Terms},
};
use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::{
            types::{FunctionTypeInfo, TypeInfo},
            value_range_analysis::{FunctionValueRanges, Interval, ValueRange},
        },
        passes::wide_witness_ints::{limb_config::LimbConfig, types::int_width},
        ssa::{
            BlockId, FunctionId, Instruction, Terminator, ValueId,
            hlssa::{BinaryArithOpKind, CastTarget, HLFunction, HLSSA, OpCode},
        },
    },
};
use num_bigint::BigInt;
use num_traits::Zero;

/// Information regarding the deferment of normalising wide integers.
pub(in super::super) struct DefermentInfo {
    /// How every deferred value is held.
    shapes: HashMap<ValueId, Shape>,

    /// The range of every value of the function.
    ranges: FunctionValueRanges,

    /// The limb every value is cut at.
    limb_bits: usize,

    /// The deferred values a use reads as canonical limbs.
    dual_use_vals: HashSet<ValueId>,

    /// Products that have deferred operands.
    deferred_products: HashSet<ValueId>,

    /// The remainders of reduction by a constant other than zero whose every use asserts that they are zero.
    zero_remainders: HashSet<ValueId>,
}

/// How a deferred value is held: i.e the signed sum of its operands.
#[derive(Clone)]
pub(super) struct Shape {
    /// The operands and the polarity added linear terms.
    pub(super) linear: Vec<(Polarity, ValueId)>,

    /// The non-linear terms of the representation
    pub(super) products: Vec<(Polarity, ValueId, ValueId)>,

    /// The range of each limb of the sum of `linear`.
    pub(super) linear_limb_ranges: Vec<IntegerRange>,

    /// How a deferred value's canonical twin is produced, when needed.
    pub(super) twin: Twin,
}

impl Shape {
    pub(super) fn carries_products(&self) -> bool {
        !self.products.is_empty()
    }
}

/// How a deferred value's canonical limbs are produced.
#[derive(Clone, Copy)]
pub(super) enum Twin {
    /// Witnessed, and held to its terms via the identity.
    Combined,

    /// The canonical limbs of the value it widens, padded with zeros, which costs nothing.
    Padded(ValueId),
}

/// What an operation does with one of its inputs, for [`Analysis::scan_uses`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// Sums it, or takes a difference with it on either side.
    LinearOp(ValueId),
    /// Widens it to the result.
    Widened(ValueId),
    /// Divides it by a divisor, for its quotient or its remainder.
    Divided,
    Other,
}

/// Every use of a value in a function.
pub(super) struct Uses<'f> {
    /// Every instruction of the reachable blocks, in dominance order.
    pub(super) ops: Vec<&'f OpCode>,

    /// The indices into [`Self::ops`] of the instructions that read a value.
    by_value: HashMap<ValueId, Vec<usize>>,

    /// The values any terminator reads.
    pub(super) read_by_a_terminator: HashSet<ValueId>,
}

impl<'f> Uses<'f> {
    fn of(function: &'f HLFunction, reachable_blocks: &[BlockId]) -> Self {
        let mut uses = Uses {
            ops: vec![],
            by_value: HashMap::default(),
            read_by_a_terminator: HashSet::default(),
        };
        for bid in reachable_blocks {
            let block = function.get_block(*bid);
            for op in block.get_instructions() {
                let index = uses.ops.len();
                uses.ops.push(op);
                for input in op.get_inputs() {
                    uses.by_value.entry(*input).or_default().push(index);
                }
            }
            match block.get_terminator() {
                Some(Terminator::Jmp(_, args) | Terminator::Return(args)) => {
                    uses.read_by_a_terminator.extend(args.iter().copied());
                }
                Some(Terminator::JmpIf(condition, ..)) => {
                    uses.read_by_a_terminator.insert(*condition);
                }
                None => {}
            }
        }
        uses
    }

    /// Th operation indices that read `value`.
    pub(super) fn ops_reading(&self, value: ValueId) -> &[usize] {
        self.by_value.get(&value).map_or(&[], Vec::as_slice)
    }

    /// Whether anything reads `value`.
    pub(super) fn any(&self, value: ValueId) -> bool {
        self.read_by_a_terminator.contains(&value) || !self.ops_reading(value).is_empty()
    }
}

impl DefermentInfo {
    /// The shapes of `fid`'s values, from its `reachable` blocks in dominance order.
    pub(in super::super) fn of(
        ssa: &HLSSA,
        fid: FunctionId,
        reachable_blocks: &[BlockId],
        type_info: &TypeInfo,
        limb_config: &LimbConfig,
        ranges: FunctionValueRanges,
    ) -> Self {
        let uses = Uses::of(ssa.get_function(fid), reachable_blocks);
        let zero_remainders = zero_remainders(ssa, &uses);
        let mut analysis = Analysis {
            types: type_info.get_function(fid),
            limb_config,
            uses,
            ranges: &ranges,
            reduced_only: HashSet::default(),
            zero_remainders,
        };
        analysis.scan_uses();

        let mut shapes = analysis.analyse_deferment();
        let (deferred_vals, dual_use_vals, deferred_products) = analysis.finalise_deferred(&shapes);
        shapes.retain(|value, _| deferred_vals.contains(value));
        let zero_remainders = analysis.zero_remainders;
        DefermentInfo {
            shapes,
            ranges,
            limb_bits: limb_config.limb_bits(),
            dual_use_vals,
            deferred_products,
            zero_remainders,
        }
    }

    /// How `value` is held where it is deferred.
    pub(super) fn shape(&self, value: ValueId) -> Option<&Shape> {
        self.shapes.get(&value)
    }

    /// Whether the value is a remainder of a non-zero constant modulus reduction,
    /// and is only used as asserted to be zero.
    pub(super) fn is_zero_remainder(&self, remainder: ValueId) -> bool {
        self.zero_remainders.contains(&remainder)
    }

    /// The known range of each limb of a value of `bits` held only as canonical limbs: what its
    /// whole bounds.
    /// Returns [`None`] where `value` is deferred.
    pub(super) fn canonical_ranges(
        &self,
        value: ValueId,
        bits: usize,
    ) -> Option<Vec<IntegerRange>> {
        if self.shapes.contains_key(&value) {
            return None;
        }
        let layout = LimbLayout::new(bits, self.limb_bits);
        Some(IntegerRange::within(
            &whole_range(&self.ranges.get(value), bits),
            layout,
        ))
    }

    /// Whether `consumer` reads its deferred operands as combinations.
    pub(super) fn accepts(&self, consumer: ValueId) -> bool {
        self.deferred_products.contains(&consumer)
    }

    /// Whether some use reads the deferred `value` as canonical limbs too.
    pub(super) fn is_dual_use(&self, value: ValueId) -> bool {
        self.dual_use_vals.contains(&value)
    }
}

/// What the analysis reads.
struct Analysis<'s> {
    types: &'s FunctionTypeInfo,
    limb_config: &'s LimbConfig,

    /// Every use of every value of the function.
    uses: Uses<'s>,

    /// The range of every value of the function.
    ranges: &'s FunctionValueRanges,

    /// The values whose every use is on the path to a reduced value.
    reduced_only: HashSet<ValueId>,

    /// The remainders whose `r` is the constant zero, from [`zero_remainders`].
    zero_remainders: HashSet<ValueId>,
}

impl Analysis<'_> {
    /// [`Self::reduced_only`], from every value's uses.
    fn scan_uses(&mut self) {
        let mut reduced_only = HashMap::default();
        for index in 0..self.uses.ops.len() {
            let op = self.uses.ops[index];
            for &result in op.get_results() {
                if self.is_reduced_only(result, &mut reduced_only) {
                    self.reduced_only.insert(result);
                }
            }
        }
    }

    /// Whether every use of `value` lies on the path towards a reduction.
    fn is_reduced_only(&self, value: ValueId, memo: &mut HashMap<ValueId, bool>) -> bool {
        if let Some(&known) = memo.get(&value) {
            return known;
        }
        let reduced = self.uses.any(value)
            && !self.uses.read_by_a_terminator.contains(&value)
            && (self.uses.ops_reading(value).iter()).all(|&index| {
                match self.use_of(self.uses.ops[index], value) {
                    Use::LinearOp(result) | Use::Widened(result) => {
                        self.is_reduced_only(result, memo)
                    }
                    Use::Divided => true,
                    Use::Other => false,
                }
            });
        memo.insert(value, reduced);
        reduced
    }

    /// What `op` does with `input`, for [`Self::scan_uses`].
    fn use_of(&self, op: &OpCode, input: ValueId) -> Use {
        if let Some((result, ..)) = self.widening(op) {
            return Use::Widened(result);
        }
        match op {
            OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UAdd,
                result,
                ..
            } => Use::LinearOp(*result),
            OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::USub,
                result,
                lhs,
                rhs,
            } if *lhs != *rhs => Use::LinearOp(*result),
            OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UDiv | BinaryArithOpKind::URem,
                lhs,
                rhs,
                ..
            } if *lhs == input && *rhs != input => Use::Divided,
            _ => Use::Other,
        }
    }

    /// Whether the whole value `op` computes, where `op` is an integer sum, difference, unsigned
    /// product or widening, stays within its width.
    fn computes_within(&self, op: &OpCode) -> bool {
        if self.widening(op).is_some() {
            return true;
        }
        let OpCode::BinaryArithOp {
            kind,
            result,
            lhs,
            rhs,
        } = op
        else {
            return false;
        };
        let Some(bits) = self.types.get_value_type(*result).int_width() else {
            return false;
        };
        let (lhs, rhs) = (self.ranges.get(*lhs), self.ranges.get(*rhs));
        let (lhs, rhs) = (lhs.unsigned(), rhs.unsigned());
        let result_interval = match kind {
            BinaryArithOpKind::UAdd => lhs.add(rhs),
            BinaryArithOpKind::USub => lhs.sub(rhs),
            BinaryArithOpKind::UMul => lhs.mul(rhs),
            _ => return false,
        };
        result_interval.proves_fits_in_unsigned_bits(bits)
    }

    /// The range of each limb of `value` read at `bits`.
    fn limb_ranges(
        &self,
        shapes: &HashMap<ValueId, Shape>,
        value: ValueId,
        bits: usize,
    ) -> Vec<IntegerRange> {
        let layout = self.limb_config.layout(bits);
        match shapes.get(&value) {
            Some(shape) => {
                let mut limbs = shape.linear_limb_ranges.clone();
                limbs.resize(layout.num_limbs(), IntegerRange::point(BigInt::zero()));
                limbs
            }
            None => IntegerRange::within(&whole_range(&self.ranges.get(value), bits), layout),
        }
    }

    /// The products among the terms of `value`, where `value` is a candidate for deferment.
    fn signed_products(
        &self,
        shapes: &HashMap<ValueId, Shape>,
        value: ValueId,
        sign: Polarity,
    ) -> Vec<(Polarity, ValueId, ValueId)> {
        let adjust_sign = |polarity: Polarity| match sign {
            Polarity::Positive => polarity,
            Polarity::Negative => polarity.flipped(),
        };
        (shapes.get(&value).into_iter())
            .flat_map(|shape| shape.products.iter())
            .map(|&(polarity, lhs, rhs)| (adjust_sign(polarity), lhs, rhs))
            .collect()
    }

    /// Produce the shape for a value of `bits` held as the signed sum of `linear` and `products`,
    /// its twin produced as `twin`.
    /// Returns [`None`] where a product's limbs spill past the layout, whose columns are all the
    /// identity certifies.
    fn shape(
        &self,
        shapes: &HashMap<ValueId, Shape>,
        linear: Vec<(Polarity, ValueId)>,
        products: Vec<(Polarity, ValueId, ValueId)>,
        bits: usize,
        twin: Twin,
    ) -> Option<Shape> {
        let num_limbs = self.limb_config.layout(bits).num_limbs();
        for &(_, lhs, rhs) in &products {
            IntegerRange::product(
                &self.limb_ranges(shapes, lhs, bits),
                &self.limb_ranges(shapes, rhs, bits),
                num_limbs,
            )?;
        }
        let mut linear_limbs = vec![IntegerRange::point(BigInt::zero()); num_limbs];
        for &(sign, operand) in &linear {
            for (limb, range) in linear_limbs
                .iter_mut()
                .zip(self.limb_ranges(shapes, operand, bits))
            {
                *limb = limb.plus(&range.with_polarity(sign));
            }
        }
        Some(Shape {
            linear,
            products,
            linear_limb_ranges: linear_limbs,
            twin,
        })
    }

    /// How every candidate for deferment is held.
    fn analyse_deferment(&self) -> HashMap<ValueId, Shape> {
        let mut shapes = HashMap::default();
        for &op in &self.uses.ops {
            if let Some((result, shape)) = self.deferred(op, &shapes) {
                shapes.insert(result, shape);
            }
        }
        shapes
    }

    /// Where `op` can be deferred, its result and shape.
    fn deferred(&self, op: &OpCode, shapes: &HashMap<ValueId, Shape>) -> Option<(ValueId, Shape)> {
        let (result, bits, linear, products, twin) = self.deferred_data_of(op, shapes)?;
        let shape = self.shape(shapes, linear, products, bits, twin)?;
        // Products are read only as a dividend, so a value held with them must lead to a division.
        if shape.carries_products() && !self.reduced_only.contains(&result) {
            return None;
        }
        let admitted = self.computes_within(op) && self.twin_admits(bits, &shape, shapes);
        admitted.then_some((result, shape))
    }

    /// The deferred data of a result of `op` where it can be held deferred:
    /// its ValueId, width, summand terms, and how its twin is produced.
    #[allow(clippy::type_complexity)]
    fn deferred_data_of(
        &self,
        op: &OpCode,
        shapes: &HashMap<ValueId, Shape>,
    ) -> Option<(
        ValueId,
        usize,
        Vec<(Polarity, ValueId)>,
        Vec<(Polarity, ValueId, ValueId)>,
        Twin,
    )> {
        // A widening carries its source's terms, padded to its width.
        if let Some((result, value, _, to)) = self.widening(op) {
            shapes.get(&value)?;
            let linear = vec![(Polarity::Positive, value)];
            let products = self.signed_products(shapes, value, Polarity::Positive);
            return Some((result, to, linear, products, Twin::Padded(value)));
        }
        let OpCode::BinaryArithOp {
            kind,
            result,
            lhs,
            rhs,
        } = op
        else {
            return None;
        };
        let bits = self.wide_width(*result)?;
        let (linear, products) = match kind {
            BinaryArithOpKind::UAdd | BinaryArithOpKind::USub => {
                let sign = match kind {
                    BinaryArithOpKind::UAdd => Polarity::Positive,
                    _ => Polarity::Negative,
                };
                let products = (self
                    .signed_products(shapes, *lhs, Polarity::Positive)
                    .into_iter())
                .chain(self.signed_products(shapes, *rhs, sign))
                .collect();
                (vec![(Polarity::Positive, *lhs), (sign, *rhs)], products)
            }
            BinaryArithOpKind::UMul => {
                // A factor of an identity is linear.
                let carries_products =
                    |value| shapes.get(value).is_some_and(Shape::carries_products);
                if carries_products(lhs) || carries_products(rhs) {
                    return None;
                }
                (vec![], vec![(Polarity::Positive, *lhs, *rhs)])
            }
            _ => return None,
        };
        Some((*result, bits, linear, products, Twin::Combined))
    }

    /// Whether the field can hold the twin of a value of `bits` held as `shape`.
    fn twin_admits(&self, bits: usize, shape: &Shape, shapes: &HashMap<ValueId, Shape>) -> bool {
        let injective = self.limb_config.injective_bits();
        let terms = self.reads(shapes).terms_of_shape(bits, shape);
        Combination::admits(self.limb_config.layout(bits), injective, &terms)
    }

    /// This analysis reading operands as their bounds, candidates by their `shapes`.
    fn reads<'a>(&'a self, shapes: &'a HashMap<ValueId, Shape>) -> ShapeReader<'a> {
        ShapeReader {
            analysis: self,
            shapes,
        }
    }

    /// Which candidates for deferment are deferred, which of those are read as canonical too, and
    /// the consumers that accept their deferred operands.
    ///
    /// Every reader of a value follows its definition in dominance order, so a walk of the
    /// operations in reverse decides each candidate from readers already decided.
    fn finalise_deferred(
        &self,
        shapes: &HashMap<ValueId, Shape>,
    ) -> (HashSet<ValueId>, HashSet<ValueId>, HashSet<ValueId>) {
        let ops = &self.uses.ops;
        let candidate_of = |index: usize| {
            (ops[index].get_results().copied()).find(|result| shapes.contains_key(result))
        };
        let mut deferred = HashSet::default();
        let mut canonical = HashSet::default();
        let mut consumers = HashSet::default();
        // Whether each operation reads its deferred operands as combinations.
        let mut accepting = vec![false; ops.len()];
        for index in (0..ops.len()).rev() {
            let op = ops[index];
            let candidate = candidate_of(index);
            if let Some(value) = candidate {
                let readers = self.uses.ops_reading(value);
                // Some reader is a deferred candidate, or accepts combinations.
                let is_deferred = readers.iter().any(|&reader| {
                    accepting[reader]
                        || candidate_of(reader).is_some_and(|result| deferred.contains(&result))
                });
                if is_deferred {
                    deferred.insert(value);
                    let read_canonical = self.uses.read_by_a_terminator.contains(&value)
                        || readers.iter().any(|&reader| match candidate_of(reader) {
                            // A twin padded from this value's canonical limbs reads them.
                            Some(result) if deferred.contains(&result) => {
                                matches!(shapes[&result].twin, Twin::Padded(source) if source == value)
                                    && canonical.contains(&result)
                            }
                            _ => !accepting[reader],
                        });
                    if read_canonical {
                        canonical.insert(value);
                    }
                }
            }
            // An operation that reads a candidate and is not deferred itself is a consumer.
            let reached = op.get_inputs().any(|input| shapes.contains_key(input))
                && !candidate.is_some_and(|value| deferred.contains(&value));
            if reached && let Some(consumer) = self.accepting_operation(op, shapes) {
                accepting[index] = true;
                consumers.insert(consumer);
            }
        }
        (deferred, canonical, consumers)
    }

    /// Where `op` widens a wide value to a wide value, its result, its source, and the source
    /// and target widths.
    fn widening(&self, op: &OpCode) -> Option<(ValueId, ValueId, usize, usize)> {
        let OpCode::Cast {
            result,
            value,
            target: CastTarget::Int(_),
        } = op
        else {
            return None;
        };
        let to = self.wide_width(*result)?;
        let from = self.wide_width(*value).filter(|from| *from <= to)?;
        Some((*result, *value, from, to))
    }

    /// Return a consumer's result where `op` is an operation whose identity the field holds over its operands.
    fn accepting_operation(
        &self,
        op: &OpCode,
        shapes: &HashMap<ValueId, Shape>,
    ) -> Option<ValueId> {
        let field = self.limb_config.field();
        let injective = self.limb_config.injective_bits();
        let mut reads = self.reads(shapes);
        if let Some(Operands { bits, lhs, rhs }) = multiplied(op, self.types, field) {
            let OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UMul,
                result,
                ..
            } = unguarded(op)
            else {
                return None;
            };
            let terms = product_terms(lhs, rhs, &mut reads)?;
            let layout = self.limb_config.layout(bits);
            return Combination::admits(layout, injective, &terms).then_some(*result);
        }
        if let Some(Operands { bits, lhs, rhs }) = divided(op, self.types, field) {
            let OpCode::BinaryArithOp { kind, result, .. } = unguarded(op) else {
                return None;
            };
            let exact = self.zero_remainders.contains(result);
            let (terms, modulus) = division_terms(*kind, bits, lhs, rhs, &mut reads)?;
            let layout = self.limb_config.layout(bits);
            return ModularExpression::admits(layout, injective, &terms, &modulus, exact)
                .then_some(*result);
        }
        let (bits, _) = modular_expression(op, self.types, field)?;
        let OpCode::ModularExpression {
            result,
            products,
            linear,
            modulus,
        } = unguarded(op)
        else {
            ice_unreachable!("`modular_expression` matches only a modular expression");
        };
        let (terms, modulus) = modular_terms(products, linear, *modulus, &mut reads)?;
        ModularExpression::admits(
            self.limb_config.layout(bits),
            injective,
            &terms,
            &modulus,
            self.zero_remainders.contains(result),
        )
        .then_some(*result)
    }

    /// The width of `value` where it is held as limbs.
    fn wide_width(&self, value: ValueId) -> Option<usize> {
        self.limb_config
            .wide_width(self.types.get_value_type(value))
    }
}

/// The analysis reading operands as their bounds.
struct ShapeReader<'a> {
    analysis: &'a Analysis<'a>,
    shapes: &'a HashMap<ValueId, Shape>,
}

impl ShapeReader<'_> {
    /// The terms of a value of `bits` held as `shape`: its products over their operands' bounds,
    /// and its linear part.
    fn terms_of_shape(&mut self, bits: usize, shape: &Shape) -> Terms<Bounds> {
        let mut products = Vec::with_capacity(shape.products.len());
        for &(sign, lhs, rhs) in &shape.products {
            let mut operand = |value| {
                (self.as_factor(value))
                    .unwrap_or_else(|| ice_unreachable!("a product's operands are linear"))
            };
            products.push((sign, operand(lhs), operand(rhs)));
        }
        let layout = self.analysis.limb_config.layout(bits);
        let linear = Bounds::new(layout, shape.linear_limb_ranges.clone());
        Terms {
            products,
            linear: vec![linear],
        }
    }
}

impl Reads<Bounds> for ShapeReader<'_> {
    fn canonical(&mut self, value: ValueId) -> Option<Bounds> {
        if self.shapes.contains_key(&value) {
            return None;
        }
        let bits = int_width(self.analysis.types.get_value_type(value));
        let ranges = self.analysis.limb_ranges(self.shapes, value, bits);
        Some(Bounds::new(self.analysis.limb_config.layout(bits), ranges))
    }

    fn deferred_terms(&mut self, value: ValueId) -> Option<Terms<Bounds>> {
        let shapes = self.shapes;
        let shape = shapes.get(&value)?;
        let bits = int_width(self.analysis.types.get_value_type(value));
        Some(self.terms_of_shape(bits, shape))
    }
}

/// The range of the whole of a value of `bits` whose range is `range`: its unsigned reading within
/// its width, or all of the width where that is empty.
fn whole_range(range: &ValueRange, bits: usize) -> IntegerRange {
    let unsigned = range.unsigned().intersect(&Interval::unsigned_full(bits));
    match (unsigned.lo(), unsigned.hi()) {
        (Some(min), Some(max)) if !unsigned.is_empty() => IntegerRange {
            min: min.clone(),
            max: max.clone(),
        },
        _ => IntegerRange::full(bits),
    }
}

#[cfg(test)]
mod tests {
    use super::DefermentInfo;
    use crate::compiler::{
        analysis::{
            flow_analysis::FlowAnalysis, types::Types, value_range_analysis::ValueRangeAnalysis,
        },
        passes::wide_witness_ints::{
            limb_config::LimbConfig,
            test_utils::{
                FIELDS, limbed_widths, program_dividing_widened_product,
                program_multiplying_differences, program_reducing_difference,
                program_reducing_difference_of_product, program_reducing_widened_product,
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
    use mavros_artifacts::{FieldConfig, FieldId};
    use mavros_int_semantics::IntBits;
    use num_bigint::BigUint;
    use num_traits::One;

    /// Assert how many candidates `shapes` defers, how many consumers read them as combinations,
    /// and how many of them a use needs canonical too.
    fn assert_deferment(
        shapes: &DefermentInfo,
        id: FieldId,
        (deferred, readers, twins): (usize, usize, usize),
    ) {
        assert_eq!(
            shapes.shapes.len(),
            deferred,
            "{id:?}: {deferred} values deferred"
        );
        assert_eq!(
            shapes.deferred_products.len(),
            readers,
            "{id:?}: {readers} consumers read them"
        );
        assert_eq!(shapes.dual_use_vals.len(), twins, "{id:?}: {twins} twins");
    }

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
        let ranges = ValueRangeAnalysis::tracking_wide_ints()
            .run(ssa, &flow, &types)
            .take_function(main);
        DefermentInfo::of(ssa, main, &reachable, &types, &limb_config, ranges)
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
            assert_deferment(&shapes, id, (2, 1, 0));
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
            assert_deferment(&shapes, id, (2, 1, 1));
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
            assert_deferment(&shapes, id, (1, 1, 0));
            let y = widened_y.expect("built");
            assert!(
                shapes
                    .canonical_ranges(y, bits)
                    .is_some_and(|ranges| ranges.last().is_some_and(|limb| limb.is_zero())),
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
            assert_deferment(&shapes, id, (2, 1, 0));
        }
    }

    /// `((x·y) as int(wide)) % p`t
    /// The product should be deferred.
    #[test]
    fn a_widened_product_is_read_by_its_division() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let bits = 2 * half + 1;
            let p = (BigUint::one() << half) - 1u8;
            let ssa =
                program_reducing_widened_product(field, (half, bits, bits + half), &p, false, None);
            let shapes = shapes(&ssa);
            assert_deferment(&shapes, id, (2, 1, 0));
        }
    }

    /// `((x·y) as int(wide)) / p`
    /// The quotient fits the result, so the division reads the widened product as its dividend .
    #[test]
    fn a_widened_product_is_read_by_its_quotient() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let bits = 2 * half + 1;
            let p = (BigUint::one() << half) - 1u8;
            let answers = [(BinaryArithOpKind::UDiv, None)];
            let ssa = program_dividing_widened_product(
                field,
                (half, bits, bits + half),
                &p,
                false,
                &answers,
            );
            let shapes = shapes(&ssa);
            assert_deferment(&shapes, id, (2, 1, 0));
        }
    }

    /// Both `n / p` and `n % p` of the same widened product: both divisions read it, and neither
    /// needs its canonical limbs.
    #[test]
    fn a_widened_product_is_read_by_both_its_answers() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let bits = 2 * half + 1;
            let p = (BigUint::one() << half) - 1u8;
            let answers = [
                (BinaryArithOpKind::UDiv, None),
                (BinaryArithOpKind::URem, None),
            ];
            let ssa = program_dividing_widened_product(
                field,
                (half, bits, bits + half),
                &p,
                false,
                &answers,
            );
            let shapes = shapes(&ssa);
            assert_deferment(&shapes, id, (2, 2, 0));
        }
    }

    /// `(c − x·y) % p` with `c = 2^(2·half)`.
    /// The product is deferred, the difference holds the deferral,
    /// and the remainder's division reads the difference as its dividend.
    #[test]
    fn a_difference_of_a_product_is_read_by_its_division() {
        for field in FIELDS {
            let id = field.id();
            let half = limbed_widths(field)[0];
            let c = BigUint::one() << (2 * half);
            let p = (BigUint::one() << half) - 1u8;
            let ssa = program_reducing_difference_of_product(
                field,
                (half, 2 * half + 1),
                &c,
                &p,
                false,
                None,
            );
            let shapes = shapes(&ssa);
            assert_deferment(&shapes, id, (2, 1, 0));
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
            assert_deferment(&shapes, id, (2, 1, 0));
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
            assert_deferment(&shapes, id, (2, 1, 0));
        }
    }

    /// `4 − x` can borrow, so difference is not deferred and nothing reads combinations.
    #[test]
    fn a_difference_that_can_borrow_is_not_deferred() {
        for field in FIELDS {
            let id = field.id();
            let shapes = differences(field, &BigUint::from(4u8), false);
            assert_deferment(&shapes, id, (0, 0, 0));
        }
    }
}
