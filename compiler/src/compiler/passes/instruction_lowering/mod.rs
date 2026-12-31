mod bit_range;
mod bit_windows;
mod degree_spilling;
mod guards;
mod integer_digits;
mod pure_decompositions;
mod pure_guards;
mod side_effect_free_guards;
mod slice_insert_remove;
mod slice_pop;
mod slice_select;
mod split_witness_writes;
mod vacuous_rangechecks;
mod witness_array;
mod witness_assert;
mod witness_bitwise;
mod witness_cast;
mod witness_compare;
mod witness_field;
mod witness_integer_arith;
mod witness_memory;
mod witness_spread;

use crate::compiler::{
    analysis::{
        flow_analysis::FlowAnalysis,
        types::{FunctionTypeInfo, Types},
        value_range_analysis::{
            FunctionValueRanges, Interval, ValueRange, ValueRangeAnalysis, Width,
        },
    },
    pass_manager::{AnalysisId, AnalysisStore, Pass, PassResult},
    passes::entry_columns::EntryColumnLayout,
    ssa::{
        BlockId, ValueId,
        hlssa::{
            HLSSA, OpCode, Type, TypeExpr,
            builder::{HLBlockEmitter, HLEmitter, HLFunctionBuilder, HLSSABuilder},
        },
    },
};

use self::{
    bit_range::LowerBitRangeOps,
    bit_windows::WideBitWindows,
    degree_spilling::LowerDegreeSpillingOps,
    guards::LowerGuards,
    integer_digits::IntegerDigits,
    pure_guards::LowerPureGuards,
    side_effect_free_guards::LowerSideEffectFreeGuards,
    slice_insert_remove::{LowerSliceInsert, LowerSliceRemove},
    slice_pop::LowerSlicePop,
    slice_select::LowerSliceSelect,
    split_witness_writes::SplitWitnessWrites,
    vacuous_rangechecks::VacuousRangechecks,
    witness_array::LowerWitnessArrayOps,
    witness_assert::LowerWitnessAssertOps,
    witness_bitwise::LowerWitnessBitwiseOps,
    witness_cast::LowerWitnessNarrowingCast,
    witness_compare::LowerWitnessCompareOps,
    witness_field::LowerWitnessFieldOps,
    witness_integer_arith::LowerWitnessIntegerArithOps,
    witness_memory::LowerWitnessMemoryOps,
    witness_spread::LowerWitnessSpreadOps,
};

const ITERATION_LIMIT: usize = 32;

// INSTRUCTION LOWERING
// ================================================================================================

pub struct InstructionLowering {
    name: &'static str,
    lowerers: Vec<Box<dyn InstructionLoweringRule>>,
    fixed_point: bool,

    /// Whether any of `lowerers` reads a value range; see
    /// [`InstructionLoweringRule::needs_value_ranges`].
    needs_value_ranges: bool,

    /// The name every instruction this pass emits is scoped under, which is what a source location
    /// in the debug sidecar attributes it to.
    ///
    /// Separate from [`Self::name`] because these passes share one: everything that has always run
    /// under this driver is scoped `instruction_lowering` collectively, and moving one of them
    /// under a per-pass scope would relabel every location it emits.
    location_scope: &'static str,
}

pub(super) struct LoweringContext<'a> {
    types: &'a FunctionTypeInfo,
    value_ranges: Option<&'a FunctionValueRanges>,
    /// The block whose instructions are being lowered, when the driver has entered one.
    ///
    /// [`Self::range`] narrows through it, so a rule that asks about an operand of the instruction
    /// it is lowering gets the range that holds _here_ rather than the one that holds everywhere.
    block: Option<BlockId>,
}

impl<'a> LoweringContext<'a> {
    pub fn new(types: &'a FunctionTypeInfo, value_ranges: Option<&'a FunctionValueRanges>) -> Self {
        Self {
            types,
            value_ranges,
            block: None,
        }
    }

    /// The same context, reading ranges as they are known inside `block`.
    pub fn in_block(&self, block: BlockId) -> Self {
        Self {
            types: self.types,
            value_ranges: self.value_ranges,
            block: Some(block),
        }
    }

    pub fn types(&self) -> &'a FunctionTypeInfo {
        self.types
    }

    /// The full range record for a value, with both readings of its bit pattern.
    pub fn range(&self, value: ValueId) -> ValueRange {
        self.value_ranges
            .map(|ranges| match self.block {
                Some(block) => ranges.get_at(block, value),
                None => ranges.get(value),
            })
            .unwrap_or_else(|| ValueRange::full(Width::NonScalar))
    }

    /// The **unsigned** reading: the raw bit pattern as a non-negative integer.
    ///
    /// This is what a rule wants whenever it is about to `cast_to_field` the value and do field
    /// arithmetic.
    pub fn urange(&self, value: ValueId) -> Interval {
        self.range(value).unsigned().clone()
    }

    /// The **signed** reading: the mathematical value of a two's-complement integer.
    pub fn srange(&self, value: ValueId) -> Interval {
        self.range(value).signed().clone()
    }
}

/// The bit width and signedness of an integer type, ignoring any `WitnessOf` wrapper, or `None`
/// if the type is not an integer.
///
/// Signedness is not among the answers: it belongs to the operation, and a rule that needs it
/// takes it from its opcode.
pub(super) fn integer_bits(ty: &Type) -> Option<usize> {
    match ty.strip_witness().expr {
        TypeExpr::Int(bits) => Some(bits),
        _ => None,
    }
}

pub(super) trait InstructionLoweringRule {
    /// Whether this rule reads the [`LoweringContext`]'s value ranges.
    ///
    /// A pass all of whose rules answer `false` skips [`ValueRangeAnalysis`] altogether, which is
    /// a whole-program fixed point it would otherwise pay for on every iteration.
    ///
    /// The default is `true` because the two mistakes are not symmetric: over-declaring costs
    /// compile time, while under-declaring makes every range read widen silently to
    /// [`ValueRange::full`] — still correct, but the rule would quietly stop discharging the
    /// checks it exists to discharge, and nothing would fail.
    fn needs_value_ranges(&self) -> bool {
        true
    }

    fn lower_instruction(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        instruction: &OpCode,
    ) -> bool;
}

impl InstructionLowering {
    /// Validate source bit decompositions before witness lowering creates raw hints.
    /// Byte decompositions are checked by the radix lowerer after radix validation.
    pub fn pure_bit_decompositions() -> Self {
        Self::with_lowerers(
            "instruction_lowering_pure_bit_decompositions",
            vec![Box::new(pure_decompositions::LowerPureBitDecompositions)],
            false,
        )
    }

    /// Rewrites program-stated shapes into the ones the backends read: bit windows and digit
    /// decompositions of single-element values only, and no range check every element passes. See
    /// [`WideBitWindows`], [`IntegerDigits`] and [`VacuousRangechecks`].
    ///
    /// It runs before untaint, where nothing is guarded, so its rules decline an `OpCode::Guard`.
    pub fn operand_shapes() -> Self {
        Self::with_lowerers(
            "instruction_lowering_operand_shapes",
            vec![
                Box::new(WideBitWindows),
                Box::new(IntegerDigits),
                Box::new(VacuousRangechecks),
            ],
            false,
        )
    }

    /// Rewrites the narrowing witness casts the program states into bit windows.
    ///
    /// A separate phase between the multi-cell representation and the lowerings below it; see
    /// [`LowerWitnessNarrowingCast`] for why it cannot share a phase with them.
    pub fn witness_narrowing_casts() -> Self {
        Self::with_lowerers(
            "instruction_lowering_witness_narrowing_casts",
            vec![Box::new(LowerWitnessNarrowingCast::new())],
            false,
        )
    }

    pub fn witness_integer_ops() -> Self {
        Self::with_lowerers(
            "instruction_lowering_witness_integer_ops",
            vec![
                Box::new(LowerSideEffectFreeGuards::new()),
                Box::new(LowerWitnessIntegerArithOps::new()),
                Box::new(LowerWitnessBitwiseOps::new()),
                Box::new(LowerWitnessSpreadOps::new()),
                Box::new(LowerBitRangeOps::new()),
                Box::new(LowerWitnessCompareOps::new()),
                Box::new(LowerWitnessAssertOps::new()),
                Box::new(LowerWitnessFieldOps::new()),
            ],
            true,
        )
    }

    pub fn slice_select() -> Self {
        Self::with_lowerers(
            "instruction_lowering_slice_select",
            vec![Box::new(LowerSliceSelect::default())],
            false,
        )
    }

    /// Splits each witness write group into single writes to its columns of `layout`.
    pub(crate) fn split_witness_writes(layout: EntryColumnLayout) -> Self {
        Self::with_lowerers(
            "instruction_lowering_split_witness_writes",
            vec![Box::new(SplitWitnessWrites { layout })],
            false,
        )
    }

    pub fn slice_ops() -> Self {
        Self::with_lowerers(
            "instruction_lowering_slice_ops",
            vec![
                Box::new(LowerSlicePop::default()),
                Box::new(LowerSliceInsert::default()),
                Box::new(LowerSliceRemove::default()),
            ],
            false,
        )
    }

    pub fn pure_guards() -> Self {
        Self::with_lowerers(
            "instruction_lowering_pure_guards",
            vec![
                Box::new(LowerSideEffectFreeGuards::new()),
                Box::new(LowerPureGuards::new()),
            ],
            false,
        )
    }

    pub fn witness_memory_ops() -> Self {
        Self::with_lowerers(
            "instruction_lowering_witness_memory_ops",
            vec![Box::new(LowerWitnessMemoryOps::new())],
            false,
        )
    }

    pub fn witness_array_access() -> Self {
        Self::with_lowerers(
            "instruction_lowering_witness_array_access",
            vec![Box::new(LowerWitnessArrayOps::new())],
            false,
        )
    }

    pub fn degree_spilling() -> Self {
        Self::with_lowerers(
            "degree_spilling",
            vec![Box::new(LowerDegreeSpillingOps::new())],
            false,
        )
    }

    /// The witgen pipeline's `Guard`/`Select` lowering.
    ///
    /// The odd one out among these: every other pass here runs in `witness_spilling`, while this
    /// one runs later, in `witgen_lowering`, on the clone that becomes the witness generator. Its
    /// name stays `lower_guards` because that is what names its debug-dump directory and its
    /// `MAVROS_DUMP_PASS_SSA` key, both of which people type — and so does its **location scope**,
    /// which is what the debug sidecar attributes the instructions it emits to. Both were
    /// `lower_guards` before this rule moved under this driver, and neither is this rule's to
    /// rename.
    pub fn guards() -> Self {
        Self::with_scope(
            "lower_guards",
            "lower_guards",
            vec![Box::new(LowerGuards::new())],
            false,
        )
    }

    fn with_lowerers(
        name: &'static str,
        lowerers: Vec<Box<dyn InstructionLoweringRule>>,
        fixed_point: bool,
    ) -> Self {
        Self::with_scope(name, "instruction_lowering", lowerers, fixed_point)
    }

    fn with_scope(
        name: &'static str,
        location_scope: &'static str,
        lowerers: Vec<Box<dyn InstructionLoweringRule>>,
        fixed_point: bool,
    ) -> Self {
        let needs_value_ranges = lowerers.iter().any(|rule| rule.needs_value_ranges());
        Self {
            name,
            lowerers,
            fixed_point,
            needs_value_ranges,
            location_scope,
        }
    }

    fn run_iteration(&self, ssa: &mut HLSSA) -> bool {
        let flow = FlowAnalysis::run(ssa);
        let types = Types::new().run(ssa, &flow);
        let value_ranges = self
            .needs_value_ranges
            .then(|| ValueRangeAnalysis::new().run(ssa, &flow, &types));

        let function_ids: Vec<_> = ssa.get_function_ids().collect();
        let mut changed = false;
        let mut sb = HLSSABuilder::new(ssa);
        for function_id in function_ids {
            let function_type_info = types.get_function(function_id);
            let function_value_ranges = value_ranges
                .as_ref()
                .map(|ranges| ranges.get_function(function_id));
            sb.modify_function(function_id, |fb| {
                changed |= self.run_on_function(fb, function_type_info, function_value_ranges);
            });
        }
        changed
    }

    fn run_on_function(
        &self,
        fb: &mut HLFunctionBuilder<'_>,
        function_type_info: &FunctionTypeInfo,
        function_value_ranges: Option<&FunctionValueRanges>,
    ) -> bool {
        let context = LoweringContext::new(function_type_info, function_value_ranges);
        let mut changed = false;
        let block_ids: Vec<_> = fb.function.get_blocks().map(|(bid, _)| *bid).collect();
        for block_id in block_ids {
            let (instructions, terminator) = {
                let mut block = fb.function.take_block(block_id);
                let instructions = block.take_instructions();
                let terminator = block.take_terminator();
                fb.function.put_block(block_id, block);
                (instructions, terminator)
            };

            // Every lowered instruction scopes its own location below; emitting outside a scope
            // is an ICE.
            let context = context.in_block(block_id);
            let mut b = fb
                .block(block_id)
                .with_scoped_source_locations(self.location_scope);
            for instruction in instructions {
                let location = instruction.location().clone();
                if b.emit_with_location(location, |b| {
                    self.try_lower_instruction(b, &context, instruction.as_ref())
                }) {
                    changed = true;
                } else {
                    b.emit_located(instruction);
                }
            }
            if let Some(terminator) = terminator {
                b.set_terminator(terminator);
            }
        }
        changed
    }

    fn try_lower_instruction(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        instruction: &OpCode,
    ) -> bool {
        for lowerer in &self.lowerers {
            if lowerer.lower_instruction(b, context, instruction) {
                return true;
            }
        }
        false
    }
}

impl Pass for InstructionLowering {
    fn name(&self) -> &'static str {
        self.name
    }

    fn run(&self, ssa: &mut HLSSA, _store: &AnalysisStore) -> PassResult {
        if !self.fixed_point {
            self.run_iteration(ssa);
            return Ok(());
        }

        for _ in 0..ITERATION_LIMIT {
            if !self.run_iteration(ssa) {
                return Ok(());
            }
        }
        ice!("instruction lowering did not reach a fixed point");
    }

    fn preserves(&self) -> Vec<AnalysisId> {
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{
        passes::shared::limbs::widest_cell_sum_bits,
        ssa::{
            Terminator,
            hlssa::{BinaryArithOpKind, CastTarget, CmpKind, LookupTarget},
        },
    };
    use mavros_artifacts::FieldConfig;

    /// The three shapes whose single-cell lowering holds only while their sum fits one element.
    #[derive(Clone, Copy)]
    enum SingleCell {
        Sum,
        Ordering,
        Assertion,
    }

    /// `main(lhs, rhs: WitnessOf<int(bits)>) { shape }` through the integer lowerings alone,
    /// without the carry chain. Returns the lowered program and the original instruction.
    fn lower_alone(shape: SingleCell, bits: usize) -> (HLSSA, OpCode) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let (lhs, rhs, result) = (ssa.fresh_value(), ssa.fresh_value(), ssa.fresh_value());
        let function = ssa.get_unique_entrypoint_mut();
        let entry = function.get_entry_mut();
        for value in [lhs, rhs] {
            entry.push_parameter(value, Type::witness_of(Type::int(bits)));
        }
        let (op, returns) = match shape {
            SingleCell::Sum => (
                OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UAdd,
                    result,
                    lhs,
                    rhs,
                },
                Some(Type::witness_of(Type::int(bits))),
            ),
            SingleCell::Ordering => (
                OpCode::Cmp {
                    kind: CmpKind::ULt,
                    result,
                    lhs,
                    rhs,
                },
                Some(Type::witness_of(Type::int(1))),
            ),
            SingleCell::Assertion => (
                OpCode::AssertCmp {
                    kind: CmpKind::ULt,
                    lhs,
                    rhs,
                },
                None,
            ),
        };
        entry.push_test_instruction(op.clone());
        let returned = match returns {
            Some(returned) => {
                function.add_return_type(returned);
                vec![result]
            }
            None => vec![],
        };
        function
            .get_entry_mut()
            .set_terminator(Terminator::Return(returned));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        (ssa, op)
    }

    /// `main(guard: WitnessOf<u1>, lhs, rhs: WitnessOf<int(operand_bits)>)` returning the guarded
    /// int32 `kind` of the two operands, through the integer lowerings alone: how many lookups and
    /// how many products it lowers to.
    fn guarded_int32_costs(kind: BinaryArithOpKind, operand_bits: usize) -> (usize, usize) {
        let mut ssa = HLSSA::with_main(FieldConfig::goldilocks(), "main".to_string());
        let [guard, lhs, rhs, wide_lhs, wide_rhs, result] =
            std::array::from_fn(|_| ssa.fresh_value());
        let function = ssa.get_unique_entrypoint_mut();
        let entry = function.get_entry_mut();
        entry.push_parameter(guard, Type::witness_of(Type::int(1)));
        for value in [lhs, rhs] {
            entry.push_parameter(value, Type::witness_of(Type::int(operand_bits)));
        }
        for (result, value) in [(wide_lhs, lhs), (wide_rhs, rhs)] {
            entry.push_test_instruction(OpCode::Cast {
                result,
                value,
                target: CastTarget::Int(32),
            });
        }
        entry.push_test_instruction(OpCode::Guard {
            condition: guard,
            inner: Box::new(OpCode::BinaryArithOp {
                kind,
                result,
                lhs: wide_lhs,
                rhs: wide_rhs,
            }),
        });
        function.add_return_type(Type::witness_of(Type::int(32)));
        function
            .get_entry_mut()
            .set_terminator(Terminator::Return(vec![result]));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        let count = |wanted: fn(&OpCode) -> bool| {
            ssa.get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .filter(|op| wanted(op))
                .count()
        };
        (
            count(|op| matches!(op, OpCode::Lookup { .. })),
            count(|op| {
                matches!(
                    op,
                    OpCode::BinaryArithOp {
                        kind: BinaryArithOpKind::UMul,
                        ..
                    }
                )
            }),
        )
    }

    /// Two bytes cannot overflow an int32, so their guarded sum or product is left as computed. Two
    /// int32 can: that result is range-checked under the guard and multiplied by it.
    #[test]
    fn a_guarded_result_is_checked_and_zeroed_only_where_it_can_overflow() {
        for (kind, products) in [(BinaryArithOpKind::UAdd, 0), (BinaryArithOpKind::UMul, 1)] {
            assert_eq!(guarded_int32_costs(kind, 8), (0, products), "{kind:?}");
            assert_eq!(guarded_int32_costs(kind, 32), (1, products + 1), "{kind:?}");
        }
    }

    fn past_the_bn254_cell() -> usize {
        widest_cell_sum_bits(FieldConfig::bn254()) + 1
    }

    /// At the widest width whose sum the field holds, each of the three lowers in one cell: its
    /// operation is gone, and a range check at the full width stands in its place.
    #[test]
    fn the_single_cell_lowerings_hold_the_widest_sum_the_field_carries() {
        let bits = widest_cell_sum_bits(FieldConfig::bn254());
        for (name, shape) in [
            ("sum", SingleCell::Sum),
            ("ordering", SingleCell::Ordering),
            ("assertion", SingleCell::Assertion),
        ] {
            let (ssa, lowered) = lower_alone(shape, bits);
            let ops: Vec<&OpCode> = ssa
                .get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .collect();
            let lowered = format!("{lowered:?}");
            assert!(
                !ops.iter().any(|op| format!("{op:?}") == lowered),
                "the int{bits} {name} survived its lowering: {ops:?}"
            );
            // The same pass lowers a witnessed range check into its lookup, so it is found in
            // either form.
            assert!(
                ops.iter().any(|op| match op {
                    OpCode::Rangecheck { max_bits, .. } => *max_bits == bits,
                    OpCode::Lookup {
                        target: LookupTarget::Rangecheck(max_bits),
                        ..
                    } => *max_bits as usize == bits,
                    _ => false,
                }),
                "the int{bits} {name} has no range check at its width: {ops:?}"
            );
        }
    }

    /// One bit wider belongs to the carry chain; each lowering refuses it rather than emit a range
    /// check a residue passes.
    #[test]
    #[should_panic(expected = "sum reached the single-cell lowering")]
    fn a_sum_past_the_cell_is_refused_by_its_single_cell_lowering() {
        lower_alone(SingleCell::Sum, past_the_bn254_cell());
    }

    #[test]
    #[should_panic(expected = "ordering reached the single-cell lowering")]
    fn an_ordering_past_the_cell_is_refused_by_its_single_cell_lowering() {
        lower_alone(SingleCell::Ordering, past_the_bn254_cell());
    }

    #[test]
    #[should_panic(expected = "ordering assertion reached the single-cell lowering")]
    fn an_asserted_ordering_past_the_cell_is_refused_by_its_single_cell_lowering() {
        lower_alone(SingleCell::Assertion, past_the_bn254_cell());
    }
}
