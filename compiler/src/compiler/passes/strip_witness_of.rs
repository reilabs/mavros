//! Strips all `WitnessOf` type wrappers from the SSA.
//!
//! In the witgen pipeline, all computation is concrete — there's no need for the WitnessOf
//! distinction. This pass converts all `WitnessOf(X)` types back to `X` and removes casts
//! that only change witness representation (`WitnessOf`, and `Map`s thereof over arrays
//! and slices), which become identities once the types are stripped.

use crate::compiler::{
    analysis::flow_analysis::FlowAnalysis,
    pass_manager::{AnalysisId, AnalysisStore, Pass, PassResult},
    passes::shared::value_replacements::ValueReplacements,
    ssa::hlssa::{HLSSA, OpCode, Type},
    util::{
        ice_int_from_limbs_after_wide_witness_ints, ice_non_elided_tuple,
        ice_unvalidated_assert_constant,
    },
};

pub struct StripWitnessOf {}

impl Pass for StripWitnessOf {
    fn name(&self) -> &'static str {
        "strip_witness_of"
    }
    fn run(&self, ssa: &mut HLSSA, _store: &AnalysisStore) -> PassResult {
        self.do_run(ssa);
        Ok(())
    }
    fn preserves(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }
}

impl StripWitnessOf {
    pub fn new() -> Self {
        Self {}
    }

    pub fn do_run(&self, ssa: &mut HLSSA) {
        // Strip from global types
        let new_global_types: Vec<Type> = ssa
            .get_global_types()
            .iter()
            .map(|t| t.strip_all_witness())
            .collect();
        ssa.set_global_types(new_global_types);

        for (_, function) in ssa.iter_functions_mut() {
            // Strip from return types
            for rtp in function.iter_returns_mut() {
                *rtp = rtp.strip_all_witness();
            }

            // Strip from block parameters and instructions
            let mut replacements = ValueReplacements::new();
            for (_, block) in function.get_blocks_mut() {
                for (_, tp) in block.get_parameters_mut() {
                    *tp = tp.strip_all_witness();
                }

                // Remove casts that only change witness representation (WitnessOf
                // injections/strips and elementwise Maps thereof): with all
                // WitnessOf types stripped they are identities, so the result
                // simply aliases the input.
                let old_instructions = block.take_instructions();
                let new_instructions: Vec<_> = old_instructions
                    .into_iter()
                    .filter_map(|mut instr| {
                        if let OpCode::Cast {
                            result,
                            value,
                            target,
                        } = &*instr
                            && target.is_witness_repr_only()
                        {
                            replacements.insert(*result, *value);
                            return None;
                        }
                        Self::strip_instruction(&mut *instr);
                        Some(instr)
                    })
                    .collect();
                block.put_instructions(new_instructions);
            }

            // Apply replacements for removed WitnessOf casts
            for (_, block) in function.get_blocks_mut() {
                for instruction in block.get_instructions_mut() {
                    replacements.replace_instruction(instruction);
                }
                replacements.replace_terminator(block.get_terminator_mut());
            }
        }
    }

    fn strip_instruction(instruction: &mut OpCode) {
        match instruction {
            OpCode::FreshWitness { result_type, .. } => {
                *result_type = result_type.strip_all_witness();
            }
            OpCode::MkSeq { elem_type, .. } => {
                *elem_type = elem_type.strip_all_witness();
            }
            OpCode::MkSeqOfBlob { element_type, .. } => {
                *element_type = element_type.strip_all_witness();
            }
            OpCode::MkRepeated { elem_type, .. } => {
                *elem_type = elem_type.strip_all_witness();
            }
            OpCode::Alloc { .. } | OpCode::Cast { .. } => {}
            OpCode::MkTuple { .. } | OpCode::TupleProj { .. } | OpCode::TupleRefProj { .. } => {
                ice_non_elided_tuple()
            }
            OpCode::IntFromLimbs { .. } => ice_int_from_limbs_after_wide_witness_ints(),
            OpCode::ReadGlobal { result_type, .. } | OpCode::BlobRead { result_type, .. } => {
                *result_type = result_type.strip_all_witness();
            }
            OpCode::Todo { result_types, .. } => {
                for tp in result_types.iter_mut() {
                    *tp = tp.strip_all_witness();
                }
            }
            OpCode::Cmp { .. }
            | OpCode::BinaryArithOp { .. }
            | OpCode::SExt { .. }
            | OpCode::BitRange { .. }
            | OpCode::Not { .. }
            | OpCode::Store { .. }
            | OpCode::Load { .. }
            | OpCode::Assert { .. }
            | OpCode::AssertCmp { .. }
            | OpCode::AssertR1C { .. }
            | OpCode::Call { .. }
            | OpCode::ArrayGet { .. }
            | OpCode::ArraySet { .. }
            | OpCode::SlicePush { .. }
            | OpCode::SlicePop { .. }
            | OpCode::SliceInsert { .. }
            | OpCode::SliceRemove { .. }
            | OpCode::SliceLen { .. }
            | OpCode::Select { .. }
            | OpCode::ToBits { .. }
            | OpCode::ToRadix { .. }
            | OpCode::MemOp { .. }
            | OpCode::WriteWitness { .. }
            | OpCode::ReserveEntryColumns { .. }
            | OpCode::NextDCoeff { .. }
            | OpCode::BumpD { .. }
            | OpCode::Constrain { .. }
            | OpCode::Lookup { .. }
            | OpCode::DLookup { .. }
            | OpCode::MulConst { .. }
            | OpCode::Rangecheck { .. }
            | OpCode::InitGlobal { .. }
            | OpCode::DropGlobal { .. }
            | OpCode::Spread { .. }
            | OpCode::Unspread { .. } => {}
            OpCode::AssertConstant { .. } => ice_unvalidated_assert_constant(),
            OpCode::Guard { .. } => {
                ice!("Found Guard but `LowerGuards` should have removed them")
            }
            OpCode::WriteWitnesses { .. } => {
                ice!("Found WriteWitnesses but `lay_out_entry_columns` should have split them")
            }
        }
    }
}
