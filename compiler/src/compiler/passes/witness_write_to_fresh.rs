//! This pass is intended to be the first step of the R1CS generation phase, and converts every
//! `WriteWitness` opcode into a `FreshWitness` opcode as the actual computed value cannot be known
//! in this portion of the pipeline.

use crate::compiler::{
    analysis::{flow_analysis::FlowAnalysis, types::TypeInfo},
    pass_manager::{Analysis, AnalysisId, AnalysisStore, Pass, PassResult},
    ssa::hlssa::{HLSSA, OpCode},
    util::{
        ice_int_from_limbs_after_wide_witness_ints, ice_non_elided_tuple,
        ice_unvalidated_assert_constant,
    },
};

pub struct WitnessWriteToFresh {}

impl Pass for WitnessWriteToFresh {
    fn name(&self) -> &'static str {
        "witness_write_to_fresh"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![TypeInfo::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        self.do_run(ssa, store.get::<TypeInfo>());
        Ok(())
    }

    fn preserves(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }
}

impl WitnessWriteToFresh {
    pub fn new() -> Self {
        Self {}
    }

    pub fn do_run(&self, ssa: &mut HLSSA, type_info: &TypeInfo) {
        for (function_id, function) in ssa.iter_functions_mut() {
            for (_, block) in function.get_blocks_mut() {
                for instruction in block.get_instructions_mut() {
                    let new_instruction = match instruction {
                        OpCode::WriteWitness {
                            result: r,
                            value: v,
                            column,
                        } => {
                            let tp = type_info.get_function(*function_id).get_value_type(*v);
                            if tp.is_witness_of() || !tp.is_numeric() {
                                ice!("a witness is written from a {:?}", tp);
                            }
                            OpCode::FreshWitness {
                                result: r
                                    .unwrap_or_else(|| ice!("a witness write without a result")),
                                result_type: tp.clone(),
                                column: *column,
                            }
                        }
                        OpCode::ReserveEntryColumns {
                            count,
                            fresh: false,
                        } => OpCode::ReserveEntryColumns {
                            count: *count,
                            fresh: true,
                        },
                        OpCode::WriteWitnesses { .. } => {
                            ice!("WriteWitnesses should be split before R1CS generation")
                        }
                        OpCode::Cmp { .. }
                        | OpCode::Cast { .. }
                        | OpCode::MkSeq { .. }
                        | OpCode::MkSeqOfBlob { .. }
                        | OpCode::MkRepeated { .. }
                        | OpCode::Alloc { .. }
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
                        | OpCode::BlobRead { .. }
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
                        | OpCode::FreshWitness { .. }
                        | OpCode::ReserveEntryColumns { fresh: true, .. }
                        | OpCode::Constrain { .. }
                        | OpCode::NextDCoeff { .. }
                        | OpCode::MulConst { .. }
                        | OpCode::BumpD { .. }
                        | OpCode::Rangecheck { .. }
                        | OpCode::Lookup { .. }
                        | OpCode::DLookup { .. }
                        | OpCode::ReadGlobal { .. }
                        | OpCode::InitGlobal { .. }
                        | OpCode::DropGlobal { .. }
                        | OpCode::Todo { .. }
                        | OpCode::Spread { .. }
                        | OpCode::Unspread { .. }
                        | OpCode::Guard { .. } => instruction.clone(),
                        OpCode::AssertConstant { .. } => ice_unvalidated_assert_constant(),
                        OpCode::TupleProj { .. }
                        | OpCode::TupleRefProj { .. }
                        | OpCode::MkTuple { .. } => ice_non_elided_tuple(),
                        OpCode::IntFromLimbs { .. } => ice_int_from_limbs_after_wide_witness_ints(),
                    };
                    *instruction = new_instruction;
                }
            }
        }
    }
}
