//! Splits every `WriteWitnesses` group into one `WriteWitness` per value.
use crate::compiler::{
    analysis::flow_analysis::FlowAnalysis,
    pass_manager::{AnalysisId, AnalysisStore, Pass, PassResult},
    ssa::hlssa::{HLSSA, OpCode},
};

pub struct SplitWitnessWrites {}

impl Pass for SplitWitnessWrites {
    fn name(&self) -> &'static str {
        "split_witness_writes"
    }
    fn run(&self, ssa: &mut HLSSA, _store: &AnalysisStore) -> PassResult {
        self.do_run(ssa);
        Ok(())
    }
    fn preserves(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }
}

impl SplitWitnessWrites {
    pub fn new() -> Self {
        Self {}
    }

    fn do_run(&self, ssa: &mut HLSSA) {
        for (_, function) in ssa.iter_functions_mut() {
            for (_, block) in function.get_blocks_mut() {
                let mut instructions = Vec::new();
                for instruction in block.take_instructions() {
                    let (op, location) = instruction.take();
                    for op in split(op) {
                        instructions.push(op.locate(location.clone()));
                    }
                }
                block.put_instructions(instructions);
            }
        }
    }
}

/// `op` as single writes if it is a group, otherwise `op` alone.
fn split(op: OpCode) -> Vec<OpCode> {
    match op {
        OpCode::WriteWitnesses {
            results,
            values,
            pinned,
        } => results
            .into_iter()
            .zip(values)
            .map(|(result, value)| OpCode::WriteWitness {
                result: Some(result),
                value,
                pinned,
            })
            .collect(),
        OpCode::Guard { condition, inner } => split(*inner)
            .into_iter()
            .map(|inner| OpCode::Guard {
                condition,
                inner: Box::new(inner),
            })
            .collect(),
        op => vec![op],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{
        passes::dead_code_elimination::{Config, DCE},
        ssa::{
            ValueId,
            hlssa::{Type, builder::HLEmitter, builder::HLSSABuilder},
        },
    };
    use mavros_artifacts::FieldConfig;

    /// `main(a: Field, b: u8)` writes both witnesses in one `WriteWitnesses`instruction,
    ///  Constrains the first result when `use_first`.
    ///  Returns the program and the group's results.
    fn grouped_write(use_first_parameter: bool, pinned: bool) -> (HLSSA, Vec<ValueId>) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let mut results = Vec::new();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let a = e.add_parameter(Type::field());
            let byte = e.add_parameter(Type::int(8));
            results = e.write_witnesses(vec![a, byte], pinned);
            if use_first_parameter {
                e.constrain(results[0], results[0], results[0]);
            }
            e.terminate_return(vec![]);
        });
        (ssa, results)
    }

    fn entry_ops(ssa: &HLSSA) -> Vec<OpCode> {
        ssa.get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .cloned()
            .collect()
    }

    fn eliminate_dead_code(ssa: &mut HLSSA) {
        let flow = FlowAnalysis::run(ssa);
        DCE::new(Config::pre_r1c()).do_run(ssa, &flow);
    }

    #[test]
    fn a_group_with_one_live_result_survives_whole() {
        let (mut ssa, results) = grouped_write(true, false);
        eliminate_dead_code(&mut ssa);
        assert!(entry_ops(&ssa).iter().any(
            |op| matches!(op, OpCode::WriteWitnesses { results: kept, .. } if *kept == results)
        ));
    }

    #[test]
    fn a_group_with_no_live_result_is_dropped_whole() {
        let (mut ssa, _) = grouped_write(false, false);
        eliminate_dead_code(&mut ssa);
        assert!(entry_ops(&ssa).is_empty());
    }

    #[test]
    fn a_pinned_group_survives_with_no_live_result() {
        let (mut ssa, results) = grouped_write(false, true);
        eliminate_dead_code(&mut ssa);
        assert!(entry_ops(&ssa).iter().any(
            |op| matches!(op, OpCode::WriteWitnesses { results: kept, .. } if *kept == results)
        ));
    }

    #[test]
    fn a_group_splits_into_its_writes_in_order() {
        let (mut ssa, results) = grouped_write(false, true);
        let OpCode::WriteWitnesses { values, .. } = &entry_ops(&ssa)[0] else {
            panic!("the group comes first");
        };
        let values = values.clone();
        SplitWitnessWrites::new().do_run(&mut ssa);
        let writes: Vec<_> = entry_ops(&ssa)
            .into_iter()
            .map(|op| match op {
                OpCode::WriteWitness {
                    result: Some(result),
                    value,
                    pinned: true,
                } => (result, value),
                op => panic!("expected a pinned write, got {op:?}"),
            })
            .collect();
        assert_eq!(writes, results.into_iter().zip(values).collect::<Vec<_>>());
    }
}
