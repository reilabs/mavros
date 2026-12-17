//! Sends a constraint's coefficient straight to the operands of a linear combination that nothing
//! else reads, so that the AD run allocates no node for the combination.
//!
//! `bump(c * x, s)` is `bump(x, s * c)` and `bump(x + y, s)` is `bump(x, s)` then `bump(y, s)`.
//! The rewrite applies when the combination is defined in the block of the bump and the bump is
//! its only use, which leaves the combination dead for the DCE that follows.

use crate::{
    collections::HashMap,
    compiler::{
        analysis::types::TypeInfo,
        pass_manager::{Analysis, AnalysisId, AnalysisStore, Pass, PassResult},
        ssa::{
            Terminator, ValueId,
            hlssa::{ArithGroup, BinaryArithOpKind, HLSSA, OpCode},
            traits::Instruction,
        },
    },
};

pub struct PushDownSensitivities {}

impl Pass for PushDownSensitivities {
    fn name(&self) -> &'static str {
        "push_down_sensitivities"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![TypeInfo::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        self.do_run(ssa, store.get::<TypeInfo>());
        Ok(())
    }
}

/// A witness value that is linear in other witness values.
enum Linear {
    Scaled { coeff: ValueId, var: ValueId },
    Sum { lhs: ValueId, rhs: ValueId },
}

impl PushDownSensitivities {
    pub fn new() -> Self {
        Self {}
    }

    fn do_run(&self, ssa: &mut HLSSA, type_info: &TypeInfo) {
        let function_ids: Vec<_> = ssa.get_function_ids().collect();
        for function_id in function_ids {
            let types = type_info.get_function(function_id);
            let function = ssa.get_function_mut(function_id);

            let mut uses: HashMap<ValueId, usize> = HashMap::default();
            for (_, block) in function.get_blocks() {
                for instruction in block.get_instructions() {
                    for input in instruction.get_inputs() {
                        *uses.entry(*input).or_default() += 1;
                    }
                }
                let terminator_inputs: &[ValueId] = match block.get_terminator() {
                    Some(Terminator::Jmp(_, args)) => args,
                    Some(Terminator::JmpIf(condition, _, _)) => std::slice::from_ref(condition),
                    Some(Terminator::Return(values)) => values,
                    None => &[],
                };
                for input in terminator_inputs {
                    *uses.entry(*input).or_default() += 1;
                }
            }

            let block_ids: Vec<_> = function.get_blocks().map(|(id, _)| *id).collect();
            let blocks: Vec<_> = block_ids
                .into_iter()
                .map(|id| (id, function.get_block_mut(id).take_instructions()))
                .collect();

            for (block_id, instructions) in blocks {
                let mut linear: HashMap<ValueId, Linear> = HashMap::default();
                let mut rewritten = Vec::with_capacity(instructions.len());
                for instruction in instructions {
                    let location = instruction.location().clone();
                    let instruction = instruction.payload();
                    match &instruction {
                        // The sensitivity is multiplied by the coefficient as a field element.
                        OpCode::MulConst {
                            result,
                            const_val,
                            var,
                        } if types.get_value_type(*const_val).is_field() => {
                            linear.insert(
                                *result,
                                Linear::Scaled {
                                    coeff: *const_val,
                                    var: *var,
                                },
                            );
                        }
                        OpCode::BinaryArithOp {
                            kind,
                            result,
                            lhs,
                            rhs,
                        } if kind.group() == ArithGroup::Add
                            && types.get_value_type(*result).is_witness_of() =>
                        {
                            linear.insert(
                                *result,
                                Linear::Sum {
                                    lhs: *lhs,
                                    rhs: *rhs,
                                },
                            );
                        }
                        OpCode::BumpD {
                            matrix,
                            variable,
                            sensitivity,
                        } => {
                            let mut pending = vec![(*variable, *sensitivity)];
                            while let Some((variable, sensitivity)) = pending.pop() {
                                let only_use = uses.get(&variable).copied() == Some(1);
                                match linear.get(&variable) {
                                    Some(Linear::Scaled { coeff, var }) if only_use => {
                                        let scaled = ssa.fresh_value();
                                        rewritten.push(
                                            OpCode::BinaryArithOp {
                                                kind: BinaryArithOpKind::UMul,
                                                result: scaled,
                                                lhs: sensitivity,
                                                rhs: *coeff,
                                            }
                                            .locate(location.clone()),
                                        );
                                        pending.push((*var, scaled));
                                    }
                                    Some(Linear::Sum { lhs, rhs }) if only_use => {
                                        pending.push((*rhs, sensitivity));
                                        pending.push((*lhs, sensitivity));
                                    }
                                    _ => rewritten.push(
                                        OpCode::BumpD {
                                            matrix: *matrix,
                                            variable,
                                            sensitivity,
                                        }
                                        .locate(location.clone()),
                                    ),
                                }
                            }
                            continue;
                        }
                        _ => {}
                    }
                    rewritten.push(instruction.locate(location));
                }
                ssa.get_function_mut(function_id)
                    .get_block_mut(block_id)
                    .put_instructions(rewritten);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{
        analysis::{flow_analysis::FlowAnalysis, types::Types},
        ssa::hlssa::{DMatrix, Type},
    };
    use mavros_artifacts::FieldConfig;

    struct Values {
        x: ValueId,
        y: ValueId,
        coeff: ValueId,
        sensitivity: ValueId,
        scaled: ValueId,
        sum: ValueId,
    }

    /// `sum = coeff * x + y` over witnesses `x` and `y`, then `bump(sum, sensitivity)`.
    fn bump_of_a_combination(
        coeff_type: Type,
        returns: impl Fn(&Values) -> Vec<ValueId>,
    ) -> (HLSSA, Values) {
        let mut ssa = HLSSA::with_main(FieldConfig::goldilocks(), "main".to_string());
        let v = Values {
            x: ssa.fresh_value(),
            y: ssa.fresh_value(),
            coeff: ssa.fresh_value(),
            sensitivity: ssa.fresh_value(),
            scaled: ssa.fresh_value(),
            sum: ssa.fresh_value(),
        };

        let entry = ssa.get_unique_entrypoint_mut().get_entry_mut();
        entry.push_parameter(v.x, Type::witness_of(Type::field()));
        entry.push_parameter(v.y, Type::witness_of(Type::field()));
        entry.push_parameter(v.coeff, coeff_type);
        entry.push_parameter(v.sensitivity, Type::field());
        entry.push_test_instruction(OpCode::MulConst {
            result: v.scaled,
            const_val: v.coeff,
            var: v.x,
        });
        entry.push_test_instruction(OpCode::BinaryArithOp {
            kind: BinaryArithOpKind::UAdd,
            result: v.sum,
            lhs: v.scaled,
            rhs: v.y,
        });
        entry.push_test_instruction(OpCode::BumpD {
            matrix: DMatrix::A,
            variable: v.sum,
            sensitivity: v.sensitivity,
        });
        entry.set_terminator(Terminator::Return(returns(&v)));

        let flow = FlowAnalysis::run(&ssa);
        let type_info = Types::new().run(&ssa, &flow);
        PushDownSensitivities::new().do_run(&mut ssa, &type_info);
        (ssa, v)
    }

    /// The bumps as `(variable, sensitivity)`, in order.
    fn bumps(ssa: &HLSSA) -> Vec<(ValueId, ValueId)> {
        ssa.get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .filter_map(|i| match i {
                OpCode::BumpD {
                    variable,
                    sensitivity,
                    ..
                } => Some((*variable, *sensitivity)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_combination_read_only_by_its_bump_is_bumped_through() {
        let (ssa, v) = bump_of_a_combination(Type::field(), |_| vec![]);

        let products: Vec<_> = ssa
            .get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .filter_map(|i| match i {
                OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UMul,
                    result,
                    lhs,
                    rhs,
                } => Some((*result, *lhs, *rhs)),
                _ => None,
            })
            .collect();
        let [(scaled_sensitivity, lhs, rhs)] = products[..] else {
            panic!("expected one product, got {products:?}");
        };
        assert_eq!((lhs, rhs), (v.sensitivity, v.coeff));
        assert_eq!(
            bumps(&ssa),
            vec![(v.x, scaled_sensitivity), (v.y, v.sensitivity)]
        );
    }

    #[test]
    fn a_combination_with_another_reader_keeps_its_bump() {
        let (ssa, v) = bump_of_a_combination(Type::field(), |v| vec![v.sum]);
        assert_eq!(bumps(&ssa), vec![(v.sum, v.sensitivity)]);
    }

    #[test]
    fn a_shared_term_stops_the_push() {
        let (ssa, v) = bump_of_a_combination(Type::field(), |v| vec![v.scaled]);
        assert_eq!(
            bumps(&ssa),
            vec![(v.scaled, v.sensitivity), (v.y, v.sensitivity)]
        );
    }

    #[test]
    fn a_product_by_an_integer_keeps_its_bump() {
        let (ssa, v) = bump_of_a_combination(Type::int(32), |_| vec![]);
        assert_eq!(
            bumps(&ssa),
            vec![(v.scaled, v.sensitivity), (v.y, v.sensitivity)]
        );
    }
}
