//! Performs both peephole optimization and algebraic simplification on the SSA IR, running until it
//! reaches an iteration limit or a fixed point.

use crate::{
    collections::HashMap,
    compiler::{
        analysis::{
            flow_analysis::FlowAnalysis,
            types::{FunctionTypeInfo, Types, pool_constant_types},
            value_definitions::{FunctionValueDefinitions, ValueDefinition},
            value_range_analysis::field_modulus,
        },
        pass_manager::{AnalysisId, AnalysisStore, Pass, PassResult},
        passes::shared::{
            limbs::{
                single_cell_division_fits_modulus, widest_cell_sum_bits, widest_injective_int_bits,
            },
            value_replacements::{ReplaceScope, ValueReplacements},
        },
        ssa::{
            FunctionId, Located, ValueId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, CastTarget, CmpKind, Constant, HLSSA, OpCode, Type,
                TypeExpr,
                builder::{HLFunctionBuilder, HLSSABuilder},
            },
        },
    },
};
use mavros_int_semantics::IntBits;

pub struct Simplifier<R: PipelineSimplifier = R1csRules> {
    max_iterations: usize,
    rules: R,
}

/// Rules a pipeline adds to the simplifier's shared ones.
pub trait PipelineSimplifier {
    fn try_rewrite(
        &self,
        instruction: &OpCode,
        defs: &FunctionValueDefinitions,
        types: &FunctionTypeInfo,
        fb: &mut HLFunctionBuilder<'_>,
    ) -> Option<Rewrite>;
}

pub struct R1csRules;

impl PipelineSimplifier for R1csRules {
    // R1CS adds nothing specific (yet).
    fn try_rewrite(
        &self,
        _instruction: &OpCode,
        _defs: &FunctionValueDefinitions,
        _types: &FunctionTypeInfo,
        _fb: &mut HLFunctionBuilder<'_>,
    ) -> Option<Rewrite> {
        None
    }
}

/// The rules of the witgen program
pub struct WitgenRules;

impl PipelineSimplifier for WitgenRules {
    /// Rewrites a cast of a field value to an integer by how that value was made.
    fn try_rewrite(
        &self,
        instruction: &OpCode,
        defs: &FunctionValueDefinitions,
        types: &FunctionTypeInfo,
        fb: &mut HLFunctionBuilder<'_>,
    ) -> Option<Rewrite> {
        let OpCode::Cast {
            result,
            value,
            target: CastTarget::Int(bits) | CastTarget::IntUnchecked(bits),
        } = instruction
        else {
            return None;
        };
        match defs.get_definition(*value)? {
            // Remove Int(w) -> Field -> Int(w) roundtrips when Field holds Int(w) injectively.
            ValueDefinition::Instruction(
                _,
                _,
                OpCode::Cast {
                    result: _,
                    value: inner,
                    target: CastTarget::Field,
                },
            ) => {
                let held = *bits <= widest_injective_int_bits(fb.field())
                    && is_int_of(types, *inner, *bits);
                held.then_some(Rewrite::Alias {
                    result: *result,
                    target: *inner,
                })
            }
            // A field sum or product of two Int(w) that cannot reach the modulus is exact, and
            // the cast keeps its low `w` bits: what the integer operation, which wraps here, gives.
            ValueDefinition::Instruction(
                _,
                _,
                OpCode::BinaryArithOp {
                    kind,
                    result: _,
                    lhs,
                    rhs,
                },
            ) => {
                let exact = match kind {
                    BinaryArithOpKind::UAdd => *bits <= widest_cell_sum_bits(fb.field()),
                    // The bound of a division's `q·d + r`, which is above any product.
                    BinaryArithOpKind::UMul => {
                        single_cell_division_fits_modulus(&field_modulus(fb.field()), *bits)
                    }
                    _ => false,
                };
                if !exact {
                    return None;
                }
                let lhs = int_of_field_operand(*lhs, *bits, defs, types, fb)?;
                let rhs = int_of_field_operand(*rhs, *bits, defs, types, fb)?;
                Some(Rewrite::Replace(vec![OpCode::BinaryArithOp {
                    kind: *kind,
                    result: *result,
                    lhs,
                    rhs,
                }]))
            }
            _ => None,
        }
    }
}

fn is_int_of(types: &FunctionTypeInfo, value: ValueId, bits: usize) -> bool {
    matches!(
        types.get_value_type(value).peel_witness().expr,
        TypeExpr::Int(value_bits) if value_bits == bits
    )
}

/// The `Int(bits)` that the field value `operand` was cast from, or is as a constant.
fn int_of_field_operand(
    operand: ValueId,
    bits: usize,
    defs: &FunctionValueDefinitions,
    types: &FunctionTypeInfo,
    fb: &mut HLFunctionBuilder<'_>,
) -> Option<ValueId> {
    if let Some(Constant::Field(element)) = fb.ssa.get_const(operand).as_deref() {
        let limbs = element.canonical_limbs();
        return IntBits::field_limbs_fit(&limbs, bits).then(|| {
            fb.ssa
                .add_const(Constant::Int(IntBits::from_field_limbs(&limbs, bits)))
        });
    }
    match defs.get_definition(operand)? {
        ValueDefinition::Instruction(
            _,
            _,
            OpCode::Cast {
                result: _,
                value: inner,
                target: CastTarget::Field,
            },
        ) if is_int_of(types, *inner, bits) => Some(*inner),
        _ => None,
    }
}

impl<R: PipelineSimplifier> Pass for Simplifier<R> {
    fn name(&self) -> &'static str {
        "simplifier"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        self.do_run(ssa, store.get::<FlowAnalysis>());
        Ok(())
    }

    fn preserves(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }
}

/// What to do with a single instruction during simplification.
pub enum Rewrite {
    /// Drop the instruction; its result becomes an alias of `target`.
    Alias { result: ValueId, target: ValueId },

    /// Replace the instruction with the given sequence (the last opcode produces the original
    /// `result` ValueId).
    Replace(Vec<OpCode>),
}

impl Simplifier<R1csRules> {
    pub fn new() -> Self {
        Self::with_max_iterations(16)
    }

    pub fn with_max_iterations(max_iterations: usize) -> Self {
        Self {
            max_iterations,
            rules: R1csRules,
        }
    }
}

impl Simplifier<WitgenRules> {
    /// The simplifier for the witgen program, with [`WitgenRules`].
    pub fn witgen() -> Self {
        Self {
            max_iterations: 16,
            rules: WitgenRules,
        }
    }
}

impl<R: PipelineSimplifier> Simplifier<R> {
    pub fn do_run(&self, ssa: &mut HLSSA, flow: &FlowAnalysis) {
        // Function signatures don't change here; build the global signature
        // map once and reuse it for per-function type inference. Owned so
        // we can mutate functions afterwards without borrow conflicts.
        let owned_sigs: HashMap<FunctionId, (Vec<Type>, Vec<Type>)> = ssa
            .iter_functions()
            .map(|(id, func)| (*id, (func.get_param_types(), func.get_returns().to_vec())))
            .collect();
        let function_types: HashMap<FunctionId, (Vec<Type>, &[Type])> = owned_sigs
            .iter()
            .map(|(id, (params, returns))| (*id, (params.clone(), returns.as_slice())))
            .collect();
        let fids: Vec<_> = ssa.get_function_ids().collect();
        let mut sb = HLSSABuilder::new(ssa);
        for function_id in fids {
            let cfg = flow.get_function_cfg(function_id);
            sb.modify_function(function_id, |fb| {
                for _ in 0..self.max_iterations {
                    // Recompute locally so newly emitted opcodes (the Const+Cast pair from
                    // `materialize_const`) appear with the right types.
                    let constant_types = pool_constant_types(&fb.ssa.const_snapshot(), &|fn_id| {
                        function_types
                            .get(&fn_id)
                            .map(|(_, returns)| returns.to_vec())
                    });
                    let fti = Types::new().run_function(
                        fb.function,
                        &function_types,
                        &constant_types,
                        cfg,
                        fb.field(),
                    );
                    if !self.run_function(fb, &fti) {
                        break;
                    }
                }
            });
        }
    }

    /// One iteration over a function. Returns `true` if anything changed.
    fn run_function(
        &self,
        fb: &mut HLFunctionBuilder<'_>,
        function_type_info: &FunctionTypeInfo,
    ) -> bool {
        let definitions = FunctionValueDefinitions::from_function(fb.function);
        let mut aliases = ValueReplacements::new();
        let mut changed = false;

        let mut new_blocks = HashMap::default();
        for (bid, mut block) in fb.function.take_blocks().into_iter() {
            let mut new_instructions = Vec::new();
            for mut instruction in block.take_instructions().into_iter() {
                // Apply aliases collected so far in this iteration before pattern-matching, so we
                // see up-to-date operands.
                aliases.replace_inputs(&mut *instruction);

                let rewrite = self
                    .try_algebraic(&instruction, &definitions, function_type_info, fb)
                    .or_else(|| {
                        self.rules
                            .try_rewrite(&instruction, &definitions, function_type_info, fb)
                    });

                match rewrite {
                    Some(Rewrite::Alias { result, target }) => {
                        aliases.insert(result, target);
                        changed = true;
                    }
                    Some(Rewrite::Replace(new_ops)) => {
                        let location = instruction.location().clone();
                        new_instructions.extend(
                            new_ops
                                .into_iter()
                                .map(|new_op| Located::new(new_op, location.clone())),
                        );
                        changed = true;
                    }
                    None => {
                        new_instructions.push(instruction);
                    }
                }
            }
            block.put_instructions(new_instructions);
            new_blocks.insert(bid, block);
        }
        fb.function.put_blocks(new_blocks);

        // Apply aliases globally. Block iteration order is arbitrary (deterministic, but not a
        // CFG order), so a block processed before its predecessor sees stale operands; sweep here
        // to fix references the in-walk substitution missed.
        aliases.apply_to_function(fb.function, ReplaceScope::Inputs);

        changed
    }

    /// Algebraic identities: x+0 → x, x*1 → x, x*0 → 0, etc.
    fn try_algebraic(
        &self,
        instruction: &OpCode,
        defs: &FunctionValueDefinitions,
        types: &FunctionTypeInfo,
        fb: &mut HLFunctionBuilder<'_>,
    ) -> Option<Rewrite> {
        match instruction {
            OpCode::BinaryArithOp {
                kind,
                result,
                lhs,
                rhs,
            } => {
                // Identities on the value, keyed on the sign-erased group. The sign matters only
                // for a constant one ([`is_one_under`]) and the `Shr` rewrite below.
                match kind.group() {
                    ArithGroup::Add => {
                        if is_zero(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                    }
                    ArithGroup::Sub => {
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if *lhs == *rhs {
                            return materialize_zero(types, *result, fb);
                        }
                        // `a - (a - x)` is `x` in a field. An integer `a - x` can trap, which the
                        // fold would drop, so only a field subtraction folds. A pure `x` under a
                        // witnessed result is cast to a witness, as `materialize_const` does.
                        if types.get_value_type(*result).strip_witness().is_field()
                            && let Some(ValueDefinition::Instruction(
                                _,
                                _,
                                OpCode::BinaryArithOp {
                                    kind: inner,
                                    lhs: inner_lhs,
                                    rhs: x,
                                    ..
                                },
                            )) = defs.get_definition(*rhs)
                            && inner.group() == ArithGroup::Sub
                            && *inner_lhs == *lhs
                        {
                            if types.get_value_type(*result).is_witness_of()
                                && !types.get_value_type(*x).is_witness_of()
                            {
                                return Some(Rewrite::Replace(vec![OpCode::Cast {
                                    result: *result,
                                    value: *x,
                                    target: CastTarget::WitnessOf,
                                }]));
                            }
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *x,
                            });
                        }
                    }
                    ArithGroup::Mul => {
                        if is_zero(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_one_under(fb.ssa, *lhs, kind.is_signed()) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_one_under(fb.ssa, *rhs, kind.is_signed()) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                    }
                    ArithGroup::Div => {
                        if is_one_under(fb.ssa, *rhs, kind.is_signed()) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        let result_type = types.get_value_type(*result);
                        if result_type.strip_witness().is_field()
                            && let Some(Constant::Field(denom)) = fb.ssa.get_const(*rhs).as_deref()
                            && !denom.is_zero()
                        {
                            let inv = fb
                                .ssa
                                .add_const(Constant::Field((*denom).inverse().unwrap()));
                            return Some(Rewrite::Replace(vec![OpCode::BinaryArithOp {
                                // Carry the division's own sign onto the multiplication rather
                                // than defaulting: a field divide is unsigned, but if this one
                                // says otherwise that is a disagreement to keep visible, not to
                                // launder away here.
                                kind: BinaryArithOpKind::with_sign(
                                    ArithGroup::Mul,
                                    kind.is_signed(),
                                ),
                                result: *result,
                                lhs: *lhs,
                                rhs: inv,
                            }]));
                        }
                    }
                    ArithGroup::And => {
                        if is_zero(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if *lhs == *rhs {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if is_all_ones(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_all_ones(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                    }
                    ArithGroup::Or => {
                        if is_zero(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if *lhs == *rhs {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                    }
                    ArithGroup::Xor => {
                        if is_zero(fb.ssa, *lhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *rhs,
                            });
                        }
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if *lhs == *rhs {
                            return materialize_zero(types, *result, fb);
                        }
                    }
                    ArithGroup::Shl | ArithGroup::Shr => {
                        if is_zero(fb.ssa, *rhs) {
                            return Some(Rewrite::Alias {
                                result: *result,
                                target: *lhs,
                            });
                        }
                        if kind.group() == ArithGroup::Shr
                            && let Some(offset) = const_as_usize(fb.ssa, *rhs)
                        {
                            let lhs_type = types.get_value_type(*lhs);
                            // Only a logical right shift is a bit-range extract (an arithmetic
                            // one sign-fills), and only at a width the field carries, since a
                            // window is cut from one element.
                            let signed = kind.is_signed();
                            let lhs_inner = lhs_type.strip_witness();
                            if !signed
                                && let TypeExpr::Int(bits) = lhs_inner.expr
                                && offset < bits
                                && bits <= widest_injective_int_bits(fb.field())
                            {
                                return Some(Rewrite::Replace(vec![OpCode::BitRange {
                                    result: *result,
                                    value: *lhs,
                                    offset,
                                    width: bits - offset,
                                }]));
                            }
                        }
                    }
                    ArithGroup::Rem => {}
                }
                None
            }
            OpCode::MulConst {
                result,
                const_val,
                var,
            } => {
                if is_zero(fb.ssa, *const_val) {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *const_val,
                    });
                }
                if is_one(fb.ssa, *const_val) {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *var,
                    });
                }
                None
            }
            OpCode::Cast {
                result,
                value,
                target,
            } => {
                if matches!(target, CastTarget::Nop) {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *value,
                    });
                }
                // cast(cast(x, T), T) → cast(x, T)
                if let Some(ValueDefinition::Instruction(
                    _,
                    _,
                    OpCode::Cast {
                        result: _,
                        value: _,
                        target: inner_target,
                    },
                )) = defs.get_definition(*value)
                {
                    if inner_target == target {
                        return Some(Rewrite::Alias {
                            result: *result,
                            target: *value,
                        });
                    }
                }
                // ValueOf(x) → x for a pure x, which an earlier fold here can produce.
                if matches!(target, CastTarget::ValueOf)
                    && !types.get_value_type(*value).is_witness_of()
                {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *value,
                    });
                }
                // ValueOf(WriteWitness(_, hint)) → hint (the slot's hint value IS what ValueOf
                // strips back to). Sound by witgen's semantics.
                if matches!(target, CastTarget::ValueOf)
                    && let Some(ValueDefinition::Instruction(
                        _,
                        _,
                        OpCode::WriteWitness {
                            result: _,
                            value: hint,
                            column: None,
                        },
                    )) = defs.get_definition(*value)
                {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *hint,
                    });
                }
                if matches!(target, CastTarget::ValueOf)
                    && let Some(ValueDefinition::Instruction(
                        _,
                        _,
                        OpCode::WriteWitnesses {
                            results, values, ..
                        },
                    )) = defs.get_definition(*value)
                    && let Some(index) = results.iter().position(|r| r == value)
                {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: values[index],
                    });
                }
                None
            }
            OpCode::Not { result, value } => {
                // ~~x → x
                if let Some(ValueDefinition::Instruction(
                    _,
                    _,
                    OpCode::Not {
                        result: _,
                        value: inner,
                    },
                )) = defs.get_definition(*value)
                {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *inner,
                    });
                }
                None
            }
            OpCode::Select {
                result,
                cond: _,
                if_t,
                if_f,
            } => {
                if *if_t == *if_f {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *if_t,
                    });
                }
                None
            }
            OpCode::BitRange {
                result,
                value,
                offset,
                width,
            } => {
                if *offset == 0 && *width == types.get_value_type(*value).get_bit_size(fb.field()) {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *value,
                    });
                }
                None
            }
            OpCode::Cmp {
                kind: CmpKind::Eq,
                result,
                lhs,
                rhs,
            } if *lhs == *rhs => materialize_one(types, *result, fb),
            OpCode::WriteWitness {
                result: Some(result),
                value,
                column: None,
            } => {
                // WriteWitness(ValueOf(x)) → x. The new slot's hint is x's
                // value, so honest prover fills both identically; merging is
                // equivalent to the always-true constraint new == x.
                if let Some(ValueDefinition::Instruction(
                    _,
                    _,
                    OpCode::Cast {
                        result: _,
                        value: inner,
                        target: CastTarget::ValueOf,
                    },
                )) = defs.get_definition(*value)
                {
                    return Some(Rewrite::Alias {
                        result: *result,
                        target: *inner,
                    });
                }
                None
            }
            _ => None,
        }
    }
}

fn materialize_const(
    types: &FunctionTypeInfo,
    result: ValueId,
    fb: &mut HLFunctionBuilder<'_>,
    pure_value: impl Fn(&TypeExpr) -> Option<Constant>,
) -> Option<Rewrite> {
    let ty = types.get_value_type(result).clone();
    let inner = ty.strip_witness();
    let value = pure_value(&inner.expr)?;
    if ty.is_witness_of() {
        let tmp = fb.ssa.add_const(value);
        Some(Rewrite::Replace(vec![OpCode::Cast {
            result,
            value: tmp,
            target: CastTarget::WitnessOf,
        }]))
    } else {
        let canon = fb.ssa.add_const(value);
        Some(Rewrite::Alias {
            result,
            target: canon,
        })
    }
}

fn materialize_zero(
    types: &FunctionTypeInfo,
    result: ValueId,
    fb: &mut HLFunctionBuilder<'_>,
) -> Option<Rewrite> {
    let field = fb.field();
    materialize_const(types, result, fb, move |t| match t {
        TypeExpr::Int(s) => Some(Constant::int(*s, 0)),
        TypeExpr::Field => Some(Constant::Field(field.zero())),
        _ => None,
    })
}

fn materialize_one(
    types: &FunctionTypeInfo,
    result: ValueId,
    fb: &mut HLFunctionBuilder<'_>,
) -> Option<Rewrite> {
    let field = fb.field();
    materialize_const(types, result, fb, move |t| match t {
        TypeExpr::Int(s) => Some(Constant::int(*s, 1)),
        TypeExpr::Field => Some(Constant::Field(field.one())),
        _ => None,
    })
}

fn is_zero(ssa: &HLSSA, v: ValueId) -> bool {
    match ssa.get_const(v).as_deref() {
        Some(Constant::Int(pattern)) => pattern.is_zero(),
        Some(Constant::Field(f)) => f.is_zero(),
        _ => false,
    }
}

fn is_one(ssa: &HLSSA, v: ValueId) -> bool {
    match ssa.get_const(v).as_deref() {
        Some(Constant::Int(pattern)) => pattern.is_one(),
        Some(Constant::Field(f)) => f.is_one(),
        _ => false,
    }
}

/// Whether `v` is the constant one under the operation's reading: in a signed `int1` the pattern
/// `1` is `-1`.
fn is_one_under(ssa: &HLSSA, v: ValueId, signed: bool) -> bool {
    match ssa.get_const(v).as_deref() {
        Some(Constant::Int(pattern)) if signed && pattern.bits() == 1 => false,
        _ => is_one(ssa, v),
    }
}

fn is_all_ones(ssa: &HLSSA, v: ValueId) -> bool {
    match ssa.get_const(v).as_deref() {
        Some(Constant::Int(pattern)) => pattern.is_all_ones(),
        _ => false,
    }
}

fn const_as_usize(ssa: &HLSSA, v: ValueId) -> Option<usize> {
    match ssa.get_const(v).as_deref() {
        Some(Constant::Int(pattern)) => usize::try_from(pattern).ok(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::ssa::{Terminator, hlssa::builder::HLEmitter};
    use mavros_artifacts::FieldConfig;

    /// A strip of a value a fold has made pure folds away, not an ICE: `w * 0` folds to the
    /// constant zero, leaving a `ValueOf` of a pure value.
    #[test]
    fn a_strip_of_a_value_folded_pure_is_that_value() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let (witness, product, stripped) =
            (ssa.fresh_value(), ssa.fresh_value(), ssa.fresh_value());
        let zero = ssa.add_const(Constant::Field(ssa.field().zero()));
        let mut builder = HLSSABuilder::new(&mut ssa);
        builder.modify_function(main, |fb| {
            fb.function.add_return_type(Type::field());
            let entry = fb.function.get_entry_id();
            fb.function
                .get_block_mut(entry)
                .push_parameter(witness, Type::witness_of(Type::field()));
            let mut block = fb.test_block(entry);
            block.emit(OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UMul,
                result: product,
                lhs: witness,
                rhs: zero,
            });
            block.emit(OpCode::Cast {
                result: stripped,
                value: product,
                target: CastTarget::ValueOf,
            });
            block.terminate_return(vec![stripped]);
        });

        let flow = FlowAnalysis::run(&ssa);
        Simplifier::new().do_run(&mut ssa, &flow);

        let function = ssa.get_function(main);
        let entry = function.get_block(function.get_entry_id());
        assert_eq!(entry.get_instructions().count(), 0, "both fold away");
        assert!(
            matches!(entry.get_terminator(), Some(Terminator::Return(values)) if values == &vec![zero]),
            "the strip is the zero it strips"
        );
    }

    /// `main(x: WitnessOf<typ>) -> (0 - (0 - x))` after simplification: what it returns, and how
    /// many instructions are left.
    fn double_subtraction_of(typ: Type, zero: Constant) -> (ValueId, ValueId, usize) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let (x, inner, outer) = (ssa.fresh_value(), ssa.fresh_value(), ssa.fresh_value());
        let zero = ssa.add_const(zero);
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            fb.function.add_return_type(Type::witness_of(typ.clone()));
            let entry = fb.function.get_entry_id();
            fb.function
                .get_block_mut(entry)
                .push_parameter(x, Type::witness_of(typ));
            let mut block = fb.test_block(entry);
            for (result, rhs) in [(inner, x), (outer, inner)] {
                block.emit(OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::USub,
                    result,
                    lhs: zero,
                    rhs,
                });
            }
            block.terminate_return(vec![outer]);
        });

        let flow = FlowAnalysis::run(&ssa);
        Simplifier::new().do_run(&mut ssa, &flow);

        let function = ssa.get_function(main);
        let entry = function.get_block(function.get_entry_id());
        let Some(Terminator::Return(values)) = entry.get_terminator() else {
            panic!("main returns");
        };
        (x, values[0], entry.get_instructions().count())
    }

    /// A field's `0 - (0 - x)` is `x`. The outer subtraction folds away, and the inner one is left
    /// unused for DCE.
    #[test]
    fn a_double_negation_of_an_element_is_the_element() {
        let field = HLSSA::with_main(FieldConfig::bn254(), "main".to_string()).field();
        let (x, returned, left) =
            double_subtraction_of(Type::field(), Constant::Field(field.zero()));
        assert_eq!(returned, x);
        assert_eq!(left, 1);
    }

    /// `w - (w - c)` folds to a pure constant `c` under a witnessed result, so the result stays a
    /// witness, the cast of `c` to one.
    #[test]
    fn a_fold_to_a_pure_value_keeps_a_witnessed_result_witnessed() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let (w, inner, outer) = (ssa.fresh_value(), ssa.fresh_value(), ssa.fresh_value());
        let five = ssa.add_const(Constant::Field(ssa.field().constant(5u64)));
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            fb.function.add_return_type(Type::witness_of(Type::field()));
            let entry = fb.function.get_entry_id();
            fb.function
                .get_block_mut(entry)
                .push_parameter(w, Type::witness_of(Type::field()));
            let mut block = fb.test_block(entry);
            for (result, rhs) in [(inner, five), (outer, inner)] {
                block.emit(OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::USub,
                    result,
                    lhs: w,
                    rhs,
                });
            }
            block.terminate_return(vec![outer]);
        });

        let flow = FlowAnalysis::run(&ssa);
        Simplifier::new().do_run(&mut ssa, &flow);

        let function = ssa.get_function(main);
        let entry = function.get_block(function.get_entry_id());
        assert!(
            entry.get_instructions().any(|op| matches!(
                op,
                OpCode::Cast { result, value, target: CastTarget::WitnessOf }
                    if *result == outer && *value == five
            )),
            "the result is `c` cast to a witness"
        );
        assert!(
            matches!(entry.get_terminator(), Some(Terminator::Return(values)) if values == &vec![outer])
        );
    }

    /// Whether the witgen simplifier turns `((x as Field) <kind> rhs) as int(bits)` into the integer
    /// `kind` of `x: int(operand_bits)` and `rhs`: the field constant `constant`, or else
    /// `y as Field` for a second parameter `y`.
    fn field_arith_becomes_integer(
        operand_bits: usize,
        bits: usize,
        kind: BinaryArithOpKind,
        constant: Option<u64>,
    ) -> bool {
        let mut ssa = HLSSA::with_main(FieldConfig::goldilocks(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let [x, y, x_field, y_field, wide, result] = std::array::from_fn(|_| ssa.fresh_value());
        let rhs = match constant {
            Some(value) => ssa.add_const(Constant::Field(ssa.field().constant(value))),
            None => y_field,
        };
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            fb.function.add_return_type(Type::int(bits));
            let entry = fb.function.get_entry_id();
            for parameter in [x, y] {
                fb.function
                    .get_block_mut(entry)
                    .push_parameter(parameter, Type::int(operand_bits));
            }
            let mut block = fb.test_block(entry);
            for (result, value) in [(x_field, x), (y_field, y)] {
                block.emit(OpCode::Cast {
                    result,
                    value,
                    target: CastTarget::Field,
                });
            }
            block.emit(OpCode::BinaryArithOp {
                kind,
                result: wide,
                lhs: x_field,
                rhs,
            });
            block.emit(OpCode::Cast {
                result,
                value: wide,
                target: CastTarget::Int(bits),
            });
            block.terminate_return(vec![result]);
        });

        let flow = FlowAnalysis::run(&ssa);
        Simplifier::witgen().do_run(&mut ssa, &flow);

        let function = ssa.get_function(main);
        let entry = function.get_block(function.get_entry_id());
        entry.get_instructions().any(|op| {
            matches!(
                op,
                OpCode::BinaryArithOp { kind: lowered, result: defined, lhs, rhs }
                    if *lowered == kind
                        && *defined == result
                        && *lhs == x
                        && (constant.is_some() || *rhs == y)
            )
        })
    }

    #[test]
    fn a_field_sum_or_product_of_integers_cast_back_is_the_integer_operation() {
        for (bits, kind, constant) in [
            // The widest of each on Goldilocks.
            (62, BinaryArithOpKind::UAdd, None),
            (32, BinaryArithOpKind::UMul, None),
            (8, BinaryArithOpKind::UMul, Some(255)),
        ] {
            assert!(
                field_arith_becomes_integer(bits, bits, kind, constant),
                "{kind:?} at {bits} bits"
            );
        }
    }

    #[test]
    fn a_field_result_that_differs_from_the_integer_one_stays_a_field_result() {
        for (operand_bits, bits, kind, constant) in [
            // Past the modulus on Goldilocks.
            (63, 63, BinaryArithOpKind::UAdd, None),
            (33, 33, BinaryArithOpKind::UMul, None),
            // A borrow is `p - d`.
            (32, 32, BinaryArithOpKind::USub, None),
            // Narrower operands would wrap at their own width.
            (8, 32, BinaryArithOpKind::UAdd, None),
            // A constant that is no `int8`.
            (8, 8, BinaryArithOpKind::UMul, Some(258)),
        ] {
            assert!(
                !field_arith_becomes_integer(operand_bits, bits, kind, constant),
                "{kind:?} at {bits} bits"
            );
        }
    }

    /// An integer's `0 - x` traps for any `x` but zero, so `0 - (0 - x)` keeps both subtractions.
    #[test]
    fn a_double_negation_of_an_integer_keeps_its_trap() {
        let (x, returned, left) = double_subtraction_of(Type::int(8), Constant::int(8, 0));
        assert_ne!(returned, x);
        assert_eq!(left, 2);
    }
}
