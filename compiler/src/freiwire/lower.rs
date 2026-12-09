//! Freiwire to HLSSA, one construct at a time, with the program's own witness types.
//!
//! | freiwire                   | HLSSA                                                         |
//! | -------------------------- | ------------------------------------------------------------- |
//! | `wire`                     | `WitnessOf(Field)`                                            |
//! | `(wint n)`                 | `WitnessOf(Int(n))`                                           |
//! | `field`, `(int n)`, `bool` | `Field`, `Int(n)`, `Int(1)`                                   |
//! | `unit`                     | the empty tuple                                               |
//! | `(prod a b)`               | a pair                                                        |
//! | `(vec n t)`                | `Array<t, n>`                                                 |
//! | `(array t)`                | `Slice<t>`                                                    |
//! | `define`, `main`           | a function of one parameter and one result                    |
//! | `app`                      | a constrained call                                            |
//! | `if`                       | `JmpIf` to two blocks, joined in a block with one parameter   |
//! | `loop`                     | a body block on the state, `JmpIf` to a back edge or the exit |
//! | `hint`                     | an unconstrained call, its results written as fresh witnesses |
//!
//! Lean's total `bv…` operations are lowered exactly, out of checked operations that never reject
//! where they are used. Every other operation maps to the HLSSA operation of the same meaning.

use std::{path::Path, sync::Arc};

use freigen_ast::{
    BigUint, BlockBody, Builtin, BvOp, CmpOp, IntOp, Rhs, Span, Stmts, Tp, Val, VarId,
};
use freiwire::{BaseTp, Freiwire, Op, Program};
use mavros_artifacts::{FieldConfig, FieldElement};
use mavros_int_semantics::IntBits;

use super::Error;
use crate::{
    collections::HashMap,
    compiler::ssa::{
        FunctionId, SourceLocation, SourcePosition, Terminator, ValueId,
        hlssa::{
            BinaryArithOpKind, CastTarget, HLSSA, OpCode, SequenceTargetType, SliceOpDir, Type,
            builder::{HLBlockEmitter, HLEmitter, HLSSABuilder, two_pow_pattern},
        },
    },
};

/// Lowers `program`, read from `path`, over `field`.
pub(super) fn lower(program: &Program, path: &Path, field: FieldConfig) -> Result<HLSSA, Error> {
    let mut ssa = HLSSA::with_main(field, "main".to_string());
    let main_id = ssa.get_unique_entrypoint_id();
    let mut functions = HashMap::default();
    for define in &program.defines {
        let id = ssa.add_function(program.vars.name(define.var).to_string());
        functions.insert(define.var, id);
    }

    let mut lowerer = Lowerer {
        program,
        path,
        file: Arc::from(path.to_string_lossy().as_ref()),
        functions,
        hints: Vec::new(),
    };
    let main = &program.main;
    lowerer.lower_function(
        &mut ssa,
        main_id,
        Function {
            name: "main".to_string(),
            param: main.param,
            out: &main.out,
            body: &main.body,
            span: main.span,
        },
    )?;
    for define in &program.defines {
        let id = lowerer.functions[&define.var];
        lowerer.lower_function(
            &mut ssa,
            id,
            Function {
                name: program.vars.name(define.var).to_string(),
                param: define.param,
                out: &define.out,
                body: &define.body,
                span: define.span,
            },
        )?;
    }
    // A hint's body is lowered once the function that holds it is done; it may hold hints itself.
    while let Some(hint) = lowerer.hints.pop() {
        lowerer.lower_function(
            &mut ssa,
            hint.function,
            Function {
                name: hint.name,
                param: hint.block.param,
                out: program.vars.tp(hint.block.body.ret),
                body: &hint.block.body,
                span: hint.span,
            },
        )?;
    }
    Ok(ssa)
}

/// What [`Lowerer::lower_function`] needs of a definition, `main` or a hint's body.
struct Function<'p> {
    name: String,
    param: VarId,
    out: &'p Tp<Freiwire>,
    body: &'p Stmts<Freiwire>,
    span: Span,
}

/// A hint whose body is still to be lowered, into `function`.
struct PendingHint<'p> {
    function: FunctionId,
    block: &'p BlockBody<Freiwire>,
    name: String,
    span: Span,
}

struct Lowerer<'p> {
    program: &'p Program,
    path: &'p Path,
    /// `path`, as instructions' locations name it.
    file: Arc<str>,
    /// The function of each `define`, by the variable it binds.
    functions: HashMap<VarId, FunctionId>,
    hints: Vec<PendingHint<'p>>,
}

/// The value of each variable in scope. Freigen binds every variable once, before its uses.
type Env = HashMap<VarId, ValueId>;

impl<'p> Lowerer<'p> {
    fn lower_function(
        &mut self,
        ssa: &mut HLSSA,
        id: FunctionId,
        function: Function<'p>,
    ) -> Result<(), Error> {
        let param_type = self.hl_type(
            self.program.vars.tp(function.param),
            function.span,
            &function.name,
        )?;
        let out_type = self.hl_type(function.out, function.span, &function.name)?;
        let location = self.location(function.span);
        HLSSABuilder::new(ssa).modify_function(id, |b| {
            b.function.add_return_type(out_type);
            let entry = b.function.get_entry_id();
            let mut e = b.block(entry).with_source_location(location);
            let mut env = Env::default();
            let param = e.add_parameter(param_type);
            env.insert(function.param, param);
            let result = self.lower_stmts(&mut e, &mut env, function.body)?;
            e.terminate_return(vec![result]);
            Ok(())
        })
    }

    fn lower_stmts(
        &mut self,
        e: &mut HLBlockEmitter<'_>,
        env: &mut Env,
        stmts: &'p Stmts<Freiwire>,
    ) -> Result<ValueId, Error> {
        for binding in &stmts.lets {
            let location = self.location(binding.span);
            let value = e.emit_with_location(location, |e| {
                self.lower_let(e, env, binding.var, &binding.rhs, binding.span)
            })?;
            env.insert(binding.var, value);
        }
        Ok(env[&stmts.ret])
    }

    fn lower_let(
        &mut self,
        e: &mut HLBlockEmitter<'_>,
        env: &mut Env,
        var: VarId,
        rhs: &'p Rhs<Freiwire>,
        span: Span,
    ) -> Result<ValueId, Error> {
        let tp = self.program.vars.tp(var);
        match rhs {
            Rhs::Lit(value) => self.literal(e, value, tp, span, var),
            Rhs::Builtin(builtin, args) => self.builtin(e, env, *builtin, args, tp, span, var),
            Rhs::Lam { .. } => Err(self.unsupported(
                span,
                var,
                "a local function (`fun`) is not lowered: programs are printed with `Lift.emit`, \
                 which eliminates the join points that print as them",
            )),
            Rhs::App(callee, arg) => {
                let Some(function) = self.functions.get(callee) else {
                    return Err(self.unsupported(
                        span,
                        var,
                        format!(
                            "`{}` is not a `define`, and only defines are called",
                            self.program.vars.name(*callee)
                        ),
                    ));
                };
                Ok(e.call(*function, vec![env[arg]], 1)[0])
            }
            Rhs::If(cond, then_branch, else_branch) => {
                let result_type = self.hl_type(tp, span, self.program.vars.name(var))?;
                let (then_block, _) = e.add_block();
                let (else_block, _) = e.add_block();
                let (join_block, _) = e.add_block();
                let result = e.fresh_value();
                e.function
                    .get_block_mut(join_block)
                    .push_parameter(result, result_type);
                e.seal_and_switch(
                    Terminator::JmpIf(env[cond], then_block, else_block),
                    then_block,
                );
                let then_value = self.lower_stmts(e, env, then_branch)?;
                e.seal_and_switch(Terminator::Jmp(join_block, vec![then_value]), else_block);
                let else_value = self.lower_stmts(e, env, else_branch)?;
                e.seal_and_switch(Terminator::Jmp(join_block, vec![else_value]), join_block);
                Ok(result)
            }
            // The body runs at least once. It returns `(next, keep_going)`, and the loop's value is
            // the last `next`, which dominates the exit.
            Rhs::Loop { init, param, body } => {
                let state_type = self.hl_type(
                    self.program.vars.tp(*param),
                    span,
                    self.program.vars.name(*param),
                )?;
                let (body_block, _) = e.add_block();
                let (back_block, _) = e.add_block();
                let (exit_block, _) = e.add_block();
                let state = e.fresh_value();
                e.function
                    .get_block_mut(body_block)
                    .push_parameter(state, state_type);
                env.insert(*param, state);
                e.seal_and_switch(Terminator::Jmp(body_block, vec![env[init]]), body_block);
                let stepped = self.lower_stmts(e, env, body)?;
                let next = e.tuple_proj(stepped, 0);
                let keep_going = e.tuple_proj(stepped, 1);
                e.seal_and_switch(
                    Terminator::JmpIf(keep_going, back_block, exit_block),
                    back_block,
                );
                e.seal_and_switch(Terminator::Jmp(body_block, vec![next]), exit_block);
                Ok(next)
            }
            Rhs::Op { op, args, blocks } => self.op(e, env, op, args, blocks, span, var),
        }
    }

    fn literal(
        &mut self,
        e: &mut HLBlockEmitter<'_>,
        value: &Val,
        tp: &Tp<Freiwire>,
        span: Span,
        var: VarId,
    ) -> Result<ValueId, Error> {
        Ok(match (value, tp) {
            (Val::Int(n), Tp::Int(bits)) => e.int_const(IntBits::from_biguint(*bits as usize, n)),
            (Val::Bool(b), Tp::Bool) => e.int_const(IntBits::from_u128(1, u128::from(*b))),
            (Val::Unit, Tp::Unit) => e.mk_tuple(vec![], vec![]),
            (Val::Pair(first, second), Tp::Prod(first_tp, second_tp)) => {
                let first_value = self.literal(e, first, first_tp, span, var)?;
                let second_value = self.literal(e, second, second_tp, span, var)?;
                let types = vec![
                    self.hl_type(first_tp, span, self.program.vars.name(var))?,
                    self.hl_type(second_tp, span, self.program.vars.name(var))?,
                ];
                e.mk_tuple(vec![first_value, second_value], types)
            }
            (Val::Vec(elements), Tp::Vec(len, element_tp)) => {
                let element_type = self.hl_type(element_tp, span, self.program.vars.name(var))?;
                let values = elements
                    .iter()
                    .map(|element| self.literal(e, element, element_tp, span, var))
                    .collect::<Result<_, _>>()?;
                e.mk_seq(
                    values,
                    SequenceTargetType::Array(*len as usize),
                    element_type,
                )
            }
            (Val::Array(elements), Tp::Array(element_tp)) => {
                let element_type = self.hl_type(element_tp, span, self.program.vars.name(var))?;
                let values = elements
                    .iter()
                    .map(|element| self.literal(e, element, element_tp, span, var))
                    .collect::<Result<_, _>>()?;
                e.mk_seq(values, SequenceTargetType::Slice, element_type)
            }
            _ => {
                return Err(self.unsupported(
                    span,
                    var,
                    format!("the literal {value:?} is not a value of its type {tp:?}"),
                ));
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn builtin(
        &mut self,
        e: &mut HLBlockEmitter<'_>,
        env: &Env,
        builtin: Builtin,
        args: &[VarId],
        tp: &Tp<Freiwire>,
        span: Span,
        var: VarId,
    ) -> Result<ValueId, Error> {
        let arg = |i: usize| env[&args[i]];
        let arg_tp = |i: usize| self.program.vars.tp(args[i]);
        let name = self.program.vars.name(var);
        Ok(match builtin {
            Builtin::Arith(op) => e.bin(int_op_kind(op), arg(0), arg(1)),
            Builtin::Cmp(CmpOp::Eq) => e.eq(arg(0), arg(1)),
            Builtin::Cmp(CmpOp::ULt) => e.ult(arg(0), arg(1)),
            Builtin::Cmp(CmpOp::SLt) => e.slt(arg(0), arg(1)),
            Builtin::Cast => {
                let (from, to) = (int_width(arg_tp(0)), int_width(tp));
                resize(e, arg(0), from, to)
            }
            Builtin::SExt => {
                let (from, to) = (int_width(arg_tp(0)), int_width(tp));
                sign_extend(e, arg(0), from, to)
            }
            Builtin::Not => e.not(arg(0)),
            Builtin::Bv(op) => total_op(e, op, arg(0), arg(1), int_width(arg_tp(0))),
            Builtin::BvNeg => {
                let bits = int_width(arg_tp(0));
                let zero = e.int_const(IntBits::zero(bits));
                total_op(e, BvOp::Sub, zero, arg(0), bits)
            }
            Builtin::BvULe => {
                let greater = e.ult(arg(1), arg(0));
                e.not(greater)
            }
            Builtin::BvSLe => {
                let greater = e.slt(arg(1), arg(0));
                e.not(greater)
            }
            Builtin::BoolNot => e.not(arg(0)),
            Builtin::BoolAnd => e.and(arg(0), arg(1)),
            Builtin::BoolOr => e.or(arg(0), arg(1)),
            Builtin::BoolEq => e.eq(arg(0), arg(1)),
            Builtin::Pair => {
                let types = vec![
                    self.hl_type(arg_tp(0), span, name)?,
                    self.hl_type(arg_tp(1), span, name)?,
                ];
                e.mk_tuple(vec![arg(0), arg(1)], types)
            }
            Builtin::Fst => e.tuple_proj(arg(0), 0),
            Builtin::Snd => e.tuple_proj(arg(0), 1),
            Builtin::ArrEmpty => {
                let Tp::Array(element) = tp else {
                    return Err(self.unsupported(span, var, "`arrEmpty` binds an `array`"));
                };
                let element_type = self.hl_type(element, span, name)?;
                e.mk_seq(vec![], SequenceTargetType::Slice, element_type)
            }
            Builtin::ArrPush => e.slice_push(arg(0), vec![arg(1)], SliceOpDir::Back),
            Builtin::ArrGet | Builtin::VecGet => e.array_get(arg(0), arg(1)),
            Builtin::ArrSet | Builtin::VecSet => e.array_set(arg(0), arg(1), arg(2)),
            Builtin::ArrLen => e.slice_len(arg(0)),
            Builtin::VecLit => {
                let Tp::Vec(len, element) = tp else {
                    return Err(self.unsupported(span, var, "`vecLit` binds a `vec`"));
                };
                let element_type = self.hl_type(element, span, name)?;
                let values = args.iter().map(|arg| env[arg]).collect();
                e.mk_seq(
                    values,
                    SequenceTargetType::Array(*len as usize),
                    element_type,
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn op(
        &mut self,
        e: &mut HLBlockEmitter<'_>,
        env: &Env,
        op: &Op,
        args: &[VarId],
        blocks: &'p [BlockBody<Freiwire>],
        span: Span,
        var: VarId,
    ) -> Result<ValueId, Error> {
        let arg = |i: usize| env[&args[i]];
        let field = e.field();
        // A constraint operation takes one argument, a pair.
        let pair = |e: &mut HLBlockEmitter<'_>| {
            let pair = arg(0);
            (e.tuple_proj(pair, 0), e.tuple_proj(pair, 1))
        };
        let unit = |e: &mut HLBlockEmitter<'_>| e.mk_tuple(vec![], vec![]);
        Ok(match op {
            Op::FAdd | Op::WAdd => e.uadd(arg(0), arg(1)),
            Op::FSub | Op::WSub => e.usub(arg(0), arg(1)),
            Op::FMul => e.umul(arg(0), arg(1)),
            Op::WScale => e.umul(arg(0), arg(1)),
            Op::FNeg | Op::WNeg => {
                let zero = e.field_const(field.zero());
                e.usub(zero, arg(0))
            }
            // Rejects a zero divisor.
            Op::FDiv => {
                let zero = e.field_const(field.zero());
                let divisor_is_zero = e.eq(arg(1), zero);
                let no = e.int_const(IntBits::zero(1));
                e.assert_eq(divisor_is_zero, no);
                e.udiv(arg(0), arg(1))
            }
            // Freigen's own inverse: `0⁻¹ = 0`.
            Op::FInv => {
                let zero = e.field_const(field.zero());
                let one = e.field_const(field.one());
                let is_zero = e.eq(arg(0), zero);
                let divisor = choose(e, is_zero, one, arg(0), Type::field());
                let inverse = e.udiv(one, divisor);
                choose(e, is_zero, zero, inverse, Type::field())
            }
            Op::FEq => e.eq(arg(0), arg(1)),
            Op::FLit(value) => {
                let element = reduce(field, value);
                e.field_const(element)
            }
            Op::WOne => {
                let one = e.field_const(field.one());
                e.cast_to_witness_of(one)
            }
            Op::AssertR1C => {
                let (a, rest) = pair(e);
                let b = e.tuple_proj(rest, 0);
                let c = e.tuple_proj(rest, 1);
                e.emit(OpCode::AssertR1C { a, b, c });
                unit(e)
            }
            Op::RangeCheck(bits) => {
                e.rangecheck(arg(0), *bits as usize);
                unit(e)
            }
            // `b` is `a` with its `bits` bits spread out. Range-checked first, `a` is read as an
            // integer without a decomposition.
            Op::AssertSpread(bits) => {
                let bits = *bits as usize;
                let (a, b) = pair(e);
                e.rangecheck(a, bits);
                let value = e.cast_to(CastTarget::IntUnchecked(bits), a);
                let spread = e.spread(value, bits);
                let spread = e.cast_to_field(spread);
                e.assert_eq(spread, b);
                unit(e)
            }
            Op::Hint { outs, .. } => {
                let [block] = blocks else {
                    return Err(self.unsupported(span, var, "a hint has exactly one block"));
                };
                let name = format!("hint_{}", self.program.vars.name(var));
                let function = e.ssa.add_function(name.clone());
                self.hints.push(PendingHint {
                    function,
                    block,
                    name,
                    span,
                });
                let values = e.cast_to(CastTarget::Map(Box::new(CastTarget::ValueOf)), arg(0));
                let results = e.call_unconstrained(function, vec![values], 1)[0];
                let witnesses = (0..*outs)
                    .map(|i| {
                        let index = e.int_const(IntBits::from_u128(32, u128::from(i)));
                        let value = e.array_get(results, index);
                        e.write_witness(value)
                    })
                    .collect();
                e.mk_seq(
                    witnesses,
                    SequenceTargetType::Array(*outs as usize),
                    Type::witness_of(Type::field()),
                )
            }
            Op::IntOp(int_op, _) | Op::IntOpC(int_op, _) => {
                let (a, b) = pair(e);
                e.bin(int_op_kind(*int_op), a, b)
            }
            Op::IntCast(from, to) => resize(e, arg(0), *from as usize, *to as usize),
            Op::IntSExt(from, to) => sign_extend(e, arg(0), *from as usize, *to as usize),
            Op::IntConst(_) => e.cast_to_witness_of(arg(0)),
            Op::AssertIntEq(_) => {
                let (a, b) = pair(e);
                e.assert_eq(a, b);
                unit(e)
            }
        })
    }

    fn hl_type(&self, tp: &Tp<Freiwire>, span: Span, var: &str) -> Result<Type, Error> {
        hl_type(tp).map_err(|message| Error::Unsupported {
            path: self.path.to_path_buf(),
            line: span.line,
            column: span.col,
            var: var.to_string(),
            message,
        })
    }

    fn location(&self, span: Span) -> SourceLocation {
        let position = SourcePosition::new(u64::from(span.line), u64::from(span.col));
        SourceLocation::new(self.file.clone(), position, position)
    }

    fn unsupported(&self, span: Span, var: VarId, message: impl Into<String>) -> Error {
        Error::Unsupported {
            path: self.path.to_path_buf(),
            line: span.line,
            column: span.col,
            var: self.program.vars.name(var).to_string(),
            message: message.into(),
        }
    }
}

fn hl_type(tp: &Tp<Freiwire>) -> Result<Type, String> {
    Ok(match tp {
        Tp::Base(BaseTp::Field) => Type::field(),
        Tp::Base(BaseTp::Wire) => Type::witness_of(Type::field()),
        Tp::Base(BaseTp::WInt(bits)) => Type::witness_of(Type::int(*bits as usize)),
        Tp::Int(bits) => Type::int(*bits as usize),
        Tp::Bool => Type::bool(),
        Tp::Unit => Type::tuple_of(vec![]),
        Tp::Array(element) => hl_type(element)?.slice_of(),
        Tp::Vec(len, element) => hl_type(element)?.array_of(*len as usize),
        Tp::Prod(first, second) => Type::tuple_of(vec![hl_type(first)?, hl_type(second)?]),
        Tp::Fn(..) => {
            return Err("a function value is not lowered: only defines are functions".to_string());
        }
    })
}

/// The width of an `(int n)` or `(wint n)`. Freigen prints only well-typed programs.
fn int_width(tp: &Tp<Freiwire>) -> usize {
    match tp {
        Tp::Int(bits) | Tp::Base(BaseTp::WInt(bits)) => *bits as usize,
        _ => ice!("an integer operation on {tp:?}"),
    }
}

fn int_op_kind(op: IntOp) -> BinaryArithOpKind {
    match op {
        IntOp::UAdd => BinaryArithOpKind::UAdd,
        IntOp::SAdd => BinaryArithOpKind::SAdd,
        IntOp::USub => BinaryArithOpKind::USub,
        IntOp::SSub => BinaryArithOpKind::SSub,
        IntOp::UMul => BinaryArithOpKind::UMul,
        IntOp::SMul => BinaryArithOpKind::SMul,
        IntOp::UDiv => BinaryArithOpKind::UDiv,
        IntOp::SDiv => BinaryArithOpKind::SDiv,
        IntOp::URem => BinaryArithOpKind::URem,
        IntOp::SRem => BinaryArithOpKind::SRem,
        IntOp::And => BinaryArithOpKind::And,
        IntOp::Or => BinaryArithOpKind::Or,
        IntOp::Xor => BinaryArithOpKind::Xor,
        // The amount is read as an unsigned magnitude.
        IntOp::Shl => BinaryArithOpKind::UShl,
        IntOp::UShr => BinaryArithOpKind::UShr,
        IntOp::SShr => BinaryArithOpKind::SShr,
    }
}

/// The low `to` bits of an integer of `from` bits, zero-extended.
fn resize(e: &mut HLBlockEmitter<'_>, value: ValueId, from: usize, to: usize) -> ValueId {
    if from == to {
        value
    } else {
        e.cast_to(CastTarget::Int(to), value)
    }
}

/// The low `to` bits of an integer of `from` bits, sign-extended.
fn sign_extend(e: &mut HLBlockEmitter<'_>, value: ValueId, from: usize, to: usize) -> ValueId {
    if to > from {
        e.sext(value, from, to)
    } else {
        resize(e, value, from, to)
    }
}

/// `if_t` where `cond` holds and `if_f` elsewhere, both of `typ`, by a branch: as the Noir path
/// lowers a choice between values that are not witnesses. A `Select` stands for a choice made by a
/// witness, which only the witness-generation half of the program lowers.
fn choose(
    e: &mut HLBlockEmitter<'_>,
    cond: ValueId,
    if_t: ValueId,
    if_f: ValueId,
    typ: Type,
) -> ValueId {
    e.build_if_else(cond, vec![typ], |_| vec![if_t], |_| vec![if_f])[0]
}

/// `value` reduced into `field`, as `(fLit value)` means.
fn reduce(field: FieldConfig, value: &BigUint) -> FieldElement {
    let modulus = BigUint::from_slice(
        &field
            .modulus_limbs()
            .iter()
            .flat_map(|limb| [*limb as u32, (*limb >> 32) as u32])
            .collect::<Vec<_>>(),
    );
    let reduced: Vec<u64> = (value % modulus).iter_u64_digits().collect();
    field
        .from_canonical_limbs(&reduced)
        .unwrap_or_else(|| ice!("a reduced constant is canonical"))
}

/// Lean's total `BitVec` operation `op` on two `bits`-wide integers, out of checked operations
/// that never reject on the operands they are given.
fn total_op(e: &mut HLBlockEmitter<'_>, op: BvOp, a: ValueId, b: ValueId, bits: usize) -> ValueId {
    let zero = e.int_const(IntBits::zero(bits));
    let one = e.int_const(IntBits::one(bits));
    // Wrapping arithmetic: the checked operation one size up, where it cannot overflow, cut back.
    let wide = |e: &mut HLBlockEmitter<'_>, wide_bits: usize| {
        (resize(e, a, bits, wide_bits), resize(e, b, bits, wide_bits))
    };
    // A divisor of zero, and the one signed division that overflows, take `1` instead; the caller
    // picks the answer Lean gives for them.
    let safe_divisor = |e: &mut HLBlockEmitter<'_>, signed: bool| {
        let divisor_is_zero = e.eq(b, zero);
        let replace = if signed {
            let min = e.int_const(two_pow_pattern(bits, bits - 1));
            let minus_one = e.int_const(IntBits::all_ones(bits));
            let a_is_min = e.eq(a, min);
            let b_is_minus_one = e.eq(b, minus_one);
            let overflows = e.and(a_is_min, b_is_minus_one);
            e.or(divisor_is_zero, overflows)
        } else {
            divisor_is_zero
        };
        (divisor_is_zero, choose(e, replace, one, b, Type::int(bits)))
    };
    // A shift amount past the width shifts every bit out.
    let in_range = |e: &mut HLBlockEmitter<'_>| {
        let width = e.int_const(IntBits::from_u128(bits, bits as u128));
        e.ult(b, width)
    };
    match op {
        BvOp::Add => {
            let (wa, wb) = wide(e, bits + 1);
            let sum = e.uadd(wa, wb);
            resize(e, sum, bits + 1, bits)
        }
        BvOp::Sub => {
            let (wa, wb) = wide(e, bits + 1);
            let offset = e.int_const(two_pow_pattern(bits + 1, bits));
            let raised = e.uadd(wa, offset);
            let difference = e.usub(raised, wb);
            resize(e, difference, bits + 1, bits)
        }
        BvOp::Mul => {
            let (wa, wb) = wide(e, 2 * bits);
            let product = e.umul(wa, wb);
            resize(e, product, 2 * bits, bits)
        }
        BvOp::UDiv => {
            let (divisor_is_zero, divisor) = safe_divisor(e, false);
            let quotient = e.udiv(a, divisor);
            choose(e, divisor_is_zero, zero, quotient, Type::int(bits))
        }
        BvOp::UMod => {
            let (divisor_is_zero, divisor) = safe_divisor(e, false);
            let remainder = e.urem(a, divisor);
            choose(e, divisor_is_zero, a, remainder, Type::int(bits))
        }
        // `INT_MIN / -1` wraps to `INT_MIN`, which is `INT_MIN / 1`.
        BvOp::SDiv => {
            let (divisor_is_zero, divisor) = safe_divisor(e, true);
            let quotient = e.sdiv(a, divisor);
            choose(e, divisor_is_zero, zero, quotient, Type::int(bits))
        }
        // `INT_MIN % -1` is `0`, which is `INT_MIN % 1`.
        BvOp::SRem => {
            let (divisor_is_zero, divisor) = safe_divisor(e, true);
            let remainder = e.srem(a, divisor);
            choose(e, divisor_is_zero, a, remainder, Type::int(bits))
        }
        // The remainder with the divisor's sign: a nonzero truncated remainder of the other sign
        // moves by the divisor.
        BvOp::SMod => {
            let remainder = total_op(e, BvOp::SRem, a, b, bits);
            let nonzero = {
                let is_zero = e.eq(remainder, zero);
                e.not(is_zero)
            };
            let remainder_negative = e.slt(remainder, zero);
            let divisor_negative = e.slt(b, zero);
            let signs_differ = e.xor(remainder_negative, divisor_negative);
            let adjust = e.and(nonzero, signs_differ);
            let adjusted = total_op(e, BvOp::Add, remainder, b, bits);
            choose(e, adjust, adjusted, remainder, Type::int(bits))
        }
        BvOp::Shl => {
            let in_range = in_range(e);
            let amount = choose(e, in_range, b, zero, Type::int(bits));
            let shifted = e.ushl(a, amount);
            choose(e, in_range, shifted, zero, Type::int(bits))
        }
        BvOp::UShr => {
            let in_range = in_range(e);
            let amount = choose(e, in_range, b, zero, Type::int(bits));
            let shifted = e.ushr(a, amount);
            choose(e, in_range, shifted, zero, Type::int(bits))
        }
        // Past the width, every bit is the sign: a shift by `bits - 1`.
        BvOp::SShr => {
            let in_range = in_range(e);
            let last = e.int_const(IntBits::from_u128(bits, (bits - 1) as u128));
            let amount = choose(e, in_range, b, last, Type::int(bits));
            e.sshr(a, amount)
        }
    }
}
