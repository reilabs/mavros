//! Creates specialized copies of functions for specific call-site argument values using symbolic
//! execution where beneficial.
//!
//! These specialized functions are wired in using a dispatch function mechanism similar to the one
//! in defunctionalization wherever needed. In some cases, we can call the specialized version
//! directly instead.

use std::collections::BTreeMap;

use itertools::Itertools;
use tracing::{info, instrument};

use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;
use num_bigint::BigUint;

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        Field,
        analysis::{
            click_cooper::lattice,
            instrumenter::{FunctionSignature, SpecializationSummary, Summary, ValueSignature},
            symbolic_executor::{self, AssertionFailure, SymbolicExecutor},
            types::TypeInfo,
        },
        pass_manager::{Analysis, AnalysisId, AnalysisStore, Pass, PassResult},
        ssa::{
            BlockId, FunctionId, SourceLocation, ValueId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, Blob, CastTarget, CmpKind, Constant, Endianness,
                HLFunction, HLSSA, LocatedOpCode, LookupTarget, OpCode, Radix, RefCountOp,
                SequenceTargetType, Type,
                builder::{HLEmitter, HLFunctionBuilder},
            },
        },
        util::{field_constant, limb_bit},
    },
};

/// Whether this pass folds `group` on a constant pair whose left side is `lhs`, or leaves it to
/// `ClickCooper`.
///
/// Everything except a **field division**. `lattice::eval_binary` does fold one by a nonzero
/// constant divisor — but minting that constant _here_ would move the cost estimate this pass takes
/// its own specialization decisions on, which is a change to what gets specialized rather than the
/// meaning of an operation. `ClickCooper` folds it either way, after those decisions are made.
fn folds_here(group: ArithGroup, lhs: &Constant) -> bool {
    !(group == ArithGroup::Div && matches!(lhs, Constant::Field(_)))
}

/// The scalar [`Constant`] a `ConstVal` denotes, for handing to the shared lattice folders.
///
/// Aggregates answer `None`: the folders are scalar, and an `Array`/`Blob`/`BitsOf` holds
/// `ValueId`s rather than a value this pass can evaluate.
fn const_val_scalar(value: Option<&ConstVal>) -> Option<Constant> {
    match value? {
        ConstVal::Int(v) => Some(Constant::Int(v.clone())),
        ConstVal::Field(f) => Some(Constant::Field(*f)),
        ConstVal::Array(_) | ConstVal::Blob(_) | ConstVal::BitsOf(..) => None,
    }
}

/// Assert that a recorded integer constant is the width the operation says its operands are.
///
/// A no-op for a `Field` (which has no width to disagree about) and for a value with no recorded
/// constant, and for an operation that did not name a width. See [`Val::cmp`] for why the two
/// widths agreeing is what lets the fold read one off the constant.
fn assert_recorded_width(bits: Option<usize>, recorded: Option<&Constant>, kind: CmpKind) {
    if let (Some(bits), Some(Constant::Int(pattern))) = (bits, recorded) {
        let s = pattern.bits();
        assert_eq!(
            s, bits,
            "{kind:?} on a {bits}-bit operand whose recorded constant {pattern:?} is {s}-bit: the \
             two readings of that pattern differ"
        );
    }
}

/// Intern a folded scalar constant and record its value, so later folds in the same run see it.
///
/// The specializer folds a whole callee body against one call site's arguments, so a constant it
/// mints here is an input to the next instruction it walks.
fn intern_folded(ctx: &mut SpecializationState, folded: Constant) -> Option<Val> {
    match folded {
        Constant::Int(pattern) => {
            let id = ctx.emit_constant(Constant::Int(pattern.clone()));
            ctx.const_vals.insert(id, ConstVal::Int(pattern));
            Some(Val(id))
        }
        Constant::Field(f) => {
            let id = ctx.field_const(f);
            ctx.const_vals.insert(id, ConstVal::Field(f));
            Some(Val(id))
        }
        Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

pub struct Specializer {
    pub savings_to_code_ratio: f64,
}

#[derive(Debug, Clone)]
enum ConstVal {
    /// A raw two's-complement pattern that carries its width, as [`Constant::Int`] does and for the
    /// same reason: a separate width beside the payload is a second copy that can drift.
    Int(IntBits),
    Field(Field),
    Array(Vec<ValueId>),
    Blob(Vec<ValueId>),
    BitsOf(Box<ValueId>, usize, Endianness),
}

/// A constant used as a machine index, refusing rather than truncating: an `as usize` could wrap a
/// huge value back inside a bounds check it should fail.
fn const_index(pattern: &IntBits) -> usize {
    usize::try_from(pattern).expect("ICE: a constant index is wider than the machine")
}

/// The pattern an integer `ConstVal` carries.
///
/// Consumers that care about signedness decode it themselves, using the sign the _operation_
/// names. Returns `None` for non-integer constants, which never fold.
fn int_pattern(value: Option<&ConstVal>) -> Option<&IntBits> {
    match value? {
        ConstVal::Int(v) => Some(v),
        ConstVal::Field(_) | ConstVal::Array(_) | ConstVal::Blob(_) | ConstVal::BitsOf(..) => None,
    }
}

fn const_val_as_field(value: &ConstVal, field: FieldConfig) -> Option<Field> {
    match value {
        ConstVal::Int(v) => field_constant(field, v),
        ConstVal::Field(f) => Some(*f),
        _ => None,
    }
}

/// The operands of an `a * b = c` constraint as field constants, if all three are known.
fn r1c_consts(
    ctx: &SpecializationState<'_>,
    a: &Val,
    b: &Val,
    c: &Val,
) -> Option<(Field, Field, Field)> {
    let field_const = |v: &Val| {
        ctx.const_vals
            .get(&v.0)
            .and_then(|cv| const_val_as_field(cv, ctx.field()))
    };
    Some((field_const(a)?, field_const(b)?, field_const(c)?))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Val(ValueId);

struct SpecializationState<'a> {
    /// Shared reference to the SSA, used to mint fresh `ValueId`s via `fresh_value(&self)` while
    /// the symbolic executor holds its own shared `&HLSSA` borrow.
    ssa: &'a HLSSA,

    /// The candidate function body, mutated in place during symbolic execution. The candidate's
    /// `FunctionId` is owned by the caller. This is just the body slot, taken out of the SSA so it
    /// can be modified while the executor holds the SSA shared.
    body: HLFunction,

    /// Constant values created during specialization, usually by constant folding.
    const_vals: HashMap<ValueId, ConstVal>,

    /// The source location of the original instruction the symbolic executor is currently
    /// interpreting (via `Context::on_location`); residual instructions are located there.
    /// Starts at the function entry's first instruction location, covering anything emitted before
    /// execution reaches the first instruction.
    current_location: SourceLocation,
}

impl HLEmitter for SpecializationState<'_> {
    fn fresh_value(&mut self) -> ValueId {
        self.ssa.fresh_value()
    }

    fn emit(&mut self, instruction: OpCode) {
        let entry = self.body.get_entry_id();
        let location = self.current_location.clone();
        self.body
            .get_block_mut(entry)
            .push_instruction(instruction.locate(location));
    }

    fn emit_located(&mut self, instruction: LocatedOpCode) {
        let entry = self.body.get_entry_id();
        self.body.get_block_mut(entry).push_instruction(instruction);
    }

    fn emit_constant(&mut self, value: Constant) -> ValueId {
        self.ssa.add_const(value)
    }

    fn field(&self) -> FieldConfig {
        self.ssa.field()
    }
}

impl symbolic_executor::Value<SpecializationState<'_>> for Val {
    /// `bits` is the caller's view of the operand width, and the fold reads its own off the
    /// `ConstVal::Int`s instead — the lattice needs a width from the constants anyway, and it folds
    /// only when the two operands agree on one. The two records must then _be_ the same width,
    /// which is what [`assert_recorded_width`] states: a signed comparison decodes at whichever it
    /// is told, and `Int(8, 0xFF)` is `-1` at 8 bits and `255` at 32. Asserted rather than
    /// preferred, because choosing between them would be choosing which of two disagreeing records
    /// to believe.
    fn cmp(
        &self,
        b: &Self,
        kind: CmpKind,
        bits: Option<usize>,
        ctx: &mut SpecializationState,
    ) -> Self {
        let l = const_val_scalar(ctx.const_vals.get(&self.0));
        let r = const_val_scalar(ctx.const_vals.get(&b.0));
        assert_recorded_width(bits, l.as_ref(), kind);
        assert_recorded_width(bits, r.as_ref(), kind);
        if let (Some(l), Some(r)) = (l, r)
            && let Some(folded) = lattice::eval_cmp(kind, &l, &r)
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }
        // Re-emitted under the same `kind` it came in as.
        Self(ctx.cmp(self.0, b.0, kind))
    }

    fn arith(
        &self,
        b: &Self,
        binary_arith_op_kind: BinaryArithOpKind,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        let a_const = ctx.const_vals.get(&self.0).cloned();
        let b_const = ctx.const_vals.get(&b.0).cloned();

        // Every constant pair is folded by the shared lattice evaluator rather than by a second
        // implementation here. When it declines, control falls through to the match below, which
        // emits the operation unfolded.
        if let (Some(l), Some(r)) = (
            const_val_scalar(a_const.as_ref()),
            const_val_scalar(b_const.as_ref()),
        ) && folds_here(binary_arith_op_kind.group(), &l)
            && let Some(folded) = lattice::eval_binary(binary_arith_op_kind, &l, &r, ctx.field())
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }

        // The identity rules below are this pass's own, not the lattice's: they fire on a pair
        // where only _one_ side is constant, which is not a fold at all.
        match (binary_arith_op_kind.group(), a_const, b_const) {
            (ArithGroup::Mul, Some(ConstVal::Field(f)), _) if f == ctx.field().one() => *b,
            (ArithGroup::Mul, _, Some(ConstVal::Field(f))) if f == ctx.field().one() => *self,
            (ArithGroup::Mul, Some(ConstVal::Field(f)), _) if f == ctx.field().zero() => *self,
            (ArithGroup::Mul, _, Some(ConstVal::Field(f))) if f == ctx.field().zero() => *b,

            (ArithGroup::Mul, None, None) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            }

            (ArithGroup::Add, Some(ConstVal::Field(f)), _) if f == ctx.field().zero() => *b,
            (ArithGroup::Add, _, Some(ConstVal::Field(f))) if f == ctx.field().zero() => *self,

            (ArithGroup::Add, _, _) => Self(ctx.bin(binary_arith_op_kind, self.0, b.0)),
            (ArithGroup::Sub, _, _) => Self(ctx.bin(binary_arith_op_kind, self.0, b.0)),
            (ArithGroup::Mul, _, _) => Self(ctx.bin(binary_arith_op_kind, self.0, b.0)),
            (ArithGroup::Div, _, _) => Self(ctx.bin(binary_arith_op_kind, self.0, b.0)),

            (ArithGroup::Rem, _, _) => Self(ctx.bin(binary_arith_op_kind, self.0, b.0)),

            (ArithGroup::And, _, _) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            }

            (ArithGroup::Or, _, _) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            }

            (ArithGroup::Xor, _, _) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            }

            // No constant-pair arm for any integer op: the lattice above folds every pair it
            // can, and one it declines must reach a catch-all and be emitted unfolded.
            (ArithGroup::Shl, _, _) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            }

            (ArithGroup::Shr, _, _) => {
                let res = ctx.bin(binary_arith_op_kind, self.0, b.0);
                Self(res)
            } /* No `_ => ice!("Not yet implemented")` arm: every op kind now ends in a catch-all
               * that emits the operation unfolded, so exhaustiveness checking proves an
               * unmodelled constant pair can no longer crash the compiler. Adding a variant to
               * `BinaryArithOpKind` will now fail to compile here rather than panicking at runtime. */
        }
    }

    fn assert_bool(&self, ctx: &mut SpecializationState) -> Result<(), AssertionFailure> {
        let v_const = ctx.const_vals.get(&self.0).cloned();
        // Truthiness is a property of the bit pattern. A non-integer constant keeps the
        // assertion: declining to decide is always safe.
        match int_pattern(v_const.as_ref()) {
            Some(val) => {
                if val.is_zero() {
                    return Err(AssertionFailure::new("assert failed: value is zero"));
                }
            }
            None => {
                HLEmitter::assert_bool(ctx, self.0);
            }
        }
        Ok(())
    }

    fn assert_cmp(
        kind: CmpKind,
        a: &Self,
        b: &Self,
        _bits: Option<usize>,
        ctx: &mut SpecializationState,
    ) -> Result<(), AssertionFailure> {
        let l_const = ctx.const_vals.get(&a.0);
        let r_const = ctx.const_vals.get(&b.0);
        match kind {
            CmpKind::Eq => match (l_const, r_const) {
                (Some(ConstVal::Int(l_val)), Some(ConstVal::Int(r_val))) => {
                    let (l_num, r_num) = (BigUint::from(l_val), BigUint::from(r_val));
                    if l_num != r_num {
                        return Err(AssertionFailure::new(format!(
                            "assert_cmp eq failed: {l_num} != {r_num}"
                        )));
                    }
                }
                (None, _) | (_, None) => {
                    HLEmitter::assert_cmp(ctx, kind, a.0, b.0);
                }
                _ => todo!("Not yet implemented {:?}", (l_const, r_const)),
            },
            _ => {
                HLEmitter::assert_cmp(ctx, kind, a.0, b.0);
            }
        }
        Ok(())
    }

    fn assert_r1c(
        a: &Self,
        b: &Self,
        c: &Self,
        ctx: &mut SpecializationState,
    ) -> Result<(), AssertionFailure> {
        match r1c_consts(ctx, a, b, c) {
            Some((a, b, c)) => {
                if a * b != c {
                    return Err(AssertionFailure::new(format!(
                        "assert_r1c failed: {a:?} * {b:?} != {c:?}"
                    )));
                }
            }
            None => ctx.emit(OpCode::AssertR1C {
                a: a.0,
                b: b.0,
                c: c.0,
            }),
        }
        Ok(())
    }

    fn array_get(
        &self,
        index: &Self,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Result<Self, AssertionFailure> {
        let a_const = ctx.const_vals.get(&self.0).cloned();
        let index_const = ctx.const_vals.get(&index.0).cloned();
        Ok(match (a_const, index_const) {
            (Some(ConstVal::Array(a) | ConstVal::Blob(a)), Some(ConstVal::Int(at)))
                if usize::try_from(&at).is_ok_and(|at| at < a.len()) =>
            {
                Self(a[const_index(&at)])
            }
            (Some(ConstVal::Array(_) | ConstVal::Blob(_)), Some(ConstVal::Int(_))) => {
                Self(HLEmitter::array_get(ctx, self.0, index.0))
            }
            (Some(ConstVal::BitsOf(v, size, endianness)), Some(ConstVal::Int(index)))
                if usize::try_from(&index).is_ok_and(|index| index < size) =>
            {
                let v_const = ctx.const_vals.get(v.as_ref()).cloned();
                match v_const {
                    Some(ConstVal::Field(f)) => {
                        let ix = match endianness {
                            Endianness::Little => const_index(&index),
                            Endianness::Big => size - const_index(&index) - 1,
                        };
                        let bit =
                            IntBits::from_u128(1, u128::from(limb_bit(&f.canonical_limbs(), ix)));
                        let res_v = ctx.emit_constant(Constant::Int(bit.clone()));
                        ctx.const_vals.insert(res_v, ConstVal::Int(bit));
                        Self(res_v)
                    }
                    _ => ice!("Not yet implemented {:?}", (v_const, endianness)),
                }
            }
            (Some(ConstVal::BitsOf(..)), Some(ConstVal::Int(_))) => {
                Self(HLEmitter::array_get(ctx, self.0, index.0))
            }
            (None, _) | (_, None) => {
                let res = HLEmitter::array_get(ctx, self.0, index.0);
                Self(res)
            }
            (a, i) => ice!("Not yet implemented {:?}", (a, i)),
        })
    }

    fn array_set(
        self,
        _index: &Self,
        _value: &Self,
        _out_type: &Type,
        _ctx: &mut SpecializationState,
    ) -> Result<Self, AssertionFailure> {
        todo!()
    }

    fn blob_read(&self, offset: &Self, out_type: &Type, ctx: &mut SpecializationState) -> Self {
        Self(HLEmitter::blob_read(
            ctx,
            self.0,
            offset.0,
            out_type.clone(),
        ))
    }

    fn sext(
        &self,
        from: usize,
        to: usize,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        if let Some(c) = const_val_scalar(ctx.const_vals.get(&self.0))
            && let Some(folded) = lattice::eval_sext(&c, from, to)
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }
        Self(ctx.sext(self.0, from, to))
    }

    fn bit_range(
        &self,
        offset: usize,
        width: usize,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        if let Some(c) = const_val_scalar(ctx.const_vals.get(&self.0))
            && let Some(folded) = lattice::eval_bit_range(&c, offset, width, ctx.field())
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }
        Self(ctx.bit_range(self.0, offset, width))
    }

    fn cast(
        &self,
        cast_target: &CastTarget,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        let Some(c) = const_val_scalar(ctx.const_vals.get(&self.0)) else {
            return Self(ctx.cast_to(cast_target.clone(), self.0));
        };
        let identity = match (cast_target, &c) {
            (
                CastTarget::Nop | CastTarget::ArrayToSlice | CastTarget::WitnessOf,
                Constant::Int(_) | Constant::Field(_),
            ) => true,
            (CastTarget::Field, Constant::Field(_)) => true,
            _ => false,
        };
        if identity {
            return *self;
        }

        if let Some(folded) = lattice::eval_cast(cast_target, &c, ctx.field())
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }
        Self(ctx.cast_to(cast_target.clone(), self.0))
    }

    fn constrain(
        a: &Self,
        b: &Self,
        c: &Self,
        ctx: &mut SpecializationState,
    ) -> Result<(), AssertionFailure> {
        match r1c_consts(ctx, a, b, c) {
            Some((a, b, c)) => {
                if a * b != c {
                    return Err(AssertionFailure::new(format!(
                        "constrain failed: {a:?} * {b:?} != {c:?}"
                    )));
                }
            }
            None => HLEmitter::constrain(ctx, a.0, b.0, c.0),
        }
        Ok(())
    }

    fn to_bits(
        &self,
        endianness: Endianness,
        size: usize,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        let val = ctx.to_bits(self.0, endianness, size);
        ctx.const_vals
            .insert(val, ConstVal::BitsOf(Box::new(self.0), size, endianness));
        Self(val)
    }

    fn not(&self, _out_type: &Type, ctx: &mut SpecializationState) -> Self {
        if let Some(c) = const_val_scalar(ctx.const_vals.get(&self.0))
            && let Some(folded) = lattice::eval_not(&c)
            && let Some(val) = intern_folded(ctx, folded)
        {
            return val;
        }
        Self(HLEmitter::not(ctx, self.0))
    }

    fn of_int(v: &IntBits, ctx: &mut SpecializationState) -> Self {
        let val = ctx.emit_constant(Constant::Int(v.clone()));
        ctx.const_vals.insert(val, ConstVal::Int(v.clone()));
        Self(val)
    }

    fn of_field(f: Field, ctx: &mut SpecializationState) -> Self {
        let val = ctx.field_const(f);
        ctx.const_vals.insert(val, ConstVal::Field(f));
        Self(val)
    }

    fn of_blob(elem_type: Type, elements: Vec<Self>, ctx: &mut SpecializationState) -> Self {
        fn constant_for(ctx: &SpecializationState<'_>, value: ValueId, typ: &Type) -> Constant {
            match ctx
                .const_vals
                .get(&value)
                .unwrap_or_else(|| ice!("Blob element v{} is not a constant", value.0))
            {
                ConstVal::Int(pattern) => Constant::Int(pattern.clone()),
                ConstVal::Field(value) => Constant::Field(*value),
                ConstVal::Blob(elements) => {
                    let inner = typ.get_array_element();
                    Constant::Blob(Blob::new(
                        inner.clone(),
                        elements
                            .iter()
                            .map(|element| constant_for(ctx, *element, &inner))
                            .collect(),
                    ))
                }
                other => ice!(
                    "Blob element v{} is not a scalar/blob constant: {:?}",
                    value.0,
                    other
                ),
            }
        }

        let element_ids = elements.iter().map(|v| v.0).collect::<Vec<_>>();
        let constants = element_ids
            .iter()
            .map(|element| constant_for(ctx, *element, &elem_type))
            .collect();
        let val = ctx.emit_constant(Constant::Blob(Blob::new(elem_type, constants)));
        ctx.const_vals.insert(val, ConstVal::Blob(element_ids));
        Self(val)
    }

    fn expect_blob(&self, ctx: &mut SpecializationState) -> Vec<Self> {
        match ctx.const_vals.get(&self.0) {
            Some(ConstVal::Blob(elements)) => elements.iter().copied().map(Self).collect(),
            other => ice!("Expected blob, got {:?}", other),
        }
    }

    fn mk_array(
        a: Vec<Self>,
        ctx: &mut SpecializationState,
        seq_type: SequenceTargetType,
        elem_type: &Type,
    ) -> Self {
        let a = a.into_iter().map(|v| v.0).collect::<Vec<_>>();
        let val = ctx.mk_seq(a.clone(), seq_type, elem_type.clone());
        ctx.const_vals.insert(val, ConstVal::Array(a));
        Self(val)
    }

    fn alloc(value: &Self, ctx: &mut SpecializationState) -> Self {
        let val = ctx.alloc(value.0);
        Self(val)
    }

    fn ptr_write(&self, val: &Self, ctx: &mut SpecializationState) {
        ctx.store(self.0, val.0);
    }

    fn ptr_read(&self, _out_type: &Type, ctx: &mut SpecializationState) -> Self {
        let val = ctx.load(self.0);
        Self(val)
    }

    fn try_constant_bool(&self, ctx: &mut SpecializationState) -> Result<bool, AssertionFailure> {
        match ctx.const_vals.get(&self.0) {
            Some(ConstVal::Int(v)) => Ok(v.is_one()),
            _ => Err(AssertionFailure::new(
                "specialization branch condition is not constant",
            )),
        }
    }

    fn select(
        &self,
        if_t: &Self,
        if_f: &Self,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        let self_const = ctx.const_vals.get(&self.0);

        match self_const {
            Some(ConstVal::Int(v)) => {
                let res = if v.is_one() { if_t.0 } else { if_f.0 };
                Self(res)
            }
            None => {
                let res = HLEmitter::select(ctx, self.0, if_t.0, if_f.0);
                Self(res)
            }
            _ => todo!(),
        }
    }

    fn write_witness(&self, tp: Option<&Type>, ctx: &mut SpecializationState) -> Self {
        if ctx.const_vals.contains_key(&self.0) {
            return *self;
        }
        match tp {
            Some(_) => Self(HLEmitter::write_witness(ctx, self.0)),
            None => {
                ctx.emit(OpCode::WriteWitness {
                    result: None,
                    value: self.0,
                    column: None,
                });
                *self
            }
        }
    }

    fn fresh_witness(result_type: &Type, ctx: &mut SpecializationState) -> Self {
        let result = ctx.fresh_value();
        ctx.emit(OpCode::FreshWitness {
            result,
            result_type: result_type.clone(),
            column: None,
        });
        Self(result)
    }

    // Nothing outside entry writes witnesses at a specified column index. So panic here.
    fn write_witness_at(&self, _column: &Self, _ctx: &mut SpecializationState) -> Self {
        ice!("a specialized function writes the entry region")
    }

    // Nothing outside entry allocates witnesses at a specified column index. So panic here.
    fn fresh_witness_at(
        _result_type: &Type,
        _column: &Self,
        _ctx: &mut SpecializationState,
    ) -> Self {
        ice!("a specialized function writes the entry region")
    }

    // Nothing outside entry allocates witnesses at a specified column index. So panic here.
    fn reserve_witnesses_at(_count: usize, _ctx: &mut SpecializationState) {
        ice!("a specialized function reserves the entry region")
    }

    fn mem_op(&self, kind: RefCountOp, ctx: &mut SpecializationState) {
        HLEmitter::mem_op(ctx, self.0, kind);
    }

    fn rangecheck(
        &self,
        max_bits: usize,
        ctx: &mut SpecializationState,
    ) -> Result<(), AssertionFailure> {
        HLEmitter::rangecheck(ctx, self.0, max_bits);
        Ok(())
    }

    fn spread(&self, value_bits: usize, ctx: &mut SpecializationState) -> Self {
        match ctx.const_vals.get(&self.0) {
            Some(ConstVal::Int(pattern)) => {
                let spread = pattern.spread(value_bits);
                Self::of_int(&spread, ctx)
            }
            _ => Self(HLEmitter::spread(ctx, self.0, value_bits)),
        }
    }

    fn unspread(&self, value_bits: usize, ctx: &mut SpecializationState) -> (Self, Self) {
        match ctx.const_vals.get(&self.0) {
            Some(ConstVal::Int(pattern)) => {
                let (odd, even) = pattern.unspread(value_bits);
                (Self::of_int(&odd, ctx), Self::of_int(&even, ctx))
            }
            _ => {
                let (odd, even) = HLEmitter::unspread(ctx, self.0, value_bits);
                (Self(odd), Self(even))
            }
        }
    }

    fn to_radix(
        &self,
        radix: &Radix<Self>,
        endianness: Endianness,
        size: usize,
        _out_type: &Type,
        ctx: &mut SpecializationState,
    ) -> Self {
        let cst_val = ctx.const_vals.get(&self.0);
        match cst_val {
            None => {
                let radix = match radix {
                    Radix::Dyn(v) => Radix::Dyn(v.0),
                    Radix::Bytes => Radix::Bytes,
                };
                let res = HLEmitter::to_radix(ctx, self.0, radix, endianness, size);
                Self(res)
            }
            Some(_) => todo!(),
        }
    }
}

impl symbolic_executor::Context<Val> for SpecializationState<'_> {
    fn on_call(
        &mut self,
        func: FunctionId,
        params: &mut [Val],
        _param_types: &[&Type],
        result_types: &[Type],
        unconstrained: bool,
    ) -> Option<Vec<Val>> {
        if unconstrained {
            // Emit the unconstrained call as-is into the specialized function
            let args: Vec<ValueId> = params.iter().map(|v| v.0).collect();
            let n = result_types.len();
            let results = self.call_unconstrained(func, args, n);
            return Some(results.into_iter().map(Val).collect());
        }
        None
    }

    fn on_return(&mut self, returns: &mut [Val], _return_types: &[Type]) {
        self.body.terminate_block_with_return(
            self.body.get_entry_id(),
            returns.iter().map(|v| v.0).collect(),
        );
    }

    fn on_jmp(&mut self, _target: BlockId, _params: &mut [Val], _param_types: &[&Type]) {}

    fn on_location(&mut self, location: &SourceLocation) {
        self.current_location = location.clone();
    }

    fn lookup(&mut self, target: LookupTarget<Val>, args: Vec<Val>, flag: Val) {
        self.emit(OpCode::Lookup {
            target: target.map(|v| v.0),
            args: args.into_iter().map(|arg| arg.0).collect(),
            flag: flag.0,
        });
    }

    fn dlookup(&mut self, target: LookupTarget<Val>, args: Vec<Val>, flag: Val) {
        self.emit(OpCode::DLookup {
            target: target.map(|v| v.0),
            args: args.into_iter().map(|arg| arg.0).collect(),
            flag: flag.0,
        });
    }

    fn todo(&mut self, payload: &str, _result_types: &[Type]) -> Vec<Val> {
        todo!("Todo opcode: {}", payload);
    }

    fn slice_len(&mut self, slice: &Val) -> Val {
        if let Some(ConstVal::Array(elements)) = self.const_vals.get(&slice.0) {
            let len = IntBits::from_u128(32, elements.len() as u128);
            let val = self.emit_constant(Constant::Int(len.clone()));
            self.const_vals.insert(val, ConstVal::Int(len));
            Val(val)
        } else {
            let val = HLEmitter::slice_len(self, slice.0);
            Val(val)
        }
    }

    fn on_guard(
        &mut self,
        inner: &OpCode,
        condition: &Val,
        inputs: Vec<&Val>,
        _result_types: Vec<&Type>,
    ) -> Vec<Val> {
        use crate::compiler::ssa::Instruction;

        // Build a mapping from old ValueIds to new ValueIds
        let orig_inputs: Vec<_> = inner.get_inputs().cloned().collect();
        let orig_results: Vec<_> = inner.get_results().cloned().collect();
        let mut id_map: HashMap<ValueId, ValueId> = HashMap::default();
        for (orig, new_val) in orig_inputs.iter().zip(inputs.iter()) {
            id_map.insert(*orig, new_val.0);
        }
        let mut result_vals = Vec::new();
        for orig_result in &orig_results {
            let fresh = self.fresh_value();
            id_map.insert(*orig_result, fresh);
            result_vals.push(Val(fresh));
        }
        // Clone and remap all operands
        let mut new_inner = inner.clone();
        for op in new_inner.get_operands_mut() {
            if let Some(new_id) = id_map.get(op) {
                *op = *new_id;
            }
        }
        self.emit(OpCode::Guard {
            condition: condition.0,
            inner: Box::new(new_inner),
        });
        result_vals
    }
}

impl Pass for Specializer {
    fn name(&self) -> &'static str {
        "specializer"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![Summary::id(), TypeInfo::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        self.specialize(
            ssa,
            store.get::<TypeInfo>(),
            store.get::<Summary>().functions.iter(),
        );
        Ok(())
    }
}

impl Specializer {
    pub fn new(savings_to_code_ratio: f64) -> Self {
        Self {
            savings_to_code_ratio,
        }
    }

    /// Tries every signature in `summaries` that is expected to save constraints, then gives each
    /// function with an accepted specialization a dispatcher.
    ///
    /// Every candidate runs on the bodies the pass started with, so acceptance order is independent
    /// of other specializations being accepted. Candidates are tried in signature order, which
    /// ensures deterministic compilation.
    fn specialize<'a>(
        &self,
        ssa: &mut HLSSA,
        type_info: &TypeInfo,
        summaries: impl IntoIterator<Item = (&'a FunctionSignature, &'a SpecializationSummary)>,
    ) {
        // Shared by every candidate, so each function's last uses are found once.
        let executor = SymbolicExecutor::new();
        let mut speculative_ids: HashSet<FunctionId> = HashSet::default();
        let mut accepted: BTreeMap<FunctionId, Vec<(FunctionSignature, FunctionId)>> =
            BTreeMap::new();
        let entry = ssa.get_unique_entrypoint_id();
        for (signature, summary) in summaries.into_iter().sorted_by(|(a, _), (b, _)| a.cmp(b)) {
            if signature.get_fun_id() != entry
                && summary.specialization_total_savings > 0
                && let Some(candidate_id) = self.try_spec(
                    ssa,
                    &executor,
                    type_info,
                    summary,
                    signature,
                    &mut speculative_ids,
                )
            {
                accepted
                    .entry(signature.get_fun_id())
                    .or_default()
                    .push((signature.clone(), candidate_id));
            }
        }

        let mut accepted_ids: HashSet<FunctionId> = HashSet::default();
        for (function_id, specializations) in &accepted {
            accepted_ids.extend(
                specializations
                    .iter()
                    .map(|(_, candidate_id)| *candidate_id),
            );
            self.install_dispatcher(ssa, *function_id, specializations);
        }

        // Drop every candidate that was not accepted. Constants the rejected candidates left
        // behind become unreferenced and are cleaned up by the DCE pass that runs immediately
        // after the specializer.
        ssa.retain_functions(|id, _| !speculative_ids.contains(&id) || accepted_ids.contains(&id));
    }

    /// Builds a candidate for `signature` and returns its id if it saves enough to keep.
    #[instrument(skip_all, name = "Specializer::try_spec", fields(function = %signature.pretty_print(ssa, true), expected_savings = summary.specialization_total_savings))]
    fn try_spec(
        &self,
        ssa: &mut HLSSA,
        executor: &SymbolicExecutor,
        type_info: &TypeInfo,
        summary: &SpecializationSummary,
        signature: &FunctionSignature,
        speculative_ids: &mut HashSet<FunctionId>,
    ) -> Option<FunctionId> {
        let name = signature.pretty_print(ssa, true);

        if summary.specialization_total_savings as f64 / self.savings_to_code_ratio < 10.0 {
            info!(
                message = %"Specialization rejected, would need less than 10 codesize to be worth it",
                specialization = %name,
                saved_constraints = summary.specialization_total_savings,
                savings_to_code_ratio = self.savings_to_code_ratio
            );
            return None;
        }

        // Snapshot the original's parameter and return types before any mutation.
        let original_param_types: Vec<Type>;
        let original_return_types: Vec<Type>;
        {
            let original_fn = ssa.get_function(signature.get_fun_id());
            original_param_types = original_fn.get_param_types();
            original_return_types = original_fn.get_returns().to_vec();
        }

        // Mint the candidate's FunctionId up-front. The empty body lives in the SSA at this
        // id until we put the filled-in one back. Track it as speculative so the end-of-pass
        // cleanup drops it if the specialization is ultimately rejected.
        let candidate_id = ssa.add_function(name.clone());
        speculative_ids.insert(candidate_id);

        // Take the empty body out so the state can mutate it while the symbolic executor
        // holds a shared `&HLSSA`.
        let mut body = ssa.take_function(candidate_id);
        for ret in &original_return_types {
            body.add_return_type(ret.clone());
        }

        // Build call params and the initial `const_vals` map. Routes through `add_const` (still
        // `&mut ssa` here) so the constants for numeric signature params are interned eagerly.
        let mut call_params: Vec<Val> = vec![];
        let mut const_vals: HashMap<ValueId, ConstVal> = HashMap::default();
        for (param, sig) in original_param_types
            .iter()
            .zip(signature.get_params().iter())
        {
            match sig {
                ValueSignature::PointerTo(_) => {
                    info!("TODO: Aborting specialization on a pointer value");
                    return None;
                }
                ValueSignature::Array(_) => {
                    info!("TODO: Aborting specialization on an array value");
                    return None;
                }
                ValueSignature::Blob(_) => {
                    info!("TODO: Aborting specialization on a blob value");
                    return None;
                }
                ValueSignature::Unknown(_)
                | ValueSignature::UnknownSlice
                | ValueSignature::WitnessOf(_) => {
                    let id = ssa.fresh_value();
                    body.get_entry_mut().push_parameter(id, param.clone());
                    call_params.push(Val(id));
                }
                ValueSignature::Field(f) => {
                    let val = ssa.add_const(Constant::Field(*f));
                    call_params.push(Val(val));
                    const_vals.insert(val, ConstVal::Field(*f));
                }
                ValueSignature::Int(pattern) => {
                    let val = ssa.add_const(Constant::Int(pattern.clone()));
                    call_params.push(Val(val));
                    const_vals.insert(val, ConstVal::Int(pattern.clone()));
                }
            }
        }

        let body = {
            let current_location = body
                .get_entry()
                .first_location()
                .cloned()
                .unwrap_or_else(|| SourceLocation::synthetic("specializer"));
            let mut state = SpecializationState {
                ssa: &*ssa,
                body,
                const_vals,
                current_location,
            };

            // Specialization is speculative: this candidate may sit behind a branch that never
            // executes at runtime. A statically-violated assertion encountered while folding
            // these constant arguments therefore does NOT mean the whole program fails — it
            // only means this particular specialization is invalid. Abort the candidate (it is
            // cleaned up by the end-of-pass `retain_functions`) and leave the unspecialized
            // function in place; if the assertion is genuinely unreachable-free, R1CS
            // generation will rediscover and report it.
            if let Err(failure) = executor.run(
                &*ssa,
                type_info,
                signature.get_fun_id(),
                call_params,
                &mut state,
            ) {
                info!(
                    message = %"Aborting specialization: cannot evaluate this candidate for these arguments",
                    specialization = %name,
                    failure = %failure
                );
                return None;
            }

            state.body
        };

        let code_bloat = body.code_size();
        let savings_to_code_ratio = summary.specialization_total_savings as f64 / code_bloat as f64;

        // Put the body back unconditionally. On rejection it stays at `candidate_id` only
        // until the end-of-pass `retain_functions` call drops it.
        ssa.put_function(candidate_id, body);

        if savings_to_code_ratio > self.savings_to_code_ratio {
            info!(message = %"Specialization accepted", code_bloat = code_bloat,  savings_to_code_ratio = savings_to_code_ratio, threshold_ratio = self.savings_to_code_ratio);
            Some(candidate_id)
        } else {
            info!(message = %"Specialization rejected", code_bloat = code_bloat,  savings_to_code_ratio = savings_to_code_ratio, threshold_ratio = self.savings_to_code_ratio);
            None
        }
    }

    /// Replaces the function `function_id` with a dispatcher. The dispatcher calls the first of
    /// `specializations` whose signature its arguments match, or a copy of the original body if
    /// they match none.
    fn install_dispatcher(
        &self,
        ssa: &mut HLSSA,
        function_id: FunctionId,
        specializations: &[(FunctionSignature, FunctionId)],
    ) {
        let original = ssa.get_function(function_id);
        let original_name = original.get_name().to_string();
        let param_types = original.get_param_types();
        let return_types = original.get_returns().to_vec();

        // The copy has fresh `ValueId`s, as the original's are about to be replaced.
        let unspecialized_id = ssa.duplicate_function(function_id);
        ssa.get_function_mut(unspecialized_id)
            .set_name(format!("{original_name}#unspecialized"));

        let dispatcher = self.build_dispatcher_for(
            ssa,
            param_types,
            return_types,
            specializations,
            format!("{original_name}#specialized"),
            unspecialized_id,
        );
        *ssa.get_function_mut(function_id) = dispatcher;
    }

    fn build_dispatcher_for(
        &self,
        ssa: &mut HLSSA,
        params: Vec<Type>,
        returns: Vec<Type>,
        specializations: &[(FunctionSignature, FunctionId)],
        fn_name: String,
        unspecialized_id: FunctionId,
    ) -> HLFunction {
        let location = SourceLocation::synthetic(&fn_name);
        let mut dispatcher = HLFunction::empty(fn_name);
        let entry_block = dispatcher.get_entry_id();

        let mut b = HLFunctionBuilder::new(&mut dispatcher, ssa);

        let mut dispatcher_params = vec![];
        {
            let mut entry = b.block(entry_block);
            for param in params {
                dispatcher_params.push(entry.add_parameter(param));
            }
        }

        for return_type in returns.iter() {
            b.function().add_return_type(return_type.clone());
        }

        // Each test block checks one signature, then branches to the call of its specialization
        // or on to the next test. The calls are emitted once the return block exists.
        let mut specialized_calls = vec![];
        let mut test_block = entry_block;
        for (signature, specialized_id) in specializations {
            let mut specialized_params = vec![];
            let matches;
            {
                let mut test = b.block(test_block).with_source_location(location.clone());
                let mut cond = test.int_const(IntBits::one(1));

                for (pval, psig) in dispatcher_params.iter().zip(signature.get_params().iter()) {
                    match psig {
                        ValueSignature::PointerTo(_) => {
                            ice_unreachable!(
                                "pointer specializations are rejected before dispatcher generation"
                            );
                        }
                        ValueSignature::Array(_) => {
                            ice_unreachable!(
                                "array specializations are rejected before dispatcher generation"
                            );
                        }
                        ValueSignature::Blob(_) => {
                            ice_unreachable!(
                                "blob specializations are rejected before dispatcher generation"
                            );
                        }
                        ValueSignature::Unknown(_)
                        | ValueSignature::UnknownSlice
                        | ValueSignature::WitnessOf(_) => {
                            specialized_params.push(*pval);
                        }
                        ValueSignature::Field(v) => {
                            let cst = test.field_const(*v);
                            let is_eq = test.eq(*pval, cst);
                            cond = test.and(cond, is_eq);
                        }
                        ValueSignature::Int(pattern) => {
                            let cst = test.emit_constant(Constant::Int(pattern.clone()));
                            let is_eq = test.eq(*pval, cst);
                            cond = test.and(cond, is_eq);
                        }
                    }
                }
                matches = cond;
            }

            let specialized_caller = b.add_block(|_| {});
            let next_test = b.add_block(|_| {});
            b.block(test_block)
                .terminate_jmp_if(matches, specialized_caller, next_test);
            specialized_calls.push((specialized_caller, *specialized_id, specialized_params));
            test_block = next_test;
        }

        let mut return_values = vec![];
        let return_block = b.add_block(|ret| {
            for r in returns {
                return_values.push(ret.add_parameter(r));
            }
            ret.terminate_return(return_values.clone());
        });

        // The arguments match no specialization.
        {
            let mut cb = b.block(test_block).with_source_location(location.clone());
            let unspecialized_returns =
                cb.call(unspecialized_id, dispatcher_params, return_values.len());
            cb.terminate_jmp(return_block, unspecialized_returns);
        }

        for (specialized_caller, specialized_id, specialized_params) in specialized_calls {
            let mut cb = b
                .block(specialized_caller)
                .with_source_location(location.clone());
            let specialized_returns =
                cb.call(specialized_id, specialized_params, return_values.len());
            cb.terminate_jmp(return_block, specialized_returns);
        }

        dispatcher
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{
        analysis::{
            flow_analysis::FlowAnalysis, instrumenter::ScalarKind, symbolic_executor::Value as _,
            types::Types,
        },
        located::SourceLocation,
        ssa::{
            DefaultSSAAnnotator,
            hlssa::{CallTarget, builder::HLSSABuilder},
        },
        util::host_word,
    };

    /// Builds `g(w, v) = w * v` and `f(w, v) = g(w, v)` over 32-bit integers. Returns the program,
    /// `g` and `f`.
    fn multiply_through_a_call() -> (HLSSA, FunctionId, FunctionId) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let mut builder = HLSSABuilder::new(&mut ssa);
        let (g, ()) = builder.add_function("g".to_string(), |b| {
            b.function.add_return_type(Type::int(32));
            let entry = b.function.get_entry_id();
            let mut e = b.block(entry).with_source_location(SourceLocation::test());
            let w = e.add_parameter(Type::int(32));
            let v = e.add_parameter(Type::int(32));
            let product = e.umul(w, v);
            e.terminate_return(vec![product]);
        });
        let (f, ()) = builder.add_function("f".to_string(), |b| {
            b.function.add_return_type(Type::int(32));
            let entry = b.function.get_entry_id();
            let mut e = b.block(entry).with_source_location(SourceLocation::test());
            let w = e.add_parameter(Type::int(32));
            let v = e.add_parameter(Type::int(32));
            let product = e.call(g, vec![w, v], 1);
            e.terminate_return(product);
        });
        (ssa, g, f)
    }

    /// `function` with its second argument fixed to `v`.
    fn with_v(function: FunctionId, v: u128) -> FunctionSignature {
        FunctionSignature::new(
            function,
            vec![
                ValueSignature::Unknown(ScalarKind::Int(32)),
                ValueSignature::Int(IntBits::from_u128(32, v)),
            ],
        )
    }

    /// Runs the specializer on `signatures`, in the order given, each saving far more than its
    /// code costs.
    fn run_specializer(ssa: &mut HLSSA, signatures: &[FunctionSignature]) {
        let types = Types::new().run(ssa, &FlowAnalysis::run(ssa));
        let summary = SpecializationSummary {
            calls: 1,
            raw_constraints: 1000,
            specialized_constraints: 0,
            specialization_total_savings: 1000,
        };
        Specializer::new(1.0).specialize(
            ssa,
            &types,
            signatures.iter().map(|signature| (signature, &summary)),
        );
    }

    fn function_named(ssa: &HLSSA, name: &str) -> FunctionId {
        ssa.iter_functions()
            .find(|(_, function)| function.get_name() == name)
            .map(|(id, _)| *id)
            .unwrap_or_else(|| panic!("no function named `{name}`"))
    }

    /// The functions `function` calls, in block order.
    fn callees(ssa: &HLSSA, function: FunctionId) -> Vec<FunctionId> {
        ssa.get_function(function)
            .get_blocks()
            .sorted_by_key(|(id, _)| **id)
            .flat_map(|(_, block)| block.get_instructions())
            .filter_map(|instruction| match instruction {
                OpCode::Call {
                    function: CallTarget::Static(callee),
                    ..
                } => Some(*callee),
                _ => None,
            })
            .collect()
    }

    /// A candidate runs on the bodies the pass started with, so a caller is specialized even when
    /// its callee was accepted first. Running `g`'s dispatcher instead would branch on whether an
    /// unknown `v` is 3, which aborts the candidate.
    #[test]
    fn a_caller_is_specialized_after_its_callee() {
        let (mut ssa, g, f) = multiply_through_a_call();
        let unknown = ValueSignature::Unknown(ScalarKind::Int(32));
        run_specializer(
            &mut ssa,
            &[
                with_v(g, 3),
                FunctionSignature::new(f, vec![unknown.clone(), unknown]),
            ],
        );
        assert_eq!(
            callees(&ssa, f),
            [
                function_named(&ssa, "f#[?, ?]"),
                function_named(&ssa, "f#unspecialized")
            ]
        );
        assert_eq!(
            callees(&ssa, g),
            [
                function_named(&ssa, "g#[?, 3]"),
                function_named(&ssa, "g#unspecialized")
            ]
        );
    }

    /// A function specialized under two signatures has one dispatcher, which tests them in
    /// signature order whatever order they arrive in.
    #[test]
    fn one_dispatcher_tests_every_specialization_in_signature_order() {
        let specialized = |order: [u128; 2]| {
            let (mut ssa, g, _) = multiply_through_a_call();
            run_specializer(&mut ssa, &order.map(|v| with_v(g, v)));
            (ssa, g)
        };
        let (ssa, g) = specialized([3, 4]);
        assert_eq!(
            callees(&ssa, g),
            [
                function_named(&ssa, "g#[?, 3]"),
                function_named(&ssa, "g#[?, 4]"),
                function_named(&ssa, "g#unspecialized")
            ]
        );
        assert_eq!(
            ssa.to_string(&DefaultSSAAnnotator),
            specialized([4, 3]).0.to_string(&DefaultSSAAnnotator)
        );
    }

    #[test]
    fn an_unknown_branch_declines_speculation() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let body = ssa.take_function(ssa.get_unique_entrypoint_id());
        let unknown = Val(ssa.fresh_value());
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("unknown_branch"),
        };
        assert!(unknown.try_constant_bool(&mut ctx).is_err());
    }

    /// Fold `a << b` exactly as the specializer does, returning the constant it produced or `None`
    /// when it declined and left the shift in the residual program.
    ///
    /// This arm is **not reachable on the corpus** — probed across nine shift- and
    /// specialization-heavy tests, none of which reaches it — so a unit test is the only thing
    /// that can hold it to the contract.
    fn specializer_shl(a: (usize, u128), b: (usize, u128)) -> Option<(usize, u128)> {
        specializer_fold(BinaryArithOpKind::UShl, a, b)
    }

    /// As [`specializer_shl`], for any binary arithmetic opcode.
    fn specializer_fold(
        kind: BinaryArithOpKind,
        a: (usize, u128),
        b: (usize, u128),
    ) -> Option<(usize, u128)> {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let fid = ssa
            .get_function_ids()
            .next()
            .expect("HLSSA::with_main makes a main");
        let body = ssa.take_function(fid);

        let lhs = ssa.add_const(Constant::int(a.0, a.1));
        let rhs = ssa.add_const(Constant::int(b.0, b.1));
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("specializer_test"),
        };
        ctx.const_vals
            .insert(lhs, ConstVal::Int(IntBits::from_u128(a.0, a.1)));
        ctx.const_vals
            .insert(rhs, ConstVal::Int(IntBits::from_u128(b.0, b.1)));

        let out = Val(lhs).arith(&Val(rhs), kind, &Type::int(a.0), &mut ctx);
        match ctx.const_vals.get(&out.0) {
            Some(ConstVal::Int(v)) => Some((v.bits(), host_word(v))),
            // Declined: `arith` emitted the shift instead, and its result has no constant.
            _ => None,
        }
    }

    /// A constant `Eq` assertion compares the operands' **values**, not their widths, as
    /// `instrumenter::cmp_op` and `hlssa_to_r1cs::assert_cmp` do. `IntBits`'s `PartialEq`
    /// includes the width.
    #[test]
    fn a_constant_eq_assertion_compares_values_and_not_widths() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let fid = ssa
            .get_function_ids()
            .next()
            .expect("HLSSA::with_main makes a main");
        let body = ssa.take_function(fid);
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("specializer_test"),
        };

        let narrow = Val::of_int(&IntBits::from_u128(8, 1), &mut ctx);
        let wide = Val::of_int(&IntBits::from_u128(32, 1), &mut ctx);
        let other = Val::of_int(&IntBits::from_u128(8, 2), &mut ctx);

        assert!(
            Val::assert_cmp(CmpKind::Eq, &narrow, &wide, Some(8), &mut ctx).is_ok(),
            "one value at two widths is one value"
        );
        assert!(Val::assert_cmp(CmpKind::Eq, &narrow, &narrow, Some(8), &mut ctx).is_ok());

        // And it still fails where the values differ.
        assert!(
            Val::assert_cmp(CmpKind::Eq, &narrow, &other, Some(8), &mut ctx).is_err(),
            "two different values must still be rejected"
        );
    }

    /// A statically failing `assert_eq` names its operands in decimal, as the author wrote them,
    /// not in `IntBits`'s `Debug` form (`8'hc8 != 8'h64`).
    #[test]
    fn a_failed_constant_eq_names_its_operands_in_decimal() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let fid = ssa
            .get_function_ids()
            .next()
            .expect("HLSSA::with_main makes a main");
        let body = ssa.take_function(fid);
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("specializer_test"),
        };

        let a = Val::of_int(&IntBits::from_u128(8, 200), &mut ctx);
        let b = Val::of_int(&IntBits::from_u128(8, 100), &mut ctx);

        let failure = Val::assert_cmp(CmpKind::Eq, &a, &b, Some(8), &mut ctx)
            .expect_err("200 and 100 are not equal");
        assert_eq!(failure.message, "assert_cmp eq failed: 200 != 100");
    }

    /// `of_int` records the constant at the width it was handed.
    #[test]
    fn a_seeded_constant_is_recorded_at_its_own_width() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let fid = ssa
            .get_function_ids()
            .next()
            .expect("HLSSA::with_main makes a main");
        let body = ssa.take_function(fid);
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("specializer_test"),
        };

        // Two widths with the same payload, which a recorder ignoring width would confuse.
        for bits in [8usize, 32] {
            let seeded = Val::of_int(&IntBits::from_u128(bits, 1), &mut ctx);
            let recorded = int_pattern(ctx.const_vals.get(&seeded.0));
            assert_eq!(
                recorded,
                Some(&IntBits::from_u128(bits, 1)),
                "a {bits}-bit seed was not recorded as one"
            );
        }
    }

    /// A constant index into a constant's bit decomposition folds only inside the decomposition.
    /// Past it the read is left to fail at run time, as a read past an array's end is, rather than
    /// underflowing the big-endian position or reading a bit the decomposition does not have.
    #[test]
    fn a_constant_bit_read_past_the_decomposition_is_left_to_fail() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let fid = ssa
            .get_function_ids()
            .next()
            .expect("HLSSA::with_main makes a main");
        let body = ssa.take_function(fid);
        let mut ctx = SpecializationState {
            ssa: &ssa,
            body,
            const_vals: HashMap::default(),
            current_location: SourceLocation::synthetic("specializer_test"),
        };

        let three = Val::of_field(ssa.field().constant(3u64), &mut ctx);
        let bit_type = Type::int(1);
        for (endianness, inside, want) in [(Endianness::Little, 1, 1), (Endianness::Big, 6, 1)] {
            let bits = three.to_bits(endianness, 8, &bit_type, &mut ctx);

            let index = Val::of_int(&IntBits::from_u128(32, inside), &mut ctx);
            let bit = bits
                .array_get(&index, &bit_type, &mut ctx)
                .expect("a read inside the decomposition");
            assert_eq!(
                int_pattern(ctx.const_vals.get(&bit.0)),
                Some(&IntBits::from_u128(1, want)),
                "{endianness:?} bit {inside} of 3"
            );

            let past = Val::of_int(&IntBits::from_u128(32, 9), &mut ctx);
            let read = bits
                .array_get(&past, &bit_type, &mut ctx)
                .expect("a read past the end is emitted, not refused");
            assert!(
                ctx.const_vals.get(&read.0).is_none(),
                "{endianness:?}: a read past the decomposition was folded"
            );
        }
    }

    #[test]
    fn unsigned_shl_folds_to_a_constant_inside_its_own_width() {
        // An amount at the width fails, so `1 << 32` at `u32` does not fold. Folding it would mint
        // an over-wide constant, which `hlssa_to_r1cs` and the VM read differently.
        assert_eq!(specializer_shl((32, 1), (32, 32)), None);
        assert_eq!(specializer_shl((8, 1), (8, 8)), None);

        // A shift that stays inside the width is unaffected.
        assert_eq!(specializer_shl((32, 1), (32, 31)), Some((32, 1 << 31)));
        assert_eq!(specializer_shl((64, 1), (64, 32)), Some((64, 1 << 32)));
        assert_eq!(specializer_shl((8, 1), (8, 0)), Some((8, 1)));

        // And one that leaves it **wraps** rather than being refused or widened -- `200 << 1` is
        // `400`, which keeps only its low eight bits. Every value here is the one
        // `noir_tests/pure_guarded_shift` checks against Noir's own execution.
        assert_eq!(specializer_shl((8, 200), (8, 1)), Some((8, 144)));
        assert_eq!(specializer_shl((8, 200), (8, 7)), Some((8, 0)));
        assert_eq!(specializer_shl((8, 255), (8, 7)), Some((8, 128)));
    }

    #[test]
    fn an_integer_fold_that_leaves_its_width_is_refused_rather_than_widened_or_panicking() {
        use BinaryArithOpKind::{SDiv, UAdd, UDiv, UShr, USub};

        // All three decline because they go through the lattice; hand-rolled `u128` arithmetic
        // would mint an over-wide constant or panic in a debug build.

        // `u8 200 + 100` is 300, which does not fit in eight bits.
        assert_eq!(specializer_fold(UAdd, (8, 200), (8, 100)), None);
        // `u8 5 - 10` underflows. `a_val - b_val` on raw `u128`s panics on the spot.
        assert_eq!(specializer_fold(USub, (8, 5), (8, 10)), None);
        // A shift amount at or past the width is a runtime error in Noir, so it must not fold to
        // anything; `a_val >> b_val` with `b_val >= 128` panics.
        assert_eq!(specializer_fold(UShr, (8, 0xFF), (8, 200)), None);

        // Folds that stay in range are unaffected...
        assert_eq!(specializer_fold(UAdd, (8, 40), (8, 2)), Some((8, 42)));
        assert_eq!(specializer_fold(USub, (8, 40), (8, 2)), Some((8, 38)));
        assert_eq!(specializer_fold(UShr, (8, 0xFF), (8, 4)), Some((8, 0x0F)));

        // ...and the opcode is what picks the reading, on operands that carry none. 0xFB is -5 as
        // two's complement and 251 as a magnitude: -5 / 2 is -2 (0xFE), 251 / 2 is 125 (0x7D).
        assert_eq!(specializer_fold(SDiv, (8, 0xFB), (8, 2)), Some((8, 0xFE)));
        assert_eq!(specializer_fold(UDiv, (8, 0xFB), (8, 2)), Some((8, 0x7D)));
    }
}
