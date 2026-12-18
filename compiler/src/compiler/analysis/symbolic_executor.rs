//! Implements a generic symbolic execution engine over the HL SSA that different clients can plug
//! into by providing their own `Value` and `Context` implementations that specialize it for their
//! use-case.

use mavros_int_semantics::IntBits;
use tracing::{Level, instrument};

use std::{cell::RefCell, rc::Rc};

use crate::{
    collections::HashMap,
    compiler::{
        Field,
        analysis::{liveness::FunctionLastUses, types::TypeInfo},
        ssa::{
            BlockId, FunctionId, Instruction, SourceLocation, Terminator, ValueId,
            hlssa::{
                BinaryArithOpKind, CallTarget, CastTarget, CmpKind, Constant, Endianness,
                HLFunction, HLSSA, HLSSAConstantsSnapshot, LookupTarget, OpCode, Radix, RefCountOp,
                SequenceTargetType, SliceOpDir, Type, TypeExpr,
            },
        },
        util::{ice_non_elided_tuple, ice_unvalidated_assert_constant},
    },
};

/// A program-level failure discovered during symbolic execution.
///
/// When the executor evaluates an assertion (`assert`, `assert_cmp`, `assert_r1c`, a
/// `constrain`, or a `rangecheck`) whose operands are all compile-time constants and the
/// condition does not hold, the program can never execute. This is NOT a compiler bug
/// (ICE): it means the input program is statically unsatisfiable and should be rejected.
/// Backends surface this to their caller as an `Err` instead of panicking, so the caller
/// can report "this program will never execute" rather than crashing the compiler.
#[derive(Debug, Clone)]
pub struct AssertionFailure {
    pub message: String,
    pub location: Option<SourceLocation>,
    /// The calls the failure propagated out of, innermost first.
    pub call_sites: Vec<SourceLocation>,
}

impl AssertionFailure {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            location: None,
            call_sites: Vec::new(),
        }
    }

    fn at(mut self, location: &SourceLocation) -> Self {
        self.location.get_or_insert_with(|| location.clone());
        self
    }

    fn called_from(mut self, location: &SourceLocation) -> Self {
        self.call_sites.push(location.clone());
        self
    }

    /// The failing instruction, then each call site, innermost first.
    pub fn frames(&self) -> impl Iterator<Item = &SourceLocation> {
        self.location.iter().chain(&self.call_sites)
    }
}

impl std::fmt::Display for AssertionFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "static assertion failure: {}", self.message)
    }
}

impl std::error::Error for AssertionFailure {}

/// The width a comparison's operands are read at, where they have one.
///
/// Which comparison is being made comes from the opcode and never from here. `Eq` and `ULt` compare
/// raw bit patterns and have no use for a width at all; `SLt` needs one only because two's
/// complement is meaningless without somewhere to put the sign bit. A non-integer operand has no
/// such width, so an `SLt` over one is a compiler bug, which we reject here once.
pub fn cmp_operand_bits(kind: CmpKind, lhs_type: &Type) -> Option<usize> {
    let bits = match &lhs_type.strip_witness().expr {
        TypeExpr::Int(bits) => Some(*bits),
        _ => None,
    };
    assert!(
        bits.is_some() || !matches!(kind, CmpKind::SLt),
        "ICE: signed comparison of a non-integer: {:?}",
        lhs_type.expr
    );
    bits
}

pub trait Value<Context>
where
    Self: Sized + Clone,
{
    /// Compare two operands, reading them the way `kind` says to.
    ///
    /// One entry point rather than an `ult`/`slt`/`eq` triple, because the split was never about
    /// three different operations: it was how the executor recovered a signedness the opcode did
    /// not carry, by picking the method from the operand's type. The opcode carries it now, so
    /// `kind` is both the choice of comparison and the choice of reading.
    ///
    /// `bits` is the width the operands are read at, and is `Some` exactly when they are integers
    /// — see [`cmp_operand_bits`], which is also where an `SLt` over a non-integer is rejected, so
    /// an implementation may treat `bits` as guaranteed present on that arm.
    fn cmp(&self, b: &Self, kind: CmpKind, bits: Option<usize>, ctx: &mut Context) -> Self;
    fn arith(
        &self,
        b: &Self,
        binary_arith_op_kind: BinaryArithOpKind,
        out_type: &Type,
        ctx: &mut Context,
    ) -> Self;
    fn assert_bool(&self, ctx: &mut Context) -> Result<(), AssertionFailure>;
    fn assert_cmp(
        kind: CmpKind,
        a: &Self,
        b: &Self,
        bits: Option<usize>,
        ctx: &mut Context,
    ) -> Result<(), AssertionFailure>;
    fn assert_r1c(a: &Self, b: &Self, c: &Self, ctx: &mut Context) -> Result<(), AssertionFailure>;
    fn array_get(
        &self,
        index: &Self,
        out_type: &Type,
        ctx: &mut Context,
    ) -> Result<Self, AssertionFailure>;
    /// Takes the array by value so that an unshared array can be written in place.
    fn array_set(
        self,
        index: &Self,
        value: &Self,
        out_type: &Type,
        ctx: &mut Context,
    ) -> Result<Self, AssertionFailure>;
    fn blob_read(&self, offset: &Self, out_type: &Type, ctx: &mut Context) -> Self;
    fn sext(&self, from: usize, to: usize, out_type: &Type, ctx: &mut Context) -> Self;
    fn bit_range(&self, offset: usize, width: usize, out_type: &Type, ctx: &mut Context) -> Self;
    fn cast(&self, cast_target: &CastTarget, out_type: &Type, ctx: &mut Context) -> Self;
    fn constrain(a: &Self, b: &Self, c: &Self, ctx: &mut Context) -> Result<(), AssertionFailure>;
    fn to_bits(
        &self,
        endianness: Endianness,
        size: usize,
        out_type: &Type,
        ctx: &mut Context,
    ) -> Self;
    fn to_radix(
        &self,
        radix: &Radix<Self>,
        endianness: Endianness,
        size: usize,
        out_type: &Type,
        ctx: &mut Context,
    ) -> Self;
    fn not(&self, out_type: &Type, ctx: &mut Context) -> Self;
    fn of_int(v: &IntBits, ctx: &mut Context) -> Self;
    fn of_field(f: Field, ctx: &mut Context) -> Self;
    fn of_blob(elem_type: Type, elements: Vec<Self>, ctx: &mut Context) -> Self;
    fn expect_blob(&self, ctx: &mut Context) -> Vec<Self>;
    fn mk_array(
        a: Vec<Self>,
        ctx: &mut Context,
        seq_type: SequenceTargetType,
        elem_type: &Type,
    ) -> Self;
    fn alloc(value: &Self, ctx: &mut Context) -> Self;
    fn ptr_write(&self, val: &Self, ctx: &mut Context);
    fn ptr_read(&self, out_type: &Type, ctx: &mut Context) -> Self;
    /// Speculative evaluators may decline a branch whose condition is not known.
    fn try_constant_bool(&self, ctx: &mut Context) -> Result<bool, AssertionFailure>;
    fn select(&self, if_t: &Self, if_f: &Self, out_type: &Type, ctx: &mut Context) -> Self;
    fn write_witness(&self, tp: Option<&Type>, ctx: &mut Context) -> Self;
    fn fresh_witness(result_type: &Type, ctx: &mut Context) -> Self;
    fn write_witness_at(&self, column: &Self, ctx: &mut Context) -> Self;
    fn fresh_witness_at(result_type: &Type, column: &Self, ctx: &mut Context) -> Self;
    fn reserve_witnesses_at(count: usize, ctx: &mut Context);
    fn mem_op(&self, kind: RefCountOp, ctx: &mut Context);
    fn rangecheck(&self, max_bits: usize, ctx: &mut Context) -> Result<(), AssertionFailure>;
    fn spread(&self, value_bits: usize, ctx: &mut Context) -> Self;
    fn unspread(&self, value_bits: usize, ctx: &mut Context) -> (Self, Self);
}

pub trait Context<V> {
    /// Called when a function call is encountered. If this returns Some, the function
    /// body is skipped and the returned values are used as call results. For unconstrained
    /// calls this MUST return Some, since unconstrained functions may contain JmpIfs on
    /// unknown values that the symbolic executor cannot trace through.
    fn on_call(
        &mut self,
        func: FunctionId,
        params: &mut [V],
        param_types: &[&Type],
        result_types: &[Type],
        unconstrained: bool,
    ) -> Option<Vec<V>>;
    fn on_return(&mut self, returns: &mut [V], return_types: &[Type]);
    fn on_jmp(&mut self, target: BlockId, params: &mut [V], param_types: &[&Type]);

    /// Called with each instruction's source location before that instruction is interpreted.
    /// Backends that emit residual instructions can use it to locate what they emit.
    fn on_location(&mut self, _location: &SourceLocation) {}

    // TODO it looks odd that this is the only opcode implemented here.
    // This is the _new_ structure, so at some point we should migrate all other opcodes here.
    fn lookup(&mut self, _target: LookupTarget<V>, _args: Vec<V>, _flag: V) {
        ice!("backend does not implement lookup");
    }

    fn dlookup(&mut self, _target: LookupTarget<V>, _args: Vec<V>, _flag: V) {
        ice!("backend does not implement dlookup");
    }

    fn todo(&mut self, payload: &str, _result_types: &[Type]) -> Vec<V> {
        ice!("Todo opcode encountered: {}", payload);
    }

    fn slice_push(&mut self, _slice: &V, _values: &[V], _dir: SliceOpDir) -> V {
        ice!("backend does not implement slice_push");
    }

    fn slice_len(&mut self, _slice: &V) -> V {
        ice!("backend does not implement slice_len");
    }

    /// Handle a Guard instruction. Receives the inner opcode, the condition value,
    /// all resolved inner inputs, and result types. Returns values for each result.
    /// The implementer should nuke information on outputs and handle effectful ops
    /// (e.g. Store → nuke ptr contents).
    fn on_guard(
        &mut self,
        inner: &OpCode,
        condition: &V,
        inputs: Vec<&V>,
        result_types: Vec<&Type>,
    ) -> Vec<V>;
}

/// Executes HLSSA functions symbolically.
pub struct SymbolicExecutor {
    last_uses: LastUses,
}

impl SymbolicExecutor {
    pub fn new() -> Self {
        Self {
            last_uses: LastUses::default(),
        }
    }

    #[instrument(skip_all, name = "SymbolicExecutor::run", level = Level::DEBUG)]
    pub fn run<V, Ctx>(
        &self,
        ssa: &HLSSA,
        type_info: &TypeInfo,
        entry_point: FunctionId,
        params: Vec<V>,
        context: &mut Ctx,
    ) -> Result<(), AssertionFailure>
    where
        V: Value<Ctx>,
        Ctx: Context<V>,
    {
        let mut globals: Vec<Option<V>> = vec![None; ssa.num_globals()];

        // Materialize the SSA constants into `V`s once. Constant ids are global and stable across
        // functions, so we build this map a single time and share it by reference with every
        // `run_fn` instead of rebuilding it (via the emitting `of_*` path) on every function entry.
        let constants = ssa.const_snapshot();
        let consts = materialize_constants(&constants, context);

        self.run_fn(
            ssa,
            type_info,
            entry_point,
            params,
            &mut globals,
            &consts,
            context,
        )?;
        Ok(())
    }

    #[instrument(skip_all, name="SymbolicExecutor::run_fn", level = Level::TRACE, fields(function = %ssa.get_function(fn_id).get_name()))]
    fn run_fn<V, Ctx>(
        &self,
        ssa: &HLSSA,
        type_info: &TypeInfo,
        fn_id: FunctionId,
        mut inputs: Vec<V>,
        globals: &mut Vec<Option<V>>,
        consts: &HashMap<ValueId, V>,
        ctx: &mut Ctx,
    ) -> Result<Vec<V>, AssertionFailure>
    where
        V: Value<Ctx>,
        Ctx: Context<V>,
    {
        let fn_body = ssa.get_function(fn_id);
        let fn_type_info = type_info.get_function(fn_id);
        let entry = fn_body.get_entry();

        let mut scope = Scope::new(consts);

        let call_result = ctx.on_call(
            fn_id,
            &mut inputs,
            &entry.get_parameters().map(|(_, tp)| tp).collect::<Vec<_>>(),
            &fn_body.get_returns(),
            false,
        );

        if let Some(call_result) = call_result {
            return Ok(call_result);
        }

        let fn_last_uses = self.last_uses.of(fn_id, fn_body);
        for (pval, ppos) in inputs.into_iter().zip(entry.get_parameter_values()) {
            scope.insert(*ppos, pval);
        }

        let mut current = Some(fn_body.get_entry_id());

        while let Some(block_id) = current {
            let block = fn_body.get_block(block_id);
            let block_last_uses = fn_last_uses.block(block_id);
            for (index, (instr, location)) in
                block.get_instructions_with_source_locations().enumerate()
            {
                let dying = block_last_uses.dying_at(index);
                ctx.on_location(location);
                match instr {
                    OpCode::Cmp {
                        kind,
                        result: r,
                        lhs: a,
                        rhs: b,
                    } => {
                        // The opcode selects the comparison and the reading. The type is consulted
                        // only for the width a signed comparison needs to place the sign bit at.
                        let bits = cmp_operand_bits(*kind, fn_type_info.get_value_type(*a));
                        let a = &scope[a];
                        let b = &scope[b];
                        scope.insert(*r, a.cmp(b, *kind, bits, ctx));
                    }
                    OpCode::BinaryArithOp {
                        kind: binary_arith_op_kind,
                        result: r,
                        lhs: a,
                        rhs: b,
                    } => {
                        let a = &scope[a];
                        let b = &scope[b];
                        scope.insert(
                            *r,
                            a.arith(
                                b,
                                *binary_arith_op_kind,
                                &fn_type_info.get_value_type(*r),
                                ctx,
                            ),
                        );
                    }
                    OpCode::Cast {
                        result: r,
                        value: a,
                        target: cast_target,
                    } => {
                        let a = &scope[a];
                        scope.insert(
                            *r,
                            a.cast(cast_target, &fn_type_info.get_value_type(*r), ctx),
                        );
                    }
                    OpCode::SExt {
                        result: r,
                        value: a,
                        from_bits: from,
                        to_bits: to,
                    } => {
                        let a = &scope[a];
                        scope.insert(
                            *r,
                            a.sext(*from, *to, &fn_type_info.get_value_type(*r), ctx),
                        );
                    }
                    OpCode::BitRange {
                        result: r,
                        value: a,
                        offset,
                        width,
                    } => {
                        let a = &scope[a];
                        scope.insert(
                            *r,
                            a.bit_range(*offset, *width, &fn_type_info.get_value_type(*r), ctx),
                        );
                    }
                    OpCode::Not {
                        result: r,
                        value: a,
                    } => {
                        let a = &scope[a];
                        scope.insert(*r, a.not(&fn_type_info.get_value_type(*r), ctx));
                    }
                    OpCode::MkSeq {
                        result: r,
                        elems: a,
                        seq_type,
                        elem_type,
                    } => {
                        let a = a.iter().map(|id| scope[id].clone()).collect::<Vec<_>>();
                        scope.insert(*r, V::mk_array(a, ctx, *seq_type, elem_type));
                    }
                    OpCode::MkSeqOfBlob {
                        result: r,
                        element_type,
                        blob,
                    } => {
                        let a = scope[blob].expect_blob(ctx);
                        let len = a.len();
                        scope.insert(
                            *r,
                            V::mk_array(a, ctx, SequenceTargetType::Array(len), element_type),
                        );
                    }
                    OpCode::MkRepeated {
                        result: r,
                        element,
                        seq_type,
                        count,
                        elem_type,
                    } => {
                        let elem = scope[element].clone();
                        let a = vec![elem; *count];
                        scope.insert(*r, V::mk_array(a, ctx, *seq_type, elem_type));
                    }
                    OpCode::Alloc { result: r, value } => {
                        let v = scope[value].clone();
                        scope.insert(*r, V::alloc(&v, ctx));
                    }
                    OpCode::Store { ptr, value: val } => {
                        let ptr = &scope[ptr];
                        let val = &scope[val];
                        ptr.ptr_write(val, ctx);
                    }
                    OpCode::Load { result: r, ptr } => {
                        let ptr = &scope[ptr];
                        scope.insert(*r, ptr.ptr_read(&fn_type_info.get_value_type(*r), ctx));
                    }
                    OpCode::AssertR1C { a, b, c } => {
                        let a = &scope[a];
                        let b = &scope[b];
                        let c = &scope[c];
                        V::assert_r1c(a, b, c, ctx).map_err(|error| error.at(location))?;
                    }
                    OpCode::Call {
                        results: returns,
                        function: CallTarget::Static(function_id),
                        args: arguments,
                        unconstrained,
                    } => {
                        let mut params = scope.move_or_clone_all(arguments, dying);
                        let outputs = if *unconstrained {
                            let entry = ssa.get_function(*function_id).get_entry();
                            let param_types: Vec<_> =
                                entry.get_parameters().map(|(_, tp)| tp).collect();
                            let result_types: Vec<_> = returns
                                .iter()
                                .map(|r| fn_type_info.get_value_type(*r).clone())
                                .collect();
                            ctx.on_call(
                                *function_id,
                                &mut params,
                                &param_types,
                                &result_types,
                                true,
                            )
                            .expect("ICE: on_call must return Some for unconstrained calls")
                        } else {
                            // For constrained calls, run_fn handles on_call internally
                            self.run_fn(ssa, type_info, *function_id, params, globals, consts, ctx)
                                .map_err(|error| error.called_from(location))?
                        };
                        assert_eq!(
                            outputs.len(),
                            returns.len(),
                            "ICE: a call to `{}` produced the wrong number of results",
                            ssa.get_function(*function_id).get_name()
                        );
                        for (result, val) in returns.iter().zip(outputs) {
                            scope.insert(*result, val);
                        }
                    }
                    OpCode::Call {
                        function: CallTarget::Dynamic(_),
                        ..
                    } => {
                        ice!("Dynamic call targets are not supported in symbolic execution")
                    }
                    OpCode::ArrayGet {
                        result: r,
                        array: a,
                        index: i,
                    } => {
                        let a = &scope[a];
                        let i = &scope[i];
                        let element = a
                            .array_get(i, &fn_type_info.get_value_type(*r), ctx)
                            .map_err(|error| error.at(location))?;
                        scope.insert(*r, element);
                    }
                    OpCode::BlobRead {
                        result,
                        blob,
                        offset,
                        result_type,
                    } => {
                        let leaf = scope[blob].blob_read(&scope[offset], result_type, ctx);
                        scope.insert(*result, leaf);
                    }
                    OpCode::ArraySet {
                        result: r,
                        array: arr,
                        index: i,
                        value: v,
                    } => {
                        let a = scope.move_or_clone(arr, dying);
                        let i = &scope[i];
                        let v = &scope[v];
                        let updated = a
                            .array_set(i, v, &fn_type_info.get_value_type(*r), ctx)
                            .map_err(|error| error.at(location))?;
                        scope.insert(*r, updated);
                    }
                    OpCode::SlicePush {
                        result,
                        slice,
                        values,
                        dir,
                    } => {
                        let sl = &scope[slice];
                        let vals: Vec<_> = values.iter().map(|v| scope[v].clone()).collect();
                        scope.insert(*result, ctx.slice_push(sl, &vals, *dir));
                    }
                    OpCode::SlicePop { .. } => {
                        ice!("SlicePop must be lowered before symbolic execution")
                    }
                    OpCode::SliceInsert { .. } => {
                        ice!("SliceInsert must be lowered before symbolic execution")
                    }
                    OpCode::SliceRemove { .. } => {
                        ice!("SliceRemove must be lowered before symbolic execution")
                    }
                    OpCode::SliceLen {
                        result: r,
                        slice: sl,
                    } => {
                        let sl = &scope[sl];
                        scope.insert(*r, ctx.slice_len(sl));
                    }
                    OpCode::Select {
                        result: r,
                        cond,
                        if_t,
                        if_f,
                    } => {
                        let cond = &scope[cond];
                        let if_t = &scope[if_t];
                        let if_f = &scope[if_f];
                        scope.insert(
                            *r,
                            cond.select(if_t, if_f, &fn_type_info.get_value_type(*r), ctx),
                        );
                    }
                    OpCode::ToBits {
                        result: r,
                        value: a,
                        endianness,
                        count: size,
                    } => {
                        let a = &scope[a];
                        scope.insert(
                            *r,
                            a.to_bits(*endianness, *size, &fn_type_info.get_value_type(*r), ctx),
                        );
                    }
                    OpCode::ToRadix {
                        result: r,
                        value: a,
                        radix,
                        endianness,
                        count: size,
                    } => {
                        let a = &scope[a];
                        let radix = match radix {
                            Radix::Bytes => Radix::Bytes,
                            Radix::Dyn(radix) => Radix::Dyn(scope[radix].clone()),
                        };
                        scope.insert(
                            *r,
                            a.to_radix(
                                &radix,
                                *endianness,
                                *size,
                                &fn_type_info.get_value_type(*r),
                                ctx,
                            ),
                        );
                    }
                    OpCode::WriteWitness {
                        result,
                        value,
                        column: Some(column),
                    } => {
                        let written = scope[value].write_witness_at(&scope[column], ctx);
                        if let Some(result) = result {
                            scope.insert(*result, written);
                        }
                    }
                    OpCode::WriteWitness {
                        result: r,
                        value: a,
                        column: None,
                    } => {
                        let a = &scope[a];
                        if let Some(r) = r {
                            scope.insert(
                                *r,
                                a.write_witness(Some(fn_type_info.get_value_type(*r)), ctx),
                            );
                        } else {
                            a.write_witness(None, ctx);
                        }
                    }
                    OpCode::WriteWitnesses {
                        results, values, ..
                    } => {
                        for (r, a) in results.iter().zip(values) {
                            let a = &scope[a];
                            let written =
                                a.write_witness(Some(fn_type_info.get_value_type(*r)), ctx);
                            scope.insert(*r, written);
                        }
                    }
                    OpCode::FreshWitness {
                        result,
                        result_type,
                        column: Some(column),
                    } => {
                        let fresh = V::fresh_witness_at(result_type, &scope[column], ctx);
                        scope.insert(*result, fresh);
                    }
                    OpCode::FreshWitness {
                        result: r,
                        result_type,
                        column: None,
                    } => {
                        scope.insert(*r, V::fresh_witness(result_type, ctx));
                    }
                    OpCode::ReserveEntryColumns { count, fresh: _ } => {
                        V::reserve_witnesses_at(*count, ctx);
                    }
                    OpCode::Constrain { a, b, c } => {
                        let a = &scope[a];
                        let b = &scope[b];
                        let c = &scope[c];
                        V::constrain(a, b, c, ctx).map_err(|error| error.at(location))?;
                    }
                    OpCode::Assert { value } => {
                        let v = &scope[value];
                        V::assert_bool(v, ctx).map_err(|error| error.at(location))?;
                    }
                    OpCode::AssertConstant { .. } => ice_unvalidated_assert_constant(),
                    OpCode::AssertCmp {
                        kind,
                        lhs: a,
                        rhs: b,
                    } => {
                        let bits = cmp_operand_bits(*kind, fn_type_info.get_value_type(*a));
                        let a = &scope[a];
                        let b = &scope[b];
                        V::assert_cmp(*kind, a, b, bits, ctx)
                            .map_err(|error| error.at(location))?;
                    }
                    OpCode::MemOp { kind, value } => {
                        let value = &scope[value];
                        value.mem_op(*kind, ctx);
                    }
                    OpCode::NextDCoeff { result: _a } => {
                        todo!()
                    }
                    OpCode::BumpD {
                        matrix: _matrix,
                        variable: _a,
                        sensitivity: _b,
                    } => {
                        todo!()
                    }
                    OpCode::MulConst {
                        result: _,
                        const_val: _,
                        var: _,
                    } => {
                        todo!()
                    }
                    OpCode::Rangecheck { value: v, max_bits } => {
                        let v = &scope[v];
                        v.rangecheck(*max_bits, ctx)
                            .map_err(|error| error.at(location))?;
                    }
                    OpCode::ReadGlobal {
                        result,
                        offset,
                        result_type: _,
                    } => {
                        let r = globals[*offset as usize]
                            .as_ref()
                            .expect("ReadGlobal: global slot not initialized")
                            .clone();
                        scope.insert(*result, r);
                    }
                    OpCode::InitGlobal { global, value } => {
                        globals[*global] = Some(scope[value].clone());
                    }
                    OpCode::DropGlobal { global } => {
                        globals[*global] = None;
                    }
                    OpCode::Lookup { target, args, flag } => {
                        let target = match target {
                            LookupTarget::Rangecheck(n) => LookupTarget::Rangecheck(*n),
                            LookupTarget::Spread(n) => LookupTarget::Spread(*n),
                            LookupTarget::Pow2(n) => LookupTarget::Pow2(*n),
                            LookupTarget::DynRangecheck(v) => {
                                LookupTarget::DynRangecheck(scope[v].clone())
                            }
                            LookupTarget::Array(arr) => LookupTarget::Array(scope[arr].clone()),
                        };
                        let args = args.iter().map(|id| scope[id].clone()).collect::<Vec<_>>();
                        let flag_value = scope[flag].clone();
                        ctx.lookup(target, args, flag_value);
                    }
                    OpCode::DLookup { target, args, flag } => {
                        let target = match target {
                            LookupTarget::Rangecheck(n) => LookupTarget::Rangecheck(*n),
                            LookupTarget::Spread(n) => LookupTarget::Spread(*n),
                            LookupTarget::Pow2(n) => LookupTarget::Pow2(*n),
                            LookupTarget::DynRangecheck(v) => {
                                LookupTarget::DynRangecheck(scope[v].clone())
                            }
                            LookupTarget::Array(arr) => LookupTarget::Array(scope[arr].clone()),
                        };
                        let args = args.iter().map(|id| scope[id].clone()).collect::<Vec<_>>();
                        let flag_value = scope[flag].clone();
                        ctx.dlookup(target, args, flag_value);
                    }
                    OpCode::TupleProj { .. }
                    | OpCode::TupleRefProj { .. }
                    | OpCode::MkTuple { .. } => ice_non_elided_tuple(),
                    OpCode::Todo {
                        payload,
                        results,
                        result_types,
                    } => {
                        // The context handler should return the result values
                        let result_values = ctx.todo(&payload, result_types);
                        if result_values.len() != results.len() {
                            ice!(
                                "Todo opcode handler returned {} values but {} were expected",
                                result_values.len(),
                                results.len()
                            );
                        }
                        for (result_id, result_value) in results.iter().zip(result_values.iter()) {
                            scope.insert(*result_id, result_value.clone());
                        }
                    }
                    OpCode::Spread {
                        result,
                        value,
                        value_bits,
                    } => {
                        let val = &scope[value];
                        scope.insert(*result, val.spread(*value_bits, ctx));
                    }
                    OpCode::Unspread {
                        result_odd,
                        result_even,
                        value,
                        value_bits,
                    } => {
                        let val = &scope[value];
                        let (odd_val, even_val) = val.unspread(*value_bits, ctx);
                        scope.insert(*result_odd, odd_val);
                        scope.insert(*result_even, even_val);
                    }
                    OpCode::ModularExpression { .. } => {
                        ice_unreachable!("unexpected ModularExpression")
                    }
                    OpCode::Guard { condition, inner } => {
                        let condition_val = &scope[condition];
                        let inputs: Vec<&V> = inner.get_inputs().map(|id| &scope[id]).collect();
                        let result_ids: Vec<_> = inner.get_results().cloned().collect();
                        let result_types: Vec<&Type> = result_ids
                            .iter()
                            .map(|id| fn_type_info.get_value_type(*id))
                            .collect();
                        let results = ctx.on_guard(inner, condition_val, inputs, result_types);
                        for (result_id, result_val) in result_ids.iter().zip(results.into_iter()) {
                            scope.insert(*result_id, result_val);
                        }
                    }
                }
                scope.drop_dead(dying);
            }
            let dying = block_last_uses.dying_at_terminator();

            match block.get_terminator().unwrap() {
                Terminator::Return(returns) => {
                    let mut outputs = scope.move_or_clone_all(returns, dying);
                    ctx.on_return(&mut outputs, &fn_body.get_returns());
                    return Ok(outputs);
                }
                Terminator::Jmp(target, params) => {
                    let mut params = scope.move_or_clone_all(params, dying);
                    let target_block = fn_body.get_block(*target);
                    let target_params = target_block.get_parameter_values();
                    ctx.on_jmp(
                        *target,
                        &mut params,
                        &target_block
                            .get_parameters()
                            .map(|(_, tp)| tp)
                            .collect::<Vec<_>>(),
                    );
                    for (i, val) in target_params.zip(params.into_iter()) {
                        scope.insert(*i, val);
                    }
                    current = Some(*target);
                }
                Terminator::JmpIf(cond, if_true, if_false) => {
                    let taken = scope[cond].try_constant_bool(ctx)?;
                    let target = if taken { *if_true } else { *if_false };
                    scope.drop_dead(dying);
                    scope.drop_dead(block_last_uses.dead_on_branch_to(target));
                    current = Some(target);
                }
            }
        }

        ice_unreachable!("function did not return");
    }
}

/// Per-function value environment, layered over the shared constant scope.
///
/// Locals (parameters and instruction results) are stored per call, constants are resolved on
/// lookup miss relying on unique value IDs.
struct Scope<'c, V> {
    locals: HashMap<ValueId, V>,
    consts: &'c HashMap<ValueId, V>,
}

impl<'c, V: Clone> Scope<'c, V> {
    fn new(consts: &'c HashMap<ValueId, V>) -> Self {
        Self {
            locals: HashMap::default(),
            consts,
        }
    }

    fn insert(&mut self, id: ValueId, v: V) {
        self.locals.insert(id, v);
    }

    fn drop_dead(&mut self, dead: &[ValueId]) {
        for id in dead {
            self.locals.remove(id);
        }
    }

    /// Returns the value of `id`, removing it from the scope if `id` is in `dying`.
    fn move_or_clone(&mut self, id: &ValueId, dying: &[ValueId]) -> V {
        if dying.contains(id)
            && let Some(value) = self.locals.remove(id)
        {
            return value;
        }
        self[id].clone()
    }

    /// Returns the values of `ids` in order.
    ///
    /// An id in `dying` is removed from the scope at its last occurrence in `ids` and cloned at any
    /// earlier occurrence.
    fn move_or_clone_all(&mut self, ids: &[ValueId], dying: &[ValueId]) -> Vec<V> {
        ids.iter()
            .enumerate()
            .map(|(position, id)| {
                if ids[position + 1..].contains(id) {
                    self[id].clone()
                } else {
                    self.move_or_clone(id, dying)
                }
            })
            .collect()
    }
}

/// Caches the last uses of each function.
#[derive(Default)]
struct LastUses(RefCell<HashMap<FunctionId, Rc<FunctionLastUses>>>);

impl LastUses {
    fn of(&self, fn_id: FunctionId, function: &HLFunction) -> Rc<FunctionLastUses> {
        let mut computed = self.0.borrow_mut();
        Rc::clone(
            computed
                .entry(fn_id)
                .or_insert_with(|| Rc::new(FunctionLastUses::of(function))),
        )
    }
}

impl<V> std::ops::Index<&ValueId> for Scope<'_, V> {
    type Output = V;

    fn index(&self, id: &ValueId) -> &V {
        self.locals
            .get(id)
            .or_else(|| self.consts.get(id))
            .expect("ICE: value id not in scope")
    }
}

/// Build the constant scope: every interned SSA constant turned into a `V`, exactly once.
///
/// Sources from [`HLSSA::const_snapshot`], which releases the constants lock before returning,
/// rather than [`HLSSA::for_each_const`], which holds the read lock across the walk. The `of_*`
/// calls below may intern constants via `add_const` (which takes the constants write lock), so
/// running them while the read lock is held would deadlock.
fn materialize_constants<V, Ctx>(
    constants: &HLSSAConstantsSnapshot,
    ctx: &mut Ctx,
) -> HashMap<ValueId, V>
where
    V: Value<Ctx>,
{
    let mut consts = HashMap::default();
    for (vid, cv) in constants {
        let v = materialize_constant_value(cv.as_ref(), ctx);
        consts.insert(*vid, v);
    }
    consts
}

fn materialize_constant_value<V, Ctx>(constant: &Constant, ctx: &mut Ctx) -> V
where
    V: Value<Ctx>,
{
    match constant {
        Constant::Int(v) => V::of_int(v, ctx),
        Constant::Field(val) => V::of_field(*val, ctx),
        Constant::FnPtr(_) => {
            todo!("FnPtrConst in symbolic executor");
        }
        Constant::Blob(blob) => {
            let elements = blob
                .elements
                .iter()
                .map(|element| materialize_constant_value(element, ctx))
                .collect();
            V::of_blob(blob.elem_type.clone(), elements, ctx)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use mavros_artifacts::FieldConfig;

    use super::*;
    use crate::compiler::{
        analysis::{flow_analysis::FlowAnalysis, types::Types},
        ssa::hlssa::builder::{HLEmitter, HLSSABuilder},
    };

    /// A test value. The programs in these tests use only integers and arrays.
    #[derive(Clone, Debug, PartialEq)]
    enum Probe {
        Int(u128),
        Array(Rc<Vec<Probe>>),
    }

    impl Probe {
        fn as_int(&self) -> u128 {
            match self {
                Probe::Int(value) => *value,
                Probe::Array(_) => panic!("not an integer: {self:?}"),
            }
        }

        fn array(values: &[u128]) -> Probe {
            Probe::Array(Rc::new(values.iter().copied().map(Probe::Int).collect()))
        }
    }

    /// What a test run did.
    #[derive(Debug, Default, PartialEq)]
    struct Observed {
        /// The array writes made.
        writes: usize,

        /// The array writes that had to copy a shared array.
        copies: usize,

        /// The values `main` returned.
        returned: Vec<Probe>,
    }

    #[derive(Default)]
    struct Recorder {
        observed: Observed,
        /// The current call depth, with `main` at 1. Only `main`'s results are kept, as keeping a
        /// callee's result would share its array and count a copy at the caller's next write.
        depth: usize,
    }

    impl Value<Recorder> for Probe {
        fn cmp(&self, b: &Self, kind: CmpKind, _: Option<usize>, _: &mut Recorder) -> Self {
            assert_eq!(kind, CmpKind::ULt);
            Probe::Int((self.as_int() < b.as_int()) as u128)
        }
        fn arith(&self, b: &Self, kind: BinaryArithOpKind, _: &Type, _: &mut Recorder) -> Self {
            assert_eq!(kind, BinaryArithOpKind::UAdd);
            Probe::Int(self.as_int() + b.as_int())
        }
        fn array_get(
            &self,
            index: &Self,
            _: &Type,
            _: &mut Recorder,
        ) -> Result<Self, AssertionFailure> {
            let Probe::Array(elements) = self else { panic!("not an array: {self:?}") };
            Ok(elements[index.as_int() as usize].clone())
        }
        fn array_set(
            self,
            index: &Self,
            value: &Self,
            _: &Type,
            recorder: &mut Recorder,
        ) -> Result<Self, AssertionFailure> {
            let Probe::Array(mut elements) = self else { panic!("not an array: {self:?}") };
            recorder.observed.writes += 1;
            if Rc::strong_count(&elements) > 1 {
                recorder.observed.copies += 1;
            }
            Rc::make_mut(&mut elements)[index.as_int() as usize] = value.clone();
            Ok(Probe::Array(elements))
        }
        fn cast(&self, target: &CastTarget, _: &Type, _: &mut Recorder) -> Self {
            assert!(matches!(target, CastTarget::Nop));
            self.clone()
        }
        fn of_int(v: &IntBits, _: &mut Recorder) -> Self {
            Probe::Int(u128::try_from(v).expect("a probe integer fits a host word"))
        }
        fn try_constant_bool(&self, _: &mut Recorder) -> Result<bool, AssertionFailure> {
            Ok(self.as_int() != 0)
        }

        fn assert_bool(&self, _: &mut Recorder) -> Result<(), AssertionFailure> {
            unreachable!()
        }
        fn assert_cmp(
            _: CmpKind,
            _: &Self,
            _: &Self,
            _: Option<usize>,
            _: &mut Recorder,
        ) -> Result<(), AssertionFailure> {
            unreachable!()
        }
        fn assert_r1c(
            _: &Self,
            _: &Self,
            _: &Self,
            _: &mut Recorder,
        ) -> Result<(), AssertionFailure> {
            unreachable!()
        }
        fn sext(&self, _: usize, _: usize, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn bit_range(&self, _: usize, _: usize, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn constrain(
            _: &Self,
            _: &Self,
            _: &Self,
            _: &mut Recorder,
        ) -> Result<(), AssertionFailure> {
            unreachable!()
        }
        fn to_bits(&self, _: Endianness, _: usize, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn to_radix(
            &self,
            _: &Radix<Self>,
            _: Endianness,
            _: usize,
            _: &Type,
            _: &mut Recorder,
        ) -> Self {
            unreachable!()
        }
        fn not(&self, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn of_field(_: Field, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn of_blob(_: Type, _: Vec<Self>, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn expect_blob(&self, _: &mut Recorder) -> Vec<Self> {
            unreachable!()
        }
        fn blob_read(&self, _: &Self, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn mk_array(_: Vec<Self>, _: &mut Recorder, _: SequenceTargetType, _: &Type) -> Self {
            unreachable!()
        }
        fn alloc(_: &Self, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn ptr_write(&self, _: &Self, _: &mut Recorder) {
            unreachable!()
        }
        fn ptr_read(&self, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn select(&self, _: &Self, _: &Self, _: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn write_witness(&self, _: Option<&Type>, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn fresh_witness(_: &Type, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn write_witness_at(&self, _: &Self, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn fresh_witness_at(_: &Type, _: &Self, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn reserve_witnesses_at(_: usize, _: &mut Recorder) {
            unreachable!()
        }
        fn mem_op(&self, _: RefCountOp, _: &mut Recorder) {
            unreachable!()
        }
        fn rangecheck(&self, _: usize, _: &mut Recorder) -> Result<(), AssertionFailure> {
            unreachable!()
        }
        fn spread(&self, _: usize, _: &mut Recorder) -> Self {
            unreachable!()
        }
        fn unspread(&self, _: usize, _: &mut Recorder) -> (Self, Self) {
            unreachable!()
        }
    }

    impl Context<Probe> for Recorder {
        fn on_call(
            &mut self,
            _: FunctionId,
            _: &mut [Probe],
            _: &[&Type],
            _: &[Type],
            _: bool,
        ) -> Option<Vec<Probe>> {
            self.depth += 1;
            None
        }
        fn on_return(&mut self, returns: &mut [Probe], _: &[Type]) {
            self.depth -= 1;
            if self.depth == 0 {
                self.observed.returned = returns.to_vec();
            }
        }
        fn on_jmp(&mut self, _: BlockId, _: &mut [Probe], _: &[&Type]) {}
        fn on_guard(&mut self, _: &OpCode, _: &Probe, _: Vec<&Probe>, _: Vec<&Type>) -> Vec<Probe> {
            unreachable!()
        }
    }

    /// Runs `ssa`'s `main` on `inputs`.
    fn run_main(ssa: &HLSSA, inputs: Vec<Probe>) -> Observed {
        let type_info = Types::new().run(ssa, &FlowAnalysis::run(ssa));
        let mut recorder = Recorder::default();
        SymbolicExecutor::new()
            .run(
                ssa,
                &type_info,
                ssa.get_unique_entrypoint_id(),
                inputs,
                &mut recorder,
            )
            .unwrap();
        recorder.observed
    }

    const LENGTH: usize = 4;
    const READ: [u128; LENGTH] = [1, 2, 3, 4];

    pub(crate) enum CopyLoop {
        /// Writes in the loop body and returns the filled array.
        Plain,
        /// Like [`CopyLoop::Plain`], but also returns the original `written`, so it stays live.
        ReturningTheOriginal,
        /// Writes by calling `set(array, index, element)` and returns the filled array.
        WritingThroughACall,
    }

    /// Builds `main(read, written)`, a loop that copies `read` into `written` one element per
    /// iteration, in the given `shape`.
    pub(crate) fn copy_loop(shape: CopyLoop) -> HLSSA {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let array = Type::field().array_of(LENGTH);
        let mut builder = HLSSABuilder::new(&mut ssa);
        let set = matches!(shape, CopyLoop::WritingThroughACall).then(|| {
            let (set, ()) = builder.add_function("set".to_string(), |b| {
                b.function.add_return_type(array.clone());
                let entry = b.function.get_entry_id();
                let mut e = b.block(entry).with_source_location(SourceLocation::test());
                let target = e.add_parameter(array.clone());
                let index = e.add_parameter(Type::int(32));
                let element = e.add_parameter(Type::field());
                let written = e.array_set(target, index, element);
                e.terminate_return(vec![written]);
            });
            set
        });
        builder.modify_function(main, |b| {
            b.function.add_return_type(array.clone());
            if matches!(shape, CopyLoop::ReturningTheOriginal) {
                b.function.add_return_type(array.clone());
            }
            let entry = b.function.get_entry_id();
            let mut e = b.block(entry).with_source_location(SourceLocation::test());
            let read = e.add_parameter(array.clone());
            let written = e.add_parameter(array.clone());
            let mut returns =
                e.build_counted_loop(LENGTH, vec![(written, array.clone())], |e, index, state| {
                    let element = e.array_get(read, index);
                    match set {
                        Some(set) => e.call(set, vec![state[0], index, element], 1),
                        None => vec![e.array_set(state[0], index, element)],
                    }
                });
            if matches!(shape, CopyLoop::ReturningTheOriginal) {
                returns.push(written);
            }
            e.terminate_return(returns);
        });
        ssa
    }

    /// Runs [`copy_loop`] on `READ` and an array of zeros.
    fn run_copy_loop(shape: CopyLoop) -> Observed {
        let inputs = vec![Probe::array(&READ), Probe::array(&[0; LENGTH])];
        run_main(&copy_loop(shape), inputs)
    }

    /// Each write in the loop is the array's last use, so it gets the only reference and happens in
    /// place.
    #[test]
    fn a_loop_filling_an_array_writes_in_place() {
        let expected = Observed {
            writes: LENGTH,
            copies: 0,
            returned: vec![Probe::array(&READ)],
        };
        assert_eq!(run_copy_loop(CopyLoop::Plain), expected);
    }

    /// If the array is still needed after the loop, the first write copies it. The later writes
    /// update the copy in place, and the original is unchanged.
    #[test]
    fn a_loop_filling_an_array_used_afterwards_copies_it_once() {
        let expected = Observed {
            writes: LENGTH,
            copies: 1,
            returned: vec![Probe::array(&READ), Probe::array(&[0; LENGTH])],
        };
        assert_eq!(run_copy_loop(CopyLoop::ReturningTheOriginal), expected);
    }

    /// Passing the array to a call is its last use in the caller, so the callee gets the only
    /// reference and writes in place.
    #[test]
    fn a_loop_writing_through_a_call_writes_in_place() {
        let expected = Observed {
            writes: LENGTH,
            copies: 0,
            returned: vec![Probe::array(&READ)],
        };
        assert_eq!(run_copy_loop(CopyLoop::WritingThroughACall), expected);
    }

    /// Builds `main(cond, a)`, which sets `alias` to a `Nop` cast of `a`. If `cond` holds, it casts
    /// `alias` again, writes to the result and returns it; otherwise it returns `a`.
    fn branch_writing_a_renamed_alias() -> HLSSA {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let array = Type::int(32).array_of(2);
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            b.function.add_return_type(array.clone());
            let entry = b.function.get_entry_id();
            let (writes, returns_a) = (b.function.add_block(), b.function.add_block());
            let (a, alias) = {
                let mut e = b.block(entry).with_source_location(SourceLocation::test());
                let cond = e.add_parameter(Type::bool());
                let a = e.add_parameter(array.clone());
                let alias = e.cast_to(CastTarget::Nop, a);
                e.terminate_jmp_if(cond, writes, returns_a);
                (a, alias)
            };
            b.block(returns_a)
                .with_source_location(SourceLocation::test())
                .terminate_return(vec![a]);
            let mut e = b.block(writes).with_source_location(SourceLocation::test());
            let renamed = e.cast_to(CastTarget::Nop, alias);
            let index = e.int_const(IntBits::zero(32));
            let nine = e.int_const(IntBits::from_u128(32, 9));
            let written = e.array_set(renamed, index, nine);
            e.terminate_return(vec![written]);
        });
        ssa
    }

    /// On the writing path, `a` dies at the branch and `alias` at the second cast. Nothing else
    /// holds the array by the time of the write, so it happens in place.
    #[test]
    fn a_write_after_every_other_holder_died_lands_in_place() {
        let observed = run_main(
            &branch_writing_a_renamed_alias(),
            vec![Probe::Int(1), Probe::array(&[1, 2])],
        );
        let expected = Observed {
            writes: 1,
            copies: 0,
            returned: vec![Probe::array(&[9, 2])],
        };
        assert_eq!(observed, expected);
    }

    /// When a dying value appears twice in one argument list, the first occurrence gets a clone and
    /// the last takes the value out of the scope.
    #[test]
    fn a_value_passed_twice_at_its_last_use_moves_into_the_last_argument() {
        let consts = HashMap::default();
        let mut scope = Scope::new(&consts);
        let (dying, live) = (ValueId(1), ValueId(2));
        scope.insert(dying, Rc::new(10));
        scope.insert(live, Rc::new(20));

        let args = scope.move_or_clone_all(&[dying, live, dying], &[dying]);
        assert_eq!(
            args.iter().map(|arg| **arg).collect::<Vec<_>>(),
            [10, 20, 10]
        );
        assert_eq!(Rc::strong_count(&args[2]), 2);
        assert!(!scope.locals.contains_key(&dying));
        assert!(scope.locals.contains_key(&live));
    }
}
