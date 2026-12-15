//! The high-level SSA representation used in the compiler and its associated types.

pub mod builder;
pub mod type_system;

use itertools::Itertools;
use std::fmt::Display;

use mavros_int_semantics::IntBits;

use crate::compiler::ssa::{
    Block, Function, FunctionId, Instruction, Located, SSA, SSAConstants, SSAConstantsSnapshot,
    SourceLocation, ValueId,
};

pub use type_system::{MAX_SPREAD_INPUT_BITS, MAX_SUPPORTED_INT_BITS, Type, TypeExpr};

// HLSSA
// ================================================================================================

/// The high-level SSA is designed for domain-level analysis without concretizing runtime details.
pub type HLSSA = SSA<OpCode, Type, Constant>;

/// Opcodes for HLSSA with attached location metadata.
pub type LocatedOpCode = Located<OpCode>;

impl OpCode {
    pub fn locate(self, location: SourceLocation) -> LocatedOpCode {
        LocatedOpCode::new(self, location)
    }
}

impl HLSSA {
    pub fn witness_slices_purified(&self) -> bool {
        self.witness_slices_purified
    }

    pub(crate) fn mark_witness_slices_purified(&mut self) {
        self.witness_slices_purified = true;
    }

    /// The width witnessed wide integers' limbs are cut at, or `None` before `WideWitnessInts`.
    pub fn witness_limb_bits(&self) -> Option<usize> {
        self.witness_limb_bits
    }

    pub(crate) fn set_witness_limb_bits(&mut self, bits: usize) {
        self.witness_limb_bits = Some(bits);
    }
}

// CONSTANT STORAGE
// ================================================================================================

/// Concrete constants side-table type for the high-level SSA.
pub type HLSSAConstants = SSAConstants<Constant>;

/// Owned, lock-free snapshot of the high-level SSA's constants, as handed out by
/// [`SSA::const_snapshot`](crate::compiler::ssa::SSA::const_snapshot).
pub type HLSSAConstantsSnapshot = SSAConstantsSnapshot<Constant>;

// ENTRY SLOTS
// ================================================================================================

/// Witnesses written at the entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EntrySlot {
    One,
    Param(usize),
    Return,
}

impl Display for EntrySlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntrySlot::One => write!(f, "one"),
            EntrySlot::Param(index) => write!(f, "param {index}"),
            EntrySlot::Return => write!(f, "return"),
        }
    }
}

// HLSSA OPCODES
// ================================================================================================

/// The high-level opcodes for use with the high-level SSA.
#[derive(Debug, Clone)]
pub enum OpCode {
    Cmp {
        kind: CmpKind,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    },
    BinaryArithOp {
        kind: BinaryArithOpKind,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    },
    Cast {
        result: ValueId,
        value: ValueId,
        target: CastTarget,
    },
    SExt {
        result: ValueId,
        value: ValueId,
        from_bits: usize,
        to_bits: usize,
    },
    BitRange {
        result: ValueId,
        value: ValueId,
        offset: usize,
        width: usize,
    },
    Not {
        result: ValueId,
        value: ValueId,
    },
    MkSeq {
        result: ValueId,
        elems: Vec<ValueId>,
        seq_type: SequenceTargetType,
        elem_type: Type,
    },
    MkSeqOfBlob {
        result: ValueId,
        element_type: Type,
        blob: ValueId,
    },
    MkRepeated {
        result: ValueId,
        element: ValueId,
        seq_type: SequenceTargetType,
        count: usize,
        elem_type: Type,
    },
    Alloc {
        result: ValueId,
        value: ValueId,
    },
    Store {
        ptr: ValueId,
        value: ValueId,
    },
    Load {
        result: ValueId,
        ptr: ValueId,
    },
    Assert {
        value: ValueId,
    },
    /// Compile-time assertion that `value` is known in every reachable calling context.
    ///
    /// This marker is removed after witness-taint inference and must not reach later passes.
    AssertConstant {
        value: ValueId,
    },
    AssertCmp {
        kind: CmpKind,
        lhs: ValueId,
        rhs: ValueId,
    },
    AssertR1C {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    Call {
        results: Vec<ValueId>,
        function: CallTarget,
        args: Vec<ValueId>,
        unconstrained: bool,
    },
    ArrayGet {
        result: ValueId,
        array: ValueId,
        index: ValueId,
    },
    ArraySet {
        result: ValueId,
        array: ValueId,
        index: ValueId,
        value: ValueId,
    },
    BlobRead {
        result: ValueId,
        blob: ValueId,
        offset: ValueId,
        result_type: Type,
    },
    SlicePush {
        dir: SliceOpDir,
        result: ValueId,
        slice: ValueId,
        values: Vec<ValueId>,
    },
    SlicePop {
        dir: SliceOpDir,
        result_slice: ValueId,
        result_elem: ValueId,
        slice: ValueId,
    },
    SliceInsert {
        result: ValueId,
        slice: ValueId,
        index: ValueId,
        value: ValueId,
    },
    SliceRemove {
        result_slice: ValueId,
        result_elem: ValueId,
        slice: ValueId,
        index: ValueId,
    },
    SliceLen {
        result: ValueId,
        slice: ValueId,
    },
    Select {
        result: ValueId,
        cond: ValueId,
        if_t: ValueId,
        if_f: ValueId,
    },
    ToBits {
        result: ValueId,
        value: ValueId,
        endianness: Endianness,
        count: usize,
    },
    ToRadix {
        result: ValueId,
        value: ValueId,
        radix: Radix<ValueId>,
        endianness: Endianness,
        count: usize,
    },
    MemOp {
        kind: RefCountOp,
        value: ValueId,
    },
    WriteWitness {
        result: Option<ValueId>,
        value: ValueId,
        /// Columns are fixed for entrypoint assigned witnesses.
        column: Option<ValueId>,
    },
    /// Writes one entry slot's values to its columns of the entry region.
    WriteWitnesses {
        results: Vec<ValueId>,
        values: Vec<ValueId>,
        /// The slot's types.
        layout: Vec<Type>,
        pinned: bool,
        slot: EntrySlot,
    },
    FreshWitness {
        result: ValueId,
        result_type: Type,
        /// As [`OpCode::WriteWitness`]'s.
        column: Option<ValueId>,
    },
    /// Sets aside witness columns `0..count` for the entry region.
    ReserveEntryColumns {
        count: usize,
        /// Whether the program counts witness indices instead of writing values
        fresh: bool,
    },
    NextDCoeff {
        result: ValueId,
    },
    BumpD {
        matrix: DMatrix,
        variable: ValueId,
        sensitivity: ValueId,
    },
    Constrain {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    Lookup {
        target: LookupTarget<ValueId>,
        args: Vec<ValueId>,
        flag: ValueId,
    },
    DLookup {
        target: LookupTarget<ValueId>,
        args: Vec<ValueId>,
        flag: ValueId,
    },
    MulConst {
        result: ValueId,
        const_val: ValueId,
        var: ValueId,
    },
    Rangecheck {
        value: ValueId,
        max_bits: usize,
    },
    ReadGlobal {
        result: ValueId,
        offset: u64,
        result_type: Type,
    },
    TupleProj {
        result: ValueId,
        tuple: ValueId,
        idx: usize,
    },
    TupleRefProj {
        result: ValueId,
        tuple_ref: ValueId,
        idx: usize,
    },
    MkTuple {
        result: ValueId,
        elems: Vec<ValueId>,
        element_types: Vec<Type>,
    },
    Todo {
        payload: String,
        results: Vec<ValueId>,
        result_types: Vec<Type>,
    },
    InitGlobal {
        global: usize,
        value: ValueId,
    },
    DropGlobal {
        global: usize,
    },
    /// Interleaves the low `value_bits` bits of `value` with zeros, into an integer twice as wide
    /// as `value`'s type.
    ///
    /// A witnessed spread rejects a `value` with bits set above the read; pure evaluation masks
    /// them off.
    Spread {
        result: ValueId,
        value: ValueId,
        /// The low bits read, `1..=` the operand's width.
        value_bits: usize,
    },
    /// Splits the low `value_bits` bits of an `int(m)` into its odd- and even-indexed bit streams,
    /// `int(floor(m/2))` and `int(ceil(m/2))`.
    ///
    /// A witnessed unspread rejects a `value` with bits set above the read; pure evaluation masks
    /// them off.
    Unspread {
        result_odd: ValueId,
        result_even: ValueId,
        value: ValueId,
        /// The low bits read across both streams, `2..=m`: `2N` for Noir's `unspread::<N>`.
        value_bits: usize,
    },
    Guard {
        condition: ValueId,
        inner: Box<OpCode>,
    },
}

impl OpCode {
    /// The [`ScalarFold`] decomposition of `self`, or `None` for any op that is not a pure
    /// single-result scalar fold (memory, witness ops, asserts, sequences, calls, ...).
    pub fn scalar_fold(&self) -> Option<ScalarFold<'_>> {
        match self {
            OpCode::BinaryArithOp { kind, lhs, rhs, .. } => Some(ScalarFold::Bin {
                kind: *kind,
                lhs: *lhs,
                rhs: *rhs,
            }),
            OpCode::Cmp { kind, lhs, rhs, .. } => Some(ScalarFold::Cmp {
                kind: *kind,
                lhs: *lhs,
                rhs: *rhs,
            }),
            OpCode::MulConst { const_val, var, .. } => Some(ScalarFold::MulConst {
                const_val: *const_val,
                var: *var,
            }),
            OpCode::Cast { value, target, .. } => Some(ScalarFold::Cast {
                target,
                value: *value,
            }),
            OpCode::SExt {
                value,
                from_bits,
                to_bits,
                ..
            } => Some(ScalarFold::SExt {
                value: *value,
                from_bits: *from_bits,
                to_bits: *to_bits,
            }),
            OpCode::BitRange {
                value,
                offset,
                width,
                ..
            } => Some(ScalarFold::BitRange {
                value: *value,
                offset: *offset,
                width: *width,
            }),
            OpCode::Not { value, .. } => Some(ScalarFold::Not { value: *value }),
            OpCode::Select {
                cond, if_t, if_f, ..
            } => Some(ScalarFold::Select {
                cond: *cond,
                if_t: *if_t,
                if_f: *if_f,
            }),

            OpCode::MkSeq { .. }
            | OpCode::MkSeqOfBlob { .. }
            | OpCode::MkRepeated { .. }
            | OpCode::Alloc { .. }
            | OpCode::Store { .. }
            | OpCode::Load { .. }
            | OpCode::Assert { .. }
            | OpCode::AssertConstant { .. }
            | OpCode::AssertCmp { .. }
            | OpCode::AssertR1C { .. }
            | OpCode::Call { .. }
            | OpCode::ArrayGet { .. }
            | OpCode::ArraySet { .. }
            | OpCode::BlobRead { .. }
            | OpCode::SlicePush { .. }
            | OpCode::SlicePop { .. }
            | OpCode::SliceInsert { .. }
            | OpCode::SliceRemove { .. }
            | OpCode::SliceLen { .. }
            | OpCode::ToBits { .. }
            | OpCode::ToRadix { .. }
            | OpCode::MemOp { .. }
            | OpCode::WriteWitness { .. }
            | OpCode::WriteWitnesses { .. }
            | OpCode::FreshWitness { .. }
            | OpCode::ReserveEntryColumns { .. }
            | OpCode::NextDCoeff { .. }
            | OpCode::BumpD { .. }
            | OpCode::Constrain { .. }
            | OpCode::Lookup { .. }
            | OpCode::DLookup { .. }
            | OpCode::Rangecheck { .. }
            | OpCode::ReadGlobal { .. }
            | OpCode::TupleProj { .. }
            | OpCode::TupleRefProj { .. }
            | OpCode::MkTuple { .. }
            | OpCode::Todo { .. }
            | OpCode::InitGlobal { .. }
            | OpCode::DropGlobal { .. }
            | OpCode::Spread { .. }
            | OpCode::Unspread { .. }
            | OpCode::Guard { .. } => None,
        }
    }

    /// `true` if `self` is a pure, side-effect-free, single-result scalar op that can be folded to
    /// a constant and have the defining instruction deleted. See [`ScalarFold`].
    ///
    /// Note that this requires the caller to verify that the operation's lack of side effects holds
    /// in context (e.g. a given multiplication cannot overflow).
    pub fn is_pure_scalar_fold(&self) -> bool {
        self.scalar_fold().is_some()
    }

    /// `true` if `self` must receive the conservative treatment used for assertions.
    ///
    /// The single classifier shared by every consumer that must treat asserts specially: the
    /// conditional analysis records their facts (`click_cooper/conditional.rs` Step 1), and
    /// consumers of its anticipated channel must never rewrite their inputs (Gate 3). A future
    /// establisher opcode must be added here _and_ have its fact recorded in Step 1.
    ///
    /// `AssertConstant` does not establish a runtime fact, but is included conservatively so its
    /// temporary presence does not change ClickCooper's treatment of assert operands. Revisit this
    /// when the analyses gain explicit support: https://github.com/reilabs/mavros/issues/260.
    pub fn is_assert(&self) -> bool {
        matches!(
            self,
            OpCode::Assert { .. } | OpCode::AssertConstant { .. } | OpCode::AssertCmp { .. }
        )
    }
}

impl Instruction for OpCode {
    fn get_static_call_targets(&self) -> Vec<FunctionId> {
        match self {
            OpCode::Call {
                function: CallTarget::Static(id),
                ..
            } => vec![*id],
            OpCode::Guard { inner, .. } => inner.get_static_call_targets(),
            _ => vec![],
        }
    }

    fn map_call_targets(&mut self, f: &mut dyn FnMut(FunctionId) -> FunctionId) {
        match self {
            OpCode::Call {
                function: CallTarget::Static(id),
                ..
            } => *id = f(*id),
            OpCode::Guard { inner, .. } => inner.map_call_targets(f),
            _ => {}
        }
    }

    fn display_instruction(
        &self,
        func_name: &dyn Fn(FunctionId) -> String,
        annotate_value: &dyn Fn(ValueId) -> String,
    ) -> String {
        match self {
            OpCode::Cmp {
                kind,
                result,
                lhs,
                rhs,
            } => {
                format!(
                    "v{}{} = v{} {} v{}",
                    result.0,
                    annotate_value(*result),
                    lhs.0,
                    kind.symbol(),
                    rhs.0
                )
            }
            OpCode::BinaryArithOp {
                kind,
                result,
                lhs,
                rhs,
            } => {
                format!(
                    "v{}{} = v{} {} v{}",
                    result.0,
                    annotate_value(*result),
                    lhs.0,
                    kind.symbol(),
                    rhs.0
                )
            }
            OpCode::Alloc { result, value } => format!(
                "v{}{} = alloc(v{})",
                result.0,
                annotate_value(*result),
                value.0
            ),
            OpCode::Store { ptr, value } => {
                format!("*v{}{} = v{}", ptr.0, annotate_value(*ptr), value.0)
            }
            OpCode::Load { result, ptr } => {
                format!("v{}{} = *v{}", result.0, annotate_value(*result), ptr.0)
            }
            OpCode::Assert { value } => format!("assert v{}", value.0),
            OpCode::AssertConstant { value } => format!("assert_constant v{}", value.0),
            OpCode::AssertCmp { kind, lhs, rhs } => {
                format!("assert v{} {} v{}", lhs.0, kind.symbol(), rhs.0)
            }
            OpCode::AssertR1C {
                a: lhs,
                b: rhs,
                c: cond,
            } => {
                format!("assert v{} * v{} - v{} == 0", lhs.0, rhs.0, cond.0)
            }
            OpCode::Call {
                results: result,
                function,
                args,
                unconstrained,
            } => {
                let args_str = args.iter().map(|v| format!("v{}", v.0)).join(", ");
                let result_str = result
                    .iter()
                    .map(|v| format!("v{}{}", v.0, annotate_value(*v)))
                    .join(", ");
                let call_prefix = if *unconstrained {
                    "call_unconstrained"
                } else {
                    "call"
                };
                match function {
                    CallTarget::Static(fn_id) => {
                        format!(
                            "{} = {} {}@{}({})",
                            result_str,
                            call_prefix,
                            func_name(*fn_id),
                            fn_id.0,
                            args_str
                        )
                    }
                    CallTarget::Dynamic(fn_ptr) => {
                        format!(
                            "{} = {}_indirect v{}({})",
                            result_str, call_prefix, fn_ptr.0, args_str
                        )
                    }
                }
            }
            OpCode::ArrayGet {
                result,
                array,
                index,
            } => {
                format!(
                    "v{}{} = v{}[v{}]",
                    result.0,
                    annotate_value(*result),
                    array.0,
                    index.0
                )
            }
            OpCode::BlobRead {
                result,
                blob,
                offset,
                result_type,
            } => {
                format!(
                    "v{}{} = blob_read<{}> v{} @ v{}",
                    result.0,
                    annotate_value(*result),
                    result_type,
                    blob.0,
                    offset.0
                )
            }
            OpCode::ArraySet {
                result,
                array,
                index,
                value: element,
            } => {
                format!(
                    "v{}{} = (v{}[v{}] = v{})",
                    result.0,
                    annotate_value(*result),
                    array.0,
                    index.0,
                    element.0
                )
            }
            OpCode::SlicePush {
                dir,
                result,
                slice,
                values,
            } => {
                let dir_str = match dir {
                    SliceOpDir::Front => "front",
                    SliceOpDir::Back => "back",
                };
                let values_str = values.iter().map(|v| format!("v{}", v.0)).join(", ");
                format!(
                    "v{}{} = slice_push_{}(v{}, [{}])",
                    result.0,
                    annotate_value(*result),
                    dir_str,
                    slice.0,
                    values_str
                )
            }
            OpCode::SlicePop {
                dir,
                result_slice,
                result_elem,
                slice,
            } => {
                let dir_str = match dir {
                    SliceOpDir::Front => "front",
                    SliceOpDir::Back => "back",
                };
                format!(
                    "v{}{}, v{}{} = slice_pop_{}(v{})",
                    result_slice.0,
                    annotate_value(*result_slice),
                    result_elem.0,
                    annotate_value(*result_elem),
                    dir_str,
                    slice.0
                )
            }
            OpCode::SliceInsert {
                result,
                slice,
                index,
                value,
            } => {
                format!(
                    "v{}{} = slice_insert(v{}, v{}, v{})",
                    result.0,
                    annotate_value(*result),
                    slice.0,
                    index.0,
                    value.0
                )
            }
            OpCode::SliceRemove {
                result_slice,
                result_elem,
                slice,
                index,
            } => {
                format!(
                    "v{}{}, v{}{} = slice_remove(v{}, v{})",
                    result_slice.0,
                    annotate_value(*result_slice),
                    result_elem.0,
                    annotate_value(*result_elem),
                    slice.0,
                    index.0
                )
            }
            OpCode::SliceLen { result, slice } => {
                format!(
                    "v{}{} = slice_len(v{})",
                    result.0,
                    annotate_value(*result),
                    slice.0
                )
            }
            OpCode::Select {
                result,
                cond,
                if_t: then,
                if_f: otherwise,
            } => {
                format!(
                    "v{}{} = v{} ? v{} : v{}",
                    result.0,
                    annotate_value(*result),
                    cond.0,
                    then.0,
                    otherwise.0
                )
            }
            OpCode::WriteWitness {
                result,
                value,
                column,
            } => {
                let r_str = if let Some(result) = result {
                    format!("v{}{} = ", result.0, annotate_value(*result))
                } else {
                    "".to_string()
                };
                let column_str = match column {
                    Some(column) => format!(", column v{}", column.0),
                    None => "".to_string(),
                };
                format!("{}write_witness(v{}{})", r_str, value.0, column_str)
            }
            OpCode::WriteWitnesses {
                results,
                values,
                layout,
                pinned,
                slot,
            } => {
                let results_str = results
                    .iter()
                    .map(|r| format!("v{}{}", r.0, annotate_value(*r)))
                    .collect::<Vec<_>>()
                    .join(", ");
                let values_str = values
                    .iter()
                    .map(|v| format!("v{}", v.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                let layout_str = layout
                    .iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let pinned_str = if *pinned { " [pinned]" } else { "" };
                format!(
                    "{results_str} = write_witnesses({values_str}) as ({layout_str}) for {slot}{pinned_str}"
                )
            }
            OpCode::FreshWitness {
                result,
                result_type: typ,
                column,
            } => {
                let column_str = match column {
                    Some(column) => format!("column v{}", column.0),
                    None => "".to_string(),
                };
                format!(
                    "v{}{} = fresh_witness({}): {}",
                    result.0,
                    annotate_value(*result),
                    column_str,
                    typ
                )
            }
            OpCode::ReserveEntryColumns { count, fresh } => {
                let fresh_str = if *fresh { " [fresh]" } else { "" };
                format!("reserve_entry_columns({count}){fresh_str}")
            }
            OpCode::Constrain { a, b, c } => {
                format!("constrain_r1c(v{} * v{} - v{} == 0)", a.0, b.0, c.0)
            }
            OpCode::Lookup { target, args, flag } => {
                let args_str = args.iter().map(|v| format!("v{}", v.0)).join(", ");
                let target_str = match target {
                    LookupTarget::Rangecheck(n) => format!("rngchk({})", n),
                    LookupTarget::DynRangecheck(v) => format!("rngchk(_ < v{})", v.0),
                    LookupTarget::Array(arr) => format!("v{}", arr.0),
                    LookupTarget::Spread(n) => format!("spread({})", n),
                    LookupTarget::Pow2(s) => format!("pow2({})", s),
                };
                format!(
                    "constrain_lookup({}, ({}), flag=v{})",
                    target_str, args_str, flag.0
                )
            }
            OpCode::NextDCoeff { result } => {
                format!("v{}{} = next_d_coeff()", result.0, annotate_value(*result))
            }
            OpCode::BumpD {
                matrix,
                variable: result,
                sensitivity: value,
            } => {
                let matrix_str = match matrix {
                    DMatrix::A => "A",
                    DMatrix::B => "B",
                    DMatrix::C => "C",
                };
                format!("∂{} / ∂v{} += v{}", matrix_str, result.0, value.0)
            }
            OpCode::DLookup { target, args, flag } => {
                let args_str = args.iter().map(|v| format!("v{}", v.0)).join(", ");
                let target_str = match target {
                    LookupTarget::Rangecheck(n) => format!("rngchk({})", n),
                    LookupTarget::DynRangecheck(v) => format!("rngchk(_ < v{})", v.0),
                    LookupTarget::Array(arr) => format!("v{}", arr.0),
                    LookupTarget::Spread(n) => format!("spread({})", n),
                    LookupTarget::Pow2(s) => format!("pow2({})", s),
                };
                format!("∂lookup({}, ({}), flag=v{})", target_str, args_str, flag.0)
            }
            OpCode::MkSeq {
                result,
                elems: values,
                seq_type,
                elem_type: typ,
            } => {
                let values_str = values.iter().map(|v| format!("v{}", v.0)).join(", ");
                format!(
                    "v{}{} = [{}] : {} of {}",
                    result.0,
                    annotate_value(*result),
                    values_str,
                    seq_type,
                    typ
                )
            }
            OpCode::MkSeqOfBlob {
                result,
                element_type: typ,
                blob,
            } => {
                format!(
                    "v{}{} = mk_seq_of_blob(v{}) of {}",
                    result.0,
                    annotate_value(*result),
                    blob.0,
                    typ
                )
            }
            OpCode::MkRepeated {
                result,
                element,
                seq_type,
                count,
                elem_type,
            } => {
                format!(
                    "v{}{} = [v{}; {}] : {} of {}",
                    result.0,
                    annotate_value(*result),
                    element.0,
                    count,
                    seq_type,
                    elem_type
                )
            }
            OpCode::Cast {
                result,
                value,
                target,
            } => {
                format!(
                    "v{}{} = cast v{} to {}",
                    result.0,
                    annotate_value(*result),
                    value.0,
                    target
                )
            }
            OpCode::SExt {
                result,
                value,
                from_bits: in_bits,
                to_bits: out_bits,
            } => {
                format!(
                    "v{}{} = sext v{} from {} bits to {} bits",
                    result.0,
                    annotate_value(*result),
                    value.0,
                    in_bits,
                    out_bits
                )
            }
            OpCode::BitRange {
                result,
                value,
                offset,
                width,
            } => {
                format!(
                    "v{}{} = bit_range(v{}, {}, {})",
                    result.0,
                    annotate_value(*result),
                    value.0,
                    offset,
                    width
                )
            }
            OpCode::Not { result, value } => {
                format!("v{}{} = ~v{}", result.0, annotate_value(*result), value.0)
            }
            OpCode::ToBits {
                result,
                value,
                endianness,
                count: output_size,
            } => {
                format!(
                    "v{}{} = to_bits v{} (endianness: {}, size: {})",
                    result.0,
                    annotate_value(*result),
                    value.0,
                    endianness,
                    output_size
                )
            }
            OpCode::ToRadix {
                result,
                value,
                radix,
                endianness,
                count: output_size,
            } => {
                let radix_str = match radix {
                    Radix::Bytes => "bytes".to_string(),
                    Radix::Dyn(radix) => format!("v{}", radix.0),
                };
                format!(
                    "v{}{} = to_radix v{} {} (endianness: {}, size: {})",
                    result.0,
                    annotate_value(*result),
                    value.0,
                    radix_str,
                    endianness,
                    output_size
                )
            }
            OpCode::MemOp { kind, value } => {
                let name = match kind {
                    RefCountOp::Bump(n) => format!("inc_rc[+{}]", n),
                    RefCountOp::Drop => "drop".to_string(),
                };
                format!("{}(v{})", name, value.0)
            }
            OpCode::MulConst {
                result,
                const_val: constant,
                var,
            } => {
                format!(
                    "v{}{} = mul_const(v{}, v{})",
                    result.0,
                    annotate_value(*result),
                    constant.0,
                    var.0
                )
            }
            OpCode::Rangecheck {
                value: val,
                max_bits,
            } => {
                format!("rangecheck(v{}, {})", val.0, max_bits)
            }
            OpCode::ReadGlobal {
                result,
                offset: index,
                result_type: typ,
            } => {
                format!(
                    "v{}{} = read_global(g{}, {})",
                    result.0,
                    annotate_value(*result),
                    index,
                    typ
                )
            }
            OpCode::TupleProj { result, tuple, idx } => {
                format!(
                    "v{}{} = v{}.{}",
                    result.0,
                    annotate_value(*result),
                    tuple.0,
                    idx
                )
            }
            OpCode::TupleRefProj {
                result,
                tuple_ref,
                idx,
            } => {
                format!(
                    "v{}{} = ref_proj(v{}, {})",
                    result.0,
                    annotate_value(*result),
                    tuple_ref.0,
                    idx
                )
            }
            OpCode::MkTuple {
                result,
                elems,
                element_types: _,
            } => {
                let elems_str = elems.iter().map(|v| format!("v{}", v.0)).join(", ");
                format!("v{}{} = ({})", result.0, annotate_value(*result), elems_str)
            }
            OpCode::Todo {
                payload,
                results,
                result_types,
            } => {
                let results_str = results
                    .iter()
                    .zip(result_types.iter())
                    .map(|(r, tp)| format!("v{}: {}", r.0, tp))
                    .join(", ");
                format!("todo(\"{}\", [{}])", payload, results_str)
            }
            OpCode::InitGlobal { global, value } => {
                format!("init_global({}, v{})", global, value.0)
            }
            OpCode::DropGlobal { global } => {
                format!("drop_global({})", global)
            }
            OpCode::Spread {
                result,
                value,
                value_bits,
            } => {
                format!(
                    "v{}{} = spread(v{}, {value_bits})",
                    result.0,
                    annotate_value(*result),
                    value.0,
                )
            }
            OpCode::Unspread {
                result_odd,
                result_even,
                value,
                value_bits,
            } => {
                format!(
                    "v{}{}, v{}{} = unspread(v{}, {value_bits})",
                    result_odd.0,
                    annotate_value(*result_odd),
                    result_even.0,
                    annotate_value(*result_even),
                    value.0,
                )
            }
            OpCode::Guard { condition, inner } => {
                format!(
                    "guard(v{}) {{ {} }}",
                    condition.0,
                    inner.display_instruction(func_name, annotate_value)
                )
            }
        }
    }

    fn get_inputs(&self) -> impl Iterator<Item = &ValueId> {
        match self {
            Self::Alloc {
                result: _,
                value: v,
            } => vec![v].into_iter(),
            Self::NextDCoeff { result: _ } | Self::ReserveEntryColumns { .. } => vec![].into_iter(),
            Self::FreshWitness {
                result: _,
                result_type: _,
                column,
            } => column.iter().collect::<Vec<_>>().into_iter(),
            Self::WriteWitness {
                result: _,
                value,
                column,
            } => {
                let mut ret_vec = vec![value];
                ret_vec.extend(column.iter());
                ret_vec.into_iter()
            }
            Self::Cmp {
                kind: _,
                result: _,
                lhs: b,
                rhs: c,
            }
            | Self::BinaryArithOp {
                kind: _,
                result: _,
                lhs: b,
                rhs: c,
            }
            | Self::ArrayGet {
                result: _,
                array: b,
                index: c,
            }
            | Self::BlobRead {
                result: _,
                blob: b,
                offset: c,
                result_type: _,
            } => vec![b, c].into_iter(),
            Self::Spread {
                result: _,
                value: v,
                ..
            } => vec![v].into_iter(),
            Self::Unspread {
                result_odd: _,
                result_even: _,
                value: v,
                ..
            } => vec![v].into_iter(),
            Self::SlicePop {
                result_slice: _,
                result_elem: _,
                slice: b,
                ..
            } => vec![b].into_iter(),
            Self::SliceInsert {
                result: _,
                slice: s,
                index: i,
                value: v,
            } => vec![s, i, v].into_iter(),
            Self::SliceRemove {
                result_slice: _,
                result_elem: _,
                slice: s,
                index: i,
            } => vec![s, i].into_iter(),
            Self::ArraySet {
                result: _,
                array: b,
                index: c,
                value: d,
            } => vec![b, c, d].into_iter(),
            Self::SlicePush {
                dir: _,
                result: _,
                slice: b,
                values: c,
            } => {
                let mut ret_vec = vec![b];
                ret_vec.extend(c.iter());
                ret_vec.into_iter()
            }
            Self::SliceLen {
                result: _,
                slice: b,
            } => vec![b].into_iter(),
            Self::AssertCmp {
                kind: _,
                lhs: b,
                rhs: c,
            }
            | Self::Store { ptr: b, value: c }
            | Self::BumpD {
                matrix: _,
                variable: b,
                sensitivity: c,
            }
            | Self::MulConst {
                result: _,
                const_val: b,
                var: c,
            } => vec![b, c].into_iter(),
            Self::Assert { value: c }
            | Self::AssertConstant { value: c }
            | Self::Load { result: _, ptr: c }
            | Self::Cast {
                result: _,
                value: c,
                target: _,
            }
            | Self::SExt {
                result: _,
                value: c,
                from_bits: _,
                to_bits: _,
            }
            | Self::BitRange {
                result: _,
                value: c,
                offset: _,
                width: _,
            } => vec![c].into_iter(),
            Self::WriteWitnesses { values, .. } => values.iter().collect::<Vec<_>>().into_iter(),
            Self::Call {
                results: _,
                function,
                args: a,
                unconstrained: _,
            } => {
                let mut ret_vec = Vec::new();
                if let CallTarget::Dynamic(fn_ptr) = function {
                    ret_vec.push(fn_ptr);
                }
                ret_vec.extend(a.iter());
                ret_vec.into_iter()
            }
            Self::MkSeq {
                result: _,
                elems: inputs,
                seq_type: _,
                elem_type: _,
            } => inputs.iter().collect::<Vec<_>>().into_iter(),
            Self::MkSeqOfBlob { blob, .. } => vec![blob].into_iter(),
            Self::MkRepeated {
                result: _,
                element,
                seq_type: _,
                count: _,
                elem_type: _,
            } => vec![element].into_iter(),
            Self::Select {
                result: _,
                cond: b,
                if_t: c,
                if_f: d,
            }
            | Self::AssertR1C { a: b, b: c, c: d }
            | Self::Constrain { a: b, b: c, c: d } => vec![b, c, d].into_iter(),
            Self::Not {
                result: _,
                value: v,
            } => vec![v].into_iter(),
            Self::ToBits {
                result: _,
                value: v,
                endianness: _,
                count: _,
            } => vec![v].into_iter(),
            Self::ToRadix {
                result: _,
                value: v,
                radix,
                endianness: _,
                count: _,
            } => {
                let mut ret_vec = vec![v];
                match radix {
                    Radix::Bytes => {}
                    Radix::Dyn(radix) => {
                        ret_vec.push(radix);
                    }
                }
                ret_vec.into_iter()
            }
            Self::MemOp { kind: _, value: v } => vec![v].into_iter(),
            Self::Rangecheck {
                value: val,
                max_bits: _,
            } => vec![val].into_iter(),
            Self::ReadGlobal {
                result: _,
                offset: _,
                result_type: _,
            } => vec![].into_iter(),
            Self::Lookup { target, args, flag } | Self::DLookup { target, args, flag } => {
                let mut ret_vec = vec![];
                match target {
                    LookupTarget::Rangecheck(_)
                    | LookupTarget::Spread(_)
                    | LookupTarget::Pow2(_) => {}
                    LookupTarget::DynRangecheck(v) => {
                        ret_vec.push(v);
                    }
                    LookupTarget::Array(arr) => {
                        ret_vec.push(arr);
                    }
                }
                ret_vec.extend(args);
                ret_vec.push(flag);
                ret_vec.into_iter()
            }
            Self::TupleProj {
                result: _,
                tuple,
                idx: _,
            }
            | Self::TupleRefProj {
                result: _,
                tuple_ref: tuple,
                idx: _,
            } => vec![tuple].into_iter(),
            OpCode::MkTuple {
                result: _,
                elems: e,
                element_types: _,
            } => e.iter().collect::<Vec<_>>().into_iter(),
            Self::Todo { .. } => vec![].into_iter(),
            Self::InitGlobal {
                global: _,
                value: v,
            } => vec![v].into_iter(),
            Self::DropGlobal { global: _ } => vec![].into_iter(),
            Self::Guard { condition, inner } => {
                let mut ret_vec = vec![condition];
                ret_vec.extend(inner.get_inputs());
                ret_vec.into_iter()
            }
        }
    }

    fn get_results(&self) -> impl Iterator<Item = &ValueId> {
        match self {
            Self::Alloc { result: r, .. }
            | Self::FreshWitness { result: r, .. }
            | Self::Cmp { result: r, .. }
            | Self::BinaryArithOp { result: r, .. }
            | Self::ArrayGet { result: r, .. }
            | Self::BlobRead { result: r, .. }
            | Self::ArraySet { result: r, .. }
            | Self::SlicePush { result: r, .. }
            | Self::SliceLen { result: r, .. }
            | Self::Load { result: r, ptr: _ }
            | Self::MkSeq { result: r, .. }
            | Self::MkSeqOfBlob { result: r, .. }
            | Self::MkRepeated { result: r, .. }
            | Self::Select { result: r, .. }
            | Self::Cast { result: r, .. }
            | Self::SExt { result: r, .. }
            | Self::BitRange { result: r, .. }
            | Self::MulConst { result: r, .. }
            | Self::NextDCoeff { result: r }
            | Self::TupleProj { result: r, .. }
            | Self::TupleRefProj { result: r, .. }
            | Self::MkTuple { result: r, .. } => vec![r].into_iter(),
            Self::WriteWitness { result: r, .. } => {
                let ret_vec = r.iter().collect::<Vec<_>>();
                ret_vec.into_iter()
            }
            Self::WriteWitnesses { results: r, .. } | Self::Call { results: r, .. } => {
                r.iter().collect::<Vec<_>>().into_iter()
            }
            Self::Constrain { .. }
            | Self::BumpD { .. }
            | Self::MemOp { .. }
            | Self::Store { .. }
            | Self::Assert { .. }
            | Self::AssertConstant { .. }
            | Self::AssertCmp { .. }
            | Self::AssertR1C { a: _, b: _, c: _ }
            | Self::ReserveEntryColumns { .. }
            | Self::Rangecheck { .. } => vec![].into_iter(),
            Self::Not { result: r, .. } | Self::Spread { result: r, .. } => vec![r].into_iter(),
            Self::Unspread {
                result_odd,
                result_even,
                ..
            } => vec![result_odd, result_even].into_iter(),
            Self::SlicePop {
                result_slice,
                result_elem,
                ..
            } => vec![result_slice, result_elem].into_iter(),
            Self::SliceInsert { result, .. } => vec![result].into_iter(),
            Self::SliceRemove {
                result_slice,
                result_elem,
                ..
            } => vec![result_slice, result_elem].into_iter(),
            Self::ToBits { result: r, .. } => vec![r].into_iter(),
            Self::ToRadix { result: r, .. } => vec![r].into_iter(),
            Self::ReadGlobal { result: r, .. } => vec![r].into_iter(),
            Self::Lookup { .. } | Self::DLookup { .. } => vec![].into_iter(),
            Self::Todo { results, .. } => {
                let ret_vec: Vec<&ValueId> = results.iter().collect();
                ret_vec.into_iter()
            }
            Self::InitGlobal { .. } => vec![].into_iter(),
            Self::DropGlobal { global: _ } => vec![].into_iter(),
            Self::Guard { inner, .. } => inner.get_results().collect::<Vec<_>>().into_iter(),
        }
    }

    fn get_results_mut(&mut self) -> impl Iterator<Item = &mut ValueId> {
        match self {
            Self::Alloc { result: r, .. }
            | Self::FreshWitness { result: r, .. }
            | Self::Cmp { result: r, .. }
            | Self::BinaryArithOp { result: r, .. }
            | Self::ArrayGet { result: r, .. }
            | Self::BlobRead { result: r, .. }
            | Self::ArraySet { result: r, .. }
            | Self::SlicePush { result: r, .. }
            | Self::SliceLen { result: r, .. }
            | Self::Load { result: r, ptr: _ }
            | Self::MkSeq { result: r, .. }
            | Self::MkSeqOfBlob { result: r, .. }
            | Self::MkRepeated { result: r, .. }
            | Self::Select { result: r, .. }
            | Self::Cast { result: r, .. }
            | Self::SExt { result: r, .. }
            | Self::BitRange { result: r, .. }
            | Self::MulConst { result: r, .. }
            | Self::NextDCoeff { result: r }
            | Self::TupleProj { result: r, .. }
            | Self::TupleRefProj { result: r, .. }
            | Self::MkTuple { result: r, .. } => vec![r].into_iter(),
            Self::WriteWitness { result: r, .. } => {
                let ret_vec = r.iter_mut().collect::<Vec<_>>();
                ret_vec.into_iter()
            }
            Self::WriteWitnesses { results: r, .. } | Self::Call { results: r, .. } => {
                r.iter_mut().collect::<Vec<_>>().into_iter()
            }
            Self::Constrain { .. }
            | Self::BumpD { .. }
            | Self::MemOp { .. }
            | Self::Store { .. }
            | Self::Assert { .. }
            | Self::AssertConstant { .. }
            | Self::AssertCmp { .. }
            | Self::AssertR1C { a: _, b: _, c: _ }
            | Self::ReserveEntryColumns { .. }
            | Self::Rangecheck { .. } => vec![].into_iter(),
            Self::Not { result: r, .. } | Self::Spread { result: r, .. } => vec![r].into_iter(),
            Self::Unspread {
                result_odd,
                result_even,
                ..
            } => vec![result_odd, result_even].into_iter(),
            Self::SlicePop {
                result_slice,
                result_elem,
                ..
            } => vec![result_slice, result_elem].into_iter(),
            Self::SliceInsert { result, .. } => vec![result].into_iter(),
            Self::SliceRemove {
                result_slice,
                result_elem,
                ..
            } => vec![result_slice, result_elem].into_iter(),
            Self::ToBits { result: r, .. } => vec![r].into_iter(),
            Self::ToRadix { result: r, .. } => vec![r].into_iter(),
            Self::ReadGlobal { result: r, .. } => vec![r].into_iter(),
            Self::Lookup { .. } | Self::DLookup { .. } => vec![].into_iter(),
            Self::Todo { results, .. } => {
                let ret_vec: Vec<&mut ValueId> = results.iter_mut().collect();
                ret_vec.into_iter()
            }
            Self::InitGlobal { .. } => vec![].into_iter(),
            Self::DropGlobal { global: _ } => vec![].into_iter(),
            Self::Guard { inner, .. } => inner.get_results_mut().collect::<Vec<_>>().into_iter(),
        }
    }

    fn get_inputs_mut(&mut self) -> impl Iterator<Item = &mut ValueId> {
        match self {
            Self::Alloc {
                result: _,
                value: v,
            } => vec![v].into_iter(),
            Self::NextDCoeff { result: _ } | Self::ReserveEntryColumns { .. } => vec![].into_iter(),
            Self::FreshWitness {
                result: _,
                result_type: _,
                column,
            } => column.iter_mut().collect::<Vec<_>>().into_iter(),
            Self::WriteWitness {
                result: _,
                value,
                column,
            } => {
                let mut ret_vec = vec![value];
                ret_vec.extend(column.iter_mut());
                ret_vec.into_iter()
            }
            Self::Cmp {
                kind: _,
                result: _,
                lhs: b,
                rhs: c,
            }
            | Self::BinaryArithOp {
                kind: _,
                result: _,
                lhs: b,
                rhs: c,
            }
            | Self::ArrayGet {
                result: _,
                array: b,
                index: c,
            }
            | Self::BlobRead {
                result: _,
                blob: b,
                offset: c,
                result_type: _,
            }
            | Self::MulConst {
                result: _,
                const_val: b,
                var: c,
            } => vec![b, c].into_iter(),
            Self::Spread {
                result: _,
                value: v,
                ..
            } => vec![v].into_iter(),
            Self::Unspread {
                result_odd: _,
                result_even: _,
                value: v,
                ..
            } => vec![v].into_iter(),
            Self::SlicePop {
                result_slice: _,
                result_elem: _,
                slice: b,
                ..
            } => vec![b].into_iter(),
            Self::SliceInsert {
                result: _,
                slice: s,
                index: i,
                value: v,
            } => vec![s, i, v].into_iter(),
            Self::SliceRemove {
                result_slice: _,
                result_elem: _,
                slice: s,
                index: i,
            } => vec![s, i].into_iter(),
            Self::ArraySet {
                result: _,
                array: b,
                index: c,
                value: d,
            } => vec![b, c, d].into_iter(),
            Self::SlicePush {
                dir: _,
                result: _,
                slice: b,
                values: c,
            } => {
                let mut ret_vec = vec![b];
                let values_vec: Vec<&mut ValueId> = c.iter_mut().collect();
                ret_vec.extend(values_vec);
                ret_vec.into_iter()
            }
            Self::SliceLen {
                result: _,
                slice: b,
            } => vec![b].into_iter(),
            Self::AssertCmp {
                kind: _,
                lhs: b,
                rhs: c,
            }
            | Self::Store { ptr: b, value: c }
            | Self::BumpD {
                matrix: _,
                variable: b,
                sensitivity: c,
            } => vec![b, c].into_iter(),
            Self::Assert { value: c }
            | Self::AssertConstant { value: c }
            | Self::Load { result: _, ptr: c }
            | Self::Cast {
                result: _,
                value: c,
                target: _,
            }
            | Self::SExt {
                result: _,
                value: c,
                from_bits: _,
                to_bits: _,
            }
            | Self::BitRange {
                result: _,
                value: c,
                offset: _,
                width: _,
            } => vec![c].into_iter(),
            Self::WriteWitnesses { values, .. } => {
                values.iter_mut().collect::<Vec<_>>().into_iter()
            }
            Self::Call {
                results: _,
                function,
                args: a,
                unconstrained: _,
            } => {
                let mut ret_vec = Vec::new();
                if let CallTarget::Dynamic(fn_ptr) = function {
                    ret_vec.push(fn_ptr);
                }
                ret_vec.extend(a.iter_mut());
                ret_vec.into_iter()
            }
            Self::MkSeq {
                result: _,
                elems: inputs,
                seq_type: _,
                elem_type: _,
            } => inputs.iter_mut().collect::<Vec<_>>().into_iter(),
            Self::MkSeqOfBlob { blob, .. } => vec![blob].into_iter(),
            Self::MkRepeated {
                result: _,
                element,
                seq_type: _,
                count: _,
                elem_type: _,
            } => vec![element].into_iter(),
            Self::MkTuple {
                result: _,
                elems: inputs,
                element_types: _,
            } => inputs.iter_mut().collect::<Vec<_>>().into_iter(),
            Self::Select {
                result: _,
                cond: b,
                if_t: c,
                if_f: d,
            }
            | Self::AssertR1C { a: b, b: c, c: d }
            | Self::Constrain { a: b, b: c, c: d } => vec![b, c, d].into_iter(),
            Self::Not {
                result: _,
                value: v,
            } => vec![v].into_iter(),
            Self::ToBits {
                result: _,
                value: v,
                endianness: _,
                count: _,
            } => vec![v].into_iter(),
            Self::ToRadix {
                result: _,
                value: v,
                radix,
                endianness: _,
                count: _,
            } => {
                let mut ret_vec = vec![v];
                match radix {
                    Radix::Bytes => {}
                    Radix::Dyn(radix) => {
                        ret_vec.push(radix);
                    }
                }
                ret_vec.into_iter()
            }
            Self::MemOp { kind: _, value: v } => vec![v].into_iter(),
            Self::Rangecheck {
                value: val,
                max_bits: _,
            } => vec![val].into_iter(),
            Self::ReadGlobal {
                result: _,
                offset: _,
                result_type: _,
            } => vec![].into_iter(),
            Self::Lookup { target, args, flag } | Self::DLookup { target, args, flag } => {
                let mut ret_vec = vec![];
                match target {
                    LookupTarget::Rangecheck(_)
                    | LookupTarget::Spread(_)
                    | LookupTarget::Pow2(_) => {}
                    LookupTarget::DynRangecheck(v) => {
                        ret_vec.push(v);
                    }
                    LookupTarget::Array(arr) => {
                        ret_vec.push(arr);
                    }
                }
                ret_vec.extend(args);
                ret_vec.push(flag);
                ret_vec.into_iter()
            }
            Self::TupleProj {
                result: _,
                tuple,
                idx: _,
            }
            | Self::TupleRefProj {
                result: _,
                tuple_ref: tuple,
                idx: _,
            } => vec![tuple].into_iter(),
            Self::Todo { .. } => vec![].into_iter(),
            Self::InitGlobal {
                global: _,
                value: v,
            } => vec![v].into_iter(),
            Self::DropGlobal { global: _ } => vec![].into_iter(),
            Self::Guard { condition, inner } => {
                let mut ret_vec = vec![condition];
                ret_vec.extend(inner.get_inputs_mut());
                ret_vec.into_iter()
            }
        }
    }

    fn get_operands_mut(&mut self) -> impl Iterator<Item = &mut ValueId> {
        match self {
            Self::Alloc {
                result: r,
                value: v,
            } => vec![r, v].into_iter(),
            Self::MemOp { kind: _, value: r } | Self::NextDCoeff { result: r } => {
                vec![r].into_iter()
            }
            Self::FreshWitness {
                result: r,
                result_type: _,
                column,
            } => {
                let mut ret_vec = vec![r];
                ret_vec.extend(column.iter_mut());
                ret_vec.into_iter()
            }
            Self::ReserveEntryColumns { .. } => vec![].into_iter(),
            Self::Cmp {
                kind: _,
                result: a,
                lhs: b,
                rhs: c,
            }
            | Self::BinaryArithOp {
                kind: _,
                result: a,
                lhs: b,
                rhs: c,
            }
            | Self::ArrayGet {
                result: a,
                array: b,
                index: c,
            }
            | Self::BlobRead {
                result: a,
                blob: b,
                offset: c,
                result_type: _,
            }
            | Self::MulConst {
                result: a,
                const_val: b,
                var: c,
            } => vec![a, b, c].into_iter(),
            Self::Cast {
                result: a,
                value: b,
                target: _,
            } => vec![a, b].into_iter(),
            Self::SExt {
                result: a,
                value: b,
                from_bits: _,
                to_bits: _,
            }
            | Self::BitRange {
                result: a,
                value: b,
                offset: _,
                width: _,
            } => vec![a, b].into_iter(),
            Self::ArraySet {
                result: a,
                array: b,
                index: c,
                value: d,
            } => vec![a, b, c, d].into_iter(),
            Self::SlicePush {
                dir: _,
                result: a,
                slice: b,
                values: c,
            } => {
                let mut ret_vec = vec![a, b];
                let values_vec = c.iter_mut().collect::<Vec<_>>();
                ret_vec.extend(values_vec);
                ret_vec.into_iter()
            }
            Self::SliceLen {
                result: a,
                slice: b,
            } => vec![a, b].into_iter(),
            Self::AssertR1C { a, b, c } | Self::Constrain { a, b, c } => vec![a, b, c].into_iter(),
            Self::Store { ptr: a, value: b }
            | Self::Load { result: a, ptr: b }
            | Self::AssertCmp {
                kind: _,
                lhs: a,
                rhs: b,
            }
            | Self::BumpD {
                matrix: _,
                variable: a,
                sensitivity: b,
            } => vec![a, b].into_iter(),
            Self::Assert { value: a } | Self::AssertConstant { value: a } => vec![a].into_iter(),
            Self::WriteWitness {
                result: a,
                value: b,
                column,
            } => {
                let mut ret_vec = a.iter_mut().collect::<Vec<_>>();
                ret_vec.push(b);
                ret_vec.extend(column.iter_mut());
                ret_vec.into_iter()
            }
            Self::WriteWitnesses {
                results,
                values,
                layout: _,
                pinned: _,
                slot: _,
            } => {
                let mut ret_vec = results.iter_mut().collect::<Vec<_>>();
                ret_vec.extend(values.iter_mut());
                ret_vec.into_iter()
            }
            Self::Call {
                results: r,
                function,
                args: a,
                unconstrained: _,
            } => {
                let mut ret_vec = r.iter_mut().collect::<Vec<_>>();
                if let CallTarget::Dynamic(fn_ptr) = function {
                    ret_vec.push(fn_ptr);
                }
                let args_vec = a.iter_mut().collect::<Vec<_>>();
                ret_vec.extend(args_vec);
                ret_vec.into_iter()
            }
            Self::Lookup { target, args, flag } | Self::DLookup { target, args, flag } => {
                let mut ret_vec = vec![];
                match target {
                    LookupTarget::Rangecheck(_)
                    | LookupTarget::Spread(_)
                    | LookupTarget::Pow2(_) => {}
                    LookupTarget::DynRangecheck(v) => {
                        ret_vec.push(v);
                    }
                    LookupTarget::Array(arr) => {
                        ret_vec.push(arr);
                    }
                }
                ret_vec.extend(args);
                ret_vec.push(flag);
                ret_vec.into_iter()
            }
            Self::MkSeq {
                result: r,
                elems: inputs,
                seq_type: _,
                elem_type: _,
            } => {
                let mut ret_vec = vec![r];
                ret_vec.extend(inputs);
                ret_vec.into_iter()
            }
            Self::MkSeqOfBlob {
                result: r, blob, ..
            } => vec![r, blob].into_iter(),
            Self::MkRepeated {
                result: r,
                element,
                seq_type: _,
                count: _,
                elem_type: _,
            } => vec![r, element].into_iter(),
            Self::Select {
                result: a,
                cond: b,
                if_t: c,
                if_f: d,
            } => vec![a, b, c, d].into_iter(),
            Self::Not {
                result: r,
                value: v,
            }
            | Self::Spread {
                result: r,
                value: v,
                ..
            } => vec![r, v].into_iter(),
            Self::Unspread {
                result_odd: a,
                result_even: b,
                value: v,
                ..
            } => vec![a, b, v].into_iter(),
            Self::SlicePop {
                result_slice: a,
                result_elem: b,
                slice: c,
                ..
            } => vec![a, b, c].into_iter(),
            Self::SliceInsert {
                result: a,
                slice: b,
                index: i,
                value: v,
            } => vec![a, b, i, v].into_iter(),
            Self::SliceRemove {
                result_slice: a,
                result_elem: b,
                slice: c,
                index: i,
            } => vec![a, b, c, i].into_iter(),
            Self::ToBits {
                result: r,
                value: v,
                endianness: _,
                count: _,
            } => vec![r, v].into_iter(),
            Self::ToRadix {
                result: r,
                value: v,
                radix,
                endianness: _,
                count: _,
            } => {
                let mut ret_vec = vec![r, v];
                match radix {
                    Radix::Bytes => {}
                    Radix::Dyn(radix) => {
                        ret_vec.push(radix);
                    }
                }
                ret_vec.into_iter()
            }
            Self::Rangecheck {
                value: val,
                max_bits: _,
            } => vec![val].into_iter(),
            Self::ReadGlobal {
                result: r,
                offset: _,
                result_type: _,
            } => vec![r].into_iter(),
            Self::TupleProj {
                result: r,
                tuple: t,
                idx: _,
            }
            | Self::TupleRefProj {
                result: r,
                tuple_ref: t,
                idx: _,
            } => vec![r, t].into_iter(),
            OpCode::MkTuple {
                result: r,
                elems: e,
                element_types: _,
            } => {
                let mut ret_vec = vec![r];
                ret_vec.extend(e);
                ret_vec.into_iter()
            }
            Self::Todo { results, .. } => {
                let ret_vec: Vec<&mut ValueId> = results.iter_mut().collect();
                ret_vec.into_iter()
            }
            Self::InitGlobal {
                global: _,
                value: v,
            } => vec![v].into_iter(),
            Self::DropGlobal { global: _ } => vec![].into_iter(),
            Self::Guard { condition, inner } => {
                let mut ret_vec = vec![condition];
                ret_vec.extend(inner.get_operands_mut());
                ret_vec.into_iter()
            }
        }
    }
}

// HLSSA TYPE ALIASES
// ================================================================================================

pub type HLFunction = Function<OpCode, Type>;
pub type HLBlock = Block<OpCode, Type>;

// SCALAR FOLD
// ================================================================================================

/// A pure, side-effect-free, single-result scalar op that may fold to a constant, decomposed into
/// its operation and operands.
///
/// This is the **single source of truth** that defines which opcodes are foldable scalar ops.
pub enum ScalarFold<'a> {
    Bin { kind: BinaryArithOpKind, lhs: ValueId, rhs: ValueId },
    Cmp { kind: CmpKind, lhs: ValueId, rhs: ValueId },
    MulConst { const_val: ValueId, var: ValueId },
    Cast { target: &'a CastTarget, value: ValueId },
    SExt { value: ValueId, from_bits: usize, to_bits: usize },
    BitRange { value: ValueId, offset: usize, width: usize },
    Not { value: ValueId },
    Select { cond: ValueId, if_t: ValueId, if_f: ValueId },
}

// CALL TARGET
// ================================================================================================

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CallTarget {
    Static(FunctionId),
    Dynamic(ValueId),
}

// BINARY ARITH OPERATION KIND
// ================================================================================================

/// The binary arithmetic operations, with signedness carried by the **operation** rather than by
/// the operand type.
///
/// This mirrors LLSSA's `IntArithOp` and the VM's `udiv_int`/`sdiv_int` split, and is the shape
/// every level below HLSSA already uses. The bitwise operations take no sign because they act on
/// the raw pattern; everything else comes in a `U`/`S` pair, even where the two agree on the
/// result bits.
///
/// The pairs differ from each other in two separate ways, and only the first is visible in a
/// result:
///
/// - `Div`, `Rem` and `Shr` compute **different values** for the same operands. Getting the sign
///   wrong there is a miscompile of the result itself.
/// - `Add`, `Sub`, `Mul` and `Shl` produce the **same bits** on every execution that succeeds; the
///   sign selects only _when_ the operation fails.
///
/// That second difference is not a lesser one, and it is worth being blunt about it because it
/// reads like it is. A failure contract is a rejection the circuit owes: `lower_unsigned_addsub`
/// range-checks the field sum to `bits`, while `lower_signed_addsub` decodes both operands and
/// range-checks the sign limb to `bits - 1`. On the raw pair `(200, 100)` at eight bits the
/// unsigned lowering rejects (`300 >= 256`) and the signed one accepts (`-56 + 100 == 44`). An
/// operation that swapped one for the other would accept a program the circuit must reject, which
/// is the worst direction for a compiler that emits constraints.
///
/// So **nothing may treat two forms of one group as interchangeable**, whichever kind of pair they
/// are — see [`BinaryArithOpKind::signedness`]. The same holds between a checked operation and its
/// unchecked twin, which agree wherever both produce a value but owe different rejections.
///
/// `Shl` is worth naming separately even so, because its failure is not about overflow at all. It
/// wraps under both readings, and what the signed form additionally rejects is a negative _amount_
/// (`pure_guards::emit_invalid_shift_cond`), which the unsigned form has no way to express.
///
/// # Unchecked Operations
///
///
/// - **Compile-time evaluation wraps**, as the VM executes the operation. Constant folding answers
///   [`residue`](mavros_int_semantics::residue) and the value-range analysis wraps both readings.
/// - **The circuit lowering may assume the promise.** On an overflowing input its result is
///   unspecified: it may be the unreduced field value, the wrapped value, or a rejection.
///
/// Each width and sign lowers as is cheapest for it:
///
/// - Narrow unsigned: the checked lowering without the result's range check, so the result is one
///   possibly unreduced field element. A `u128` product is then a single field product, as the result
///   is guaranteed to fit in an element.
/// - Narrow signed: unchanged. The lowering decodes through the sign encoding, which bounds the result anyway.
/// - Wide unsigned `+`/`-`: the carry chain without the top limb's range check.
/// - Wide signed `+`/`-`: the carry chain, which wraps in two's complement limbs, without the sign
///   cuts and the check that the operands' and result's signs agree.
/// - Wide `*`: unchanged. The polynomial identity rejects an overflow as it checks the product, so
///   there is no separate check to drop.
///
/// Since some of these still reject on overflow, an unchecked operation is **not** total, and is
/// never speculated (`partial_redundancy_elimination::totality`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryArithOpKind {
    UAdd,
    SAdd,
    USub,
    SSub,
    UMul,
    SMul,
    UAddUnchecked,
    SAddUnchecked,
    USubUnchecked,
    SSubUnchecked,
    UMulUnchecked,
    SMulUnchecked,
    UDiv,
    SDiv,
    URem,
    SRem,
    UShl,
    SShl,
    UShr,
    SShr,
    And,
    Or,
    Xor,
}

/// A [`BinaryArithOpKind`] with its sign erased — _which_ operation, irrespective of how it reads
/// its operands.
///
/// Use this only where the sign genuinely does not participate (naming an operation in a
/// diagnostic, say). Consumers that make a decision should match the sign-carrying variants
/// directly, so that adding one is a compile error rather than a silent fall-through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithGroup {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    And,
    Or,
    Xor,
}

impl From<BinaryArithOpKind> for mavros_int_semantics::IntOp {
    /// The model operation of the same name. Many-to-one: [`BinaryArithOpKind::UShl`] and
    /// [`BinaryArithOpKind::SShl`] are both `IntOp::Shl`, as a left shift is one map on the bit
    /// pattern under either reading, with an unsigned amount. Each unchecked operation is its
    /// checked twin, as the two compute the same residue. Rejections belong to the guard IR, not to
    /// `eval`.
    ///
    /// So `eval` rejects an overflowing unchecked operation that owes no rejection. A caller asking
    /// about one wants [`residue`](mavros_int_semantics::residue) instead.
    ///
    /// Written out rather than derived, so a new variant on either side is a compile error here.
    fn from(kind: BinaryArithOpKind) -> Self {
        use mavros_int_semantics::IntOp;
        match kind {
            BinaryArithOpKind::UAdd | BinaryArithOpKind::UAddUnchecked => IntOp::UAdd,
            BinaryArithOpKind::SAdd | BinaryArithOpKind::SAddUnchecked => IntOp::SAdd,
            BinaryArithOpKind::USub | BinaryArithOpKind::USubUnchecked => IntOp::USub,
            BinaryArithOpKind::SSub | BinaryArithOpKind::SSubUnchecked => IntOp::SSub,
            BinaryArithOpKind::UMul | BinaryArithOpKind::UMulUnchecked => IntOp::UMul,
            BinaryArithOpKind::SMul | BinaryArithOpKind::SMulUnchecked => IntOp::SMul,
            BinaryArithOpKind::UDiv => IntOp::UDiv,
            BinaryArithOpKind::SDiv => IntOp::SDiv,
            BinaryArithOpKind::URem => IntOp::URem,
            BinaryArithOpKind::SRem => IntOp::SRem,
            BinaryArithOpKind::And => IntOp::And,
            BinaryArithOpKind::Or => IntOp::Or,
            BinaryArithOpKind::Xor => IntOp::Xor,
            BinaryArithOpKind::UShl | BinaryArithOpKind::SShl => IntOp::Shl,
            BinaryArithOpKind::UShr => IntOp::UShr,
            BinaryArithOpKind::SShr => IntOp::SShr,
        }
    }
}

impl From<CmpKind> for mavros_int_semantics::CmpOp {
    /// A bijection: the model's `CmpOp` has the same three variants as [`CmpKind`].
    fn from(kind: CmpKind) -> Self {
        use mavros_int_semantics::CmpOp;
        match kind {
            CmpKind::Eq => CmpOp::Eq,
            CmpKind::ULt => CmpOp::ULt,
            CmpKind::SLt => CmpOp::SLt,
        }
    }
}

impl BinaryArithOpKind {
    /// Every operation, so a new variant cannot be added without appearing here.
    ///
    /// A conformance sweep of a _lowering_ drives from this, not from `IntOp::ALL`, whose sixteen
    /// cover only one of `UShl`/`SShl` and fold each unchecked operation into its checked twin.
    pub const ALL: [BinaryArithOpKind; 23] = [
        Self::UAdd,
        Self::SAdd,
        Self::USub,
        Self::SSub,
        Self::UMul,
        Self::SMul,
        Self::UAddUnchecked,
        Self::SAddUnchecked,
        Self::USubUnchecked,
        Self::SSubUnchecked,
        Self::UMulUnchecked,
        Self::SMulUnchecked,
        Self::UDiv,
        Self::SDiv,
        Self::URem,
        Self::SRem,
        Self::UShl,
        Self::SShl,
        Self::UShr,
        Self::SShr,
        Self::And,
        Self::Or,
        Self::Xor,
    ];

    /// This operation with its sign erased.
    pub fn group(self) -> ArithGroup {
        match self {
            Self::UAdd | Self::SAdd | Self::UAddUnchecked | Self::SAddUnchecked => ArithGroup::Add,
            Self::USub | Self::SSub | Self::USubUnchecked | Self::SSubUnchecked => ArithGroup::Sub,
            Self::UMul | Self::SMul | Self::UMulUnchecked | Self::SMulUnchecked => ArithGroup::Mul,
            Self::UDiv | Self::SDiv => ArithGroup::Div,
            Self::URem | Self::SRem => ArithGroup::Rem,
            Self::UShl | Self::SShl => ArithGroup::Shl,
            Self::UShr | Self::SShr => ArithGroup::Shr,
            Self::And => ArithGroup::And,
            Self::Or => ArithGroup::Or,
            Self::Xor => ArithGroup::Xor,
        }
    }

    /// Whether this operation reads its operands as two's complement.
    ///
    /// The bitwise operations answer `false`: they have no signed form, and `false` is the reading
    /// that describes what they do to the raw pattern. Callers that need to tell "unsigned" from
    /// "sign does not apply" want [`BinaryArithOpKind::signedness`].
    pub fn is_signed(self) -> bool {
        self.signedness().unwrap_or(false)
    }

    /// The reading this operation asks the reference model for.
    ///
    /// Bitwise operations have no signed form, and answer `Unsigned` because that is the reading
    /// that describes what they do to the raw pattern.
    pub fn sign(self) -> mavros_int_semantics::Sign {
        if self.is_signed() {
            mavros_int_semantics::Sign::Signed
        } else {
            mavros_int_semantics::Sign::Unsigned
        }
    }

    /// The sign this operation reads its operands with, or `None` for `And`, `Or` and `Xor`, which
    /// act on the bit pattern alone.
    ///
    /// # The Value-Numbering Discriminator
    ///
    /// The three value-numbering sites (`click_cooper::congruence::op_signature`, `CSE`'s
    /// `ExprNode`, `partial_redundancy_elimination::eliminate`'s `CanonNode`) key on the whole
    /// kind, which carries this sign, so a signed and an unsigned form are never merged.
    ///
    /// That holds even where both forms compute the same bits (`Add`/`Sub`/`Mul`/`Shl`): a merge
    /// keeps one opcode, and `LowerWitnessIntegerArithOps` and `LowerPureGuards` read it to choose
    /// the rejecting constraints, so merging `UAdd` into `SAdd` deletes the unsigned overflow
    /// check. `noir_failure_tests/signed_unsigned_vn_merge` fails on exactly that.
    ///
    /// Operand identity does not keep them apart either: value numbering keys on congruence
    /// classes, and `u8::unsafe_from(x)` and `i8::unsafe_from(x)` are one class, as are `u8 200`
    /// and `i8 -56` (one [`Constant::Int`]).
    ///
    /// [`Constant::Int`]: Constant::Int
    pub fn signedness(self) -> Option<bool> {
        match self {
            Self::SAdd
            | Self::SSub
            | Self::SMul
            | Self::SAddUnchecked
            | Self::SSubUnchecked
            | Self::SMulUnchecked
            | Self::SDiv
            | Self::SRem
            | Self::SShl
            | Self::SShr => Some(true),
            Self::UAdd
            | Self::USub
            | Self::UMul
            | Self::UAddUnchecked
            | Self::USubUnchecked
            | Self::UMulUnchecked
            | Self::UDiv
            | Self::URem
            | Self::UShl
            | Self::UShr => Some(false),
            Self::And | Self::Or | Self::Xor => None,
        }
    }

    /// Whether the caller promises the result fits its type. See [`BinaryArithOpKind`].
    pub fn is_unchecked(self) -> bool {
        matches!(
            self,
            Self::UAddUnchecked
                | Self::SAddUnchecked
                | Self::USubUnchecked
                | Self::SSubUnchecked
                | Self::UMulUnchecked
                | Self::SMulUnchecked
        )
    }

    /// Rebuild a checked operation from its group and a sign.
    ///
    /// The sign is ignored for the bitwise groups, which have only one form.
    pub fn checked_with_sign(group: ArithGroup, signed: bool) -> Self {
        match group {
            ArithGroup::Add if signed => Self::SAdd,
            ArithGroup::Add => Self::UAdd,
            ArithGroup::Sub if signed => Self::SSub,
            ArithGroup::Sub => Self::USub,
            ArithGroup::Mul if signed => Self::SMul,
            ArithGroup::Mul => Self::UMul,
            ArithGroup::Div if signed => Self::SDiv,
            ArithGroup::Div => Self::UDiv,
            ArithGroup::Rem if signed => Self::SRem,
            ArithGroup::Rem => Self::URem,
            ArithGroup::Shl if signed => Self::SShl,
            ArithGroup::Shl => Self::UShl,
            ArithGroup::Shr if signed => Self::SShr,
            ArithGroup::Shr => Self::UShr,
            ArithGroup::And => Self::And,
            ArithGroup::Or => Self::Or,
            ArithGroup::Xor => Self::Xor,
        }
    }

    /// The unchecked form of an `Add`/`Sub`/`Mul` with the given sign, or `None` for other groups.
    pub fn unchecked_with_sign(group: ArithGroup, signed: bool) -> Option<Self> {
        match group {
            ArithGroup::Add if signed => Some(Self::SAddUnchecked),
            ArithGroup::Add => Some(Self::UAddUnchecked),
            ArithGroup::Sub if signed => Some(Self::SSubUnchecked),
            ArithGroup::Sub => Some(Self::USubUnchecked),
            ArithGroup::Mul if signed => Some(Self::SMulUnchecked),
            ArithGroup::Mul => Some(Self::UMulUnchecked),
            ArithGroup::Div
            | ArithGroup::Rem
            | ArithGroup::Shl
            | ArithGroup::Shr
            | ArithGroup::And
            | ArithGroup::Or
            | ArithGroup::Xor => None,
        }
    }

    /// How this operation prints in an SSA dump.
    ///
    /// Signed operations add an `s` prefix, unchecked operations have a `!` suffix.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::UAdd => "+",
            Self::SAdd => "s+",
            Self::USub => "-",
            Self::SSub => "s-",
            Self::UMul => "*",
            Self::SMul => "s*",
            Self::UAddUnchecked => "+!",
            Self::SAddUnchecked => "s+!",
            Self::USubUnchecked => "-!",
            Self::SSubUnchecked => "s-!",
            Self::UMulUnchecked => "*!",
            Self::SMulUnchecked => "s*!",
            Self::UDiv => "/",
            Self::SDiv => "s/",
            Self::URem => "%",
            Self::SRem => "s%",
            Self::UShl => "<<",
            Self::SShl => "s<<",
            Self::UShr => ">>",
            Self::SShr => "s>>",
            Self::And => "&",
            Self::Or => "|",
            Self::Xor => "^",
        }
    }
}

// COMPARISON KIND
// ================================================================================================

/// The comparisons, with signedness on the operation for the same reasons as
/// [`BinaryArithOpKind`].
///
/// Equality needs no sign — two patterns are equal or they are not, under either reading — so
/// only the ordering comes in a pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpKind {
    ULt,
    SLt,
    Eq,
}

impl CmpKind {
    /// Whether this comparison reads its operands as two's complement. `Eq` answers `false`,
    /// which is accurate: it reads them as raw patterns.
    pub fn is_signed(self) -> bool {
        matches!(self, Self::SLt)
    }

    /// The ordering comparison at the given sign.
    pub fn lt(signed: bool) -> Self {
        if signed { Self::SLt } else { Self::ULt }
    }

    /// How this comparison prints in an SSA dump; see [`BinaryArithOpKind::symbol`].
    pub fn symbol(self) -> &'static str {
        match self {
            Self::ULt => "<",
            Self::SLt => "s<",
            Self::Eq => "==",
        }
    }
}

// SEQUENCE TYPE
// ================================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SequenceTargetType {
    Array(usize),
    Slice,
    Tuple,
}

impl SequenceTargetType {
    pub fn of(&self, t: Type) -> Type {
        match self {
            SequenceTargetType::Array(len) => t.array_of(*len),
            SequenceTargetType::Slice => t.slice_of(),
            SequenceTargetType::Tuple => ice!("Tuple type requires multiple element types"),
        }
    }
}

impl Display for SequenceTargetType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SequenceTargetType::Array(len) => write!(f, "Array[{}]", len),
            SequenceTargetType::Slice => write!(f, "Slice"),
            SequenceTargetType::Tuple => write!(f, "Tuple"),
        }
    }
}

// CAST TARGET
// ================================================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CastTarget {
    /// An integer's unsigned reading reduced modulo the field's modulus, or a field element
    /// unchanged.
    Field,

    /// An integer of `bits` raw two's-complement bits.
    Int(usize),

    /// [`CastTarget::Int`], from an emitter that bounds the value below `2^bits`.
    ///
    /// It differs only on a witnessed narrowing of a value one field element carries: it gets no
    /// bit window, so it relabels the element. A pure one truncates, and a wide one is lowered as a
    /// checked one. `LowerWitnessNarrowingCast` rewrites every one into `Int`, so none reaches a
    /// backend.
    IntUnchecked(usize),

    WitnessOf,

    /// Strips one `WitnessOf` wrapper.
    ValueOf,

    Nop,

    ArrayToSlice,

    /// Applies the inner cast to every element of an array or slice.
    /// Lowered to an explicit loop late, by `LowerMapCasts`; witness-only maps
    /// never reach codegen in the witgen pipeline (`StripWitnessOf` erases them).
    Map(Box<CastTarget>),

    /// An integer's **injective** field image, typed as one `Field`: one element per witness limb
    /// of an integer `WideWitnessInts` represents as limbs.
    ///
    /// [`CastTarget::Field`] reduces, so two integers that differ by the modulus share its image,
    /// and a lookup keyed on it would let one stand in for the other. The witness array lowering
    /// casts each integer leaf wider than one element with this, and `WideWitnessInts` rewrites
    /// every one into `Field` casts of the limbs, so none reaches a later pass.
    FieldLimbs,
}

impl CastTarget {
    /// The cast target injecting witness wrappers to convert a value of type
    /// `src` into type `tgt`, or `None` when no conversion is needed (equal
    /// types, or types differing only in ways that share a runtime
    /// representation).
    ///
    /// Panics on conversions casts cannot express — in particular on
    /// witness _strips_ (`WitnessOf(X) → X`): silently erasing witness-ness at
    /// a typed-slot boundary would drop the constraint connection, so such a
    /// request always indicates a witness-inference inconsistency. Strips are
    /// only legal for unconstrained call arguments, via [`Self::strip_conversion`].
    pub fn conversion(src: &Type, tgt: &Type) -> Option<CastTarget> {
        Self::assert_conversion(src, tgt);
        Self::conversion_impl(src, tgt)
    }

    /// Assert that witness-injecting conversion is legal, without constructing a cast.
    pub fn assert_conversion(src: &Type, tgt: &Type) {
        Self::assert_conversion_impl(src, tgt, false);
    }

    /// The cast target stripping witness wrappers to convert a value of type
    /// `src` into type `tgt` (for unconstrained call arguments), or `None`
    /// when the types already match.
    pub fn strip_conversion(src: &Type, tgt: &Type) -> Option<CastTarget> {
        Self::assert_conversion_impl(src, tgt, true);
        Self::conversion_impl(src, tgt)
    }

    fn assert_conversion_impl(src: &Type, tgt: &Type, strip: bool) {
        if src == tgt {
            return;
        }
        match (&src.expr, &tgt.expr) {
            (TypeExpr::Field | TypeExpr::Int(_), TypeExpr::WitnessOf(_)) if !strip => {}
            (TypeExpr::WitnessOf(inner), TypeExpr::Field | TypeExpr::Int(_))
                if strip && inner.as_ref() == tgt => {}
            // Same runtime representation on both sides.
            (TypeExpr::WitnessOf(_), TypeExpr::WitnessOf(_)) if !strip => {}
            (TypeExpr::Ref(_), TypeExpr::Ref(_)) if !strip => {}
            (TypeExpr::Array(s, n), TypeExpr::Array(t, m)) => {
                assert_eq!(
                    n, m,
                    "array size mismatch in cast conversion: {src} -> {tgt}"
                );
                Self::assert_conversion_impl(s, t, strip)
            }
            (TypeExpr::Slice(s), TypeExpr::Slice(t)) => Self::assert_conversion_impl(s, t, strip),
            _ => ice!(
                "no cast target converts {:?} -> {:?} (strip: {})",
                src,
                tgt,
                strip
            ),
        }
    }

    fn conversion_impl(src: &Type, tgt: &Type) -> Option<CastTarget> {
        if src == tgt {
            return None;
        }
        match (&src.expr, &tgt.expr) {
            (TypeExpr::Field | TypeExpr::Int(_), TypeExpr::WitnessOf(_)) => Some(Self::WitnessOf),
            (TypeExpr::WitnessOf(_), TypeExpr::Field | TypeExpr::Int(_)) => Some(Self::ValueOf),
            (TypeExpr::Array(s, _), TypeExpr::Array(t, _))
            | (TypeExpr::Slice(s), TypeExpr::Slice(t)) => {
                Self::conversion_impl(s, t).map(|inner| Self::Map(Box::new(inner)))
            }
            _ => None, // Validated equal representations (witnesses or references).
        }
    }

    /// The type a cast with this target produces for an input of `value_type`.
    pub fn result_type(&self, value_type: &Type) -> Type {
        match self {
            CastTarget::Field | CastTarget::FieldLimbs => {
                if value_type.is_witness_of() {
                    Type::witness_of(Type::field())
                } else {
                    Type::field()
                }
            }
            CastTarget::Int(size) | CastTarget::IntUnchecked(size) => {
                if value_type.is_witness_of() {
                    Type::witness_of(Type::int(*size))
                } else {
                    Type::int(*size)
                }
            }
            CastTarget::Nop => value_type.clone(),
            CastTarget::ArrayToSlice => match &value_type.expr {
                TypeExpr::Array(elem, _len) => elem.as_ref().clone().slice_of(),
                _ => ice!("ArrayToSlice cast on non-array type"),
            },
            CastTarget::WitnessOf => Type::witness_of(value_type.clone()),
            CastTarget::ValueOf => match &value_type.expr {
                TypeExpr::WitnessOf(inner) => inner.as_ref().clone(),
                _ => value_type.clone(),
            },
            CastTarget::Map(inner) => match &value_type.expr {
                TypeExpr::Array(elem, len) => inner.result_type(elem).array_of(*len),
                TypeExpr::Slice(elem) => inner.result_type(elem).slice_of(),
                _ => ice!("Map cast on non-sequence type {:?}", value_type),
            },
        }
    }

    /// Whether this cast only changes the witness representation of a value
    /// (injects or strips `WitnessOf` wrappers, possibly elementwise). After
    /// stripping `WitnessOf` from all types such casts are identities.
    pub fn is_witness_repr_only(&self) -> bool {
        match self {
            CastTarget::WitnessOf | CastTarget::ValueOf => true,
            CastTarget::Map(inner) => inner.is_witness_repr_only(),
            CastTarget::Field
            | CastTarget::FieldLimbs
            | CastTarget::Int(_)
            | CastTarget::IntUnchecked(_)
            | CastTarget::Nop
            | CastTarget::ArrayToSlice => false,
        }
    }

    /// Whether this cast strips witness wrappers (`ValueOf`, possibly under
    /// `Map`s). Strips are only emitted for hint chains and unconstrained call
    /// arguments, both of which are dead by R1CS generation.
    pub fn is_value_of(&self) -> bool {
        match self {
            CastTarget::ValueOf => true,
            CastTarget::Map(inner) => inner.is_value_of(),
            CastTarget::Field
            | CastTarget::FieldLimbs
            | CastTarget::Int(_)
            | CastTarget::IntUnchecked(_)
            | CastTarget::WitnessOf
            | CastTarget::Nop
            | CastTarget::ArrayToSlice => false,
        }
    }
}

impl Display for CastTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CastTarget::Field => write!(f, "Field"),
            CastTarget::Int(size) => write!(f, "int{}", size),
            CastTarget::IntUnchecked(size) => write!(f, "unchecked_int{}", size),
            CastTarget::WitnessOf => write!(f, "WitnessOf"),
            CastTarget::ValueOf => write!(f, "ValueOf"),
            CastTarget::Nop => write!(f, "Nop"),
            CastTarget::ArrayToSlice => write!(f, "ArrayToSlice"),
            CastTarget::Map(inner) => write!(f, "Map({})", inner),
            CastTarget::FieldLimbs => write!(f, "FieldLimbs"),
        }
    }
}

// ENDIANNESS
// ================================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Endianness {
    Big,
    Little,
}

impl Display for Endianness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Endianness::Big => write!(f, "big"),
            Endianness::Little => write!(f, "little"),
        }
    }
}

// SLICE OPERAND DIRECTION
// ================================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceOpDir {
    Front,
    Back,
}

// CONSTANTS
// ================================================================================================

/// A compile-time-only sequence of constants used for long constant data.
/// Blobs are homogeneous: every element has type `elem_type`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Blob {
    pub elem_type: Type,
    pub elements: Vec<Constant>,
}

impl Blob {
    pub fn new(elem_type: Type, elements: Vec<Constant>) -> Self {
        Self {
            elem_type,
            elements,
        }
    }

    pub fn len(&self) -> usize {
        self.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }
}

/// The value type stored in the high-level SSA's constants side-table.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Constant {
    /// Raw two's-complement bits at a declared width, with **no reading attached**.
    ///
    /// There is no signed/unsigned pair, for the same reason [`TypeExpr::Int`] has no sign: a bit
    /// pattern does not say how to read it, and every consumer that cares takes the reading from
    /// the opcode. That also makes interning exact: one pattern is one constant, so
    /// `u32 0xFFFFFFFE` and `i32 -2` are the same `ValueId`.
    ///
    /// The width lives inside the [`IntBits`], so no second copy here can disagree with it.
    ///
    /// [`TypeExpr::Int`]: crate::compiler::ssa::hlssa::TypeExpr::Int
    Int(IntBits),
    Field(crate::compiler::Field),
    FnPtr(FunctionId),
    Blob(Blob),
}

impl Constant {
    /// A `bits`-wide integer constant carrying `value`, discarding any bits at or above `bits`.
    #[must_use]
    pub fn int(bits: usize, value: u128) -> Self {
        Self::Int(IntBits::from_u128(bits, value))
    }

    /// `true` if this is a scalar constant (not an aggregate `Blob`).
    pub fn is_scalar(&self) -> bool {
        match self {
            Self::Int(_) | Self::Field(_) | Self::FnPtr(_) => true,
            Self::Blob(_) => false,
        }
    }

    /// `true` if this constant is, or transitively contains, a function pointer.
    pub fn contains_fn_ptr(&self) -> bool {
        match self {
            Self::FnPtr(_) => true,
            Self::Blob(blob) => blob.elements.iter().any(Constant::contains_fn_ptr),
            Self::Int(_) | Self::Field(_) => false,
        }
    }
}

// REFERENCE COUNTING OPS
// ================================================================================================

#[derive(Debug, Clone, Copy)]
pub enum RefCountOp {
    /// A reference count increment operation, bumping by the provided amount.
    Bump(usize),

    /// A reference count decrement operation (always by one).
    Drop,
}

// R1CS MATRICES
// ================================================================================================

#[derive(Debug, Clone, Copy)]
pub enum DMatrix {
    A,
    B,
    C,
}

// LOOKUP TARGET
// ================================================================================================

/// The largest [`LookupTarget::Pow2`] payload any backend can build a table for.
///
/// A **ceiling on the representation**, not the safety bound: every backend indexes its table cache
/// by size (see the assert below). It is `7` because bn254 needs exactly that.
///
/// The safety bound is per field: a size-`s` table's widest row is `2^(2^s - 1)`, and a row at or
/// past the modulus wraps identically in every evaluator, so `factor == 2^amount`, and with it
/// `witness_bitwise::wrap_shifted_product`'s `factor <= 2^(bits-1)` premise, silently fails.
/// `passes::shared::limbs::max_pow2_table_size` derives it, clamped to this ceiling: `7` on bn254
/// (widest row `2^127`), `6` on goldilocks.
pub const MAX_POW2_TABLE_SIZE: usize = 7;

/// A `Pow2` table is indexed into the backends' fixed-size table caches (`vm::VM::pow2_tables`, and
/// the per-size helper maps on the WASM side) by its own size, so the cache must have a slot for
/// every size this ceiling admits. Guarantee it at compile time, as `lookup_sizing::MAX_TABLE_BITS`
/// does for the rangecheck and spread caches.
const _: () = assert!(
    MAX_POW2_TABLE_SIZE < crate::vm::bytecode::NUM_TABLE_SIZE_SLOTS,
    "MAX_POW2_TABLE_SIZE exceeds the VM's fixed-size table cache; widen pow2_tables",
);

#[derive(Debug, Clone, Copy)]
pub enum LookupTarget<V> {
    Rangecheck(u8),
    DynRangecheck(V),
    Array(V),
    Spread(u8),
    /// `(n, 2^n)` for every `n` below `2^s`.
    Pow2(u8),
}

impl<V> LookupTarget<V> {
    /// Map the value payload (dynamic rangecheck bound or array operand), keeping the target kind.
    pub fn map<U>(&self, mut f: impl FnMut(&V) -> U) -> LookupTarget<U> {
        match self {
            LookupTarget::Rangecheck(bits) => LookupTarget::Rangecheck(*bits),
            LookupTarget::DynRangecheck(bound) => LookupTarget::DynRangecheck(f(bound)),
            LookupTarget::Array(array) => LookupTarget::Array(f(array)),
            LookupTarget::Spread(bits) => LookupTarget::Spread(*bits),
            LookupTarget::Pow2(s) => LookupTarget::Pow2(*s),
        }
    }
}

// RADIX
// ================================================================================================

#[derive(Debug, Clone, Copy)]
pub enum Radix<V> {
    Bytes,
    Dyn(V),
}

// TESTS
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_and_sign_reconstruct_the_operation() {
        // `with_sign` is the inverse of `(group, signedness)` on everything that has a sign, which
        // is what lets a consumer decompose an operation, decide on the sign separately, and put
        // it back together -- the shape the whole Stage-2 shim depends on.
        for op in BinaryArithOpKind::ALL {
            // `checked_with_sign` builds only checked operations, so an unchecked one has no
            // inverse here.
            if op.is_unchecked() {
                continue;
            }
            match op.signedness() {
                Some(signed) => {
                    assert_eq!(BinaryArithOpKind::checked_with_sign(op.group(), signed), op)
                }
                // The bitwise groups have one form, so both signs must land back on it.
                None => {
                    assert_eq!(BinaryArithOpKind::checked_with_sign(op.group(), false), op);
                    assert_eq!(BinaryArithOpKind::checked_with_sign(op.group(), true), op);
                }
            }
        }
    }

    #[test]
    fn the_bitwise_operations_are_the_only_sign_free_ones() {
        for op in BinaryArithOpKind::ALL {
            let sign_free = op.signedness().is_none();
            assert_eq!(
                sign_free,
                matches!(
                    op.group(),
                    ArithGroup::And | ArithGroup::Or | ArithGroup::Xor
                ),
                "{op:?}"
            );
            // `is_signed` collapses "unsigned" and "no sign" onto `false`, which is the reading
            // that describes what a bitwise op does to the raw pattern.
            assert_eq!(op.is_signed(), op.signedness() == Some(true), "{op:?}");
        }
    }

    #[test]
    fn unsigned_operations_print_exactly_as_they_always_have() {
        // Today's dumps must not move for the unsigned majority; a signed operation takes an `s`
        // prefix so it stands out.
        assert_eq!(BinaryArithOpKind::UAdd.symbol(), "+");
        assert_eq!(BinaryArithOpKind::SAdd.symbol(), "s+");
        assert_eq!(BinaryArithOpKind::UDiv.symbol(), "/");
        assert_eq!(BinaryArithOpKind::SDiv.symbol(), "s/");
        assert_eq!(BinaryArithOpKind::UShr.symbol(), ">>");
        assert_eq!(BinaryArithOpKind::SShr.symbol(), "s>>");
        assert_eq!(BinaryArithOpKind::And.symbol(), "&");
        assert_eq!(CmpKind::ULt.symbol(), "<");
        assert_eq!(CmpKind::SLt.symbol(), "s<");
        assert_eq!(CmpKind::Eq.symbol(), "==");

        // Every symbol is distinct, so a dump can be read back unambiguously.
        let mut symbols: Vec<_> = BinaryArithOpKind::ALL
            .iter()
            .map(|op| op.symbol())
            .collect();
        symbols.extend([CmpKind::ULt, CmpKind::SLt, CmpKind::Eq].map(|k| k.symbol()));
        let count = symbols.len();
        symbols.sort_unstable();
        symbols.dedup();
        assert_eq!(symbols.len(), count, "two operations print the same way");
    }

    #[test]
    fn equality_is_the_sign_free_comparison() {
        // `Eq` is the one comparison with no sign to carry, and `lt` reconstructs the other two
        // from theirs -- which is what lets a consumer decompose a comparison, decide the sign
        // separately, and put it back together.
        assert!(!CmpKind::Eq.is_signed());
        for kind in [CmpKind::ULt, CmpKind::SLt] {
            assert_eq!(CmpKind::lt(kind.is_signed()), kind);
        }
    }
}
