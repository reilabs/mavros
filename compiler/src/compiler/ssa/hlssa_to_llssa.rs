//! HLSSA -> LLSSA lowering pass
//!
//! Array types lower to heap-allocated RC'd structs behind `Ptr`. MkSeq, ArrayGet, ArraySet, and
//! MemOp (Bump/Drop) are lowered to explicit memory operations.

use mavros_artifacts::{ConstraintsLayout, FieldConfig, LogupStrides, TableKind, WitnessLayout};
use mavros_int_semantics::{IntBits, int_bits::FIELD_LIMB_BITS};
use std::{collections::BTreeMap, marker::PhantomData};

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::{
            flow_analysis::{self, FlowAnalysis},
            types::{FunctionTypeInfo, TypeInfo},
        },
        codegen::CodeGenOptions,
        ssa::{
            BlockId, FunctionId, Instruction, SourceLocation, Terminator, ValueId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, CmpKind, Constant, DMatrix, Endianness, HLFunction,
                HLSSA, HLSSAConstantsSnapshot, MAX_POW2_TABLE_SIZE, SliceOpDir, Type as HLType,
                TypeExpr as HLTypeExpr,
            },
            llssa::{
                Blob as LLBlob, Constant as LLConstant, FieldArithOp, IntArithOp, IntCmpOp,
                LLFieldType, LLFunction, LLOp, LLSSA, LLStruct, RC_IMMORTAL_OBJECT, Type as LLType,
                builder::{LLBlockEditor, LLBlockEmitter, LLEmitter},
            },
        },
        util::ice_non_elided_tuple,
    },
};

// =============================================================================
// Type helpers
// =============================================================================

/// Map an HLSSA type to an LLType.
fn lower_type(ty: &HLType, field: FieldConfig) -> LLType {
    match &ty.expr {
        HLTypeExpr::Field => LLType::Struct(LLStruct::field_elem(field)),
        HLTypeExpr::Int(bits) => LLType::Int(*bits as u32),
        HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => LLType::Ptr,
        // In the AD path, WitnessOf values are heap-allocated AD nodes
        HLTypeExpr::WitnessOf(_) => LLType::Ptr,
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::Ref(_) => LLType::Ptr,
        HLTypeExpr::Blob(..) => LLType::Ptr,
        _ => ice!("Unsupported type in HLSSA->LLSSA lowering: {}", ty),
    }
}

/// Get the LLStruct layout for a single element of the given HLSSA type,
/// for use in InlineArray fields. Scalar types become single-field structs.
fn elem_struct(ty: &HLType, field: FieldConfig) -> LLStruct {
    match &ty.expr {
        HLTypeExpr::Field => LLStruct::field_elem(field),
        HLTypeExpr::Int(bits) => LLStruct::new(vec![LLFieldType::Int(*bits as u32)]),
        HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => LLStruct::new(vec![LLFieldType::Ptr]),
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::WitnessOf(_) => LLStruct::new(vec![LLFieldType::Ptr]),
        HLTypeExpr::Ref(_) => LLStruct::new(vec![LLFieldType::Ptr]),
        _ => ice!("Unsupported element type: {}", ty),
    }
}

/// Get the RC'd sequence struct shared by Array<T, N> and Slice<T> types.
fn rc_seq_struct(elem_type: &HLType, field: FieldConfig) -> LLStruct {
    LLStruct::rc_seq(elem_struct(elem_type, field))
}

/// Convert an HLSSA element type to an LLFieldType for use in RC'd cell struct layouts.
fn tuple_field_type(ty: &HLType, field: FieldConfig) -> LLFieldType {
    match &ty.expr {
        HLTypeExpr::Field => LLFieldType::Inline(LLStruct::field_elem(field)),
        HLTypeExpr::Int(bits) => LLFieldType::Int(*bits as u32),
        HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => LLFieldType::Ptr,
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::WitnessOf(_) => LLFieldType::Ptr,
        HLTypeExpr::Ref(_) => LLFieldType::Ptr,
        _ => ice!("Unsupported tuple element type: {}", ty),
    }
}

/// Build the LLStruct layout for the heap-allocated RC'd cell `Ref<T>`.
fn rc_ref_cell_struct(inner_type: &HLType, field: FieldConfig) -> LLStruct {
    LLStruct::new(vec![
        LLFieldType::Inline(LLStruct::rc_header()),
        tuple_field_type(inner_type, field),
    ])
}

/// Extract (element_type, count) from an HLSSA array type.
fn array_info(ty: &HLType) -> (&HLType, usize) {
    match &ty.expr {
        HLTypeExpr::Array(inner, n) => (inner.as_ref(), *n),
        _ => ice!("Expected array type, got: {}", ty),
    }
}

fn sequence_elem_type(ty: &HLType) -> &HLType {
    match &ty.expr {
        HLTypeExpr::Array(inner, _) | HLTypeExpr::Slice(inner) => inner.as_ref(),
        _ => ice!("Expected array or slice type, got: {}", ty),
    }
}

fn sequence_rc_struct(ty: &HLType, field: FieldConfig) -> LLStruct {
    match &ty.expr {
        HLTypeExpr::Array(inner, _) | HLTypeExpr::Slice(inner) => rc_seq_struct(inner, field),
        _ => ice!("Expected array or slice type, got: {}", ty),
    }
}

/// Arrays and slices share the same layout: { rc, table_id, len, data }.
const SEQ_LEN_FIELD: usize = 2;
const SEQ_DATA_FIELD: usize = 3;

fn sequence_data_field(ty: &HLType) -> usize {
    match &ty.expr {
        HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => SEQ_DATA_FIELD,
        _ => ice!("Expected array or slice type, got: {}", ty),
    }
}

fn sequence_len_value(e: &mut LLBlockEmitter<'_>, ptr: ValueId, ty: &HLType) -> ValueId {
    match &ty.expr {
        HLTypeExpr::Array(_, n) | HLTypeExpr::Blob(_, n) => e.emit_int_const(64, *n as u64),
        HLTypeExpr::Slice(_) => {
            let rc_struct = sequence_rc_struct(ty, e.field());
            let len_ptr = e.struct_field_ptr(ptr, rc_struct, SEQ_LEN_FIELD);
            e.ll_load(len_ptr, LLType::i64())
        }
        _ => ice!("Expected array or slice type, got: {}", ty),
    }
}

fn sequence_data_ptr(e: &mut LLBlockEmitter<'_>, ptr: ValueId, ty: &HLType) -> ValueId {
    // Blob values are already raw pointers to their packed element data.
    if ty.is_blob() {
        return ptr;
    }
    let rc_struct = sequence_rc_struct(ty, e.field());
    e.struct_field_ptr(ptr, rc_struct, sequence_data_field(ty))
}

// =============================================================================
// Drop function tracking
// =============================================================================

struct DropFn;
struct ArrayFn;
struct DArrayFn;

struct TypeFnEntry<Kind> {
    ty: HLType,
    fn_id: FunctionId,
    _marker: PhantomData<Kind>,
}

impl<Kind> TypeFnEntry<Kind> {
    fn new(ty: HLType, fn_id: FunctionId) -> Self {
        Self {
            ty,
            fn_id,
            _marker: PhantomData,
        }
    }
}

type DropFnEntry = TypeFnEntry<DropFn>;
type ArrayLookupFnEntry<Kind> = TypeFnEntry<Kind>;

/// Get or create a drop function for a type that needs dropping (an Array, Slice, Ref or
/// WitnessOf). For arrays, recursively creates drop functions for inner elements that need
/// dropping.
fn get_or_create_drop_fn(
    ty: &HLType,
    llssa: &mut LLSSA,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
) -> FunctionId {
    // Check if already exists
    for entry in drop_fns.iter() {
        if entry.ty == *ty {
            return entry.fn_id;
        }
    }

    // Recursively create drop fns for inner heap-allocated elements first
    match &ty.expr {
        HLTypeExpr::Array(inner, _) | HLTypeExpr::Slice(inner) => {
            if needs_drop(&inner.expr) {
                get_or_create_drop_fn(inner, llssa, drop_fns, ad_fns);
            }
        }
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::Ref(inner) => {
            if needs_drop(&inner.expr) {
                get_or_create_drop_fn(inner, llssa, drop_fns, ad_fns);
            }
        }
        _ => {}
    }

    // Resolve or create the drop function ID
    let fn_id = match &ty.expr {
        HLTypeExpr::WitnessOf(_) => ad_fns.get_drop_fn(llssa),
        HLTypeExpr::Array(_inner, _) | HLTypeExpr::Slice(_inner) => {
            llssa.add_function(format!("drop_{}", ty))
        }
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::Ref(_) => llssa.add_function(format!("drop_{}", ty)),
        _ => ice!("{} is not supported yet", ty),
    };
    drop_fns.push(DropFnEntry::new(ty.clone(), fn_id));
    fn_id
}

// =============================================================================
// AD generated function tracking
// =============================================================================

/// Holds function IDs for the generated AD dispatch functions.
/// These are created lazily on first use.
struct AdBumpIds {
    da: FunctionId,
    db: FunctionId,
    dc: FunctionId,
}

impl AdBumpIds {
    fn get(&self, matrix: DMatrix) -> FunctionId {
        match matrix {
            DMatrix::A => self.da,
            DMatrix::B => self.db,
            DMatrix::C => self.dc,
        }
    }
}

struct AdFunctions {
    bumps: Option<AdBumpIds>,
    ad_drop: Option<FunctionId>,
}

impl AdFunctions {
    fn new() -> Self {
        Self {
            bumps: None,
            ad_drop: None,
        }
    }

    fn ensure_bumps(&mut self, llssa: &mut LLSSA) -> &AdBumpIds {
        self.bumps.get_or_insert_with(|| AdBumpIds {
            da: llssa.add_function("__ad_bump_da".to_string()),
            db: llssa.add_function("__ad_bump_db".to_string()),
            dc: llssa.add_function("__ad_bump_dc".to_string()),
        })
    }

    fn get_bump_fn(&mut self, matrix: DMatrix, llssa: &mut LLSSA) -> FunctionId {
        self.ensure_bumps(llssa).get(matrix)
    }

    fn get_drop_fn(&mut self, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.ad_drop {
            return id;
        }
        self.ensure_bumps(llssa);
        let id = llssa.add_function("__ad_drop".to_string());
        self.ad_drop = Some(id);
        id
    }
}

// =============================================================================
// Lookup generated function tracking
// =============================================================================

/// IDs of the lookup helper functions generated on demand.
struct LookupFunctions {
    /// Forward-pass rangecheck helpers, keyed by rangecheck bit-width.
    rngchk: BTreeMap<u8, FunctionId>,
    /// AD-path rangecheck helpers, keyed by rangecheck bit-width. Each branches
    /// internally on the runtime rangecheck sentinel: first call allocates the
    /// table region and runs the init body; subsequent calls reuse the snapshot.
    drngchk_call: BTreeMap<u8, FunctionId>,
    /// Forward-pass spread lookup helpers, keyed by spread input bit-width.
    spread: BTreeMap<u8, FunctionId>,
    /// AD-path spread lookup helpers, keyed by spread input bit-width.
    dspread_call: BTreeMap<u8, FunctionId>,
    /// Forward-pass powers-of-two lookup helpers, keyed by table size (`log2` of the width).
    pow2: BTreeMap<u8, FunctionId>,
    /// AD-path powers-of-two lookup helpers, keyed by table size.
    dpow2_call: BTreeMap<u8, FunctionId>,
    /// Forward-pass array lookup helpers, keyed by concrete array type.
    array: Vec<ArrayLookupFnEntry<ArrayFn>>,
    /// AD-path array lookup helpers, keyed by concrete array type.
    darray_call: Vec<ArrayLookupFnEntry<DArrayFn>>,
    /// Internal zero-initialized globals storing `table_idx + 1` for the
    /// forward rangecheck helpers, keyed by bit-width. Zero means unallocated.
    rngchk_table_idx_globals: BTreeMap<u8, usize>,
    /// Internal zero-initialized globals storing `table_idx + 1` for forward
    /// spread helpers. Zero means unallocated.
    spread_table_idx_globals: BTreeMap<u8, usize>,
    /// Internal zero-initialized globals storing `inv_cnst_off + 1` for AD
    /// spread helpers. Zero means unallocated.
    dspread_inv_cnst_off_globals: BTreeMap<u8, usize>,
    /// Internal zero-initialized globals storing `inv_cnst_off + 1` for the
    /// AD rangecheck helpers, keyed by bit-width. Zero means unallocated.
    drngchk_inv_cnst_off_globals: BTreeMap<u8, usize>,
    /// Internal zero-initialized globals storing `table_idx + 1` for forward
    /// powers-of-two helpers. Zero means unallocated.
    pow2_table_idx_globals: BTreeMap<u8, usize>,
    /// Internal zero-initialized globals storing `inv_cnst_off + 1` for AD
    /// powers-of-two helpers. Zero means unallocated.
    dpow2_inv_cnst_off_globals: BTreeMap<u8, usize>,
}

impl LookupFunctions {
    fn new() -> Self {
        Self {
            rngchk: BTreeMap::new(),
            drngchk_call: BTreeMap::new(),
            spread: BTreeMap::new(),
            dspread_call: BTreeMap::new(),
            pow2: BTreeMap::new(),
            dpow2_call: BTreeMap::new(),
            array: Vec::new(),
            darray_call: Vec::new(),
            rngchk_table_idx_globals: BTreeMap::new(),
            spread_table_idx_globals: BTreeMap::new(),
            dspread_inv_cnst_off_globals: BTreeMap::new(),
            drngchk_inv_cnst_off_globals: BTreeMap::new(),
            pow2_table_idx_globals: BTreeMap::new(),
            dpow2_inv_cnst_off_globals: BTreeMap::new(),
        }
    }

    fn get_rngchk_fn(&mut self, bits: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.rngchk.get(&bits) {
            return *id;
        }
        let id = llssa.add_function(format!("__rngchk_{}", bits));
        self.rngchk.insert(bits, id);
        id
    }

    fn get_spread_fn(&mut self, bits: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.spread.get(&bits) {
            return *id;
        }
        let id = llssa.add_function(format!("__spread_{}_lookup", bits));
        self.spread.insert(bits, id);
        id
    }

    fn get_dspread_call_fn(&mut self, bits: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.dspread_call.get(&bits) {
            return *id;
        }
        let id = llssa.add_function(format!("__dspread_{}_ad_call", bits));
        self.dspread_call.insert(bits, id);
        id
    }

    fn get_pow2_fn(&mut self, size: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.pow2.get(&size) {
            return *id;
        }
        let id = llssa.add_function(format!("__pow2_{}_lookup", size));
        self.pow2.insert(size, id);
        id
    }

    fn get_dpow2_call_fn(&mut self, size: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.dpow2_call.get(&size) {
            return *id;
        }
        let id = llssa.add_function(format!("__dpow2_{}_ad_call", size));
        self.dpow2_call.insert(size, id);
        id
    }

    fn get_array_lookup_fn(&mut self, array_type: &HLType, llssa: &mut LLSSA) -> FunctionId {
        if let Some(entry) = self.array.iter().find(|entry| entry.ty == *array_type) {
            return entry.fn_id;
        }
        let id = llssa.add_function(format!("__array_lookup_{}", array_type));
        self.array
            .push(ArrayLookupFnEntry::new(array_type.clone(), id));
        id
    }

    fn get_darray_call_fn(&mut self, array_type: &HLType, llssa: &mut LLSSA) -> FunctionId {
        if let Some(entry) = self
            .darray_call
            .iter()
            .find(|entry| entry.ty == *array_type)
        {
            return entry.fn_id;
        }
        let id = llssa.add_function(format!("__darray_lookup_{}_ad_call", array_type));
        self.darray_call
            .push(ArrayLookupFnEntry::new(array_type.clone(), id));
        id
    }

    /// Lazily register the AD rangecheck helper for `bits`. Allocation of the
    /// table region happens lazily inside the helper on first call, so there's
    /// no separate init step or main-prologue hoist.
    fn get_drngchk_call_fn(&mut self, bits: u8, llssa: &mut LLSSA) -> FunctionId {
        if let Some(id) = self.drngchk_call.get(&bits) {
            return *id;
        }
        let id = llssa.add_function(format!("__drngchk_{}_ad_call", bits));
        self.drngchk_call.insert(bits, id);
        id
    }

    fn needs_ad_bump_helpers(&self) -> bool {
        !self.drngchk_call.is_empty()
            || !self.dspread_call.is_empty()
            || !self.dpow2_call.is_empty()
            || !self.darray_call.is_empty()
    }

    fn allocate_internal_globals(&mut self, llssa: &mut LLSSA) {
        for bits in self.rngchk.keys() {
            if !self.rngchk_table_idx_globals.contains_key(bits) {
                let global = add_ll_global(llssa, LLType::i32());
                self.rngchk_table_idx_globals.insert(*bits, global);
            }
        }
        for bits in self.spread.keys() {
            if !self.spread_table_idx_globals.contains_key(bits) {
                let global = add_ll_global(llssa, LLType::i32());
                self.spread_table_idx_globals.insert(*bits, global);
            }
        }
        for bits in self.dspread_call.keys() {
            if !self.dspread_inv_cnst_off_globals.contains_key(bits) {
                let global = add_ll_global(llssa, LLType::i32());
                self.dspread_inv_cnst_off_globals.insert(*bits, global);
            }
        }
        for bits in self.drngchk_call.keys() {
            if !self.drngchk_inv_cnst_off_globals.contains_key(bits) {
                let global = add_ll_global(llssa, LLType::i32());
                self.drngchk_inv_cnst_off_globals.insert(*bits, global);
            }
        }
        for size in self.pow2.keys() {
            if !self.pow2_table_idx_globals.contains_key(size) {
                let global = add_ll_global(llssa, LLType::i32());
                self.pow2_table_idx_globals.insert(*size, global);
            }
        }
        for size in self.dpow2_call.keys() {
            if !self.dpow2_inv_cnst_off_globals.contains_key(size) {
                let global = add_ll_global(llssa, LLType::i32());
                self.dpow2_inv_cnst_off_globals.insert(*size, global);
            }
        }
    }
}

fn add_ll_global(llssa: &mut LLSSA, ty: LLType) -> usize {
    let mut global_types = llssa.get_global_types().to_vec();
    let id = global_types.len();
    global_types.push(ty);
    llssa.set_global_types(global_types);
    id
}

// =============================================================================
// Main entry point
// =============================================================================

/// Lower with R1CS layout info — required when the program contains
/// `OpCode::Lookup` or `OpCode::DLookup`, since the generated helpers bake
/// absolute witness/constraint offsets into their bodies.
pub fn lower_with_layout(
    hlssa: &HLSSA,
    flow_analysis: &FlowAnalysis,
    type_info: &TypeInfo,
    witness_layout: WitnessLayout,
    constraints_layout: ConstraintsLayout,
    options: CodeGenOptions,
) -> LLSSA {
    lower_inner(
        hlssa,
        flow_analysis,
        type_info,
        Some((witness_layout, constraints_layout)),
        options,
    )
}

fn lower_inner(
    hlssa: &HLSSA,
    flow_analysis: &FlowAnalysis,
    type_info: &TypeInfo,
    layout: Option<(WitnessLayout, ConstraintsLayout)>,
    options: CodeGenOptions,
) -> LLSSA {
    // The lowered program preserves the HLSSA's field and entry-point set. This runs on the merged
    // program, which may have several entry points, so it treats them uniformly and singles none
    // out as "main".
    let mut llssa = LLSSA::with_field(hlssa.field());
    let mut fn_map: HashMap<FunctionId, FunctionId> = HashMap::default();
    let mut drop_fns: Vec<DropFnEntry> = Vec::new();
    let mut ad_fns = AdFunctions::new();
    let mut lookup_fns = LookupFunctions::new();

    // Transfer global types from HLSSA to LLSSA
    let hlssa_global_types: Vec<HLType> = hlssa.get_global_types().to_vec();
    let ll_global_types: Vec<LLType> = hlssa_global_types
        .iter()
        .map(|ty| lower_type(ty, llssa.field()))
        .collect();
    llssa.set_global_types(ll_global_types);

    // First pass: create every LL function and record the HL→LL id mapping. Entry-point functions
    // are created first so their LL ids follow the program's entry-point order.
    for entry in hlssa.get_entry_points() {
        let ll_fn_id = llssa.add_function(hlssa.get_function(*entry).get_name().to_string());
        fn_map.insert(*entry, ll_fn_id);
    }
    for (fn_id, function) in hlssa.iter_functions() {
        if hlssa.is_entry_point(*fn_id) {
            continue;
        }
        let ll_fn_id = llssa.add_function(function.get_name().to_string());
        fn_map.insert(*fn_id, ll_fn_id);
    }

    // Mirror the HLSSA's entry-point set onto the lowered program.
    for entry in hlssa.get_entry_points() {
        llssa.add_entry_point(fn_map[entry]);
    }

    // Second pass: lower each function body. Snapshot the constants once; every function lowering
    // reads from the same lock-free view.
    let constants = hlssa.const_snapshot();
    for (fn_id, function) in hlssa.iter_functions() {
        let ll_fn_id = fn_map[fn_id];
        let fn_type_info = type_info.get_function(*fn_id);
        let cfg = flow_analysis.get_function_cfg(*fn_id);

        let ll_func = lower_function(
            function,
            fn_type_info,
            cfg,
            &fn_map,
            &mut llssa,
            &mut drop_fns,
            &mut ad_fns,
            &mut lookup_fns,
            &hlssa_global_types,
            &constants,
            options,
        );

        llssa.put_function(ll_fn_id, ll_func);
    }

    // Third pass: generate drop function bodies
    generate_all_drop_functions(&mut llssa, &drop_fns);

    // AD lookup helper generators call `ad_fns.get_bump_fn(...)`, but lookup
    // bodies are generated after `generate_all_ad_functions`. Allocate the
    // bump IDs before AD body generation so those IDs get bodies.
    if lookup_fns.needs_ad_bump_helpers() {
        ad_fns.ensure_bumps(&mut llssa);
    }
    lookup_fns.allocate_internal_globals(&mut llssa);

    // Fourth pass: generate AD dispatch function bodies
    generate_all_ad_functions(&mut llssa, &ad_fns);

    // Fifth pass: generate lookup helper function bodies (needs layout).
    generate_all_lookup_functions(&mut llssa, &lookup_fns, layout, &mut ad_fns);

    llssa
}

// =============================================================================
// Per-function lowering
// =============================================================================

/// Lower every HLSSA constant `ValueId` referenced by `function` into LLSSA.
///
/// All HLSSA constants are interned into LLSSA's module-level constants table. `Int` constants
/// become `LLConstant::Int`; field constants become an aggregate `LLConstant::Struct` holding the
/// `field_elem` layout with one `Int` value per limb.
///
/// Blob constants additionally get a `ConstDataPtr` emitted in the entry block, and the HLSSA
/// value maps to that pointer. This keeps the runtime representation of blob values uniform:
/// a blob value in LLSSA is always a raw pointer to its packed element data.
fn lower_constants_llssa(
    function: &HLFunction,
    constants: &HLSSAConstantsSnapshot,
    ll_func: &mut LLFunction,
    llssa: &mut LLSSA,
    val_map: &mut HashMap<ValueId, ValueId>,
) {
    let mut referenced = HashSet::default();
    let mut source_locations = HashMap::<ValueId, SourceLocation>::default();
    for (_, block) in function.get_blocks() {
        for (instr, source_location) in block.get_instructions_with_source_locations() {
            for vid in instr.get_inputs() {
                if constants.contains_key(vid) {
                    referenced.insert(*vid);
                    source_locations
                        .entry(*vid)
                        .or_insert_with(|| source_location.clone());
                }
            }
        }
        if let Some(term) = block.get_terminator() {
            match term {
                Terminator::Jmp(_, args) | Terminator::Return(args) => {
                    for vid in args {
                        if constants.contains_key(vid) {
                            referenced.insert(*vid);
                        }
                    }
                }
                Terminator::JmpIf(cond, _, _) => {
                    if constants.contains_key(cond) {
                        referenced.insert(*cond);
                    }
                }
            }
        }
    }

    if referenced.is_empty() {
        return;
    }

    let mut referenced: Vec<ValueId> = referenced.into_iter().collect();
    referenced.sort_by_key(|v| v.0);

    let entry_id = ll_func.get_entry_id();
    // Constants referenced only by terminators (e.g. a blob that is directly
    // returned) have no instruction to inherit a location from.
    let fallback_location = SourceLocation::synthetic("const_lowering");
    let mut e =
        LLBlockEditor::new(ll_func, llssa, entry_id).with_source_location(fallback_location);
    for vid in referenced {
        let constant = constants.get(&vid).expect("vid is in constants");
        let ll_constant = lower_constant_to_ll_constant(constant.as_ref(), e.field());
        let ll_val = e.ssa.add_const(ll_constant);
        match constant.as_ref() {
            // An empty blob has no backing data; its (never dereferenced)
            // data pointer is null.
            Constant::Blob(blob) if blob.is_empty() => {
                let null_ptr = e.ssa.add_const(LLConstant::NullPtr);
                val_map.insert(vid, null_ptr);
            }
            Constant::Blob(blob) => {
                let data_ptr = match source_locations.get(&vid) {
                    Some(source_location) => e.emit_with_location(source_location.clone(), |e| {
                        e.const_data_ptr(elem_struct(&blob.elem_type, e.field()), ll_val)
                    }),
                    None => e.const_data_ptr(elem_struct(&blob.elem_type, e.field()), ll_val),
                };
                val_map.insert(vid, data_ptr);
            }
            _ => {
                val_map.insert(vid, ll_val);
            }
        }
    }
}

fn lower_constant_to_ll_constant(constant: &Constant, field: FieldConfig) -> LLConstant {
    match constant {
        // Both tags hold the same raw pattern, and LLSSA has one `Int`, so one arm serves both.
        Constant::Int(v) => LLConstant::Int(v.clone()),
        Constant::Field(fr) => {
            let values = fr
                .storage_cells()
                .iter()
                .map(|&limb| LLConstant::int(64, limb as u128))
                .collect();
            LLConstant::Struct {
                layout: LLStruct::field_elem(field),
                values,
            }
        }
        Constant::Blob(blob) => LLConstant::Blob(LLBlob::new(
            blob.elements
                .iter()
                .map(|element| lower_constant_to_ll_constant(element, field))
                .collect(),
        )),
        Constant::FnPtr(_) => {
            ice!("FnPtr constants not supported in HLSSA->LLSSA lowering");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    function: &HLFunction,
    fn_type_info: &FunctionTypeInfo,
    cfg: &flow_analysis::CFG,
    fn_map: &HashMap<FunctionId, FunctionId>,
    llssa: &mut LLSSA,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
    lookup_fns: &mut LookupFunctions,
    hlssa_global_types: &[HLType],
    constants: &HLSSAConstantsSnapshot,
    options: CodeGenOptions,
) -> LLFunction {
    let mut ll_func = LLFunction::empty(function.get_name().to_string());
    let mut val_map: HashMap<ValueId, ValueId> = HashMap::default();
    let mut block_map: HashMap<BlockId, BlockId> = HashMap::default();

    let hl_entry_id = function.get_entry_id();
    let ll_entry_id = ll_func.get_entry_id();
    block_map.insert(hl_entry_id, ll_entry_id);
    add_vm_parameter(&mut ll_func, llssa);

    // Create blocks for non-entry blocks
    for (block_id, _) in function.get_blocks() {
        if *block_id != hl_entry_id {
            let ll_block_id = ll_func.add_block();
            block_map.insert(*block_id, ll_block_id);
        }
    }

    // Add return types
    for ret_type in function.get_returns() {
        ll_func.add_return_type(lower_type(ret_type, llssa.field()));
    }

    // Add block parameters
    for (block_id, _) in function.get_blocks() {
        let block = function.get_block(*block_id);
        let ll_block_id = block_map[block_id];
        for (param_id, param_type) in block.get_parameters() {
            let ll_type = lower_type(param_type, llssa.field());
            let ll_param_id = llssa.fresh_value();
            ll_func
                .get_block_mut(ll_block_id)
                .push_parameter(ll_param_id, ll_type);
            val_map.insert(*param_id, ll_param_id);
        }
    }

    lower_constants_llssa(function, constants, &mut ll_func, llssa, &mut val_map);

    // Lower instructions and terminators in domination order
    for block_id in cfg.get_domination_pre_order() {
        let block = function.get_block(block_id);
        let ll_block_id = block_map[&block_id];

        // Create a BlockEmitter for this block. Every instruction is emitted under its HL
        // instruction's location below; emitting outside those scopes is an ICE.
        let mut emitter = LLBlockEditor::new(&mut ll_func, llssa, ll_block_id)
            .with_scoped_source_locations("hlssa_to_llssa");

        // Lower instructions
        for (instruction, source_location) in block.get_instructions_with_source_locations() {
            emitter.emit_with_location(source_location.clone(), |emitter| {
                lower_instruction(
                    instruction,
                    emitter,
                    &mut val_map,
                    fn_type_info,
                    fn_map,
                    drop_fns,
                    ad_fns,
                    lookup_fns,
                    hlssa_global_types,
                    options,
                );
            });
        }

        // Lower terminator (into current block, which may have changed due to block splits)
        if let Some(terminator) = block.get_terminator() {
            lower_terminator(
                terminator,
                &mut emitter,
                &val_map,
                &block_map,
                fn_type_info,
                function.get_returns(),
            );
        }
    }

    ll_func
}

fn new_ll_function(llssa: &mut LLSSA, name: impl Into<String>) -> LLFunction {
    let mut func = LLFunction::empty(name.into());
    add_vm_parameter(&mut func, llssa);
    func
}

/// Block emitter for a compiler-generated helper function: every instruction it emits is located
/// at the helper's synthetic source, named after the function.
fn new_helper_block_emitter<'a>(
    func: &'a mut LLFunction,
    llssa: &'a mut LLSSA,
    block_id: BlockId,
) -> LLBlockEmitter<'a> {
    let location = SourceLocation::synthetic(func.get_name());
    LLBlockEditor::new(func, llssa, block_id).with_source_location(location)
}

fn add_vm_parameter(func: &mut LLFunction, llssa: &mut LLSSA) -> ValueId {
    let entry = func.get_entry_id();
    let id = llssa.fresh_value();
    func.get_block_mut(entry).push_parameter(id, LLType::Ptr);
    id
}

// =============================================================================
// Instruction lowering
// =============================================================================

/// The LLSSA integer operation for an HLSSA arithmetic group at a given signedness.
///
/// `signed` picks the machine operation in the three groups where the sign matters. `Shl` has no
/// signed form: `UShl` and `SShl` differ only in their overflow contract, and agree on the result.
pub(crate) fn int_arith_op(group: ArithGroup, signed: bool) -> IntArithOp {
    match group {
        ArithGroup::Add => IntArithOp::Add,
        ArithGroup::Sub => IntArithOp::Sub,
        ArithGroup::Mul => IntArithOp::Mul,
        ArithGroup::And => IntArithOp::And,
        ArithGroup::Or => IntArithOp::Or,
        ArithGroup::Xor => IntArithOp::Xor,
        ArithGroup::Shl => IntArithOp::Shl,
        // The arithmetic shift: Noir specifies sign-fill for a signed `>>`, and the cost
        // interpreter (`instrumenter.rs`) agrees. Emitting `UShr` here would make the backends
        // disagree with both.
        ArithGroup::Shr if signed => IntArithOp::AShr,
        ArithGroup::Shr => IntArithOp::UShr,
        ArithGroup::Div if signed => IntArithOp::SDiv,
        ArithGroup::Div => IntArithOp::UDiv,
        ArithGroup::Rem if signed => IntArithOp::SRem,
        ArithGroup::Rem => IntArithOp::URem,
    }
}

/// Check that an integer `BinaryArithOp`'s operands are exactly as wide as its result.
///
/// HLSSA intentionally does not enforce this. [`HLType`]'s arithmetic rule makes a result as wide
/// as the _wider_ operand, so a mismatched pair is representable. LLSSA's `IntArith` records no
/// widths, and both backends read them off the operands. The LLVM one would then hand arithmetic
/// builders differently-typed values, which results in invalid LLVM IR.
fn assert_int_arith_widths(
    fn_type_info: &FunctionTypeInfo,
    kind: &BinaryArithOpKind,
    result_bits: usize,
    lhs: ValueId,
    rhs: ValueId,
) {
    for (side, value) in [("lhs", lhs), ("rhs", rhs)] {
        let ty = fn_type_info.get_value_type(value);
        assert!(
            matches!(ty.expr, HLTypeExpr::Int(bits) if bits == result_bits),
            "{kind:?}'s {side} is {ty}, not the i{result_bits} its result is"
        );
    }
}

/// Lower a single HLSSA instruction to LLSSA ops.
#[allow(clippy::too_many_arguments)]
fn lower_instruction(
    instruction: &crate::compiler::ssa::hlssa::OpCode,
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    fn_map: &HashMap<FunctionId, FunctionId>,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
    lookup_fns: &mut LookupFunctions,
    hlssa_global_types: &[HLType],
    options: CodeGenOptions,
) {
    use crate::compiler::ssa::hlssa::{
        CallTarget, CastTarget, OpCode, Radix, RefCountOp, SequenceTargetType,
    };

    match instruction {
        OpCode::BinaryArithOp {
            kind,
            result,
            lhs,
            rhs,
        } => {
            let ll_lhs = val_map[lhs];
            let ll_rhs = val_map[rhs];
            let result_type = fn_type_info.get_value_type(*result);

            // The operation decides the signedness; the result type supplies only the width.
            let signed = kind.is_signed();

            let ll_result = match &result_type.expr {
                HLTypeExpr::Field => {
                    let op = match kind.group() {
                        ArithGroup::Mul => FieldArithOp::Mul,
                        ArithGroup::Add => FieldArithOp::Add,
                        ArithGroup::Sub => FieldArithOp::Sub,
                        ArithGroup::Div => FieldArithOp::Div,
                        _ => ice!("Unsupported field arith op: {:?}", kind),
                    };
                    e.field_arith(op, ll_lhs, ll_rhs)
                }
                HLTypeExpr::Int(bits) => {
                    assert_int_arith_widths(fn_type_info, kind, *bits, *lhs, *rhs);
                    e.int_arith(int_arith_op(kind.group(), signed), ll_lhs, ll_rhs)
                }
                HLTypeExpr::WitnessOf(_) => {
                    // AD path: Add on WitnessOf → allocate ADSumNode
                    match kind.group() {
                        ArithGroup::Add => lower_ad_sum(e, ll_lhs, ll_rhs),
                        _ => ice!(
                            "Unsupported WitnessOf arith op: {:?} (should be lowered by WitnessLowering)",
                            kind
                        ),
                    }
                }
                _ => ice!(
                    "Unsupported type for BinaryArithOp in lowering: {:?}",
                    result_type
                ),
            };
            val_map.insert(*result, ll_result);
        }

        OpCode::Cmp {
            kind,
            result,
            lhs,
            rhs,
        } => {
            let ll_lhs = val_map[lhs];
            let ll_rhs = val_map[rhs];
            let lhs_type = fn_type_info.get_value_type(*lhs);
            let rhs_type = fn_type_info.get_value_type(*rhs);
            let lhs_stripped = lhs_type.strip_witness();
            let rhs_stripped = rhs_type.strip_witness();

            // The comparison the opcode names. The type is matched below only for the width.
            let signed = kind.is_signed();
            let lt = if signed { IntCmpOp::SLt } else { IntCmpOp::ULt };

            let ll_result = match (kind, &lhs_stripped.expr, &rhs_stripped.expr) {
                (CmpKind::Eq, HLTypeExpr::Int(lhs_bits), HLTypeExpr::Int(rhs_bits))
                    if lhs_bits == rhs_bits =>
                {
                    e.int_cmp(IntCmpOp::Eq, ll_lhs, ll_rhs)
                }
                (
                    CmpKind::ULt | CmpKind::SLt,
                    HLTypeExpr::Int(lhs_bits),
                    HLTypeExpr::Int(rhs_bits),
                ) if lhs_bits == rhs_bits => e.int_cmp(lt, ll_lhs, ll_rhs),
                (CmpKind::Eq, HLTypeExpr::Field, HLTypeExpr::Field) => e.field_eq(ll_lhs, ll_rhs),
                // `ULt` alone: a field element has no two's complement reading, so an `SLt` over
                // one is a compiler bug, with nothing to lower. It falls to the panic below,
                // agreeing with `symbolic_executor::cmp_operand_bits`, which rejects the same
                // combination on the path that does go through the executor.
                (CmpKind::ULt, HLTypeExpr::Field, HLTypeExpr::Field) => e.field_lt(ll_lhs, ll_rhs),
                _ => ice!("unsupported args {} {}", lhs_type, rhs_type),
            };
            val_map.insert(*result, ll_result);
        }

        OpCode::Constrain { a, b, c } => {
            let ll_a = val_map[a];
            let ll_b = val_map[b];
            let ll_c = val_map[c];
            if options.check_constraints {
                let product = e.field_arith(FieldArithOp::Mul, ll_a, ll_b);
                let eq = e.field_eq(product, ll_c);
                assert(e, eq);
            }
            e.constrain(ll_a, ll_b, ll_c);
        }

        OpCode::WriteWitness {
            result,
            value,
            column,
        } => {
            let ll_value = val_map[value];
            match column {
                Some(column) => e.write_witness_at(ll_value, val_map[column]),
                None => e.write_witness(ll_value),
            }
            if let Some(result_id) = result {
                val_map.insert(*result_id, ll_value);
            }
        }

        OpCode::ReserveEntryColumns {
            count,
            fresh: false,
        } => e.reserve_entry_columns_after(*count),
        OpCode::ReserveEntryColumns { count, fresh: true } => e.ad_reserve_entry_columns(*count),

        OpCode::Call {
            results,
            function: CallTarget::Static(callee),
            args,
            unconstrained: _,
        } => {
            let ll_callee = fn_map[callee];
            let ll_args: Vec<ValueId> = args.iter().map(|a| val_map[a]).collect();
            let ll_results = e.call(ll_callee, ll_args, results.len());
            for (hl_result, ll_result) in results.iter().zip(ll_results.iter()) {
                val_map.insert(*hl_result, *ll_result);
            }
        }

        OpCode::Not { result, value } => {
            let ll_value = val_map[value];
            let ll_result = e.not(ll_value);
            val_map.insert(*result, ll_result);
        }

        OpCode::Select {
            result,
            cond,
            if_t,
            if_f,
        } => {
            let ll_cond = val_map[cond];
            let ll_if_t = val_map[if_t];
            let ll_if_f = val_map[if_f];
            let ll_result = e.select(ll_cond, ll_if_t, ll_if_f);
            val_map.insert(*result, ll_result);
        }

        // -- Array operations --
        OpCode::MkSeq {
            result,
            elems,
            seq_type: SequenceTargetType::Array(count),
            elem_type,
        } => {
            lower_mk_array(e, val_map, *result, elems, elem_type, *count);
        }

        OpCode::MkSeq {
            result,
            elems,
            seq_type: SequenceTargetType::Slice,
            elem_type,
        } => {
            lower_mk_slice(e, val_map, *result, elems, elem_type);
        }

        OpCode::MkSeqOfBlob {
            result,
            element_type,
            blob,
        } => {
            let count = match &fn_type_info.get_value_type(*result).expr {
                HLTypeExpr::Array(_, count) => *count,
                other => ice!("MkSeqOfBlob result must be an array, got {:?}", other),
            };
            lower_mk_blob_array(e, val_map, *result, *blob, element_type, count);
        }

        OpCode::MkRepeated {
            result,
            element,
            seq_type,
            count,
            elem_type,
        } => match seq_type {
            SequenceTargetType::Array(_) => {
                lower_mk_repeated_array(e, val_map, *result, *element, elem_type, *count);
            }
            SequenceTargetType::Slice => {
                lower_mk_repeated_slice(e, val_map, *result, *element, elem_type, *count);
            }
            SequenceTargetType::Tuple => {
                ice!("MkRepeated(Tuple) is not supported in HLSSA->LLSSA lowering");
            }
        },

        OpCode::ArrayGet {
            result,
            array,
            index,
        } => {
            lower_array_get(e, val_map, fn_type_info, *result, *array, *index);
        }

        OpCode::BlobRead {
            result,
            blob,
            offset,
            result_type,
        } => {
            lower_blob_read(
                e,
                val_map,
                fn_type_info,
                *result,
                *blob,
                *offset,
                result_type,
            );
        }

        OpCode::ArraySet {
            result,
            array,
            index,
            value,
        } => {
            lower_array_set(
                e,
                val_map,
                fn_type_info,
                *result,
                *array,
                *index,
                *value,
                drop_fns,
                ad_fns,
            );
        }

        OpCode::SliceLen { result, slice } => {
            let slice_type = fn_type_info.get_value_type(*slice);
            let ll_slice = val_map[slice];
            let len64 = sequence_len_value(e, ll_slice, slice_type);
            let ll_len = e.truncate(len64, 32);
            val_map.insert(*result, ll_len);
        }

        OpCode::SlicePush {
            result,
            slice,
            values,
            dir,
        } => {
            lower_slice_push(
                e,
                val_map,
                fn_type_info,
                *result,
                *slice,
                values,
                *dir,
                drop_fns,
                ad_fns,
            );
        }

        // -- RC operations --
        OpCode::MemOp {
            kind: RefCountOp::Bump(n),
            value,
        } => {
            let val_type = fn_type_info.get_value_type(*value);
            if val_type.is_witness_of() {
                lower_ad_rc_bump(e, val_map, *n, *value);
            } else {
                lower_rc_bump(e, val_map, fn_type_info, *n, *value);
            }
        }

        OpCode::MemOp {
            kind: RefCountOp::Drop,
            value,
        } => {
            let val_type = fn_type_info.get_value_type(*value);
            if val_type.is_witness_of() {
                lower_ad_rc_drop(e, val_map, *value, ad_fns);
            } else {
                lower_rc_drop(e, val_map, fn_type_info, *value, drop_fns, ad_fns);
            }
        }

        // -- AD operations --
        OpCode::NextDCoeff { result } => {
            let ll_result = e.next_d_coeff();
            val_map.insert(*result, ll_result);
        }

        OpCode::BumpD {
            matrix,
            variable,
            sensitivity,
        } => {
            let ll_var = val_map[variable];
            let ll_sens = val_map[sensitivity];
            let bump_fn = ad_fns.get_bump_fn(*matrix, e.ssa);
            e.call(bump_fn, vec![ll_var, ll_sens], 0);
        }

        OpCode::FreshWitness { result, column, .. } => {
            let column = column.map(|column| val_map[&column]);
            lower_ad_fresh_witness(e, val_map, *result, column);
        }

        OpCode::MulConst {
            result,
            const_val,
            var,
        } => {
            let coeff_type = fn_type_info.get_value_type(*const_val);
            lower_ad_mul_const(e, val_map, *result, *const_val, *var, &coeff_type);
        }

        OpCode::Cast {
            result,
            value,
            target,
        } => {
            let ll_value = val_map[value];
            let source_type = fn_type_info.get_value_type(*value);
            let result_type = fn_type_info.get_value_type(*result);
            // Ahead of the witness-to-witness no-op below, which would let one through.
            if matches!(target, CastTarget::FieldLimbs) {
                ice!("{target} cast should have been lowered by WideWitnessInts");
            }
            if source_type.is_witness_of()
                && result_type.is_witness_of()
                && !matches!(target, CastTarget::WitnessOf)
            {
                // WitnessOf(A) → WitnessOf(B): no-op at runtime (both are AD refs)
                val_map.insert(*result, ll_value);
                return;
            }
            match target {
                CastTarget::WitnessOf => {
                    // Pure value → AD constant node
                    lower_ad_const_wrap(e, val_map, *result, *value, &source_type);
                }
                CastTarget::Field => {
                    if source_type.is_field() {
                        // Field → Field: identity cast (no-op)
                        val_map.insert(*result, ll_value);
                    } else {
                        let source_bits = match &source_type.expr {
                            HLTypeExpr::Int(bits) => *bits,
                            _ => ice!("Cast to Field from unsupported type: {}", source_type),
                        };
                        let field_val = cast_int_to_field(e, ll_value, source_bits);
                        val_map.insert(*result, field_val);
                    }
                }
                CastTarget::Int(target_bits) => {
                    let ll_result = match &source_type.expr {
                        HLTypeExpr::Field => {
                            // Field → int(n): every raw limb the target has room for, combined and
                            // truncated to its width. The reading is the element's magnitude, so
                            // this agrees with the constant folders, which read the same limbs
                            // through `IntBits::from_field_limbs`.
                            let limbs = e.field_to_limbs(ll_value);
                            int_from_raw_limbs(e, limbs, *target_bits)
                        }
                        HLTypeExpr::Int(source_bits) => {
                            // Integer → integer. A cast is a raw-bit conversion, so widening
                            // zero-extends whatever the source is: `SExt` is the separate opcode
                            // for the signed widening.
                            if *target_bits > *source_bits {
                                e.zext(ll_value, *target_bits as u32)
                            } else if *target_bits < *source_bits {
                                e.truncate(ll_value, *target_bits as u32)
                            } else {
                                ll_value
                            }
                        }
                        _ => ice!(
                            "Cast to int({}) from unsupported type: {}",
                            target_bits,
                            source_type
                        ),
                    };
                    val_map.insert(*result, ll_result);
                }
                CastTarget::Nop => {
                    val_map.insert(*result, ll_value);
                }
                CastTarget::ArrayToSlice => {
                    // Arrays and slices share the same heap layout, so this
                    // cast is a pure alias: ownership of the object transfers
                    // to the result, matching the VM backend's nop semantics.
                    val_map.insert(*result, ll_value);
                }
                CastTarget::ValueOf | CastTarget::Map(_) => {
                    ice!(
                        "{} cast should have been lowered before HLSSA->LLSSA lowering",
                        target
                    );
                }
                CastTarget::FieldLimbs => ice_unreachable!("refused above"),
                CastTarget::IntUnchecked(_) => {
                    ice_unreachable!("LowerWitnessNarrowingCast rewrites every unchecked cast")
                }
            }
        }

        OpCode::BitRange { .. } => {
            ice!("BitRange should have been lowered before HLSSA->LLSSA lowering");
        }

        OpCode::Spread {
            result,
            value,
            value_bits,
        } => {
            let result_bits = integer_width(fn_type_info.get_value_type(*result));
            let ll_result = e.spread(val_map[value], *value_bits as u32, result_bits);
            val_map.insert(*result, ll_result);
        }

        OpCode::Unspread {
            result_odd,
            result_even,
            value,
            value_bits,
        } => {
            let odd_bits = integer_width(fn_type_info.get_value_type(*result_odd));
            let even_bits = integer_width(fn_type_info.get_value_type(*result_even));
            let (ll_odd, ll_even) =
                e.unspread(val_map[value], *value_bits as u32, odd_bits, even_bits);
            val_map.insert(*result_odd, ll_odd);
            val_map.insert(*result_even, ll_even);
        }

        OpCode::MkTuple { .. } | OpCode::TupleProj { .. } | OpCode::TupleRefProj { .. } => {
            ice_non_elided_tuple()
        }

        OpCode::Alloc { result, value } => {
            let elem_type = fn_type_info.get_value_type(*value);
            lower_alloc(e, val_map, *result, elem_type, *value);
        }

        OpCode::Store { ptr, value } => {
            let ptr_type = fn_type_info.get_value_type(*ptr);
            let inner_type = ptr_type.get_pointed();
            lower_ref_store(e, val_map, *ptr, *value, &inner_type, drop_fns, ad_fns);
        }

        OpCode::Load { result, ptr } => {
            let ptr_type = fn_type_info.get_value_type(*ptr);
            let inner_type = ptr_type.get_pointed();
            lower_ref_load(e, val_map, *result, *ptr, &inner_type);
        }

        OpCode::Assert { value } => {
            let ll_value = val_map[value];
            assert(e, ll_value);
        }

        OpCode::AssertCmp { kind, lhs, rhs } => {
            let ll_lhs = val_map[lhs];
            let ll_rhs = val_map[rhs];
            let lhs_type = fn_type_info.get_value_type(*lhs);
            let rhs_type = fn_type_info.get_value_type(*rhs);

            let cmp_result = match kind {
                CmpKind::Eq => match (&lhs_type.expr, &rhs_type.expr) {
                    (HLTypeExpr::Field, HLTypeExpr::Field) => e.field_eq(ll_lhs, ll_rhs),
                    (HLTypeExpr::Int(lhs_bits), HLTypeExpr::Int(rhs_bits))
                        if lhs_bits == rhs_bits =>
                    {
                        e.int_cmp(IntCmpOp::Eq, ll_lhs, ll_rhs)
                    }
                    _ => ice!("unsupported args {} {}", lhs_type, rhs_type),
                },
                CmpKind::ULt | CmpKind::SLt => {
                    let signed = kind.is_signed();
                    let lt = if signed { IntCmpOp::SLt } else { IntCmpOp::ULt };
                    match (&lhs_type.expr, &rhs_type.expr) {
                        (HLTypeExpr::Int(lhs_bits), HLTypeExpr::Int(rhs_bits))
                            if lhs_bits == rhs_bits =>
                        {
                            e.int_cmp(lt, ll_lhs, ll_rhs)
                        }
                        // Unsigned alone, as at the `Cmp` site above: a signed comparison of field
                        // elements has no reading to perform, so it falls to the panic.
                        (HLTypeExpr::Field, HLTypeExpr::Field) if !signed => {
                            e.field_lt(ll_lhs, ll_rhs)
                        }
                        _ => ice!("unsupported args {} {}", lhs_type, rhs_type),
                    }
                }
            };

            assert(e, cmp_result);
        }

        OpCode::AssertR1C { a, b, c } => {
            let ll_a = val_map[a];
            let ll_b = val_map[b];
            let ll_c = val_map[c];
            let a_type = fn_type_info.get_value_type(*a);
            let b_type = fn_type_info.get_value_type(*b);
            let c_type = fn_type_info.get_value_type(*c);
            if !a_type.is_field() || !b_type.is_field() || !c_type.is_field() {
                ice!(
                    "Unsupported type for AssertR1C in HLSSA->LLSSA lowering: {:?}, {:?}, {:?}",
                    a_type,
                    b_type,
                    c_type
                );
            }

            let product = e.field_arith(FieldArithOp::Mul, ll_a, ll_b);
            let eq = e.field_eq(product, ll_c);
            assert(e, eq);
        }

        OpCode::Rangecheck { value, max_bits } => {
            let value_type = fn_type_info.get_value_type(*value);
            assert!(
                value_type.is_field(),
                "HLSSA->LLSSA Rangecheck expects a Field, got {value_type}"
            );
            // Below the bit size of an odd prime modulus, `2^max_bits` is less than the modulus.
            let field_bits = e.ssa.field().field_bit_size() as usize;
            assert!(
                *max_bits < field_bits,
                "HLSSA->LLSSA Rangecheck width {max_bits} is outside the {field_bits}-bit field"
            );
            // The limit sets one bit of the limbs, so the field's canonical integer must fit them.
            assert!(
                field_bits <= int_to_field_max_bits(e.field()),
                "a {field_bits}-bit field does not fit {} raw limbs",
                e.field().canonical_limbs()
            );

            // A canonical field value fits in `max_bits` exactly when it is less than 2^max_bits.
            let active_limb = max_bits / FIELD_LIMB_BITS;
            let active_bit = max_bits % FIELD_LIMB_BITS;
            let limbs = (0..e.field().canonical_limbs())
                .map(|limb| {
                    let value = if limb == active_limb {
                        1_u64 << active_bit
                    } else {
                        0
                    };
                    e.emit_int_const(FIELD_LIMB_BITS as u32, value)
                })
                .collect();
            let limit_limbs = e.mk_struct(LLStruct::limbs(e.field()), limbs);
            let limit = e.field_from_limbs(limit_limbs);
            let in_range = e.field_lt(val_map[value], limit);
            assert(e, in_range);
        }

        OpCode::InitGlobal { global, value } => {
            let ll_value = val_map[value];
            let r = e.fresh_value();
            e.emit_ll(LLOp::GlobalAddr {
                result: r,
                global_id: *global,
            });
            e.ll_store(r, ll_value);
        }

        OpCode::ReadGlobal {
            result,
            offset,
            result_type,
        } => {
            let r = e.fresh_value();
            e.emit_ll(LLOp::GlobalAddr {
                result: r,
                global_id: *offset as usize,
            });
            let ll_type = lower_type(result_type, e.field());
            let loaded = e.ll_load(r, ll_type);
            val_map.insert(*result, loaded);
        }

        OpCode::DropGlobal { global } => {
            let global_type = &hlssa_global_types[*global];
            // Load the value from the global slot, then call its drop function.
            let r = e.fresh_value();
            e.emit_ll(LLOp::GlobalAddr {
                result: r,
                global_id: *global,
            });
            let ll_type = lower_type(global_type, e.field());
            let ll_value = e.ll_load(r, ll_type);
            let drop_fn_id = get_or_create_drop_fn(global_type, e.ssa, drop_fns, ad_fns);
            e.call(drop_fn_id, vec![ll_value], 0);
        }

        OpCode::ToBits {
            result,
            value,
            endianness,
            count,
        } if matches!(fn_type_info.get_value_type(*value).expr, HLTypeExpr::Field) => {
            lower_to_bits(e, val_map, *result, *value, *endianness, *count);
        }

        OpCode::ToBits { value, .. } => {
            ice!(
                "HLSSA->LLSSA lowering: ToBits only supports pure Field inputs, got {}: {:?}",
                fn_type_info.get_value_type(*value),
                instruction
            );
        }

        // Supported ToRadix: Radix::Bytes on a pure Field input.
        // All other ToRadix shapes are rejected by the explicit catch-all below.
        OpCode::ToRadix {
            result,
            value,
            radix: Radix::Bytes,
            endianness,
            count,
        } if matches!(fn_type_info.get_value_type(*value).expr, HLTypeExpr::Field) => {
            lower_to_bytes(e, val_map, *result, *value, *endianness, *count);
        }

        OpCode::ToRadix { value, radix, .. } => {
            let value_type = fn_type_info.get_value_type(*value);
            let reason = match (radix, &value_type.expr) {
                (Radix::Dyn(_), _) => "ToRadix with a dynamic radix is not supported".to_string(),
                (Radix::Bytes, HLTypeExpr::WitnessOf(_)) => {
                    "ToRadix on a witness value is not supported; witness byte decomposition \
                     must be lowered via constrained byte decomposition before this pass"
                        .to_string()
                }
                (Radix::Bytes, _) => format!(
                    "ToRadix(Bytes) only supports Field inputs, got {}",
                    value_type
                ),
            };
            ice!("HLSSA->LLSSA lowering: {}: {:?}", reason, instruction);
        }

        OpCode::Lookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Array(arr),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Array lookup must have exactly one key and one result"
            );
            let arr_type = fn_type_info.get_value_type(*arr);
            let ll_arr = val_map[arr];
            let key = val_map[&args[0]];
            let result = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_array_lookup_fn(arr_type, e.ssa);
            e.call(fn_id, vec![ll_arr, key, result, flag_val], 0);
        }
        OpCode::Lookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Rangecheck(bits),
            args,
            flag,
        } => {
            assert_eq!(args.len(), 1, "Rangecheck lookup must have exactly one key");
            let key = val_map[&args[0]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_rngchk_fn(*bits, e.ssa);
            e.call(fn_id, vec![key, flag_val], 0);
        }
        OpCode::Lookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Spread(bits),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Spread lookup must have exactly one key and one result"
            );
            let key = val_map[&args[0]];
            let result = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_spread_fn(*bits, e.ssa);
            e.call(fn_id, vec![key, result, flag_val], 0);
        }
        OpCode::Lookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Pow2(size),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Pow2 lookup must have exactly one amount and one factor"
            );
            let amount = val_map[&args[0]];
            let factor = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_pow2_fn(*size, e.ssa);
            e.call(fn_id, vec![amount, factor, flag_val], 0);
        }
        OpCode::Lookup { .. } => {
            ice!(
                "Unsupported Lookup variant in HLSSA->LLSSA lowering: {:?}",
                instruction
            );
        }

        OpCode::DLookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Array(arr),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Array dlookup must have exactly one key and one result"
            );
            let arr_type = fn_type_info.get_value_type(*arr);
            let ll_arr = val_map[arr];
            let key = val_map[&args[0]];
            let result = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_darray_call_fn(arr_type, e.ssa);
            e.call(fn_id, vec![ll_arr, key, result, flag_val], 0);
        }
        OpCode::DLookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Rangecheck(bits),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                1,
                "Rangecheck dlookup must have exactly one key"
            );
            let key = val_map[&args[0]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_drngchk_call_fn(*bits, e.ssa);
            e.call(fn_id, vec![key, flag_val], 0);
        }
        OpCode::DLookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Spread(bits),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Spread dlookup must have exactly one key and one result"
            );
            let key = val_map[&args[0]];
            let result = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_dspread_call_fn(*bits, e.ssa);
            e.call(fn_id, vec![key, result, flag_val], 0);
        }
        OpCode::DLookup {
            target: crate::compiler::ssa::hlssa::LookupTarget::Pow2(size),
            args,
            flag,
        } => {
            assert_eq!(
                args.len(),
                2,
                "Pow2 dlookup must have exactly one amount and one factor"
            );
            let amount = val_map[&args[0]];
            let factor = val_map[&args[1]];
            let flag_val = val_map[flag];
            let fn_id = lookup_fns.get_dpow2_call_fn(*size, e.ssa);
            e.call(fn_id, vec![amount, factor, flag_val], 0);
        }
        OpCode::DLookup { .. } => {
            ice!(
                "Unsupported DLookup variant in HLSSA->LLSSA lowering: {:?}",
                instruction
            );
        }

        _ => ice!(
            "Unsupported opcode in HLSSA->LLSSA lowering: {:?}",
            instruction
        ),
    }
}

fn integer_width(ty: &HLType) -> u32 {
    let bits = ty
        .int_width()
        .unwrap_or_else(|| ice!("Expected integer type, got {}", ty));
    bits as u32
}

// =============================================================================
// Array lowering helpers
// =============================================================================

fn init_rc_sequence_header(
    e: &mut LLBlockEmitter<'_>,
    ptr: ValueId,
    rc_struct: LLStruct,
    len: ValueId,
) {
    let rc_hdr = e.struct_field_ptr(ptr, rc_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);
    let table_id = e.struct_field_ptr(ptr, rc_struct.clone(), 1);
    let unassigned = e.emit_int_const(64, u64::MAX);
    e.ll_store(table_id, unassigned);
    let len_ptr = e.struct_field_ptr(ptr, rc_struct, SEQ_LEN_FIELD);
    e.ll_store(len_ptr, len);
}

/// Lower MkSeq(Array) to heap allocation + element stores.
fn lower_mk_array(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    elems: &[ValueId],
    elem_type: &HLType,
    count: usize,
) {
    let es = elem_struct(elem_type, e.field());
    let (arr, rc_struct) = lower_alloc_rc_array(e, elem_type, count);

    // Store elements
    let data = e.struct_field_ptr(arr, rc_struct, SEQ_DATA_FIELD);
    for (i, elem) in elems.iter().enumerate() {
        let idx = e.emit_int_const(64, i as u64);
        let elem_ptr = e.array_elem_ptr(data, es.clone(), idx);
        let ll_elem = val_map[elem];
        e.ll_store(elem_ptr, ll_elem);
    }

    val_map.insert(result, arr);
}

/// Lower MkSeq(Slice) to heap allocation + runtime length + element stores.
fn lower_mk_slice(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    elems: &[ValueId],
    elem_type: &HLType,
) {
    let rc_struct = rc_seq_struct(elem_type, e.field());
    let es = elem_struct(elem_type, e.field());
    let len = e.emit_int_const(64, elems.len() as u64);

    let slice = e.heap_alloc(rc_struct.clone(), Some(len));
    init_rc_sequence_header(e, slice, rc_struct.clone(), len);

    let data = e.struct_field_ptr(slice, rc_struct, SEQ_DATA_FIELD);
    for (i, elem) in elems.iter().enumerate() {
        let idx = e.emit_int_const(64, i as u64);
        let elem_ptr = e.array_elem_ptr(data, es.clone(), idx);
        let ll_elem = val_map[elem];
        e.ll_store(elem_ptr, ll_elem);
    }

    val_map.insert(result, slice);
}

/// Lower MkSeqOfBlob(Array) to heap allocation + memcpy from constant data.
fn lower_mk_blob_array(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    blob: ValueId,
    elem_type: &HLType,
    count: usize,
) {
    let es = elem_struct(elem_type, e.field());
    let (arr, rc_struct) = lower_alloc_rc_array(e, elem_type, count);

    if count > 0 {
        let data = e.struct_field_ptr(arr, rc_struct, SEQ_DATA_FIELD);
        let blob_data = val_map[&blob];
        let count_val = e.emit_int_const(64, count as u64);
        e.memcpy(data, blob_data, es, Some(count_val));
    }

    val_map.insert(result, arr);
}

fn lower_alloc_rc_array(
    e: &mut LLBlockEmitter<'_>,
    elem_type: &HLType,
    count: usize,
) -> (ValueId, LLStruct) {
    let rc_struct = rc_seq_struct(elem_type, e.field());
    let len = e.emit_int_const(64, count as u64);
    let arr = e.heap_alloc(rc_struct.clone(), Some(len));
    init_rc_sequence_header(e, arr, rc_struct.clone(), len);

    (arr, rc_struct)
}

/// Lower MkRepeated to heap allocation + a counted loop that stores the
/// element at each index.  The HLSSA-level RC pass has already bumped the
/// element's refcount by `count`, so we just spread the same `ll_element`
/// across all slots.
fn lower_mk_repeated_array(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    element: ValueId,
    elem_type: &HLType,
    count: usize,
) {
    let es = elem_struct(elem_type, e.field());
    let (arr, rc_struct) = lower_alloc_rc_array(e, elem_type, count);

    let data = e.struct_field_ptr(arr, rc_struct, SEQ_DATA_FIELD);
    let ll_element = val_map[&element];

    let len = e.emit_int_const(64, count as u64);
    e.build_counted_loop(len, vec![], |emitter, i, _accs| {
        let elem_ptr = emitter.array_elem_ptr(data, es.clone(), i);
        emitter.ll_store(elem_ptr, ll_element);
        vec![]
    });

    val_map.insert(result, arr);
}

fn lower_mk_repeated_slice(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    element: ValueId,
    elem_type: &HLType,
    count: usize,
) {
    let rc_struct = rc_seq_struct(elem_type, e.field());
    let es = elem_struct(elem_type, e.field());
    let len = e.emit_int_const(64, count as u64);

    let slice = e.heap_alloc(rc_struct.clone(), Some(len));
    init_rc_sequence_header(e, slice, rc_struct.clone(), len);

    let data = e.struct_field_ptr(slice, rc_struct, SEQ_DATA_FIELD);
    let ll_element = val_map[&element];

    e.build_counted_loop(len, vec![], |emitter, i, _accs| {
        let elem_ptr = emitter.array_elem_ptr(data, es.clone(), i);
        emitter.ll_store(elem_ptr, ll_element);
        vec![]
    });

    val_map.insert(result, slice);
}

fn rc_struct_for_droppable_type(ty: &HLType, field: FieldConfig) -> LLStruct {
    match &ty.expr {
        HLTypeExpr::Array(inner, _) | HLTypeExpr::Slice(inner) => rc_seq_struct(inner, field),
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::WitnessOf(_) => LLStruct::ad_node_base(),
        HLTypeExpr::Ref(inner) => rc_ref_cell_struct(inner, field),
        _ => ice!("Unsupported RC type: {}", ty),
    }
}

fn bump_rc_value(e: &mut LLBlockEmitter<'_>, value: ValueId, ty: &HLType, n: usize) {
    let rc_struct = rc_struct_for_droppable_type(ty, e.field());
    let hdr = e.struct_field_ptr(value, rc_struct, 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    modify_rc(e, rc_ptr, n as i64);
}

fn lower_to_bytes(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    value: ValueId,
    endianness: Endianness,
    count: usize,
) {
    let ll_value = val_map[&value];

    // The canonical integer's little-endian limbs: limb 0 is the least significant.
    let limb = field_limbs(e, ll_value);

    // Extract `count` bytes in little-endian order (byte 0 = LSB). Byte i lives in limb
    // `i / bytes_per_limb` at bit offset `(i % bytes_per_limb) * 8`, and a byte past the limbs is
    // zero, as the integer has no bits there.
    let bytes_per_limb = FIELD_LIMB_BITS / 8;
    let zero_byte = e.emit_int_const(8, 0);
    let mut bytes_le = Vec::with_capacity(count);
    for i in 0..count {
        if i >= int_to_field_max_bits(e.field()) / 8 {
            bytes_le.push(zero_byte);
            continue;
        }
        let limb_idx = i / bytes_per_limb;
        let byte_offset = (i % bytes_per_limb) * 8;
        let shifted = if byte_offset == 0 {
            limb[limb_idx]
        } else {
            // The amount is at the limb's width, as both operands of a shift must be.
            let shift = e.emit_int_const(FIELD_LIMB_BITS as u32, byte_offset as u64);
            e.int_arith(IntArithOp::UShr, limb[limb_idx], shift)
        };
        let byte_val = e.truncate(shifted, 8);
        bytes_le.push(byte_val);
    }

    // Allocate RC'd array of u8
    let u8_type = HLType::int(8);
    let rc_struct = rc_seq_struct(&u8_type, e.field());
    let es = elem_struct(&u8_type, e.field());

    let len = e.emit_int_const(64, count as u64);
    let arr = e.heap_alloc(rc_struct.clone(), Some(len));
    init_rc_sequence_header(e, arr, rc_struct.clone(), len);

    // Store bytes into the array
    let data = e.struct_field_ptr(arr, rc_struct, SEQ_DATA_FIELD);
    for i in 0..count {
        let src_idx = match endianness {
            Endianness::Big => count - 1 - i,
            Endianness::Little => i,
        };
        let idx = e.emit_int_const(64, i as u64);
        let elem_ptr = e.array_elem_ptr(data, es.clone(), idx);
        e.ll_store(elem_ptr, bytes_le[src_idx]);
    }

    val_map.insert(result, arr);
}

fn lower_to_bits(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    value: ValueId,
    endianness: Endianness,
    count: usize,
) {
    let ll_value = val_map[&value];
    let limbs = field_limbs(e, ll_value);

    let zero_bit = e.emit_int_const(1, 0);
    let mut bits_le = Vec::with_capacity(count);
    for i in 0..count {
        if i >= int_to_field_max_bits(e.field()) {
            bits_le.push(zero_bit);
            continue;
        }
        let limb_idx = i / FIELD_LIMB_BITS;
        let bit_offset = i % FIELD_LIMB_BITS;
        let shifted = if bit_offset == 0 {
            limbs[limb_idx]
        } else {
            // The amount is at the limb's width, as both operands of a shift must be.
            let shift = e.emit_int_const(FIELD_LIMB_BITS as u32, bit_offset as u64);
            e.int_arith(IntArithOp::UShr, limbs[limb_idx], shift)
        };
        bits_le.push(e.truncate(shifted, 1));
    }

    let u1_type = HLType::int(1);
    let rc_struct = rc_seq_struct(&u1_type, e.field());
    let es = elem_struct(&u1_type, e.field());
    let len = e.emit_int_const(64, count as u64);
    let arr = e.heap_alloc(rc_struct.clone(), Some(len));
    init_rc_sequence_header(e, arr, rc_struct.clone(), len);

    let data = e.struct_field_ptr(arr, rc_struct, SEQ_DATA_FIELD);
    for i in 0..count {
        let src_idx = match endianness {
            Endianness::Big => count - 1 - i,
            Endianness::Little => i,
        };
        let idx = e.emit_int_const(64, i as u64);
        let elem_ptr = e.array_elem_ptr(data, es.clone(), idx);
        e.ll_store(elem_ptr, bits_le[src_idx]);
    }

    val_map.insert(result, arr);
}

/// Lower `Alloc { result, elem_type }` to heap_alloc of an RC'd ref cell.
fn lower_alloc(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    elem_type: &HLType,
    value: ValueId,
) {
    let rc_struct = rc_ref_cell_struct(elem_type, e.field());

    let ptr = e.heap_alloc(rc_struct.clone(), None);

    let rc_hdr = e.struct_field_ptr(ptr, rc_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);

    let slot = e.struct_field_ptr(ptr, rc_struct, 1);
    let ll_val = val_map[&value];
    e.ll_store(slot, ll_val);

    val_map.insert(result, ptr);
}

#[allow(clippy::too_many_arguments)]
fn lower_ref_store(
    e: &mut LLBlockEmitter<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    ptr: ValueId,
    value: ValueId,
    inner_type: &HLType,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
) {
    let rc_struct = rc_ref_cell_struct(inner_type, e.field());
    let ll_ptr = val_map[&ptr];
    let ll_val = val_map[&value];

    let slot = e.struct_field_ptr(ll_ptr, rc_struct, 1);

    if needs_drop(&inner_type.expr) {
        let drop_fn = get_or_create_drop_fn(inner_type, e.ssa, drop_fns, ad_fns);
        let old = e.ll_load(slot, LLType::Ptr);
        let null = e.emit_nullptr_const();
        let is_null = e.int_eq(old, null);
        e.build_if_else(
            is_null,
            vec![],
            |_| vec![],
            |be| {
                be.call(drop_fn, vec![old], 0);
                vec![]
            },
        );
    }

    e.ll_store(slot, ll_val);
}

/// Lower `Load { result, ptr }` to a read from the ref cell's inner slot.
fn lower_ref_load(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    ptr: ValueId,
    inner_type: &HLType,
) {
    let rc_struct = rc_ref_cell_struct(inner_type, e.field());
    let ll_ptr = val_map[&ptr];

    let slot = e.struct_field_ptr(ll_ptr, rc_struct, 1);
    let inner_ll_type = lower_type(inner_type, e.field());
    let val = e.ll_load(slot, inner_ll_type);

    val_map.insert(result, val);
}

/// Bounds-check ArrayGet before computing an element pointer and loading it.
fn lower_array_get(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    result: ValueId,
    array: ValueId,
    index: ValueId,
) {
    let arr_type = fn_type_info.get_value_type(array);
    let et = arr_type.get_array_element();
    let es = elem_struct(&et, e.field());
    let ll_elem_type = lower_type(&et, e.field());

    let ll_arr = val_map[&array];
    let ll_idx = val_map[&index];

    // Check the full index before wasm32 pointer arithmetic can truncate or wrap it.
    // This also covers constant blobs, whose data comes from sequence_data_ptr.
    let idx64 = e.zext(ll_idx, 64);
    let len = sequence_len_value(e, ll_arr, arr_type);
    let in_bounds = e.int_ult(idx64, len);
    assert(e, in_bounds);

    let data = sequence_data_ptr(e, ll_arr, arr_type);
    let elem_ptr = e.array_elem_ptr(data, es, idx64);
    let val = e.ll_load(elem_ptr, ll_elem_type);

    val_map.insert(result, val);
}

/// Bounds-check a BlobRead, then decode its leaf from `offset` 64-bit cells into the blob.
fn lower_blob_read(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    result: ValueId,
    blob: ValueId,
    offset: ValueId,
    result_type: &HLType,
) {
    let blob_type = fn_type_info.get_value_type(blob);
    let blob_size = match &blob_type.expr {
        HLTypeExpr::Blob(_, len) => *len,
        _ => ice!(
            "Attempting to lower BlobRead from a non-blob: {}",
            blob_type
        ),
    };
    let cells_per_leaf = result_type.blob_cells(e.field());
    if cells_per_leaf > blob_size {
        ice!("a {cells_per_leaf}-cell {result_type} read from a {blob_size}-cell blob");
    }

    let offset64 = e.zext(val_map[&offset], 64);
    let num_starts = e.emit_int_const(64, (blob_size - cells_per_leaf + 1) as u64);
    let in_bounds = e.int_ult(offset64, num_starts);
    assert(e, in_bounds);

    let cell = elem_struct(&HLType::int(64), e.field());
    let data = sequence_data_ptr(e, val_map[&blob], blob_type);
    let leaf_ptr = e.array_elem_ptr(data, cell, offset64);
    let leaf_bits = (64 * cells_per_leaf) as u32;
    let words = e.ll_load(leaf_ptr, LLType::Int(leaf_bits));
    let val = match result_type.expr {
        HLTypeExpr::Int(bits) if bits as u32 == leaf_bits => words,
        HLTypeExpr::Int(bits) => {
            let val = e.truncate(words, bits as u32);
            let back = e.zext(val, leaf_bits);
            let canonical = e.int_eq(back, words);
            assert(e, canonical);
            val
        }
        HLTypeExpr::Field => {
            let modulus = e.emit_constant(LLConstant::Int(IntBits::from_limbs(
                leaf_bits as usize,
                &e.field().modulus_limbs(),
            )));
            let canonical = e.int_ult(words, modulus);
            assert(e, canonical);
            e.ll_load(leaf_ptr, lower_type(result_type, e.field()))
        }
        _ => ice!("a blob holds field and integer leaves, not {result_type}"),
    };

    val_map.insert(result, val);
}

/// Lower ArraySet with copy-on-write semantics.
/// Creates new blocks for the RC check + conditional copy.
///
/// When elements are themselves RC'd (arrays of arrays):
/// - Reuse branch: drop the old element's RC (it's being replaced)
/// - Copy branch: bump RC of every copied element except the one at `index`
///   (which is overwritten), then decrement old array's RC
fn lower_array_set(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    result: ValueId,
    array: ValueId,
    index: ValueId,
    value: ValueId,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
) {
    let arr_type = fn_type_info.get_value_type(array);
    let et = sequence_elem_type(arr_type);
    let rc_struct = sequence_rc_struct(arr_type, e.field());
    let es = elem_struct(et, e.field());
    let elem_is_rc = needs_drop(&et.expr);

    let inner_drop_fn = if elem_is_rc {
        Some(get_or_create_drop_fn(et, e.ssa, drop_fns, ad_fns))
    } else {
        None
    };

    let ll_arr = val_map[&array];
    let ll_idx = val_map[&index];
    let ll_val = val_map[&value];
    let len = sequence_len_value(e, ll_arr, arr_type);

    // Reject invalid indices before pointer arithmetic or copy-on-write side effects.
    let idx64 = e.zext(ll_idx, 64);
    let in_bounds = e.int_ult(idx64, len);
    assert(e, in_bounds);

    // Load RC
    let hdr = e.struct_field_ptr(ll_arr, rc_struct.clone(), 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    let rc = e.ll_load(rc_ptr, LLType::i64());
    let one = e.emit_int_const(64, 1);
    let unique = e.int_eq(rc, one);

    let merge_results = e.build_if_else(
        unique,
        vec![LLType::Ptr],
        // -- Mutate in place --
        |me| {
            let data = sequence_data_ptr(me, ll_arr, arr_type);
            let slot = me.array_elem_ptr(data, es.clone(), idx64);

            // Drop old element's RC before overwriting
            if let Some(drop_fn) = inner_drop_fn {
                let old_elem = me.ll_load(slot, LLType::Ptr);
                me.call(drop_fn, vec![old_elem], 0);
            }

            me.ll_store(slot, ll_val);
            let table_id = me.struct_field_ptr(ll_arr, rc_struct.clone(), 1);
            let unassigned = me.emit_int_const(64, u64::MAX);
            me.ll_store(table_id, unassigned);
            vec![ll_arr]
        },
        // -- Copy then mutate --
        |ce| {
            // Decrement old array's RC (immortal objects are left untouched)
            modify_rc(ce, rc_ptr, -1);

            // Allocate new array/slice
            let new_arr = ce.heap_alloc(rc_struct.clone(), Some(len));

            // Init new RC to 1
            init_rc_sequence_header(ce, new_arr, rc_struct.clone(), len);

            // Copy all data
            let old_data = sequence_data_ptr(ce, ll_arr, arr_type);
            let new_data = sequence_data_ptr(ce, new_arr, arr_type);
            ce.memcpy(new_data, old_data, es.clone(), Some(len));

            // Bump RC of all copied elements except the one we're overwriting
            if inner_drop_fn.is_some() {
                ce.build_counted_loop(len, vec![], |ce, i_val, _| {
                    let elem_ptr = ce.array_elem_ptr(new_data, es.clone(), i_val);
                    let elem_val = ce.ll_load(elem_ptr, LLType::Ptr);
                    let is_replaced = ce.int_eq(i_val, idx64);
                    // Bump RC only if this is NOT the replaced element
                    let not_replaced = ce.not(is_replaced);
                    ce.build_if_else(
                        not_replaced,
                        vec![],
                        |be| {
                            bump_rc_value(be, elem_val, et, 1);
                            vec![]
                        },
                        |_| vec![],
                    );
                    vec![]
                });
            }

            // Write new value at index
            let new_slot = ce.array_elem_ptr(new_data, es.clone(), idx64);
            ce.ll_store(new_slot, ll_val);

            vec![new_arr]
        },
    );

    val_map.insert(result, merge_results[0]);
}

#[allow(clippy::too_many_arguments)]
fn lower_slice_push(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    result: ValueId,
    slice: ValueId,
    values: &[ValueId],
    dir: SliceOpDir,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
) {
    let slice_type = fn_type_info.get_value_type(slice);
    let et = sequence_elem_type(slice_type);
    let rc_struct = sequence_rc_struct(slice_type, e.field());
    let es = elem_struct(et, e.field());
    let elem_is_rc = needs_drop(&et.expr);
    if elem_is_rc {
        get_or_create_drop_fn(et, e.ssa, drop_fns, ad_fns);
    }

    let ll_slice = val_map[&slice];
    let n = values.len();
    let n_const = e.emit_int_const(64, n as u64);
    let front = matches!(dir, SliceOpDir::Front);

    let old_len = sequence_len_value(e, ll_slice, slice_type);
    let new_len = e.int_add(old_len, n_const);

    let hdr = e.struct_field_ptr(ll_slice, rc_struct.clone(), 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    let rc = e.ll_load(rc_ptr, LLType::i64());
    let one = e.emit_int_const(64, 1);
    let is_unique = e.int_eq(rc, one);

    let new_seq = e.heap_alloc(rc_struct.clone(), Some(new_len));
    init_rc_sequence_header(e, new_seq, rc_struct.clone(), new_len);

    let old_data = sequence_data_ptr(e, ll_slice, slice_type);
    let new_data = sequence_data_ptr(e, new_seq, slice_type);
    let old_dst = if front {
        e.array_elem_ptr(new_data, es.clone(), n_const)
    } else {
        new_data
    };
    e.memcpy(old_dst, old_data, es.clone(), Some(old_len));

    e.build_if_else(
        is_unique,
        vec![],
        |me| {
            me.free(ll_slice);
            vec![]
        },
        |se| {
            if elem_is_rc {
                se.build_counted_loop(old_len, vec![], |le, i_val, _| {
                    let elem_ptr = le.array_elem_ptr(old_data, es.clone(), i_val);
                    let elem_val = le.ll_load(elem_ptr, LLType::Ptr);
                    bump_rc_value(le, elem_val, et, 1);
                    vec![]
                });
            }
            modify_rc(se, rc_ptr, -1);
            vec![]
        },
    );

    for (i, v) in values.iter().enumerate() {
        let ll_v = val_map[v];
        let slot_index = if front {
            e.emit_int_const(64, i as u64)
        } else {
            let i_const = e.emit_int_const(64, i as u64);
            e.int_add(old_len, i_const)
        };
        let slot = e.array_elem_ptr(new_data, es.clone(), slot_index);
        e.ll_store(slot, ll_v);
    }

    val_map.insert(result, new_seq);
}

/// Modify the provided `rc_ptr` by `delta` and store it back.
///
/// The returned value is the effective refcount afterward, allowing the liveness check to proceed
/// based on that value.
fn modify_rc(e: &mut LLBlockEmitter<'_>, rc_ptr: ValueId, delta: i64) -> ValueId {
    let rc = e.ll_load(rc_ptr, LLType::i64());
    let immortal = e.emit_int_const(64, RC_IMMORTAL_OBJECT);
    let is_immortal = e.int_eq(rc, immortal);
    let results = e.build_if_else(
        is_immortal,
        vec![LLType::i64()],
        |_| vec![rc], // immortal: leave the refcount untouched
        |e| {
            let mag = e.emit_int_const(64, delta.unsigned_abs());
            let new_rc = if delta >= 0 {
                e.int_add(rc, mag)
            } else {
                e.int_sub(rc, mag)
            };
            e.ll_store(rc_ptr, new_rc);
            vec![new_rc]
        },
    );
    results[0]
}

/// Lower MemOp::Bump(n) -- increment refcount by n.
fn lower_rc_bump(
    e: &mut LLBlockEmitter<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    n: usize,
    value: ValueId,
) {
    let val_type = fn_type_info.get_value_type(value);

    let rc_struct = match &val_type.expr {
        HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => sequence_rc_struct(val_type, e.field()),
        HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
        HLTypeExpr::Ref(inner) => rc_ref_cell_struct(inner, e.field()),
        _ => ice!("lower_rc_bump: unexpected type {}", val_type),
    };

    let ll_arr = val_map[&value];

    let hdr = e.struct_field_ptr(ll_arr, rc_struct, 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    modify_rc(e, rc_ptr, n as i64);
}

/// Lower MemOp::Drop -- call the generated drop function.
fn lower_rc_drop(
    e: &mut LLBlockEmitter<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    fn_type_info: &FunctionTypeInfo,
    value: ValueId,
    drop_fns: &mut Vec<DropFnEntry>,
    ad_fns: &mut AdFunctions,
) {
    let arr_type = fn_type_info.get_value_type(value);
    let drop_fn_id = get_or_create_drop_fn(arr_type, e.ssa, drop_fns, ad_fns);
    let ll_arr = val_map[&value];
    e.call(drop_fn_id, vec![ll_arr], 0);
}

// AD LOWERING HELPERS
// ================================================================================================

/// The widest integer the raw-limb packing below carries: the capacity of [`LLStruct::limbs`], not
/// a bound on which integers one or more field elements can represent.
///
/// The limb it counts is the **field's** limb, whatever the host's word.
pub fn int_to_field_max_bits(field: FieldConfig) -> usize {
    field.canonical_limbs() * FIELD_LIMB_BITS
}

/// The raw little-endian limbs of a `bits`-wide integer, one per cell of [`LLStruct::limbs`].
///
/// A limb the width cannot reach is the zero constant, with no shift to compute it, so an integer
/// narrow enough to sit in one limb packs into exactly one instruction.
fn int_to_raw_limbs(e: &mut LLBlockEmitter<'_>, value: ValueId, bits: usize) -> Vec<ValueId> {
    assert!(
        bits <= int_to_field_max_bits(e.field()),
        "an integer crosses the field boundary through {} raw limbs, so int{bits} has no packing",
        e.field().canonical_limbs()
    );

    let limb_bits = FIELD_LIMB_BITS as u32;
    (0..e.field().canonical_limbs())
        .map(|index| {
            let offset = index * FIELD_LIMB_BITS;
            if offset >= bits {
                e.emit_int_const(limb_bits, 0)
            } else if bits < FIELD_LIMB_BITS {
                e.zext(value, limb_bits)
            } else if bits == FIELD_LIMB_BITS {
                value
            } else if offset == 0 {
                e.truncate(value, limb_bits)
            } else {
                let shift = e.emit_int_const(bits as u32, offset as u64);
                let shifted = e.int_arith(IntArithOp::UShr, value, shift);
                e.truncate(shifted, limb_bits)
            }
        })
        .collect()
}

/// A `bits`-wide integer as a field element, its unsigned reading reduced modulo the modulus.
///
/// The runtime's `from_limbs` reduces one packing's worth, so a wider integer is folded from the
/// top a packing at a time, `acc · 2^w + chunk` with `w` the packing's width.
fn cast_int_to_field(e: &mut LLBlockEmitter<'_>, value: ValueId, bits: usize) -> ValueId {
    let packed = |e: &mut LLBlockEmitter<'_>, chunk: ValueId, chunk_bits: usize| {
        let limb_values = int_to_raw_limbs(e, chunk, chunk_bits);
        let limbs = e.mk_struct(LLStruct::limbs(e.field()), limb_values);
        e.field_from_limbs(limbs)
    };
    let packing = int_to_field_max_bits(e.field());
    if bits <= packing {
        return packed(e, value, bits);
    }

    let base = Constant::Field(e.field().two_pow(packing));
    let base = e.emit_constant(lower_constant_to_ll_constant(&base, e.field()));
    let mut acc = None;
    for offset in (0..bits).step_by(packing).rev() {
        let chunk_bits = (bits - offset).min(packing);
        let shifted = if offset == 0 {
            value
        } else {
            let amount = e.emit_int_const(bits as u32, offset as u64);
            e.int_arith(IntArithOp::UShr, value, amount)
        };
        let chunk = e.truncate(shifted, chunk_bits as u32);
        let chunk = packed(e, chunk, chunk_bits);
        acc = Some(match acc {
            None => chunk,
            Some(acc) => {
                let scaled = e.field_arith(FieldArithOp::Mul, acc, base);
                e.field_arith(FieldArithOp::Add, scaled, chunk)
            }
        });
    }
    acc.expect("a width past the packing has at least two chunks")
}

/// A `bits`-wide integer read out of the raw little-endian limbs of a field element. A target
/// wider than [`int_to_field_max_bits`] is zero-filled above them; the element has no bits there.
fn int_from_raw_limbs(e: &mut LLBlockEmitter<'_>, limbs: ValueId, bits: usize) -> ValueId {
    let used = e
        .field()
        .canonical_limbs()
        .min(bits.div_ceil(FIELD_LIMB_BITS));
    let raw: Vec<ValueId> = (0..used)
        .map(|index| e.extract_field(limbs, LLStruct::limbs(e.field()), index))
        .collect();

    if bits < FIELD_LIMB_BITS {
        return e.truncate(raw[0], bits as u32);
    }
    if bits == FIELD_LIMB_BITS {
        return raw[0];
    }

    let widened: Vec<ValueId> = raw.iter().map(|limb| e.zext(*limb, bits as u32)).collect();
    let mut combined = widened[0];
    for (index, limb) in widened.iter().enumerate().skip(1) {
        let shift = e.emit_int_const(bits as u32, (index * FIELD_LIMB_BITS) as u64);
        let shifted = e.int_arith(IntArithOp::Shl, *limb, shift);
        combined = e.int_arith(IntArithOp::Or, combined, shifted);
    }
    combined
}

/// Ensure a value is Field-sized, with non-field integer types cast into the field.
fn ensure_field_sized(
    e: &mut LLBlockEmitter<'_>,
    ll_val: ValueId,
    source_type: &HLType,
) -> ValueId {
    if source_type.is_field() || source_type.is_witness_of() {
        return ll_val;
    }
    let HLTypeExpr::Int(bits) = &source_type.expr else {
        ice!("ensure_field_sized: unsupported type: {}", source_type)
    };
    cast_int_to_field(e, ll_val, *bits)
}

/// Allocate an ADConstNode wrapping a pure field value.
fn lower_ad_const_wrap(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    value: ValueId,
    source_type: &HLType,
) {
    let ll_val = ensure_field_sized(e, val_map[&value], source_type);
    let node_struct = LLStruct::ad_const_node(e.field());
    let node = e.heap_alloc(node_struct.clone(), None);

    // RC = 1
    let rc_hdr = e.struct_field_ptr(node, node_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);

    // tag = AD_TAG_CONST
    let tag_ptr = e.struct_field_ptr(node, node_struct.clone(), 1);
    let tag = e.emit_int_const(32, LLStruct::AD_TAG_CONST);
    e.ll_store(tag_ptr, tag);

    // value = field element
    let val_ptr = e.struct_field_ptr(node, node_struct, 2);
    e.ll_store(val_ptr, ll_val);

    val_map.insert(result, node);
}

/// Allocate an ADWitnessNode with `column`, an `i32`, or else the next witness index.
fn lower_ad_fresh_witness(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    column: Option<ValueId>,
) {
    let node_struct = LLStruct::ad_witness_node();
    let node = e.heap_alloc(node_struct.clone(), None);

    // RC = 1
    let rc_hdr = e.struct_field_ptr(node, node_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);

    // tag = AD_TAG_WITNESS
    let tag_ptr = e.struct_field_ptr(node, node_struct.clone(), 1);
    let tag = e.emit_int_const(32, LLStruct::AD_TAG_WITNESS);
    e.ll_store(tag_ptr, tag);

    let index = match column {
        Some(column) => column,
        None => e.ad_fresh_witness(),
    };
    let index64 = e.zext(index, 64);
    let idx_ptr = e.struct_field_ptr(node, node_struct, 2);
    e.ll_store(idx_ptr, index64);

    val_map.insert(result, node);
}

/// Allocate an ADSumNode for two AD values.
fn lower_ad_sum(e: &mut LLBlockEmitter<'_>, ll_a: ValueId, ll_b: ValueId) -> ValueId {
    let node_struct = LLStruct::ad_sum_node(e.field());
    let node = e.heap_alloc(node_struct.clone(), None);

    // RC = 1
    let rc_hdr = e.struct_field_ptr(node, node_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);

    // tag = AD_TAG_SUM
    let tag_ptr = e.struct_field_ptr(node, node_struct.clone(), 1);
    let tag = e.emit_int_const(32, LLStruct::AD_TAG_SUM);
    e.ll_store(tag_ptr, tag);

    // a, b = children
    let a_ptr = e.struct_field_ptr(node, node_struct.clone(), 2);
    e.ll_store(a_ptr, ll_a);
    let b_ptr = e.struct_field_ptr(node, node_struct.clone(), 3);
    e.ll_store(b_ptr, ll_b);

    // da, db, dc = zero
    let zero_field = make_field_zero(e);
    let da_ptr = e.struct_field_ptr(node, node_struct.clone(), 4);
    e.ll_store(da_ptr, zero_field);
    let db_ptr = e.struct_field_ptr(node, node_struct.clone(), 5);
    e.ll_store(db_ptr, zero_field);
    let dc_ptr = e.struct_field_ptr(node, node_struct, 6);
    e.ll_store(dc_ptr, zero_field);

    node
}

/// Allocate an ADMulConstNode: coeff * var.
fn lower_ad_mul_const(
    e: &mut LLBlockEmitter<'_>,
    val_map: &mut HashMap<ValueId, ValueId>,
    result: ValueId,
    const_val: ValueId,
    var: ValueId,
    coeff_type: &HLType,
) {
    let ll_coeff = ensure_field_sized(e, val_map[&const_val], coeff_type);
    let ll_var = val_map[&var];
    let node_struct = LLStruct::ad_mul_const_node(e.field());
    let node = e.heap_alloc(node_struct.clone(), None);

    // RC = 1
    let rc_hdr = e.struct_field_ptr(node, node_struct.clone(), 0);
    let rc_word = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let one = e.emit_int_const(64, 1);
    e.ll_store(rc_word, one);

    // tag = AD_TAG_MUL_CONST
    let tag_ptr = e.struct_field_ptr(node, node_struct.clone(), 1);
    let tag = e.emit_int_const(32, LLStruct::AD_TAG_MUL_CONST);
    e.ll_store(tag_ptr, tag);

    // coeff
    let coeff_ptr = e.struct_field_ptr(node, node_struct.clone(), 2);
    e.ll_store(coeff_ptr, ll_coeff);

    // value (child)
    let val_ptr = e.struct_field_ptr(node, node_struct.clone(), 3);
    e.ll_store(val_ptr, ll_var);

    // da, db, dc = zero
    let zero_field = make_field_zero(e);
    let da_ptr = e.struct_field_ptr(node, node_struct.clone(), 4);
    e.ll_store(da_ptr, zero_field);
    let db_ptr = e.struct_field_ptr(node, node_struct.clone(), 5);
    e.ll_store(db_ptr, zero_field);
    let dc_ptr = e.struct_field_ptr(node, node_struct, 6);
    e.ll_store(dc_ptr, zero_field);

    val_map.insert(result, node);
}

/// RC bump for AD nodes: load RC, add n, store.
fn lower_ad_rc_bump(
    e: &mut LLBlockEmitter<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    n: usize,
    value: ValueId,
) {
    let ll_node = val_map[&value];
    let base = LLStruct::ad_node_base();
    let hdr = e.struct_field_ptr(ll_node, base, 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    modify_rc(e, rc_ptr, n as i64);
}

/// RC drop for AD nodes: call __ad_drop.
fn lower_ad_rc_drop(
    e: &mut LLBlockEmitter<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    value: ValueId,
    ad_fns: &mut AdFunctions,
) {
    let ll_node = val_map[&value];
    let drop_fn = ad_fns.get_drop_fn(e.ssa);
    e.call(drop_fn, vec![ll_node], 0);
}

/// Construct a zero field element as a struct value.
fn make_field_zero(e: &mut LLBlockEmitter<'_>) -> ValueId {
    let z = e.emit_int_const(64, 0);
    let cells = vec![z; e.field().storage_cells()];
    e.mk_struct(LLStruct::field_elem(e.field()), cells)
}

// =============================================================================
// AD generated function bodies
// =============================================================================

/// Generate all AD dispatch function bodies.
fn generate_all_ad_functions(llssa: &mut LLSSA, ad_fns: &AdFunctions) {
    if let Some(bumps) = &ad_fns.bumps {
        for matrix in [DMatrix::A, DMatrix::B, DMatrix::C] {
            let id = bumps.get(matrix);
            let func = generate_ad_bump_function(llssa, matrix);
            llssa.put_function(id, func);
        }
    }

    if let Some(drop_id) = ad_fns.ad_drop {
        let bumps = ad_fns.bumps.as_ref().expect(
            "ICE: ad_drop allocated without bump functions. \
             This is a bug in AdFunctions — get_drop_fn must call ensure_bumps.",
        );
        let func = generate_ad_drop_function(llssa, bumps, drop_id);
        llssa.put_function(drop_id, func);
    }
}

/// Generate __ad_bump_d{a,b,c}(node: Ptr, amount: FieldElem):
///
/// Reads the tag from the node, then:
///   CONST:     ad_write_const(matrix, node.value, amount)
///   WITNESS:   ad_write_witness(matrix, node.index, amount)
///   SUM:       node.d{a,b,c} += amount  (field add)
///   MUL_CONST: node.d{a,b,c} += amount  (field add)
fn generate_ad_bump_function(llssa: &mut LLSSA, matrix: DMatrix) -> LLFunction {
    let name = match matrix {
        DMatrix::A => "__ad_bump_da",
        DMatrix::B => "__ad_bump_db",
        DMatrix::C => "__ad_bump_dc",
    };
    let d_field: usize = match matrix {
        DMatrix::A => 4,
        DMatrix::B => 5,
        DMatrix::C => 6,
    };

    let mut func = new_ll_function(llssa, name.to_string());
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let node = e.add_parameter(LLType::Ptr);
    let amount_type = LLType::Struct(LLStruct::field_elem(e.field()));
    let amount = e.add_parameter(amount_type);

    let tag_ptr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 1);
    let tag = e.ll_load(tag_ptr, LLType::i32());

    // CONST?
    let const_tag = e.emit_int_const(32, LLStruct::AD_TAG_CONST);
    let is_const = e.int_eq(tag, const_tag);
    e.build_if_else(
        is_const,
        vec![],
        |e| {
            // CONST: write to output matrix directly
            let val_ptr = e.struct_field_ptr(node, LLStruct::ad_const_node(e.field()), 2);
            let const_val = e.ll_load(val_ptr, LLType::Struct(LLStruct::field_elem(e.field())));
            e.ad_write_const(matrix, const_val, amount);
            vec![]
        },
        |e| {
            // Not CONST — check WITNESS
            let tag_ptr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 1);
            let tag = e.ll_load(tag_ptr, LLType::i32());
            let wit_tag = e.emit_int_const(32, LLStruct::AD_TAG_WITNESS);
            let is_wit = e.int_eq(tag, wit_tag);
            e.build_if_else(
                is_wit,
                vec![],
                |e| {
                    // WITNESS: write to output matrix at witness index
                    let idx_ptr = e.struct_field_ptr(node, LLStruct::ad_witness_node(), 2);
                    let index64 = e.ll_load(idx_ptr, LLType::i64());
                    let index32 = e.truncate(index64, 32);
                    e.ad_write_witness(matrix, index32, amount);
                    vec![]
                },
                |e| {
                    // SUM or MUL_CONST: accumulate into node.d{a,b,c}
                    let tag_ptr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 1);
                    let tag = e.ll_load(tag_ptr, LLType::i32());
                    let sum_tag = e.emit_int_const(32, LLStruct::AD_TAG_SUM);
                    let is_sum = e.int_eq(tag, sum_tag);
                    e.build_if_else(
                        is_sum,
                        vec![],
                        |e| {
                            // SUM node
                            let d_ptr =
                                e.struct_field_ptr(node, LLStruct::ad_sum_node(e.field()), d_field);
                            let old_d =
                                e.ll_load(d_ptr, LLType::Struct(LLStruct::field_elem(e.field())));
                            let new_d = e.field_arith(FieldArithOp::Add, old_d, amount);
                            e.ll_store(d_ptr, new_d);
                            vec![]
                        },
                        |e| {
                            // MUL_CONST node
                            let d_ptr = e.struct_field_ptr(
                                node,
                                LLStruct::ad_mul_const_node(e.field()),
                                d_field,
                            );
                            let old_d =
                                e.ll_load(d_ptr, LLType::Struct(LLStruct::field_elem(e.field())));
                            let new_d = e.field_arith(FieldArithOp::Add, old_d, amount);
                            e.ll_store(d_ptr, new_d);
                            vec![]
                        },
                    );
                    vec![]
                },
            );
            vec![]
        },
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

/// Generate __ad_drop(node: Ptr):
///
/// Decrements RC. If RC hits zero, dispatches on tag:
///   CONST/WITNESS: free
///   SUM: propagate da/db/dc to children, drop children, free
///   MUL_CONST: propagate da*coeff/db*coeff/dc*coeff to child, drop child, free
fn generate_ad_drop_function(
    llssa: &mut LLSSA,
    bumps: &AdBumpIds,
    ad_drop_id: FunctionId,
) -> LLFunction {
    let mut func = new_ll_function(llssa, "__ad_drop".to_string());
    let entry = func.get_entry_id();

    let field_type = LLType::Struct(LLStruct::field_elem(llssa.field()));

    let bump_da = bumps.da;
    let bump_db = bumps.db;
    let bump_dc = bumps.dc;

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let node = e.add_parameter(LLType::Ptr);

    // Decrement RC
    let rc_hdr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 0);
    let rc_ptr = e.struct_field_ptr(rc_hdr, LLStruct::rc_header(), 0);
    let new_rc = modify_rc(&mut e, rc_ptr, -1);

    // If RC hit zero, dispatch on tag and tear down
    let zero = e.emit_int_const(64, 0);
    let dead = e.int_eq(new_rc, zero);
    e.build_if_else(
        dead,
        vec![],
        |e| {
            // Read tag
            let tag_ptr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 1);
            let tag = e.ll_load(tag_ptr, LLType::i32());

            // CONST or WITNESS (tag < 2) → just free
            let two = e.emit_int_const(32, 2);
            let is_simple = e.int_ult(tag, two);
            e.build_if_else(
                is_simple,
                vec![],
                |e| {
                    e.free(node);
                    vec![]
                },
                |e| {
                    // SUM or MUL_CONST
                    let tag_ptr = e.struct_field_ptr(node, LLStruct::ad_node_base(), 1);
                    let tag = e.ll_load(tag_ptr, LLType::i32());
                    let sum_tag = e.emit_int_const(32, LLStruct::AD_TAG_SUM);
                    let is_sum = e.int_eq(tag, sum_tag);
                    e.build_if_else(
                        is_sum,
                        vec![],
                        |e| {
                            // SUM: propagate da/db/dc to both children
                            let sum = LLStruct::ad_sum_node(e.field());
                            let a_ptr = e.struct_field_ptr(node, sum.clone(), 2);
                            let a = e.ll_load(a_ptr, LLType::Ptr);
                            let b_ptr = e.struct_field_ptr(node, sum.clone(), 3);
                            let b = e.ll_load(b_ptr, LLType::Ptr);

                            let da_ptr = e.struct_field_ptr(node, sum.clone(), 4);
                            let da = e.ll_load(da_ptr, field_type.clone());
                            let db_ptr = e.struct_field_ptr(node, sum.clone(), 5);
                            let db = e.ll_load(db_ptr, field_type.clone());
                            let dc_ptr = e.struct_field_ptr(node, sum, 6);
                            let dc = e.ll_load(dc_ptr, field_type.clone());

                            e.call(bump_da, vec![a, da], 0);
                            e.call(bump_db, vec![a, db], 0);
                            e.call(bump_dc, vec![a, dc], 0);
                            e.call(bump_da, vec![b, da], 0);
                            e.call(bump_db, vec![b, db], 0);
                            e.call(bump_dc, vec![b, dc], 0);
                            e.call(ad_drop_id, vec![a], 0);
                            e.call(ad_drop_id, vec![b], 0);
                            e.free(node);
                            vec![]
                        },
                        |e| {
                            // MUL_CONST: scale sensitivities by coeff, propagate
                            let mul = LLStruct::ad_mul_const_node(e.field());
                            let coeff_ptr = e.struct_field_ptr(node, mul.clone(), 2);
                            let coeff = e.ll_load(coeff_ptr, field_type.clone());
                            let val_ptr = e.struct_field_ptr(node, mul.clone(), 3);
                            let child = e.ll_load(val_ptr, LLType::Ptr);

                            let da_ptr = e.struct_field_ptr(node, mul.clone(), 4);
                            let da = e.ll_load(da_ptr, field_type.clone());
                            let db_ptr = e.struct_field_ptr(node, mul.clone(), 5);
                            let db = e.ll_load(db_ptr, field_type.clone());
                            let dc_ptr = e.struct_field_ptr(node, mul, 6);
                            let dc = e.ll_load(dc_ptr, field_type.clone());

                            let scaled_da = e.field_arith(FieldArithOp::Mul, da, coeff);
                            let scaled_db = e.field_arith(FieldArithOp::Mul, db, coeff);
                            let scaled_dc = e.field_arith(FieldArithOp::Mul, dc, coeff);

                            e.call(bump_da, vec![child, scaled_da], 0);
                            e.call(bump_db, vec![child, scaled_db], 0);
                            e.call(bump_dc, vec![child, scaled_dc], 0);
                            e.call(ad_drop_id, vec![child], 0);
                            e.free(node);
                            vec![]
                        },
                    );
                    vec![]
                },
            );
            vec![]
        },
        |_| vec![],
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

// =============================================================================
// Drop function generation
// =============================================================================

/// Generate all drop function bodies after user functions are lowered.
fn generate_all_drop_functions(llssa: &mut LLSSA, drop_fns: &[DropFnEntry]) {
    for entry in drop_fns {
        let func = match &entry.ty.expr {
            HLTypeExpr::Array(..) | HLTypeExpr::Slice(..) => {
                generate_drop_function_for_array(llssa, &entry.ty, drop_fns)
            }
            HLTypeExpr::Tuple(_) => ice_non_elided_tuple(),
            HLTypeExpr::Ref(inner) => {
                generate_drop_function_for_ref(llssa, inner, &entry.ty, drop_fns)
            }
            // WitnessOf points to ad_drop, whose body is generated by generate_all_ad_functions
            HLTypeExpr::WitnessOf(_) => continue,
            other => ice!("No drop function generator for type: {:?}", other),
        };
        llssa.put_function(entry.fn_id, func);
    }
}

fn needs_drop(expr: &HLTypeExpr) -> bool {
    matches!(
        expr,
        HLTypeExpr::Array(..)
            | HLTypeExpr::Slice(..)
            | HLTypeExpr::WitnessOf(..)
            | HLTypeExpr::Ref(..)
    )
}

/// Generate a drop function for an array type.
///
/// Pseudocode:
///   fn drop(ptr):
///     rc = --ptr.header.rc
///     if rc == 0:
///       for i in 0..count:        // only if elements are RC'd
///         drop(ptr.data[i])
///       free(ptr)
///     return
fn generate_drop_function_for_array(
    llssa: &mut LLSSA,
    ty: &HLType,
    drop_fns: &[DropFnEntry],
) -> LLFunction {
    let et = sequence_elem_type(ty);
    let rc_struct = sequence_rc_struct(ty, llssa.field());
    let es = elem_struct(et, llssa.field());
    let elem_is_rc = needs_drop(&et.expr);

    let mut func = new_ll_function(llssa, format!("drop_{}", ty));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);

    let ptr = e.add_parameter(LLType::Ptr);

    // Decrement RC
    let hdr = e.struct_field_ptr(ptr, rc_struct.clone(), 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    let new_rc = modify_rc(&mut e, rc_ptr, -1);

    // If RC hit zero, drop inner elements and free
    let zero = e.emit_int_const(64, 0);
    let dead = e.int_eq(new_rc, zero);
    e.build_if_else(
        dead,
        vec![],
        |e| {
            if elem_is_rc {
                let inner_drop_fn = drop_fns
                    .iter()
                    .find(|entry| entry.ty == *et)
                    .expect("inner drop fn should exist")
                    .fn_id;

                let len = sequence_len_value(e, ptr, ty);
                let data = sequence_data_ptr(e, ptr, ty);
                e.build_counted_loop(len, vec![], |e, i_val, _| {
                    let elem_ptr = e.array_elem_ptr(data, es.clone(), i_val);
                    let elem_val = e.ll_load(elem_ptr, LLType::Ptr);
                    e.call(inner_drop_fn, vec![elem_val], 0);
                    vec![]
                });
            }
            e.free(ptr);
            vec![]
        },
        |_| vec![],
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

/// Generate a drop function for a Ref<T> cell.
///
/// Pseudocode:
///   fn drop(ptr):
///     rc = --ptr.header.rc
///     if rc == 0:
///       if inner_needs_drop:
///         inner = ptr.inner
///         if inner != null:
///           drop_inner(inner)
///       free(ptr)
///     return
fn generate_drop_function_for_ref(
    llssa: &mut LLSSA,
    inner_type: &HLType,
    ty: &HLType,
    drop_fns: &[DropFnEntry],
) -> LLFunction {
    let rc_struct = rc_ref_cell_struct(inner_type, llssa.field());
    let inner_is_rc = needs_drop(&inner_type.expr);

    let mut func = new_ll_function(llssa, format!("drop_{}", ty));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let ptr = e.add_parameter(LLType::Ptr);

    let hdr = e.struct_field_ptr(ptr, rc_struct.clone(), 0);
    let rc_ptr = e.struct_field_ptr(hdr, LLStruct::rc_header(), 0);
    let new_rc = modify_rc(&mut e, rc_ptr, -1);

    let zero = e.emit_int_const(64, 0);
    let dead = e.int_eq(new_rc, zero);
    e.build_if_else(
        dead,
        vec![],
        |e| {
            if inner_is_rc {
                let inner_drop_fn = drop_fns
                    .iter()
                    .find(|entry| entry.ty == *inner_type)
                    .expect("inner drop fn should exist for ref")
                    .fn_id;

                let slot = e.struct_field_ptr(ptr, rc_struct.clone(), 1);
                let inner_val = e.ll_load(slot, LLType::Ptr);
                let null = e.emit_nullptr_const();
                let is_null = e.int_eq(inner_val, null);
                e.build_if_else(
                    is_null,
                    vec![],
                    |_| vec![],
                    |be| {
                        be.call(inner_drop_fn, vec![inner_val], 0);
                        vec![]
                    },
                );
            }
            e.free(ptr);
            vec![]
        },
        |_| vec![],
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

// =============================================================================
// Terminator lowering
// =============================================================================

fn lower_terminator(
    terminator: &Terminator,
    e: &mut LLBlockEditor<'_>,
    val_map: &HashMap<ValueId, ValueId>,
    block_map: &HashMap<BlockId, BlockId>,
    fn_type_info: &FunctionTypeInfo,
    return_types: &[HLType],
) {
    match terminator {
        Terminator::Jmp(target, args) => {
            let ll_target = block_map[target];
            let ll_args: Vec<ValueId> = args.iter().map(|a| val_map[a]).collect();
            e.terminate_jmp(ll_target, ll_args);
        }
        Terminator::JmpIf(cond, then_target, else_target) => {
            let ll_cond = val_map[cond];
            let ll_then = block_map[then_target];
            let ll_else = block_map[else_target];
            e.terminate_jmp_if(ll_cond, ll_then, ll_else);
        }
        Terminator::Return(values) => {
            assert_eq!(
                values.len(),
                return_types.len(),
                "Return terminator has {} values but function declares {} returns",
                values.len(),
                return_types.len()
            );
            let ll_values: Vec<ValueId> = values
                .iter()
                .zip(return_types.iter())
                .map(|(v, expected_type)| {
                    let actual_type = fn_type_info.get_value_type(*v);
                    assert_eq!(
                        actual_type, expected_type,
                        "Return type mismatch: value {:?} has type {}, but function declares {}",
                        v, actual_type, expected_type
                    );
                    val_map[v]
                })
                .collect();
            e.terminate_return(ll_values);
        }
    }
}

// =============================================================================
// Lookup generated function bodies
// =============================================================================

/// Generate all lookup helper function bodies that were registered during
/// per-function lowering.
fn generate_all_lookup_functions(
    llssa: &mut LLSSA,
    lookup_fns: &LookupFunctions,
    layout: Option<(WitnessLayout, ConstraintsLayout)>,
    ad_fns: &mut AdFunctions,
) {
    for (bits, id) in &lookup_fns.rngchk {
        let table_idx_global = lookup_fns
            .rngchk_table_idx_globals
            .get(bits)
            .copied()
            .expect("rangecheck helper registered without internal table-id global");
        let func = generate_rngchk_function(llssa, *bits, table_idx_global);
        llssa.put_function(*id, func);
    }

    for (bits, id) in &lookup_fns.spread {
        let table_idx_global = lookup_fns
            .spread_table_idx_globals
            .get(bits)
            .copied()
            .expect("spread helper registered without internal table-id global");
        let func = generate_spread_lookup_function(llssa, *bits, table_idx_global);
        llssa.put_function(*id, func);
    }

    for (size, id) in &lookup_fns.pow2 {
        let table_idx_global = lookup_fns
            .pow2_table_idx_globals
            .get(size)
            .copied()
            .expect("pow2 helper registered without internal table-id global");
        let func = generate_pow2_lookup_function(llssa, *size, table_idx_global);
        llssa.put_function(*id, func);
    }

    for entry in &lookup_fns.array {
        let func = generate_array_lookup_function(llssa, &entry.ty);
        llssa.put_function(entry.fn_id, func);
    }

    for (bits, call_id) in &lookup_fns.drngchk_call {
        let inv_cnst_off_global = lookup_fns
            .drngchk_inv_cnst_off_globals
            .get(bits)
            .copied()
            .expect("AD rangecheck helper registered without internal offset global");
        let logup =
            AdLogup::new(layout.expect("R1CS layout required to generate AD rangecheck helper"));
        let bump_db_id = ad_fns.get_bump_fn(DMatrix::B, llssa);
        let bump_dc_id = ad_fns.get_bump_fn(DMatrix::C, llssa);
        let call_fn = generate_drngchk_ad_call(
            llssa,
            *bits,
            inv_cnst_off_global,
            logup,
            bump_db_id,
            bump_dc_id,
        );
        llssa.put_function(*call_id, call_fn);
    }

    for (bits, call_id) in &lookup_fns.dspread_call {
        let inv_cnst_off_global = lookup_fns
            .dspread_inv_cnst_off_globals
            .get(bits)
            .copied()
            .expect("AD spread helper registered without internal offset global");
        let logup =
            AdLogup::new(layout.expect("R1CS layout required to generate AD spread helper"));
        let bump_da_id = ad_fns.get_bump_fn(DMatrix::A, llssa);
        let bump_db_id = ad_fns.get_bump_fn(DMatrix::B, llssa);
        let bump_dc_id = ad_fns.get_bump_fn(DMatrix::C, llssa);
        let call_fn = generate_dspread_ad_call(
            llssa,
            *bits,
            inv_cnst_off_global,
            logup,
            bump_da_id,
            bump_db_id,
            bump_dc_id,
        );
        llssa.put_function(*call_id, call_fn);
    }

    for (size, call_id) in &lookup_fns.dpow2_call {
        let inv_cnst_off_global = lookup_fns
            .dpow2_inv_cnst_off_globals
            .get(size)
            .copied()
            .expect("AD pow2 helper registered without internal offset global");
        let logup = AdLogup::new(layout.expect("R1CS layout required to generate AD pow2 helper"));
        let bump_da_id = ad_fns.get_bump_fn(DMatrix::A, llssa);
        let bump_db_id = ad_fns.get_bump_fn(DMatrix::B, llssa);
        let bump_dc_id = ad_fns.get_bump_fn(DMatrix::C, llssa);
        let call_fn = generate_dpow2_ad_call(
            llssa,
            *size,
            inv_cnst_off_global,
            logup,
            bump_da_id,
            bump_db_id,
            bump_dc_id,
        );
        llssa.put_function(*call_id, call_fn);
    }

    for entry in &lookup_fns.darray_call {
        let logup =
            AdLogup::new(layout.expect("R1CS layout required to generate AD array lookup helper"));
        let bump_db_id = ad_fns.get_bump_fn(DMatrix::B, llssa);
        let bump_dc_id = ad_fns.get_bump_fn(DMatrix::C, llssa);
        let call_fn = generate_darray_ad_call(llssa, &entry.ty, logup, bump_db_id, bump_dc_id);
        llssa.put_function(entry.fn_id, call_fn);
    }
}

/// The raw little-endian limbs of a Field value, one per cell of [`LLStruct::limbs`].
fn field_limbs(e: &mut LLBlockEmitter<'_>, val: ValueId) -> Vec<ValueId> {
    let limbs = e.field_to_limbs(val);
    (0..e.field().canonical_limbs())
        .map(|index| e.extract_field(limbs, LLStruct::limbs(e.field()), index))
        .collect()
}

/// Assert that `ok` is true.
fn assert(e: &mut LLBlockEmitter<'_>, ok: ValueId) {
    e.build_if_else(
        ok,
        vec![],
        |_ok_e| vec![],
        |bad_e| {
            bad_e.trap();
            vec![]
        },
    );
}

/// Build a Field whose low limb is `lo` and upper limbs are zero.
fn u64_as_field(e: &mut LLBlockEmitter<'_>, lo: ValueId) -> ValueId {
    let zero = e.emit_int_const(64, 0);
    let mut cells = vec![zero; e.field().canonical_limbs()];
    cells[0] = lo;
    let limbs = e.mk_struct(LLStruct::limbs(e.field()), cells);
    e.field_from_limbs(limbs)
}

/// Negate a Field as `0 - value`.
fn field_neg_via_sub(e: &mut LLBlockEmitter<'_>, value: ValueId) -> ValueId {
    let zero_i64 = e.emit_int_const(64, 0);
    let zero_field = u64_as_field(e, zero_i64);
    e.field_arith(FieldArithOp::Sub, zero_field, value)
}

/// Emit: `bump_u64_at(cursor, delta)` — advance the cursor stored at
/// `cursor_slot_ptr` by one Field, writing `value` into the low cell of the
/// slot the old cursor pointed at.
fn write_tape_entry_u64(e: &mut LLBlockEmitter<'_>, cursor_field: usize, value_u64: ValueId) {
    let cursor_slot = e.witgen_vm_field_ptr(cursor_field);
    let cursor = e.ll_load(cursor_slot, LLType::Ptr);
    // Store value into low limb via struct_field_ptr.
    let low_ptr = e.struct_field_ptr(cursor, LLStruct::field_elem(e.field()), 0);
    e.ll_store(low_ptr, value_u64);
    // Advance cursor by one Field.
    let one = e.emit_int_const(32, 1);
    let next = e.array_elem_ptr(cursor, LLStruct::field_elem(e.field()), one);
    e.ll_store(cursor_slot, next);
}

fn write_tape_entry_field(e: &mut LLBlockEmitter<'_>, cursor_field: usize, field_val: ValueId) {
    // Same structure as `write_field_cursor` used by Constrain.
    let cursor_slot = e.witgen_vm_field_ptr(cursor_field);
    let cursor = e.ll_load(cursor_slot, LLType::Ptr);
    e.ll_store(cursor, field_val);
    let one = e.emit_int_const(32, 1);
    let next = e.array_elem_ptr(cursor, LLStruct::field_elem(e.field()), one);
    e.ll_store(cursor_slot, next);
}

/// Pointer to the host-visible table metadata slot for runtime `table_idx`.
/// Subsequent field reads go through
/// `struct_field_ptr(slot_ptr, table_info_slot(), TABLE_INFO_*)`.
fn witgen_table_info_ptr(e: &mut LLBlockEmitter<'_>, table_idx: ValueId) -> ValueId {
    let arr_base_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_TABLES_PTR);
    let arr_base = e.ll_load(arr_base_slot, LLType::Ptr);
    e.array_elem_ptr(arr_base, LLStruct::table_info_slot(), table_idx)
}

/// GEP a field within a `TableInfoSlot` (already-pointed-to). Wraps the
/// `struct_field_ptr` boilerplate so call sites read as
/// `table_info_field_ptr(e, slot_ptr, LLStruct::TABLE_INFO_MULTS_BASE)`.
fn table_info_field_ptr(e: &mut LLBlockEmitter<'_>, slot_ptr: ValueId, field: usize) -> ValueId {
    e.struct_field_ptr(slot_ptr, LLStruct::table_info_slot(), field)
}

#[derive(Clone, Copy)]
enum ForwardLookupTableState {
    Global { table_idx_global: usize },
    Array { table_id_ptr: ValueId, table_id_or_sentinel: ValueId },
}

#[derive(Clone, Copy)]
enum LookupTableColumns {
    KeyOnly,
    KeyValue,
    Spread,
    Pow2,
}

#[derive(Clone, Copy)]
struct LookupTableSpec {
    length: usize,
    columns: LookupTableColumns,
}

impl LookupTableSpec {
    fn rangecheck(bits: u8) -> Self {
        Self {
            length: 1usize << bits,
            columns: LookupTableColumns::KeyOnly,
        }
    }

    fn spread(bits: u8) -> Self {
        Self {
            length: 1usize << bits,
            columns: LookupTableColumns::Spread,
        }
    }

    fn pow2(size: u8) -> Self {
        // The AD init body builds each row by doubling a field accumulator, so no _host_ integer
        // caps the row value; what does is the field, and [`MAX_POW2_TABLE_SIZE`] is where that
        // bound is stated. Re-asserted here because this backend must be willing to build every
        // table the lowering is willing to ask for.
        assert!(
            size as usize <= MAX_POW2_TABLE_SIZE,
            "pow2 lookup table supports sizes up to {MAX_POW2_TABLE_SIZE}, got {size}"
        );
        Self {
            length: 1usize << size,
            columns: LookupTableColumns::Pow2,
        }
    }

    fn array(length: usize) -> Self {
        Self {
            length,
            columns: LookupTableColumns::KeyValue,
        }
    }

    fn kind(self) -> TableKind {
        match self.columns {
            LookupTableColumns::KeyOnly => TableKind::RangeCheck,
            LookupTableColumns::KeyValue => TableKind::Array,
            LookupTableColumns::Spread => TableKind::Spread,
            LookupTableColumns::Pow2 => TableKind::Pow2,
        }
    }

    fn witness_slots(self) -> usize {
        match self.columns {
            LookupTableColumns::KeyOnly => self.length,
            LookupTableColumns::KeyValue => 2 * self.length,
            // One folded constraint/witness per entry, like a key-only table.
            LookupTableColumns::Spread | LookupTableColumns::Pow2 => self.length,
        }
    }

    fn constraint_slots(self) -> usize {
        self.witness_slots() + 1
    }

    fn sum_constraint_offset(self) -> usize {
        self.witness_slots()
    }

    /// Whether the table has a value column, which its rows fold in with `β`.
    fn has_value(self) -> bool {
        !matches!(self.columns, LookupTableColumns::KeyOnly)
    }

    fn assert_key_value(self, context: &str) {
        assert!(
            self.has_value(),
            "{} expects a key-value lookup table",
            context
        );
    }
}

fn get_or_init_forward_lookup_table(
    e: &mut LLBlockEmitter<'_>,
    state: ForwardLookupTableState,
    lookup: LookupTableSpec,
    init_table_values: impl FnOnce(&mut LLBlockEmitter<'_>, ValueId),
) -> (ValueId, ValueId) {
    let is_unalloc = match state {
        ForwardLookupTableState::Global { table_idx_global } => {
            let snap_idx_slot = e.global_addr(table_idx_global);
            let snap_idx_plus_one = e.ll_load(snap_idx_slot, LLType::i32());
            let zero_i32 = e.emit_int_const(32, 0);
            e.int_eq(snap_idx_plus_one, zero_i32)
        }
        ForwardLookupTableState::Array {
            table_id_or_sentinel,
            ..
        } => {
            let sentinel = e.emit_int_const(64, u64::MAX);
            e.int_eq(table_id_or_sentinel, sentinel)
        }
    };

    let merge = e.build_if_else(
        is_unalloc,
        vec![LLType::Ptr, LLType::Int(32)],
        |e| {
            let mults_cursor_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_MULTS_CURSOR);
            let mults_base = e.ll_load(mults_cursor_slot, LLType::Ptr);
            let len_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_TABLES_LEN);
            let table_idx = e.ll_load(len_slot, LLType::i32());
            let cap_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_TABLES_CAP);
            let tables_cap = e.ll_load(cap_slot, LLType::i32());
            let has_capacity = e.int_ult(table_idx, tables_cap);
            assert(e, has_capacity);
            let cnst_cursor_slot =
                e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_CURRENT_CNST_TABLES_OFF);
            let inv_cnst_off = e.ll_load(cnst_cursor_slot, LLType::i32());
            let wit_cursor_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_CURRENT_WIT_TABLES_OFF);
            let inv_wit_off = e.ll_load(wit_cursor_slot, LLType::i32());

            let slot_ptr = witgen_table_info_ptr(e, table_idx);
            let one_i32 = e.emit_int_const(32, 1);
            let table_len_i32 = e.emit_int_const(32, lookup.length as u64);
            let table_kind_i32 = e.emit_int_const(32, lookup.kind().code() as u64);
            let table_wit_bump_i32 = e.emit_int_const(32, lookup.witness_slots() as u64);
            let table_cnst_bump_i32 = e.emit_int_const(32, lookup.constraint_slots() as u64);
            let table_info_writes = [
                (LLStruct::TABLE_INFO_MULTS_BASE, mults_base),
                (LLStruct::TABLE_INFO_INV_CNST_OFF, inv_cnst_off),
                (LLStruct::TABLE_INFO_INV_WIT_OFF, inv_wit_off),
                (LLStruct::TABLE_INFO_NUM_INDICES, one_i32),
                (LLStruct::TABLE_INFO_KIND, table_kind_i32),
                (LLStruct::TABLE_INFO_LENGTH, table_len_i32),
            ];
            for (field, value) in table_info_writes {
                let p = table_info_field_ptr(e, slot_ptr, field);
                e.ll_store(p, value);
            }

            init_table_values(e, inv_cnst_off);

            let table_idx_plus_one = e.int_arith(IntArithOp::Add, table_idx, one_i32);
            match state {
                ForwardLookupTableState::Global { table_idx_global } => {
                    let snap_idx_slot = e.global_addr(table_idx_global);
                    e.ll_store(snap_idx_slot, table_idx_plus_one);
                }
                ForwardLookupTableState::Array { table_id_ptr, .. } => {
                    let table_idx_u64 = e.zext(table_idx, 64);
                    e.ll_store(table_id_ptr, table_idx_u64);
                }
            }

            let next_mults =
                e.array_elem_ptr(mults_base, LLStruct::field_elem(e.field()), table_len_i32);
            e.ll_store(mults_cursor_slot, next_mults);
            e.ll_store(len_slot, table_idx_plus_one);
            let next_cnst = e.int_arith(IntArithOp::Add, inv_cnst_off, table_cnst_bump_i32);
            e.ll_store(cnst_cursor_slot, next_cnst);
            let next_wit = e.int_arith(IntArithOp::Add, inv_wit_off, table_wit_bump_i32);
            e.ll_store(wit_cursor_slot, next_wit);

            vec![mults_base, table_idx]
        },
        |e| {
            let table_idx = match state {
                ForwardLookupTableState::Global { table_idx_global } => {
                    let snap_idx_slot = e.global_addr(table_idx_global);
                    let snap_idx_plus_one = e.ll_load(snap_idx_slot, LLType::i32());
                    let one_i32 = e.emit_int_const(32, 1);
                    e.int_arith(IntArithOp::Sub, snap_idx_plus_one, one_i32)
                }
                ForwardLookupTableState::Array {
                    table_id_or_sentinel,
                    ..
                } => e.truncate(table_id_or_sentinel, 32),
            };
            let slot_ptr = witgen_table_info_ptr(e, table_idx);
            let mults_p = table_info_field_ptr(e, slot_ptr, LLStruct::TABLE_INFO_MULTS_BASE);
            let mults_base = e.ll_load(mults_p, LLType::Ptr);
            vec![mults_base, table_idx]
        },
    );

    (merge[0], merge[1])
}

fn emit_forward_lookup_key_entry(
    e: &mut LLBlockEmitter<'_>,
    mults_base: ValueId,
    key_field: ValueId,
    key: ValueId,
    key_high_limbs: &[ValueId],
    flag_u64: ValueId,
    zero_i64: ValueId,
    lookup: LookupTableSpec,
) {
    let flag_zero = e.int_eq(flag_u64, zero_i64);
    e.build_if_else(
        flag_zero,
        vec![],
        |e| {
            write_tape_entry_field(e, LLStruct::WITGEN_VM_LOOKUPS_B, key_field);
            vec![]
        },
        |e| {
            let table_len_i64 = e.emit_int_const(64, lookup.length as u64);
            let in_range = e.int_ult(key, table_len_i64);
            assert(e, in_range);
            for &high in key_high_limbs {
                let ok = e.int_eq(high, zero_i64);
                assert(e, ok);
            }
            let slot_ptr = e.array_elem_ptr(mults_base, LLStruct::field_elem(e.field()), key);
            let low_ptr = e.struct_field_ptr(slot_ptr, LLStruct::field_elem(e.field()), 0);
            let old_low = e.ll_load(low_ptr, LLType::i64());
            let new_low = e.int_add(old_low, flag_u64);
            e.ll_store(low_ptr, new_low);
            write_tape_entry_u64(e, LLStruct::WITGEN_VM_LOOKUPS_B, key);
            vec![]
        },
    );
}

fn emit_forward_key_value_lookup(
    e: &mut LLBlockEmitter<'_>,
    mults_base: ValueId,
    table_idx_i32: ValueId,
    key_field: ValueId,
    key: ValueId,
    key_high_limbs: &[ValueId],
    result_field: ValueId,
    flag_u64: ValueId,
    zero_i64: ValueId,
    lookup: LookupTableSpec,
) {
    lookup.assert_key_value("forward lookup emission");
    let table_id = e.zext(table_idx_i32, 64);

    write_tape_entry_u64(e, LLStruct::WITGEN_VM_LOOKUPS_A, table_id);
    write_tape_entry_field(e, LLStruct::WITGEN_VM_LOOKUPS_B, result_field);
    write_tape_entry_u64(e, LLStruct::WITGEN_VM_LOOKUPS_C, zero_i64);

    write_tape_entry_u64(e, LLStruct::WITGEN_VM_LOOKUPS_A, table_id);
    emit_forward_lookup_key_entry(
        e,
        mults_base,
        key_field,
        key,
        key_high_limbs,
        flag_u64,
        zero_i64,
        lookup,
    );
    write_tape_entry_u64(e, LLStruct::WITGEN_VM_LOOKUPS_C, flag_u64);
}

fn int_to_field(e: &mut LLBlockEmitter<'_>, value: ValueId, bits: usize) -> ValueId {
    ensure_field_sized(e, value, &HLType::int(bits))
}

fn load_pure_lookup_elem_as_field(
    e: &mut LLBlockEmitter<'_>,
    elem_ptr: ValueId,
    elem_type: &HLType,
) -> ValueId {
    match &elem_type.expr {
        HLTypeExpr::Field => e.ll_load(elem_ptr, LLType::Struct(LLStruct::field_elem(e.field()))),
        HLTypeExpr::Int(bits) => {
            let value = e.ll_load(elem_ptr, LLType::Int(*bits as u32));
            int_to_field(e, value, *bits)
        }
        HLTypeExpr::WitnessOf(_) => {
            ice!("Forward array lookup cannot materialize WitnessOf table elements")
        }
        _ => ice!("Unsupported array element type in lookup: {}", elem_type),
    }
}

fn ad_bump_lookup_elem_db(
    e: &mut LLBlockEmitter<'_>,
    elem_ptr: ValueId,
    elem_type: &HLType,
    coeff: ValueId,
    bump_db_fn: FunctionId,
) {
    match &elem_type.expr {
        HLTypeExpr::Field => {
            let value = e.ll_load(elem_ptr, LLType::Struct(LLStruct::field_elem(e.field())));
            e.ad_write_const(DMatrix::B, value, coeff);
        }
        HLTypeExpr::Int(bits) => {
            let value = e.ll_load(elem_ptr, LLType::Int(*bits as u32));
            let value_field = int_to_field(e, value, *bits);
            e.ad_write_const(DMatrix::B, value_field, coeff);
        }
        HLTypeExpr::WitnessOf(inner) => {
            assert!(
                !inner.is_witness_of(),
                "Nested WitnessOf in array lookup element type: {}",
                elem_type
            );
            let value = e.ll_load(elem_ptr, LLType::Ptr);
            e.call(bump_db_fn, vec![value, coeff], 0);
        }
        _ => ice!("Unsupported array element type in lookup: {}", elem_type),
    }
}

fn lookup_leaf_count(elem_type: &HLType) -> usize {
    match &elem_type.expr {
        HLTypeExpr::Field | HLTypeExpr::Int(_) | HLTypeExpr::WitnessOf(_) => 1,
        HLTypeExpr::Array(inner, n) => {
            let inner_count = lookup_leaf_count(inner);
            n.checked_mul(inner_count)
                .expect("Array lookup table length overflow")
        }
        HLTypeExpr::Slice(_) => {
            ice!("Array lookup over nested slices is not supported in HLSSA->LLSSA lowering")
        }
        _ => ice!("Unsupported array element type in lookup: {}", elem_type),
    }
}

fn lookup_array_len(array_type: &HLType) -> usize {
    let (elem_type, count) = array_info(array_type);
    count
        .checked_mul(lookup_leaf_count(elem_type))
        .expect("Array lookup table length overflow")
}

fn emit_lookup_leaf_loop(
    e: &mut LLBlockEmitter<'_>,
    array: ValueId,
    array_type: &HLType,
    start_index: ValueId,
    on_leaf: &mut impl FnMut(&mut LLBlockEmitter<'_>, ValueId, &HLType, ValueId),
) -> ValueId {
    let (elem_type, count) = array_info(array_type);
    let rc_struct = rc_seq_struct(elem_type, e.field());
    let data = e.struct_field_ptr(array, rc_struct, SEQ_DATA_FIELD);

    let count = e.emit_int_const(64, count as u64);
    let results = e.build_counted_loop(
        count,
        vec![(start_index, LLType::i64())],
        |e, i_i64, accs| {
            let flat_index = accs[0];
            let elem_ptr = e.array_elem_ptr(data, elem_struct(elem_type, e.field()), i_i64);
            let next_index = match &elem_type.expr {
                HLTypeExpr::Array(..) => {
                    let inner_array = e.ll_load(elem_ptr, LLType::Ptr);
                    emit_lookup_leaf_loop(e, inner_array, elem_type, flat_index, on_leaf)
                }
                HLTypeExpr::Slice(_) => {
                    ice!(
                        "Array lookup over nested slices is not supported in HLSSA->LLSSA lowering"
                    )
                }
                _ => {
                    on_leaf(e, elem_ptr, elem_type, flat_index);
                    let one_i64 = e.emit_int_const(64, 1);
                    e.int_arith(IntArithOp::Add, flat_index, one_i64)
                }
            };
            vec![next_index]
        },
    );
    results[0]
}

fn emit_lookup_table_const_row(
    e: &mut LLBlockEmitter<'_>,
    inv_cnst_off: ValueId,
    elem_field: ValueId,
    i_i64: ValueId,
) {
    let i_i32 = e.truncate(i_i64, 32);
    let two_i32 = e.emit_int_const(32, 2);
    let doubled_i = e.int_arith(IntArithOp::Mul, i_i32, two_i32);
    let table_slot_idx = e.int_arith(IntArithOp::Add, inv_cnst_off, doubled_i);
    let a_base_slot = e.witgen_vm_field_ptr(LLStruct::WITGEN_VM_A_BASE);
    let a_base = e.ll_load(a_base_slot, LLType::Ptr);
    let table_slot = e.array_elem_ptr(a_base, LLStruct::field_elem(e.field()), table_slot_idx);
    e.ll_store(table_slot, elem_field);
}

fn emit_array_lookup_const_rows(
    e: &mut LLBlockEmitter<'_>,
    array: ValueId,
    array_type: &HLType,
    inv_cnst_off: ValueId,
) {
    let zero_i64 = e.emit_int_const(64, 0);
    let _ = emit_lookup_leaf_loop(
        e,
        array,
        array_type,
        zero_i64,
        &mut |e, elem_ptr, leaf_type, i_i64| {
            let elem_field = load_pure_lookup_elem_as_field(e, elem_ptr, leaf_type);
            emit_lookup_table_const_row(e, inv_cnst_off, elem_field, i_i64);
        },
    );
}

fn generate_array_lookup_function(llssa: &mut LLSSA, array_type: &HLType) -> LLFunction {
    let (elem_type, _) = array_info(array_type);
    let lookup = LookupTableSpec::array(lookup_array_len(array_type));
    let rc_struct = rc_seq_struct(elem_type, llssa.field());
    let mut func = new_ll_function(llssa, format!("__array_lookup_{}", array_type));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let array = e.add_parameter(LLType::Ptr);
    let field_type = LLType::Struct(LLStruct::field_elem(e.field()));
    let key_field = e.add_parameter(field_type.clone());
    let result_field = e.add_parameter(field_type.clone());
    let flag_field = e.add_parameter(field_type);

    let key_limbs = field_limbs(&mut e, key_field);
    let flag_limbs = field_limbs(&mut e, flag_field);
    let key = key_limbs[0];
    let flag_u64 = flag_limbs[0];

    let zero_i64 = e.emit_int_const(64, 0);
    for &high in &flag_limbs[1..] {
        let ok = e.int_eq(high, zero_i64);
        assert(&mut e, ok);
    }

    let table_id_ptr = e.struct_field_ptr(array, rc_struct.clone(), 1);
    let table_id_or_sentinel = e.ll_load(table_id_ptr, LLType::i64());
    let (mults_base, table_idx_i32) = get_or_init_forward_lookup_table(
        &mut e,
        ForwardLookupTableState::Array {
            table_id_ptr,
            table_id_or_sentinel,
        },
        lookup,
        |e, inv_cnst_off| {
            emit_array_lookup_const_rows(e, array, array_type, inv_cnst_off);
        },
    );

    emit_forward_key_value_lookup(
        &mut e,
        mults_base,
        table_idx_i32,
        key_field,
        key,
        &key_limbs[1..],
        result_field,
        flag_u64,
        zero_i64,
        lookup,
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

fn generate_spread_lookup_function(
    llssa: &mut LLSSA,
    bits: u8,
    table_idx_global: usize,
) -> LLFunction {
    assert!(
        bits <= 16,
        "Spread lookup helper currently supports bit-widths up to 16, got {}",
        bits
    );
    let lookup = LookupTableSpec::spread(bits);
    let mut func = new_ll_function(llssa, format!("__spread_{}_lookup", bits));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let field_type = LLType::Struct(LLStruct::field_elem(e.field()));
    let key_field = e.add_parameter(field_type.clone());
    let result_field = e.add_parameter(field_type.clone());
    let flag_field = e.add_parameter(field_type);

    let key_limbs = field_limbs(&mut e, key_field);
    let flag_limbs = field_limbs(&mut e, flag_field);
    let key = key_limbs[0];
    let flag_u64 = flag_limbs[0];

    let zero_i64 = e.emit_int_const(64, 0);
    // flag is 0 or 1 by construction; sanity-check its high BigInt limbs.
    // `key`'s high limbs and `key < length` are validated only when
    // `flag != 0` (see post-merge tape emission below), matching the VM's
    // `forward_kv_lookup_emit` shape and `__rngchk_<bits>`.
    for &high in &flag_limbs[1..] {
        let ok = e.int_eq(high, zero_i64);
        assert(&mut e, ok);
    }

    // The folded spread allocation needs no per-entry value dump: each entry's
    // value `spread(i)` is a pure function of its index, so Phase 2 recomputes
    // it directly when filling the single `y·(α-i+β·spread(i))=m` constraint
    // (see `run_phase2` in `vm/src/interpreter.rs`). We only reserve the table
    // region (its footprint comes from `LookupTableSpec::spread`).
    let (mults_base, table_idx_i32) = get_or_init_forward_lookup_table(
        &mut e,
        ForwardLookupTableState::Global { table_idx_global },
        lookup,
        |_, _| {},
    );

    emit_forward_key_value_lookup(
        &mut e,
        mults_base,
        table_idx_i32,
        key_field,
        key,
        &key_limbs[1..],
        result_field,
        flag_u64,
        zero_i64,
        lookup,
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

/// Generate __pow2_<size>_lookup(amount: FieldElem, factor: FieldElem, flag: FieldElem).
///
/// The WASM twin of `pow2_lookup_field` in `vm/src/bytecode.rs`. Like the spread helper it dumps
/// no per-entry values: each row's `2^n` is a pure function of its index, so Phase 2 recomputes
/// it when filling the folded `y·(α-n+β·2^n)=m` constraint. Only the table region is reserved.
fn generate_pow2_lookup_function(
    llssa: &mut LLSSA,
    size: u8,
    table_idx_global: usize,
) -> LLFunction {
    let lookup = LookupTableSpec::pow2(size);
    let mut func = new_ll_function(llssa, format!("__pow2_{}_lookup", size));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let field_type = LLType::Struct(LLStruct::field_elem(e.field()));
    let key_field = e.add_parameter(field_type.clone());
    let result_field = e.add_parameter(field_type.clone());
    let flag_field = e.add_parameter(field_type);

    let key_limbs = field_limbs(&mut e, key_field);
    let flag_limbs = field_limbs(&mut e, flag_field);
    let key = key_limbs[0];
    let flag_u64 = flag_limbs[0];

    let zero_i64 = e.emit_int_const(64, 0);
    for &high in &flag_limbs[1..] {
        let ok = e.int_eq(high, zero_i64);
        assert(&mut e, ok);
    }

    let (mults_base, table_idx_i32) = get_or_init_forward_lookup_table(
        &mut e,
        ForwardLookupTableState::Global { table_idx_global },
        lookup,
        |_, _| {},
    );

    emit_forward_key_value_lookup(
        &mut e,
        mults_base,
        table_idx_i32,
        key_field,
        key,
        &key_limbs[1..],
        result_field,
        flag_u64,
        zero_i64,
        lookup,
    );

    e.terminate_return(vec![]);
    drop(e);

    func
}

/// Generate __rngchk_<bits>(val: FieldElem, flag: FieldElem):
///
/// Emits one entry into the LogUp lookup argument for the `bits`-bit rangecheck
/// table. Extracts the raw low u64 limb of both `val` and `flag`, asserts
/// upper limbs are zero and `val < (1 << bits)`, then lazily allocates a runtime
/// table id for the rangecheck. On first use it appends one `TableInfoSlot`
/// at `tables[tables_len]`, stores that id in the rangecheck sentinel, and
/// bumps the table-region cursors. On every call it bumps the multiplicity
/// slot at `mults_base[key]` and writes `(table_id, key, flag)` into the
/// forward lookup tape.
///
/// Mirrors `rngchk_field` in `vm/src/bytecode.rs`: the table id and multiplicities-base pointer
/// come from runtime cursors, so adding other lookup kinds (which allocate separate table regions
/// before or after this one) doesn't break the rangecheck path.
///
/// Phase 2 — which runs on the host after WASM returns — fixes the raw-u64
/// multiplicity slots into Montgomery form and materializes the per-slot
/// inverses + sum constraint.
fn generate_rngchk_function(llssa: &mut LLSSA, bits: u8, table_idx_global: usize) -> LLFunction {
    let lookup = LookupTableSpec::rangecheck(bits);
    let mut func = new_ll_function(llssa, format!("__rngchk_{}", bits));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let field_type = LLType::Struct(LLStruct::field_elem(e.field()));
    let val = e.add_parameter(field_type.clone());
    let flag = e.add_parameter(field_type);

    // BigInt limbs (Montgomery → BigInt) for index/u64 uses.
    let key_limbs = field_limbs(&mut e, val);
    let flag_limbs = field_limbs(&mut e, flag);
    let flag_u64 = flag_limbs[0];
    let key = key_limbs[0];

    // flag is 0 or 1 by construction; sanity-check its high BigInt limbs.
    let zero_i64 = e.emit_int_const(64, 0);
    for &high in &flag_limbs[1..] {
        let ok = e.int_eq(high, zero_i64);
        assert(&mut e, ok);
    }

    let (mults_base, table_idx_i32) = get_or_init_forward_lookup_table(
        &mut e,
        ForwardLookupTableState::Global { table_idx_global },
        lookup,
        |_, _| {},
    );
    let table_id = e.zext(table_idx_i32, 64);

    write_tape_entry_u64(&mut e, LLStruct::WITGEN_VM_LOOKUPS_A, table_id);
    emit_forward_lookup_key_entry(
        &mut e,
        mults_base,
        val,
        key,
        &key_limbs[1..],
        flag_u64,
        zero_i64,
        lookup,
    );
    write_tape_entry_u64(&mut e, LLStruct::WITGEN_VM_LOOKUPS_C, flag_u64);

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

/// Post-increment `AdCurrentLookupWitOff` by one, returning the old i32 value.
fn ad_next_lookup_wit_off(e: &mut LLBlockEmitter<'_>) -> ValueId {
    let slot = e.ad_vm_field_ptr(LLStruct::AD_VM_CURRENT_LOOKUP_WIT_OFF);
    let idx = e.ll_load(slot, LLType::i32());
    let one = e.emit_int_const(32, 1);
    let next = e.int_add(idx, one);
    e.ll_store(slot, next);
    idx
}

/// Emit SSA to read `ad_coeffs[offset_i32]` via random access (GEP on AdCoeffsBase; no cursor
/// advance). Used when we need a coefficient whose absolute index the R1CS layout determines,
/// independent of the main AD cursor.
fn ad_read_coeff_at_dyn(e: &mut LLBlockEmitter<'_>, offset_i32: ValueId) -> ValueId {
    let base_slot = e.ad_vm_field_ptr(LLStruct::AD_VM_COEFFS_BASE);
    let base = e.ll_load(base_slot, LLType::Ptr);
    let slot = e.array_elem_ptr(base, LLStruct::field_elem(e.field()), offset_i32);
    e.ll_load(slot, LLType::Struct(LLStruct::field_elem(e.field())))
}

/// Where each LogUp repetition sits, for the AD helpers.
///
/// A helper's cursors and snapshots name repetition 0, as the phase-1 table records do, and each
/// repetition's rows and columns are whole strides past those. The multiplicity columns are shared,
/// so every repetition's row bumps the same ones.
#[derive(Clone, Copy)]
struct AdLogup {
    challenges_start: usize,
    lookups_witness_start: usize,
    lookups_constraint_start: usize,
    strides: LogupStrides,
}

impl AdLogup {
    fn new((witness_layout, constraints_layout): (WitnessLayout, ConstraintsLayout)) -> Self {
        Self {
            challenges_start: witness_layout.challenges_start(),
            lookups_witness_start: witness_layout.lookups_data_start(),
            lookups_constraint_start: constraints_layout.lookups_data_start(),
            strides: LogupStrides::new(&witness_layout, &constraints_layout),
        }
    }

    /// None when the layout has no lookups, as on the VM. A lookup on a path the constraint generator
    /// did not execute still gets a helper there, which then bumps nothing.
    fn repetitions(&self) -> std::ops::Range<usize> {
        0..self.strides.repetitions
    }

    fn alpha_column(&self, repetition: usize) -> u64 {
        (self.challenges_start + self.strides.alpha(repetition)) as u64
    }

    /// One past `alpha`. Unchecked against the layout, as an uncalled key-value helper can sit in a
    /// program whose tables have no value column, and [`LogupStrides::beta`] panics on that.
    fn beta_column(&self, repetition: usize) -> u64 {
        self.alpha_column(repetition) + 1
    }

    /// Each repetition's sum-constraint coefficient, given repetition 0's row.
    fn sum_coeffs(&self, e: &mut LLBlockEmitter<'_>, sum_idx: ValueId) -> Vec<ValueId> {
        self.repetitions()
            .map(|repetition| {
                let idx = at_stride(e, sum_idx, repetition, self.strides.constraint_tables);
                ad_read_coeff_at_dyn(e, idx)
            })
            .collect()
    }

    /// Repetition `repetition` of the `lookup` table whose repetition-0 rows start at
    /// `inv_cnst_off` and whose inverse columns start at `inv_wit_off`.
    fn table_repetition(
        &self,
        e: &mut LLBlockEmitter<'_>,
        lookup: LookupTableSpec,
        inv_cnst_off: ValueId,
        inv_wit_off: ValueId,
        repetition: usize,
    ) -> AdTableRepetition {
        let inv_cnst_off = at_stride(e, inv_cnst_off, repetition, self.strides.constraint_tables);
        let inv_wit_off = at_stride(e, inv_wit_off, repetition, self.strides.witness_tables);

        // The sum row sits past the table's per-entry rows.
        let sum_offset_i32 = e.emit_int_const(32, lookup.sum_constraint_offset() as u64);
        let sum_idx = e.int_arith(IntArithOp::Add, inv_cnst_off, sum_offset_i32);
        let inv_sum_coeff = ad_read_coeff_at_dyn(e, sum_idx);
        let alpha = e.emit_int_const(32, self.alpha_column(repetition));
        let beta = lookup
            .has_value()
            .then(|| e.emit_int_const(32, self.beta_column(repetition)));
        AdTableRepetition {
            inv_cnst_off,
            inv_wit_off,
            inv_sum_coeff,
            alpha,
            beta,
        }
    }
}

/// One LogUp repetition of a table region, as [`AdLogup::table_repetition`] places it.
#[derive(Clone, Copy)]
struct AdTableRepetition {
    /// The first per-entry row.
    inv_cnst_off: ValueId,
    /// The first inverse column.
    inv_wit_off: ValueId,
    /// The sum row's coefficient.
    inv_sum_coeff: ValueId,
    alpha: ValueId,
    /// [`None`] for a table without a value column.
    beta: Option<ValueId>,
}

impl AdTableRepetition {
    fn beta(&self) -> ValueId {
        self.beta.expect("a key-value table has a beta")
    }

    /// The sum row's B is the constant one: `out_db[0] += inv_sum_coeff`.
    fn bump_sum_row_b(&self, e: &mut LLBlockEmitter<'_>) {
        let one_i64 = e.emit_int_const(64, 1);
        let one_field = u64_as_field(e, one_i64);
        e.ad_write_const(DMatrix::B, one_field, self.inv_sum_coeff);
    }
}

/// `base` moved `repetition` strides on. Repetition 0 emits nothing, so a one-repetition program's
/// helpers hold exactly the instructions of a single argument.
fn at_stride(
    e: &mut LLBlockEmitter<'_>,
    base: ValueId,
    repetition: usize,
    stride: usize,
) -> ValueId {
    if repetition == 0 {
        return base;
    }
    let distance = e.emit_int_const(32, (repetition * stride) as u64);
    e.int_arith(IntArithOp::Add, base, distance)
}

fn claim_ad_lookup_table_region(
    e: &mut LLBlockEmitter<'_>,
    lookup: LookupTableSpec,
) -> (ValueId, ValueId, ValueId) {
    let cnst_tables_slot = e.ad_vm_field_ptr(LLStruct::AD_VM_CURRENT_CNST_TABLES_OFF);
    let inv_cnst_off = e.ll_load(cnst_tables_slot, LLType::i32());
    let wit_tables_slot = e.ad_vm_field_ptr(LLStruct::AD_VM_CURRENT_WIT_TABLES_OFF);
    let inv_wit_off = e.ll_load(wit_tables_slot, LLType::i32());
    let wit_mults_slot = e.ad_vm_field_ptr(LLStruct::AD_VM_CURRENT_WIT_MULTIPLICITIES_OFF);
    let mults_wit_off = e.ll_load(wit_mults_slot, LLType::i32());

    let cnst_bump = e.emit_int_const(32, lookup.constraint_slots() as u64);
    let next_cnst = e.int_arith(IntArithOp::Add, inv_cnst_off, cnst_bump);
    e.ll_store(cnst_tables_slot, next_cnst);
    let wit_bump = e.emit_int_const(32, lookup.witness_slots() as u64);
    let next_wit = e.int_arith(IntArithOp::Add, inv_wit_off, wit_bump);
    e.ll_store(wit_tables_slot, next_wit);
    let mults_bump = e.emit_int_const(32, lookup.length as u64);
    let next_mults = e.int_arith(IntArithOp::Add, mults_wit_off, mults_bump);
    e.ll_store(wit_mults_slot, next_mults);

    (inv_cnst_off, inv_wit_off, mults_wit_off)
}

fn store_ad_global_snapshot(
    e: &mut LLBlockEmitter<'_>,
    inv_cnst_off_global: usize,
    inv_cnst_off: ValueId,
) {
    let snap_slot = e.global_addr(inv_cnst_off_global);
    let one_i32 = e.emit_int_const(32, 1);
    let snap = e.int_arith(IntArithOp::Add, inv_cnst_off, one_i32);
    e.ll_store(snap_slot, snap);
}

fn emit_key_value_ad_table_row(
    e: &mut LLBlockEmitter<'_>,
    table: AdTableRepetition,
    mults_wit_off: ValueId,
    i_i64: ValueId,
    emit_value_db: impl FnOnce(&mut LLBlockEmitter<'_>, ValueId),
) {
    let i_i32 = e.truncate(i_i64, 32);
    let two_i32 = e.emit_int_const(32, 2);
    let twice_i = e.int_arith(IntArithOp::Mul, i_i32, two_i32);
    let x_cnst_idx = e.int_arith(IntArithOp::Add, table.inv_cnst_off, twice_i);
    let one_i32 = e.emit_int_const(32, 1);
    let y_cnst_idx = e.int_arith(IntArithOp::Add, x_cnst_idx, one_i32);
    let x_coeff = ad_read_coeff_at_dyn(e, x_cnst_idx);
    let y_coeff = ad_read_coeff_at_dyn(e, y_cnst_idx);

    let x_wit_idx = e.int_arith(IntArithOp::Add, table.inv_wit_off, twice_i);
    let y_wit_idx = e.int_arith(IntArithOp::Add, x_wit_idx, one_i32);

    e.ad_write_witness(DMatrix::A, table.beta(), x_coeff);
    emit_value_db(e, x_coeff);
    let neg_x_coeff = field_neg_via_sub(e, x_coeff);
    e.ad_write_witness(DMatrix::C, x_wit_idx, neg_x_coeff);

    e.ad_write_witness(DMatrix::A, y_wit_idx, y_coeff);
    e.ad_write_witness(DMatrix::B, table.alpha, y_coeff);
    let i_field = u64_as_field(e, i_i64);
    let neg_i_field = field_neg_via_sub(e, i_field);
    e.ad_write_const(DMatrix::B, neg_i_field, y_coeff);
    let neg_y_coeff = field_neg_via_sub(e, y_coeff);
    e.ad_write_witness(DMatrix::B, x_wit_idx, neg_y_coeff);

    let mults_idx = e.int_arith(IntArithOp::Add, mults_wit_off, i_i32);
    e.ad_write_witness(DMatrix::C, mults_idx, y_coeff);
    e.ad_write_witness(DMatrix::A, y_wit_idx, table.inv_sum_coeff);
}

fn emit_key_value_ad_lookup_call_body(
    e: &mut LLBlockEmitter<'_>,
    inv_cnst_off: ValueId,
    lookup: LookupTableSpec,
    key_ptr: ValueId,
    result_ptr: ValueId,
    flag_ptr: ValueId,
    logup: AdLogup,
    bump_db_fn: FunctionId,
    bump_dc_fn: FunctionId,
) {
    lookup.assert_key_value("AD lookup call");

    let sum_offset_i32 = e.emit_int_const(32, lookup.sum_constraint_offset() as u64);
    let sum_idx = e.int_arith(IntArithOp::Add, inv_cnst_off, sum_offset_i32);
    let inv_sum_coeffs = logup.sum_coeffs(e, sum_idx);

    let x_wit_off = ad_next_lookup_wit_off(e);
    let y_wit_off = ad_next_lookup_wit_off(e);
    let lookups_wit_start_i32 = e.emit_int_const(32, logup.lookups_witness_start as u64);
    let lookups_cnst_start_i32 = e.emit_int_const(32, logup.lookups_constraint_start as u64);
    let x_n = e.int_arith(IntArithOp::Sub, x_wit_off, lookups_wit_start_i32);
    let x_cnst_idx = e.int_arith(IntArithOp::Add, lookups_cnst_start_i32, x_n);
    let y_n = e.int_arith(IntArithOp::Sub, y_wit_off, lookups_wit_start_i32);
    let y_cnst_idx = e.int_arith(IntArithOp::Add, lookups_cnst_start_i32, y_n);

    let strides = logup.strides;
    for repetition in logup.repetitions() {
        let x_cnst_idx = at_stride(e, x_cnst_idx, repetition, strides.constraint_lookups);
        let y_cnst_idx = at_stride(e, y_cnst_idx, repetition, strides.constraint_lookups);
        let x_coeff = ad_read_coeff_at_dyn(e, x_cnst_idx);
        let y_coeff = ad_read_coeff_at_dyn(e, y_cnst_idx);
        let x_wit_off = at_stride(e, x_wit_off, repetition, strides.witness_lookups);
        let y_wit_off = at_stride(e, y_wit_off, repetition, strides.witness_lookups);

        let logup_alpha_i32 = e.emit_int_const(32, logup.alpha_column(repetition));
        let logup_beta_i32 = e.emit_int_const(32, logup.beta_column(repetition));

        e.ad_write_witness(DMatrix::A, logup_beta_i32, x_coeff);
        e.call(bump_db_fn, vec![result_ptr, x_coeff], 0);
        let neg_x_coeff = field_neg_via_sub(e, x_coeff);
        e.ad_write_witness(DMatrix::C, x_wit_off, neg_x_coeff);

        e.ad_write_witness(DMatrix::A, y_wit_off, y_coeff);
        e.ad_write_witness(DMatrix::B, logup_alpha_i32, y_coeff);
        let neg_y_coeff = field_neg_via_sub(e, y_coeff);
        e.ad_write_witness(DMatrix::B, x_wit_off, neg_y_coeff);
        e.call(bump_db_fn, vec![key_ptr, neg_y_coeff], 0);
        e.call(bump_dc_fn, vec![flag_ptr, y_coeff], 0);
        e.ad_write_witness(DMatrix::C, y_wit_off, inv_sum_coeffs[repetition]);
    }
}

/// Emit the per-element AD bumps that allocate the rangecheck table region.
///
/// Mirrors the first-call branch of `drngchk_field` in `vm/src/bytecode.rs`:
/// snapshots the three table-region cursors out of the AD VM struct, advances
/// them by the rangecheck footprint and, in every LogUp repetition, runs the
/// loop that bumps `out_da`, `out_db`, `out_dc` for each entry plus the
/// post-loop `out_db[0] += inv_sum_coeff`. Stores `inv_cnst_off` in the AD
/// rangecheck sentinel so subsequent calls find the same region. Returns
/// repetition 0's `inv_cnst_off`, which the caller's lookup row reads from.
///
/// Reads the challenge columns from `logup` because they are structural constants of the layout
/// that no runtime allocation moves.
fn emit_rngchk_ad_init_body(
    e: &mut LLBlockEmitter<'_>,
    bits: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
) -> ValueId {
    let lookup = LookupTableSpec::rangecheck(bits);
    let (inv_cnst_off, inv_wit_off, mults_wit_off) = claim_ad_lookup_table_region(e, lookup);
    store_ad_global_snapshot(e, inv_cnst_off_global, inv_cnst_off);

    for repetition in logup.repetitions() {
        let table = logup.table_repetition(e, lookup, inv_cnst_off, inv_wit_off, repetition);

        let length = e.emit_int_const(64, lookup.length as u64);
        e.build_counted_loop(length, vec![], |e, i_i64, _| {
            let i_i32 = e.truncate(i_i64, 32);
            // coeff = ad_coeffs[inv_cnst_off + i] — random access, does NOT
            // advance the main AdCoeffs cursor (reserved for algebraic
            // constraints).
            let coeff_idx = e.int_arith(IntArithOp::Add, table.inv_cnst_off, i_i32);
            let coeff = ad_read_coeff_at_dyn(e, coeff_idx);

            // out_da[inv_wit_off + i] += coeff
            let da_idx = e.int_arith(IntArithOp::Add, table.inv_wit_off, i_i32);
            e.ad_write_witness(DMatrix::A, da_idx, coeff);

            // out_db[α] += coeff
            e.ad_write_witness(DMatrix::B, table.alpha, coeff);

            // out_db[0] += (-i_field) * coeff.
            let i_field = u64_as_field(e, i_i64);
            let neg_i_field = field_neg_via_sub(e, i_field);
            e.ad_write_const(DMatrix::B, neg_i_field, coeff);

            // out_dc[mults_wit_off + i] += coeff
            let dc_idx = e.int_arith(IntArithOp::Add, mults_wit_off, i_i32);
            e.ad_write_witness(DMatrix::C, dc_idx, coeff);

            // Second pass: out_da[inv_wit_off + i] += inv_sum_coeff
            e.ad_write_witness(DMatrix::A, da_idx, table.inv_sum_coeff);

            vec![]
        });

        table.bump_sum_row_b(e);
    }

    inv_cnst_off
}

fn emit_spread_ad_init_body(
    e: &mut LLBlockEmitter<'_>,
    bits: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
) -> ValueId {
    assert!(
        bits <= 16,
        "AD spread lookup helper currently supports bit-widths up to 16, got {}",
        bits
    );
    let lookup = LookupTableSpec::spread(bits);

    // The folded spread allocation is one constraint per entry:
    //   y · (α - i + β·spread(i)) = mᵢ
    // so this mirrors the single-constraint rangecheck AD init
    // (`emit_rngchk_ad_init_body`), with the extra `β·spread(i)` B-term.
    let (inv_cnst_off, inv_wit_off, mults_wit_off) = claim_ad_lookup_table_region(e, lookup);
    store_ad_global_snapshot(e, inv_cnst_off_global, inv_cnst_off);

    for repetition in logup.repetitions() {
        let table = logup.table_repetition(e, lookup, inv_cnst_off, inv_wit_off, repetition);

        let length = e.emit_int_const(64, lookup.length as u64);
        e.build_counted_loop(length, vec![], |e, i_i64, _| {
            let i_i32 = e.truncate(i_i64, 32);
            // coeff = ad_coeffs[inv_cnst_off + i] (random access; no cursor bump).
            let coeff_idx = e.int_arith(IntArithOp::Add, table.inv_cnst_off, i_i32);
            let coeff = ad_read_coeff_at_dyn(e, coeff_idx);

            // A = (y): out_da[inv_wit_off + i] += coeff
            let da_idx = e.int_arith(IntArithOp::Add, table.inv_wit_off, i_i32);
            e.ad_write_witness(DMatrix::A, da_idx, coeff);

            // B = α - i + β·spread(i):
            //   out_db[α] += coeff
            e.ad_write_witness(DMatrix::B, table.alpha, coeff);
            //   out_db[0] += (-i) · coeff
            let i_field = u64_as_field(e, i_i64);
            let neg_i_field = field_neg_via_sub(e, i_field);
            e.ad_write_const(DMatrix::B, neg_i_field, coeff);
            //   out_db[β] += spread(i) · coeff
            let i_key = e.truncate(i_i64, bits as u32);
            let spread = e.spread(i_key, bits as u32, bits as u32 * 2);
            let spread_u64 = if bits as u32 * 2 == 64 {
                spread
            } else {
                e.zext(spread, 64)
            };
            let spread_field = u64_as_field(e, spread_u64);
            let spread_coeff = e.field_arith(FieldArithOp::Mul, spread_field, coeff);
            e.ad_write_witness(DMatrix::B, table.beta(), spread_coeff);

            // C = (m): out_dc[mults_wit_off + i] += coeff
            let dc_idx = e.int_arith(IntArithOp::Add, mults_wit_off, i_i32);
            e.ad_write_witness(DMatrix::C, dc_idx, coeff);

            // Sum constraint: out_da[inv_wit_off + i] += inv_sum_coeff
            e.ad_write_witness(DMatrix::A, da_idx, table.inv_sum_coeff);

            vec![]
        });

        table.bump_sum_row_b(e);
    }

    inv_cnst_off
}

fn emit_pow2_ad_init_body(
    e: &mut LLBlockEmitter<'_>,
    size: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
) -> ValueId {
    let lookup = LookupTableSpec::pow2(size);

    // Folded allocation, one constraint per entry:
    //   y · (α - n + β·2^n) = m_n
    // so this is the spread AD init with `2^n` in the B-term where spread has `spread(n)`.
    let (inv_cnst_off, inv_wit_off, mults_wit_off) = claim_ad_lookup_table_region(e, lookup);
    store_ad_global_snapshot(e, inv_cnst_off_global, inv_cnst_off);

    for repetition in logup.repetitions() {
        let table = logup.table_repetition(e, lookup, inv_cnst_off, inv_wit_off, repetition);

        let length = e.emit_int_const(64, lookup.length as u64);
        // `2^n` is carried from row to row: a `u64` shift would cap the table at 64 rows, and repeated
        // squaring per row would be quadratic. Doubling one accumulator is exact at every row and costs
        // one field add.
        let one_i64_seed = e.emit_int_const(64, 1);
        let pow_seed = u64_as_field(e, one_i64_seed);
        let field_ty = LLType::Struct(LLStruct::field_elem(e.field()));
        e.build_counted_loop(length, vec![(pow_seed, field_ty)], |e, i_i64, accs| {
            let pow_field = accs[0];
            let i_i32 = e.truncate(i_i64, 32);
            let coeff_idx = e.int_arith(IntArithOp::Add, table.inv_cnst_off, i_i32);
            let coeff = ad_read_coeff_at_dyn(e, coeff_idx);

            // A = (y): out_da[inv_wit_off + n] += coeff
            let da_idx = e.int_arith(IntArithOp::Add, table.inv_wit_off, i_i32);
            e.ad_write_witness(DMatrix::A, da_idx, coeff);

            // B = α - n + β·2^n:
            //   out_db[α] += coeff
            e.ad_write_witness(DMatrix::B, table.alpha, coeff);
            //   out_db[0] += (-n) · coeff
            let i_field = u64_as_field(e, i_i64);
            let neg_i_field = field_neg_via_sub(e, i_field);
            e.ad_write_const(DMatrix::B, neg_i_field, coeff);
            //   out_db[β] += 2^n · coeff
            let pow_coeff = e.field_arith(FieldArithOp::Mul, pow_field, coeff);
            e.ad_write_witness(DMatrix::B, table.beta(), pow_coeff);

            // C = (m): out_dc[mults_wit_off + n] += coeff
            let dc_idx = e.int_arith(IntArithOp::Add, mults_wit_off, i_i32);
            e.ad_write_witness(DMatrix::C, dc_idx, coeff);

            // Sum constraint: out_da[inv_wit_off + n] += inv_sum_coeff
            e.ad_write_witness(DMatrix::A, da_idx, table.inv_sum_coeff);

            let next_pow = e.field_arith(FieldArithOp::Add, pow_field, pow_field);
            vec![next_pow]
        });

        table.bump_sum_row_b(e);
    }

    inv_cnst_off
}

fn emit_array_ad_init_body(
    e: &mut LLBlockEmitter<'_>,
    array: ValueId,
    array_type: &HLType,
    bump_db_fn: FunctionId,
    logup: AdLogup,
) -> ValueId {
    let (elem_type, _) = array_info(array_type);
    let lookup = LookupTableSpec::array(lookup_array_len(array_type));
    let rc_struct = rc_seq_struct(elem_type, e.field());

    lookup.assert_key_value("AD table init");

    let (inv_cnst_off, inv_wit_off, mults_wit_off) = claim_ad_lookup_table_region(e, lookup);
    let table_id_ptr = e.struct_field_ptr(array, rc_struct, 1);
    let one_i32 = e.emit_int_const(32, 1);
    let snap = e.int_arith(IntArithOp::Add, inv_cnst_off, one_i32);
    let snap_u64 = e.zext(snap, 64);
    e.ll_store(table_id_ptr, snap_u64);

    for repetition in logup.repetitions() {
        let table = logup.table_repetition(e, lookup, inv_cnst_off, inv_wit_off, repetition);

        let zero_i64 = e.emit_int_const(64, 0);
        let _ = emit_lookup_leaf_loop(
            e,
            array,
            array_type,
            zero_i64,
            &mut |e, elem_ptr, leaf_type, i_i64| {
                emit_key_value_ad_table_row(e, table, mults_wit_off, i_i64, |e, x_coeff| {
                    ad_bump_lookup_elem_db(e, elem_ptr, leaf_type, x_coeff, bump_db_fn)
                });
            },
        );

        table.bump_sum_row_b(e);
    }

    inv_cnst_off
}

fn generate_darray_ad_call(
    llssa: &mut LLSSA,
    array_type: &HLType,
    logup: AdLogup,
    bump_db_fn: FunctionId,
    bump_dc_fn: FunctionId,
) -> LLFunction {
    let (elem_type, _) = array_info(array_type);
    let lookup = LookupTableSpec::array(lookup_array_len(array_type));
    let rc_struct = rc_seq_struct(elem_type, llssa.field());
    let mut func = new_ll_function(llssa, format!("__darray_lookup_{}_ad_call", array_type));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let array = e.add_parameter(LLType::Ptr);
    let key_ptr = e.add_parameter(LLType::Ptr);
    let result_ptr = e.add_parameter(LLType::Ptr);
    let flag_ptr = e.add_parameter(LLType::Ptr);

    let table_id_ptr = e.struct_field_ptr(array, rc_struct, 1);
    let snap = e.ll_load(table_id_ptr, LLType::i64());
    let sentinel = e.emit_int_const(64, u64::MAX);
    let is_unalloc = e.int_eq(snap, sentinel);
    let merge = e.build_if_else(
        is_unalloc,
        vec![LLType::Int(32)],
        |e| {
            let inv_cnst_off = emit_array_ad_init_body(e, array, array_type, bump_db_fn, logup);
            vec![inv_cnst_off]
        },
        |e| {
            let snap_i32 = e.truncate(snap, 32);
            let one_i32 = e.emit_int_const(32, 1);
            let inv_cnst_off = e.int_arith(IntArithOp::Sub, snap_i32, one_i32);
            vec![inv_cnst_off]
        },
    );
    let inv_cnst_off = merge[0];

    emit_key_value_ad_lookup_call_body(
        &mut e,
        inv_cnst_off,
        lookup,
        key_ptr,
        result_ptr,
        flag_ptr,
        logup,
        bump_db_fn,
        bump_dc_fn,
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

fn generate_dpow2_ad_call(
    llssa: &mut LLSSA,
    size: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
    _bump_da_fn: FunctionId,
    bump_db_fn: FunctionId,
    bump_dc_fn: FunctionId,
) -> LLFunction {
    let lookup = LookupTableSpec::pow2(size);
    let mut func = new_ll_function(llssa, format!("__dpow2_{}_ad_call", size));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let key_ptr = e.add_parameter(LLType::Ptr);
    let result_ptr = e.add_parameter(LLType::Ptr);
    let flag_ptr = e.add_parameter(LLType::Ptr);

    let snap_slot = e.global_addr(inv_cnst_off_global);
    let snap = e.ll_load(snap_slot, LLType::i32());
    let zero_i32 = e.emit_int_const(32, 0);
    let is_unalloc = e.int_eq(snap, zero_i32);
    let merge = e.build_if_else(
        is_unalloc,
        vec![LLType::Int(32)],
        |e| {
            let inv_cnst_off = emit_pow2_ad_init_body(e, size, inv_cnst_off_global, logup);
            vec![inv_cnst_off]
        },
        |e| {
            let snap_slot = e.global_addr(inv_cnst_off_global);
            let snap = e.ll_load(snap_slot, LLType::i32());
            let one_i32 = e.emit_int_const(32, 1);
            let inv_cnst_off = e.int_arith(IntArithOp::Sub, snap, one_i32);
            vec![inv_cnst_off]
        },
    );
    let inv_cnst_off = merge[0];

    emit_key_value_ad_lookup_call_body(
        &mut e,
        inv_cnst_off,
        lookup,
        key_ptr,
        result_ptr,
        flag_ptr,
        logup,
        bump_db_fn,
        bump_dc_fn,
    );

    e.terminate_return(vec![]);
    drop(e);

    func
}

fn generate_dspread_ad_call(
    llssa: &mut LLSSA,
    bits: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
    _bump_da_fn: FunctionId,
    bump_db_fn: FunctionId,
    bump_dc_fn: FunctionId,
) -> LLFunction {
    let lookup = LookupTableSpec::spread(bits);
    let mut func = new_ll_function(llssa, format!("__dspread_{}_ad_call", bits));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let key_ptr = e.add_parameter(LLType::Ptr);
    let result_ptr = e.add_parameter(LLType::Ptr);
    let flag_ptr = e.add_parameter(LLType::Ptr);

    let snap_slot = e.global_addr(inv_cnst_off_global);
    let snap = e.ll_load(snap_slot, LLType::i32());
    let zero_i32 = e.emit_int_const(32, 0);
    let is_unalloc = e.int_eq(snap, zero_i32);
    let merge = e.build_if_else(
        is_unalloc,
        vec![LLType::Int(32)],
        |e| {
            let inv_cnst_off = emit_spread_ad_init_body(e, bits, inv_cnst_off_global, logup);
            vec![inv_cnst_off]
        },
        |e| {
            let snap_slot = e.global_addr(inv_cnst_off_global);
            let snap = e.ll_load(snap_slot, LLType::i32());
            let one_i32 = e.emit_int_const(32, 1);
            let inv_cnst_off = e.int_arith(IntArithOp::Sub, snap, one_i32);
            vec![inv_cnst_off]
        },
    );
    let inv_cnst_off = merge[0];

    emit_key_value_ad_lookup_call_body(
        &mut e,
        inv_cnst_off,
        lookup,
        key_ptr,
        result_ptr,
        flag_ptr,
        logup,
        bump_db_fn,
        bump_dc_fn,
    );

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

/// Generate __drngchk_<bits>_ad_call(val: AdNode*, flag: AdNode*):
///
/// On first call (private zero-initialized helper state is 0) allocates the rangecheck table region
/// from the AD VM cursors and runs the per-element init bumps. On every call (first and subsequent)
/// does the per-lookup AD work: reads `inv_sum_coeff` and `inv_coeff`, allocates the next
/// lookup-witness offset via `AdCurrentLookupWitOff`, and bumps:
///   out_dc[inv_wit_off] += inv_sum_coeff
///   out_da[inv_wit_off] += inv_coeff
///   out_db[logup_challenge_off] += inv_coeff
///   val.bump_db(-inv_coeff)
///   flag.bump_dc(inv_coeff)
/// in every LogUp repetition.
///
/// Matches `drngchk_field` in `vm/src/bytecode.rs` end-to-end. The init branch reads the table
/// region's start from runtime cursors; no `tables_data_start` constant is baked in.
fn generate_drngchk_ad_call(
    llssa: &mut LLSSA,
    bits: u8,
    inv_cnst_off_global: usize,
    logup: AdLogup,
    bump_db_fn: FunctionId,
    bump_dc_fn: FunctionId,
) -> LLFunction {
    let lookup = LookupTableSpec::rangecheck(bits);
    let mut func = new_ll_function(llssa, format!("__drngchk_{}_ad_call", bits));
    let entry = func.get_entry_id();

    let mut e = new_helper_block_emitter(&mut func, llssa, entry);
    let val_ptr = e.add_parameter(LLType::Ptr);
    let flag_ptr = e.add_parameter(LLType::Ptr);

    // First-use check: the helper's private zero-initialized global stores `inv_cnst_off + 1`. Zero
    // means "unallocated".
    let snap_slot = e.global_addr(inv_cnst_off_global);
    let snap = e.ll_load(snap_slot, LLType::i32());
    let zero_i32 = e.emit_int_const(32, 0);
    let is_unalloc = e.int_eq(snap, zero_i32);
    let merge = e.build_if_else(
        is_unalloc,
        vec![LLType::Int(32)],
        |e| {
            let inv_cnst_off = emit_rngchk_ad_init_body(e, bits, inv_cnst_off_global, logup);
            vec![inv_cnst_off]
        },
        |e| {
            // Table already allocated — just reload the snapshot.
            let snap_slot = e.global_addr(inv_cnst_off_global);
            let snap = e.ll_load(snap_slot, LLType::i32());
            let one_i32 = e.emit_int_const(32, 1);
            let inv_cnst_off = e.int_arith(IntArithOp::Sub, snap, one_i32);
            vec![inv_cnst_off]
        },
    );
    let inv_cnst_off = merge[0];

    // inv_sum_coeff = ad_coeffs[inv_cnst_off + sum_constraint_offset]
    let sum_offset_i32 = e.emit_int_const(32, lookup.sum_constraint_offset() as u64);
    let sum_idx = e.int_arith(IntArithOp::Add, inv_cnst_off, sum_offset_i32);
    let inv_sum_coeffs = logup.sum_coeffs(&mut e, sum_idx);

    let inv_wit_off = ad_next_lookup_wit_off(&mut e);

    // inv_coeff = ad_coeffs[lookups_cnst_start + (inv_wit_off - lookups_wit_start)]
    //
    // Random-access; the main AdCoeffs cursor is for the algebraic
    // constraints, so it is _not_ correct to advance it here. The
    // lookups-section start offsets are layout-structural (a Lookup
    // section is one contiguous slab whose start is fixed by the layout),
    // not table-allocation dynamic, so they can stay as constants.
    let lookups_wit_start_i32 = e.emit_int_const(32, logup.lookups_witness_start as u64);
    let lookups_cnst_start_i32 = e.emit_int_const(32, logup.lookups_constraint_start as u64);
    let n = e.int_arith(IntArithOp::Sub, inv_wit_off, lookups_wit_start_i32);
    let cnst_idx = e.int_arith(IntArithOp::Add, lookups_cnst_start_i32, n);

    let strides = logup.strides;
    for repetition in logup.repetitions() {
        let cnst_idx = at_stride(&mut e, cnst_idx, repetition, strides.constraint_lookups);
        let inv_coeff = ad_read_coeff_at_dyn(&mut e, cnst_idx);
        let inv_wit_off = at_stride(&mut e, inv_wit_off, repetition, strides.witness_lookups);

        e.ad_write_witness(DMatrix::C, inv_wit_off, inv_sum_coeffs[repetition]);
        e.ad_write_witness(DMatrix::A, inv_wit_off, inv_coeff);
        let logup_ch_i32 = e.emit_int_const(32, logup.alpha_column(repetition));
        e.ad_write_witness(DMatrix::B, logup_ch_i32, inv_coeff);

        // val.bump_db(-inv_coeff) — `0 - inv_coeff` via the Sub runtime
        // helper, matching the lowering of FieldArithOp::Sub.
        let zero_i64 = e.emit_int_const(64, 0);
        let zero_field = u64_as_field(&mut e, zero_i64);
        let neg_inv = e.field_arith(FieldArithOp::Sub, zero_field, inv_coeff);
        e.call(bump_db_fn, vec![val_ptr, neg_inv], 0);

        // flag.bump_dc(inv_coeff)
        e.call(bump_dc_fn, vec![flag_ptr, inv_coeff], 0);
    }

    e.terminate_return(vec![]);
    // LLBlockEmitter writes its block back and releases the `func` borrow in Drop.
    drop(e);

    func
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::ssa::{DefaultSSAAnnotator, llssa::builder::LLSSABuilder};
    use mavros_int_semantics::IntBits;

    /// Exercise the backend backstop directly, without the earlier guard-insertion passes.
    /// Noir corpus cases cover that full pipeline separately.
    #[test]
    fn indexed_accesses_trap_in_wasm_before_pointer_arithmetic() {
        use crate::compiler::{
            analysis::types::Types,
            codegen::llssa_to_llvm::{LLVMCodeGen, WasmCompileOpts},
            ssa::hlssa::{
                CastTarget, SequenceTargetType,
                builder::{HLEmitter, HLSSABuilder},
            },
        };
        use mavros_wasm_layout::{WITGEN_INPUTS_PTR_OFFSET, WITGEN_VM_STRUCT_SIZE};
        let runtime =
            crate::wasm_runtime::locate_or_build().unwrap_or_else(|error| panic!("{error}"));
        for (name, sequence, write) in [
            ("array_get", Some(SequenceTargetType::Array(2)), false),
            ("slice_get", Some(SequenceTargetType::Slice), false),
            ("blob_get", None, false),
            ("array_set", Some(SequenceTargetType::Array(2)), true),
            ("slice_set", Some(SequenceTargetType::Slice), true),
        ] {
            let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), name.to_string());
            let main = hlssa.get_unique_entrypoint_id();
            hlssa
                .get_function_mut(main)
                .add_return_type(HLType::int(64));
            HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
                let entry = fb.function.get_entry_id();
                let mut e = fb.test_block(entry);
                let inputs = e.add_parameter(HLType::blob(HLType::int(64), 3));
                let zero = e.int_const(IntBits::from(0u32));
                let index = e.array_get(inputs, zero);
                let index = e.cast_to(CastTarget::Int(32), index);
                let array = if let Some(kind) = sequence {
                    let a = e.int_const(IntBits::from(10u64));
                    let b = e.int_const(IntBits::from(20u64));
                    e.mk_seq(vec![a, b], kind, HLType::int(64))
                } else {
                    inputs
                };
                let array = if write {
                    let value = e.int_const(IntBits::from(99u64));
                    e.array_set(array, index, value)
                } else {
                    array
                };
                // A valid read after ArraySet must not mask a missing write-side guard.
                let read_index = if write {
                    e.int_const(IntBits::from(1u32))
                } else {
                    index
                };
                let result = e.array_get(array, read_index);
                e.terminate_return(vec![result]);
            });
            let flow = FlowAnalysis::run(&hlssa);
            let types = Types::new().run(&hlssa, &flow);
            let llssa = lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
            let context = inkwell::context::Context::create();
            let mut codegen = LLVMCodeGen::new(&context, name, llssa.field());
            codegen.compile(&llssa, &FlowAnalysis::run(&llssa));
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("bounds.wasm");
            codegen
                .compile_to_wasm(&path, WasmCompileOpts::fast(runtime.clone()))
                .unwrap_or_else(|error| panic!("{error}"));
            let engine = wasmtime::Engine::default();
            let module = wasmtime::Module::from_file(&engine, &path).unwrap();
            let len = if name == "blob_get" { 3 } else { 2 };
            // The large index wraps an eight-byte offset to zero; it must trap even though
            // that wrapped address lies inside linear memory and names an allocated element.
            for index in [1u64, len, 1 << 29, u64::from(u32::MAX)] {
                let mut store = wasmtime::Store::new(&engine, ());
                let memory =
                    wasmtime::Memory::new(&mut store, wasmtime::MemoryType::new(8, None)).unwrap();
                let mut linker = wasmtime::Linker::new(&engine);
                linker.define(&store, "env", "memory", memory).unwrap();
                let instance = linker.instantiate(&mut store, &module).unwrap();
                let data_end = instance
                    .get_global(&mut store, "__data_end")
                    .unwrap()
                    .get(&mut store)
                    .i32()
                    .unwrap() as u32;
                let vm = (data_end + 15) & !15;
                let inputs = (vm + WITGEN_VM_STRUCT_SIZE + 7) & !7;
                memory
                    .write(
                        &mut store,
                        (vm + WITGEN_INPUTS_PTR_OFFSET) as usize,
                        &inputs.to_le_bytes(),
                    )
                    .unwrap();
                for (i, value) in [index, 10, 20].into_iter().enumerate() {
                    memory
                        .write(&mut store, inputs as usize + 8 * i, &value.to_le_bytes())
                        .unwrap();
                }
                let run = instance
                    .get_typed_func::<i32, i64>(&mut store, "mavros_main")
                    .unwrap();
                let result = run.call(&mut store, vm as i32);
                if index == 1 {
                    assert_eq!(
                        result.unwrap(),
                        if write {
                            99
                        } else if name == "blob_get" {
                            10
                        } else {
                            20
                        },
                        "{name}"
                    );
                } else {
                    assert_eq!(
                        result.unwrap_err().downcast_ref::<wasmtime::Trap>(),
                        Some(&wasmtime::Trap::UnreachableCodeReached),
                        "{name}, index={index}"
                    );
                }
            }
        }
    }

    /// The limbs a width reaches, and nothing above them.
    fn packing_dump(bits: usize, pack: bool) -> String {
        let mut ssa = LLSSA::with_main(FieldConfig::bn254(), "packing".to_string());
        let main_id = ssa.get_unique_entrypoint_id();

        let mut sb = LLSSABuilder::new(&mut ssa);
        sb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            if pack {
                let value = e.emit_int_const_u128(bits as u32, 7);
                let limb_values = int_to_raw_limbs(&mut e, value, bits);
                let limbs = e.mk_struct(LLStruct::limbs(e.field()), limb_values);
                let _ = e.field_from_limbs(limbs);
            } else {
                // An element built from a 64-bit constant, which packs without a shift and so
                // leaves the `int.shl` count below to the unpacking alone.
                let seed = e.emit_int_const(64, 7);
                let seed_limbs = int_to_raw_limbs(&mut e, seed, 64);
                let packed = e.mk_struct(LLStruct::limbs(e.field()), seed_limbs);
                let element = e.field_from_limbs(packed);
                let limbs = e.field_to_limbs(element);
                let _ = int_from_raw_limbs(&mut e, limbs, bits);
            }
            e.terminate_return(vec![]);
        });

        ssa.to_string(&DefaultSSAAnnotator)
    }

    /// The number of `int.ushr`/`int.shl` sites, which is one per limb above the first.
    fn shift_offsets(dump: &str, mnemonic: &str) -> usize {
        dump.matches(mnemonic).count()
    }

    /// The packing fills exactly the limbs the width reaches, and the rest are the zero constant,
    /// so the instruction count shows an off-by-one limb the narrow corpus widths would not.
    #[test]
    fn the_packing_reaches_every_limb_the_width_does() {
        for (bits, shifts) in [(64usize, 0usize), (128, 1), (129, 2), (200, 3), (256, 3)] {
            let dump = packing_dump(bits, true);
            assert_eq!(
                shift_offsets(&dump, "= ushr "),
                shifts,
                "int{bits} packed with the wrong number of limb shifts:\n{dump}"
            );
        }
    }

    /// The unpacking reads exactly the limbs the target has room for, and no more than the element
    /// has.
    ///
    /// A target past [`int_to_field_max_bits`] stops at the element's limbs and shifts in no zeros
    /// it already has, which is why 256 and 320 agree.
    #[test]
    fn the_unpacking_reads_every_limb_the_target_has_room_for() {
        for (bits, shifts) in [
            (63usize, 0usize),
            (64, 0),
            (128, 1),
            (129, 2),
            (200, 3),
            (256, 3),
            (320, 3),
        ] {
            let dump = packing_dump(bits, false);
            assert_eq!(
                shift_offsets(&dump, "= shl "),
                shifts,
                "int{bits} unpacked with the wrong number of limb shifts:\n{dump}"
            );
        }
    }

    /// A guarded refcount mutation must compare against `RC_IMMORTAL_OBJECT`
    /// before touching the refcount word.
    #[test]
    fn guarded_rc_add_emits_immortal_check() {
        let mut ssa = LLSSA::with_main(FieldConfig::bn254(), "guard_test".to_string());
        let main_id = ssa.get_unique_entrypoint_id();

        let rc_header = LLStruct::rc_header();
        let rc_array = LLStruct::new(vec![
            LLFieldType::Inline(rc_header.clone()),
            LLFieldType::Int(64),
        ]);

        let mut sb = LLSSABuilder::new(&mut ssa);
        sb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let arr = e.heap_alloc(rc_array.clone(), None);
            let hdr = e.struct_field_ptr(arr, rc_array.clone(), 0);
            let rc_ptr = e.struct_field_ptr(hdr, rc_header, 0);
            // Decrement through the guarded helper.
            let _ = modify_rc(&mut e, rc_ptr, -1);
            e.terminate_return(vec![]);
        });

        let dump = ssa.to_string(&DefaultSSAAnnotator);
        // The immortal sentinel must be materialized and compared.
        assert!(
            dump.contains("Int(64'hffffffffffffffff)"),
            "expected RC_IMMORTAL_OBJECT sentinel in dump:\n{dump}"
        );
        assert!(
            dump.contains("icmp.eq"),
            "expected immortal equality check in dump:\n{dump}"
        );
        // The guarded decrement emits a subtraction on the mortal path.
        assert!(
            dump.contains("sub"),
            "expected guarded decrement in dump:\n{dump}"
        );
    }

    /// A felt constant must be interned as an aggregate `Struct` constant (the bn254
    /// `field_elem` layout), with no `MkStruct` instruction to build it.
    #[test]
    fn felt_constant_lowers_to_struct_constant() {
        use crate::compiler::ssa::hlssa::builder::{HLEmitter, HLSSABuilder};

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "felt_test".to_string());
        let main_id = hlssa.get_unique_entrypoint_id();
        let seven = hlssa.field().constant(7u64);
        let mut hb = HLSSABuilder::new(&mut hlssa);
        hb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let c = e.field_const(seven);
            e.terminate_return(vec![c]);
        });

        let constants = hlssa.const_snapshot();
        let function = hlssa.get_unique_entrypoint();

        let mut llssa = LLSSA::with_main(FieldConfig::bn254(), "felt_test".to_string());
        let mut ll_func = LLFunction::empty("felt_test".to_string());
        let mut val_map = HashMap::default();
        lower_constants_llssa(function, &constants, &mut ll_func, &mut llssa, &mut val_map);

        let dump = llssa.to_string(&DefaultSSAAnnotator);
        // The felt is a module-level aggregate constant...
        assert!(
            dump.contains("Struct {"),
            "expected an aggregate Struct constant in dump:\n{dump}"
        );
        // ...with its i64 limb values inside it.
        assert!(
            dump.contains("Int(64'h"),
            "expected i64 limb values in the struct constant:\n{dump}"
        );
        // ...and is NOT emitted as a runtime MkStruct instruction.
        assert!(
            !dump.contains("mk_struct"),
            "felt constant should not lower to an MkStruct instruction:\n{dump}"
        );
        assert_eq!(val_map.len(), 1, "the felt constant should be mapped");
    }

    /// A one-limb field through every lowering that reads the element's width: its parameters,
    /// constants and AD-free arithmetic hold one `i64`, and an integer past the packing folds in
    /// chunks of that one limb. `mk_struct` asserts each packing's arity.
    #[test]
    fn a_one_limb_field_lowers_to_one_limb_elements() {
        use crate::compiler::ssa::hlssa::{
            CastTarget, Radix,
            builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::goldilocks(), "one_limb".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        let field = hlssa.field();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(200));
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let element = e.add_parameter(HLType::field());
            let constant = e.field_const(field.constant(7u64));
            let _ = e.eq(element, constant);
            e.rangecheck(element, 63);
            let _ = e.to_radix(element, Radix::Bytes, Endianness::Little, 10);
            let _ = e.to_bits(element, Endianness::Little, 70);
            let wide = e.int_const(IntBits::from_biguint(
                200,
                &(num_bigint::BigUint::from(1u8) << 150),
            ));
            let folded = e.cast_to_field(wide);
            let narrow = e.cast_to(CastTarget::Int(32), folded);
            let zero_extended = e.cast_to(CastTarget::Int(200), narrow);
            e.terminate_return(vec![zero_extended]);
        });

        let flow = FlowAnalysis::run(&hlssa);
        let types = crate::compiler::analysis::types::Types::new().run(&hlssa, &flow);
        let llssa = lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
        let dump = llssa.to_string(&DefaultSSAAnnotator);
        assert!(dump.contains("{ i64 }"), "{dump}");
        assert!(!dump.contains("{ i64, i64"), "{dump}");
    }

    /// Lowers `hlssa`, whose main takes a blob of `inputs.len()` words and returns one `int(64)`,
    /// to WASM, and runs `mavros_main` on `inputs`.
    fn run_main_in_wasm(hlssa: &HLSSA, inputs: &[u64]) -> wasmtime::Result<i64> {
        use crate::compiler::{
            analysis::types::Types,
            codegen::llssa_to_llvm::{LLVMCodeGen, WasmCompileOpts},
        };
        use mavros_wasm_layout::{WITGEN_INPUTS_PTR_OFFSET, WITGEN_VM_STRUCT_SIZE};

        let flow = FlowAnalysis::run(hlssa);
        let types = Types::new().run(hlssa, &flow);
        let llssa = lower_inner(hlssa, &flow, &types, None, CodeGenOptions::default());
        let context = inkwell::context::Context::create();
        let mut codegen = LLVMCodeGen::new(&context, "subject", llssa.field());
        codegen.compile(&llssa, &FlowAnalysis::run(&llssa));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("subject.wasm");
        let runtime =
            crate::wasm_runtime::locate_or_build().unwrap_or_else(|error| panic!("{error}"));
        codegen
            .compile_to_wasm(&path, WasmCompileOpts::fast(runtime))
            .unwrap_or_else(|error| panic!("{error}"));

        let engine = wasmtime::Engine::default();
        let module = wasmtime::Module::from_file(&engine, &path).unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let memory = wasmtime::Memory::new(&mut store, wasmtime::MemoryType::new(8, None)).unwrap();
        let mut linker = wasmtime::Linker::new(&engine);
        linker.define(&store, "env", "memory", memory).unwrap();
        let instance = linker.instantiate(&mut store, &module).unwrap();
        let data_end = instance
            .get_global(&mut store, "__data_end")
            .unwrap()
            .get(&mut store)
            .i32()
            .unwrap() as u32;
        let vm = (data_end + 15) & !15;
        let blob = (vm + WITGEN_VM_STRUCT_SIZE + 7) & !7;
        memory
            .write(
                &mut store,
                (vm + WITGEN_INPUTS_PTR_OFFSET) as usize,
                &blob.to_le_bytes(),
            )
            .unwrap();
        for (i, value) in inputs.iter().enumerate() {
            memory
                .write(&mut store, blob as usize + 8 * i, &value.to_le_bytes())
                .unwrap();
        }
        instance
            .get_typed_func::<i32, i64>(&mut store, "mavros_main")
            .unwrap()
            .call(&mut store, vm as i32)
    }

    /// Bytes and bits read the canonical integer limb by limb: in every limb, at a byte offset in
    /// the upper half of a limb, and as zero past the limbs.
    #[test]
    fn a_field_decomposes_into_its_bytes_and_bits_through_wasm() {
        use crate::compiler::ssa::hlssa::{
            CastTarget, Radix,
            builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "decompose".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(64));
        let field = hlssa.field();
        let value = field.two_pow(200)
            + field.two_pow(130)
            + field.two_pow(70)
            + field.constant((3u64 << 40) | 0x0102);
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            e.add_parameter(HLType::blob(HLType::int(64), 1));
            let value = e.field_const(value);
            let bytes = e.to_radix(value, Radix::Bytes, Endianness::Little, 40);
            let bits = e.to_bits(value, Endianness::Little, 260);
            let mut digest = e.int_const(IntBits::from(0u64));
            let mut position = 0u64;
            let picks = [0, 1, 5, 8, 16, 25, 33].map(|index| (bytes, index, 8));
            let picks = picks
                .into_iter()
                .chain([70, 130, 200, 257].map(|index| (bits, index, 1)));
            for (digits, index, width) in picks {
                let index = e.int_const(IntBits::from(index as u32));
                let digit = e.array_get(digits, index);
                let digit = e.cast_to(CastTarget::Int(64), digit);
                let shift = e.int_const(IntBits::from(position));
                let placed = e.ushl(digit, shift);
                digest = e.or(digest, placed);
                position += width;
            }
            e.terminate_return(vec![digest]);
        });

        let want_bytes = [0x02u64, 0x01, 0x03, 0x40, 0x04, 0x01, 0x00];
        let want_bits = [1u64, 1, 1, 0];
        let want = want_bytes
            .iter()
            .enumerate()
            .map(|(i, byte)| byte << (8 * i))
            .chain(want_bits.iter().enumerate().map(|(i, bit)| bit << (56 + i)))
            .fold(0, |digest, digit| digest | digit);
        assert_eq!(run_main_in_wasm(&hlssa, &[0]).unwrap() as u64, want);
    }

    /// A blob of `u8`, `Field` and `u128` leaves laid out as cells, `[u8 | Field: 4 | u128: 2]`
    /// on bn254, read back by type: `main` packs each leaf's low bits into its return.
    fn mixed_blob_reader(u128_offset: u32) -> HLSSA {
        use crate::compiler::ssa::hlssa::{
            CastTarget,
            builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "blob_read".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(64));
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let blob = e.add_parameter(HLType::blob(HLType::int(64), 7));
            let mut read = |offset: u32, typ: HLType| {
                let offset = e.int_const(IntBits::from(offset));
                e.blob_read(blob, offset, typ)
            };
            let byte = read(0, HLType::int(8));
            let field = read(1, HLType::field());
            let wide = read(u128_offset, HLType::int(128));

            let byte = e.cast_to(CastTarget::Int(64), byte);
            let field = e.cast_to(CastTarget::Int(64), field);
            let low = e.cast_to(CastTarget::Int(64), wide);
            let shift = e.int_const(IntBits::from_u128(128, 64));
            let high = e.ushr(wide, shift);
            let high = e.cast_to(CastTarget::Int(64), high);
            let mut digest = byte;
            for (value, position) in [(field, 8u64), (high, 24), (low, 40)] {
                let shift = e.int_const(IntBits::from(position));
                let placed = e.ushl(value, shift);
                digest = e.or(digest, placed);
            }
            e.terminate_return(vec![digest]);
        });
        hlssa
    }

    /// The cells `mixed_blob_reader` reads: `0xab`, the field `0x1234` in its frame encoding, and
    /// `0x55·2^64 + 0x77` as little-endian words.
    fn mixed_blob_cells() -> Vec<u64> {
        use mavros_artifacts::{Bn254, MavrosField};

        let mut field = [0u64; 4];
        Bn254::from(0x1234u64).to_frame_cells(&mut field);
        [&[0xab][..], &field, &[0x77, 0x55]].concat()
    }

    #[test]
    fn a_blob_reads_each_leaf_at_its_own_width_through_wasm() {
        let digest = run_main_in_wasm(&mixed_blob_reader(5), &mixed_blob_cells()).unwrap();
        assert_eq!(digest as u64, 0xab | 0x1234 << 8 | 0x55 << 24 | 0x77 << 40);
    }

    /// Two cells from the blob's last one run one past its end.
    #[test]
    fn a_blob_read_past_the_end_traps_through_wasm() {
        assert!(run_main_in_wasm(&mixed_blob_reader(6), &mixed_blob_cells()).is_err());
    }

    /// Cells that don't hold a leaf should trap.
    #[test]
    fn a_blob_read_of_cells_holding_no_leaf_traps_through_wasm() {
        let reader = mixed_blob_reader(5);
        let mut dirty_byte = mixed_blob_cells();
        dirty_byte[0] = 0x1ab;
        assert!(run_main_in_wasm(&reader, &dirty_byte).is_err());

        let mut field_at_modulus = mixed_blob_cells();
        field_at_modulus[1..5].copy_from_slice(&FieldConfig::bn254().modulus_limbs());
        assert!(run_main_in_wasm(&reader, &field_at_modulus).is_err());
    }

    /// The limit `2^130` is bit 2 of limb 2: `3·2^128` fits in 130 bits and `2^130` does not.
    #[test]
    fn a_field_rangecheck_traps_exactly_at_its_limit_through_wasm() {
        use crate::compiler::ssa::hlssa::builder::{HLEmitter, HLSSABuilder};

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "rangecheck".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(64));
        let scale = hlssa.field().two_pow(128);
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let inputs = e.add_parameter(HLType::blob(HLType::int(64), 1));
            let zero = e.int_const(IntBits::from(0u32));
            let x = e.array_get(inputs, zero);
            let x = e.cast_to_field(x);
            let scale = e.field_const(scale);
            let scaled = e.umul(x, scale);
            e.rangecheck(scaled, 130);
            let one = e.int_const(IntBits::from(1u64));
            e.terminate_return(vec![one]);
        });

        assert_eq!(run_main_in_wasm(&hlssa, &[3]).unwrap(), 1);
        assert!(run_main_in_wasm(&hlssa, &[4]).is_err());
    }

    /// On a one-limb field, the limit `2^40` admits `3·2^38` and refuses `2^40`. The comparison is on
    /// the canonical integers: stored, `3·2^38` is `p - 192` and `2^40` is `p - 256`, so comparing
    /// storage refuses the value that fits.
    #[test]
    fn a_one_limb_rangecheck_traps_exactly_at_its_limit_through_wasm() {
        use crate::compiler::ssa::hlssa::builder::{HLEmitter, HLSSABuilder};

        let mut hlssa = HLSSA::with_main(FieldConfig::goldilocks(), "rangecheck".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(64));
        let scale = hlssa.field().two_pow(38);
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let inputs = e.add_parameter(HLType::blob(HLType::int(64), 1));
            let zero = e.int_const(IntBits::from(0u32));
            let x = e.array_get(inputs, zero);
            let x = e.cast_to_field(x);
            let scale = e.field_const(scale);
            let scaled = e.umul(x, scale);
            e.rangecheck(scaled, 40);
            let one = e.int_const(IntBits::from(1u64));
            e.terminate_return(vec![one]);
        });

        assert_eq!(run_main_in_wasm(&hlssa, &[3]).unwrap(), 1);
        assert!(run_main_in_wasm(&hlssa, &[4]).is_err());
    }

    /// On a one-limb field, bytes and bits read the canonical integer's one limb, and are zero past
    /// it.
    #[test]
    fn a_one_limb_field_decomposes_into_its_bytes_and_bits_through_wasm() {
        use crate::compiler::ssa::hlssa::{
            CastTarget, Radix,
            builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::goldilocks(), "decompose".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main)
            .add_return_type(HLType::int(64));
        let value = hlssa.field().constant(0x4000_0300_0000_0102u64);
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            e.add_parameter(HLType::blob(HLType::int(64), 1));
            let value = e.field_const(value);
            let bytes = e.to_radix(value, Radix::Bytes, Endianness::Little, 10);
            let bits = e.to_bits(value, Endianness::Little, 70);
            let mut digest = e.int_const(IntBits::from(0u64));
            let mut position = 0u64;
            let picks = [0, 1, 5, 7, 9].map(|index| (bytes, index, 8));
            let picks = picks
                .into_iter()
                .chain([8, 62, 69].map(|index| (bits, index, 1)));
            for (digits, index, width) in picks {
                let index = e.int_const(IntBits::from(index as u32));
                let digit = e.array_get(digits, index);
                let digit = e.cast_to(CastTarget::Int(64), digit);
                let shift = e.int_const(IntBits::from(position));
                let placed = e.ushl(digit, shift);
                digest = e.or(digest, placed);
                position += width;
            }
            e.terminate_return(vec![digest]);
        });

        let want_bytes = [0x02u64, 0x01, 0x03, 0x40, 0x00];
        let want_bits = [1u64, 1, 0];
        let want = want_bytes
            .iter()
            .enumerate()
            .map(|(i, byte)| byte << (8 * i))
            .chain(want_bits.iter().enumerate().map(|(i, bit)| bit << (40 + i)))
            .fold(0, |digest, digit| digest | digit);
        assert_eq!(run_main_in_wasm(&hlssa, &[0]).unwrap() as u64, want);
    }

    /// `2^max_bits` is below the modulus only under the field's bit size, so a rangecheck as wide
    /// as the field has no limit to compare against.
    #[test]
    #[should_panic(expected = "outside the 254-bit field")]
    fn a_rangecheck_as_wide_as_the_field_is_refused() {
        use crate::compiler::{
            analysis::types::Types,
            ssa::hlssa::builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "wide_rangecheck".to_string());
        let main = hlssa.get_unique_entrypoint_id();
        let one = hlssa.field().one();
        HLSSABuilder::new(&mut hlssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let value = e.field_const(one);
            e.rangecheck(value, 254);
            e.terminate_return(vec![]);
        });
        let flow = FlowAnalysis::run(&hlssa);
        let types = Types::new().run(&hlssa, &flow);
        lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
    }

    /// A width-mismatched integer arithmetic op is representable in HLSSA — its result takes the
    /// _wider_ operand's width — and must be caught here: the LLVM builder would be handed two
    /// differently-typed operands. See [`assert_int_arith_widths`].
    #[test]
    #[should_panic(expected = "its result is")]
    fn a_width_mismatched_int_arith_is_rejected_before_llvm() {
        use crate::compiler::{
            analysis::types::Types,
            ssa::hlssa::builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "width_mismatch_test".to_string());
        let main_id = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main_id)
            .add_return_type(HLType::int(16));

        let mut hb = HLSSABuilder::new(&mut hlssa);
        hb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let narrow = e.int_const(IntBits::one(8));
            let wide = e.int_const(IntBits::one(16));
            let sum = e.uadd(narrow, wide);
            e.terminate_return(vec![sum]);
        });

        let flow = FlowAnalysis::run(&hlssa);
        let types = Types::new().run(&hlssa, &flow);
        lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
    }

    #[test]
    fn mk_seq_of_blob_lowers_to_const_data_memcpy() {
        use crate::compiler::{
            analysis::types::Types,
            ssa::hlssa::{
                Blob as HLBlob, Constant as HLConstant,
                builder::{HLEmitter, HLSSABuilder},
            },
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "blob_seq_test".to_string());
        let main_id = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main_id)
            .add_return_type(HLType::int(8).array_of(3));

        let mut hb = HLSSABuilder::new(&mut hlssa);
        hb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let blob = e.emit_constant(HLConstant::Blob(HLBlob::new(
                HLType::int(8),
                vec![
                    HLConstant::int(8, 1),
                    HLConstant::int(8, 2),
                    HLConstant::int(8, 3),
                ],
            )));
            let arr = e.mk_seq_of_blob(HLType::int(8), blob);
            e.terminate_return(vec![arr]);
        });

        let flow = FlowAnalysis::run(&hlssa);
        let types = Types::new().run(&hlssa, &flow);
        let llssa = lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
        let dump = llssa.to_string(&DefaultSSAAnnotator);

        assert!(
            dump.contains("Blob(Blob"),
            "expected lowered blob constant in LLSSA dump:\n{dump}"
        );
        assert!(
            dump.contains("const_data"),
            "expected ConstDataPtr in LLSSA dump:\n{dump}"
        );
        assert!(
            dump.contains("memcpy"),
            "expected memcpy from const data in LLSSA dump:\n{dump}"
        );
    }

    #[test]
    fn field_to_bits_lowers_to_limb_extraction_and_an_array() {
        use crate::compiler::{
            analysis::types::Types,
            ssa::hlssa::builder::{HLEmitter, HLSSABuilder},
        };

        let mut hlssa = HLSSA::with_main(FieldConfig::bn254(), "to_bits_test".to_string());
        let main_id = hlssa.get_unique_entrypoint_id();
        hlssa
            .get_function_mut(main_id)
            .add_return_type(HLType::int(1).array_of(5));

        let mut hb = HLSSABuilder::new(&mut hlssa);
        hb.modify_function(main_id, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let value = e.field_const(13u64);
            let bits = e.to_bits(value, Endianness::Big, 5);
            e.terminate_return(vec![bits]);
        });

        let flow = FlowAnalysis::run(&hlssa);
        let types = Types::new().run(&hlssa, &flow);
        let llssa = lower_inner(&hlssa, &flow, &types, None, CodeGenOptions::default());
        let dump = llssa.to_string(&DefaultSSAAnnotator);

        assert!(
            dump.contains("field.to_limbs"),
            "expected field limb extraction in LLSSA dump:\n{dump}"
        );
        assert!(
            dump.contains("heap_alloc"),
            "expected an allocated bit array in LLSSA dump:\n{dump}"
        );
        assert!(
            dump.contains("trunc"),
            "expected limb values to be truncated to bits in LLSSA dump:\n{dump}"
        );
    }

    /// [`int_to_field_max_bits`] is the layout's capacity.
    #[test]
    fn the_packing_carries_more_than_the_field_does_injectively() {
        for field in [FieldConfig::bn254(), FieldConfig::goldilocks()] {
            assert_eq!(
                int_to_field_max_bits(field),
                LLStruct::limbs(field).fields.len() * FIELD_LIMB_BITS,
                "the packing fills every limb the layout has"
            );
            assert!(
                int_to_field_max_bits(field) < crate::compiler::ssa::hlssa::MAX_SUPPORTED_INT_BITS
            );
        }
    }
}
