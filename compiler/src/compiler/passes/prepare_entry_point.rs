//! Wraps `main` with a single `Blob<Int(64); N>` input of `u64` cells to keep its parameter count
//! independent of input size. The wrapper reads each parameter's leaves, writes them to the
//! witness, reconstructs their typed values (range-checking integers), initializes globals, calls
//! `main`, binds its return, then deinitializes globals. This pass also prepares unconstrained call
//! arguments and witnesses their results.
//!
//!
//! # Reference Arguments
//!
//! Argument lowering relies on Noir's monomorphizer rejecting mutable references with
//! `ConstrainedReferenceToUnconstrained`, and nested references and references inside tuples,
//! structs, arrays, or closure environments with `NestedOrContainerReferenceToUnconstrained`.
//! Only a direct immutable `&T` with reference-free `T` can cross this boundary. That guarantee
//! makes copying the pointee sound and checking only top-level `Ref` parameters complete:
//! HLSSA's `Ref<T>` itself does not retain mutability. Ordinary calls keep their original
//! signatures and reference identity.
//!
//! This runs before witness inference and points-to analysis, so neither needs to convert or
//! reason about references crossing an unconstrained boundary. Only static calls carry the
//! `unconstrained` flag; dynamic calls are not boundary calls in this IR.
//!
//! # Witness Layout
//!
//! The constant one, each input parameter and the return are each written by one `WriteWitnesses` group
//! public parameters and the return are pinned.
use std::{cell::RefCell, collections::BTreeSet, rc::Rc};

use crate::{
    collections::HashMap,
    compiler::{
        pass_manager::{AnalysisStore, Pass, PassResult},
        passes::{
            shared::MIN_LOOPED_RUN,
            wide_witness_ints::{int_limb_widths, multi_cell_int_bits},
        },
        ssa::{
            BlockId, FunctionId, Located, SourceLocation, ValueId,
            hlssa::{
                CallTarget, CastTarget, EntrySlot, HLSSA, OpCode, SequenceTargetType, Type,
                TypeExpr,
                builder::{HLBlockEmitter, HLEmitter, HLSSABuilder},
            },
        },
    },
};
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobSlot {
    pub typ: Type,
    pub offset: usize,
    /// The number of blob cells the BlobSlot occupies.
    pub len: usize,
    /// The ABI's `pub`, or every parameter of a hand-built SSA.
    pub public: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryBlobLayout {
    pub params: Vec<BlobSlot>,
    /// `main`'s return types
    /// `Some` only  when the ABI declares a return. `Some` of empty types is a zero-width return.
    pub returns: Option<Vec<Type>>,
    pub total: usize,
    pub field: FieldConfig,
}

pub struct PrepareEntryPoint {
    main_is_unconstrained: bool,
    abi_has_return: Option<bool>,
    /// `None` treats every parameter as public, which keeps hand-built SSA on fixed columns.
    param_is_public: Option<Vec<bool>>,
    layout_sink: Option<Rc<RefCell<Option<EntryBlobLayout>>>>,
}

struct PrepareFnEntry {
    hlssa_type: Type,
    fn_id: FunctionId,
}

/// A variable in the input or output of the circuit.
trait Param {
    /// The type a parameter value takes once converted.
    fn output_type(typ: &Type, field: FieldConfig) -> Type;
    /// Emit a narrow integer value
    fn emit_narrow_int(e: &mut HLBlockEmitter<'_>, value: ValueId, bits: usize) -> ValueId;
    /// Emit `WitnessOf` value
    fn emit_witness_of(e: &mut HLBlockEmitter<'_>, value: ValueId) -> ValueId;
}

/// An input parameter
struct Input;

impl Param for Input {
    fn output_type(typ: &Type, _field: FieldConfig) -> Type {
        typ.clone()
    }

    fn emit_narrow_int(e: &mut HLBlockEmitter<'_>, value: ValueId, bits: usize) -> ValueId {
        PrepareEntryPoint::emit_bounded_int(e, value, bits)
    }

    fn emit_witness_of(e: &mut HLBlockEmitter<'_>, value: ValueId) -> ValueId {
        e.cast_to_witness_of(value)
    }
}

/// The circuit's reeturn value.
struct Return;

impl Param for Return {
    fn output_type(typ: &Type, field: FieldConfig) -> Type {
        typ.hint_type(field)
    }

    fn emit_narrow_int(e: &mut HLBlockEmitter<'_>, value: ValueId, _bits: usize) -> ValueId {
        e.cast_to_field(value)
    }

    fn emit_witness_of(_e: &mut HLBlockEmitter<'_>, value: ValueId) -> ValueId {
        value
    }
}

struct ReferenceArgumentWrapper {
    function: FunctionId,
    ref_params: Vec<bool>,
}

impl ReferenceArgumentWrapper {
    fn new(ssa: &mut HLSSA, callee: FunctionId) -> Option<Self> {
        let function = ssa.get_function(callee);
        let params = function.get_param_types();
        let ref_params: Vec<_> = params
            .iter()
            .map(|ty| matches!(ty.expr, TypeExpr::Ref(_)))
            .collect();
        if !ref_params.iter().any(|is_ref| *is_ref) {
            return None;
        }
        let returns = function.get_returns().to_vec();
        let name = format!("{}_ref_wrapper", function.get_name());
        let (function, ()) = HLSSABuilder::new(ssa).add_function(name, |fb| {
            for ty in &returns {
                fb.function.add_return_type(ty.clone());
            }
            let entry = fb.function.get_entry_id();
            let mut e = fb
                .block(entry)
                .with_source_location(SourceLocation::synthetic("lower_reference_arguments"));
            let args = params
                .iter()
                .map(|ty| match &ty.expr {
                    TypeExpr::Ref(inner) => {
                        let value = e.add_parameter(inner.as_ref().clone());
                        e.alloc(value)
                    }
                    _ => e.add_parameter(ty.clone()),
                })
                .collect();
            let results = e.call(callee, args, returns.len());
            e.terminate_return(results);
        });
        Some(Self {
            function,
            ref_params,
        })
    }
}

impl Pass for PrepareEntryPoint {
    fn name(&self) -> &'static str {
        "prepare_entry_point"
    }

    fn run(&self, ssa: &mut HLSSA, _store: &AnalysisStore) -> PassResult {
        let layout = Self::wrap_main(
            ssa,
            self.main_is_unconstrained,
            self.abi_has_return,
            self.param_is_public.as_deref(),
        );
        if let Some(sink) = &self.layout_sink {
            *sink.borrow_mut() = Some(layout);
        }
        Self::process_unconstrained_calls(ssa);
        Ok(())
    }
}

impl PrepareEntryPoint {
    /// Defaults to signature-based return presence for hand-built SSA only.
    /// Noir lowering materializes unit as one result, so callers compiling Noir
    /// must also supply `with_abi_return` (as `Driver` does).
    pub fn new(main_is_unconstrained: bool) -> Self {
        Self {
            main_is_unconstrained,
            abi_has_return: None,
            param_is_public: None,
            layout_sink: None,
        }
    }

    /// The Noir ABI distinguishes unit (no public return) from an empty struct even
    /// though both have an empty-tuple HLSSA result. Hand-built SSA defaults to its signature.
    pub fn with_abi_return(mut self, has_return: bool) -> Self {
        self.abi_has_return = Some(has_return);
        self
    }

    pub fn with_param_visibility(mut self, param_is_public: Vec<bool>) -> Self {
        self.param_is_public = Some(param_is_public);
        self
    }

    pub fn with_layout_sink(mut self, sink: Rc<RefCell<Option<EntryBlobLayout>>>) -> Self {
        self.layout_sink = Some(sink);
        self
    }

    fn wrap_main(
        ssa: &mut HLSSA,
        main_is_unconstrained: bool,
        abi_has_return: Option<bool>,
        param_is_public: Option<&[bool]>,
    ) -> EntryBlobLayout {
        let original_main_id = ssa.get_unique_entrypoint_id();
        let original_main = ssa.get_unique_entrypoint();
        let param_types = original_main.get_param_types();
        let return_types = original_main.get_returns().to_vec();

        let globals_init_fn = ssa.get_globals_init_fn();
        let globals_deinit_fn = ssa.get_globals_deinit_fn();

        ssa.get_unique_entrypoint_mut()
            .set_name("original_main".to_string());

        let has_return = abi_has_return.unwrap_or(!return_types.is_empty());
        if !has_return && !return_types.iter().all(Self::is_leafless_result) {
            ice!("ABI without a return cannot discard nonempty SSA results");
        }
        let param_is_public: Vec<bool> = match param_is_public {
            Some(flags) => {
                if flags.len() != param_types.len() {
                    ice!(
                        "{} parameter visibilities supplied for an entry point with {} parameters",
                        flags.len(),
                        param_types.len()
                    );
                }
                flags.to_vec()
            }
            None => vec![true; param_types.len()],
        };
        let field = ssa.field();
        let layout = Self::entry_blob_layout(
            &param_types,
            &return_types,
            has_return,
            &param_is_public,
            field,
        );
        let total_cells = layout.total;

        let wrapper_id = ssa.add_function("wrapper_main".to_string());
        let mut sb = HLSSABuilder::new(ssa);
        sb.modify_function(wrapper_id, |b| {
            let entry_block = b.function.get_entry_id();
            let mut e = b
                .block(entry_block)
                .with_source_location(SourceLocation::synthetic("wrapper_main"));

            let blob_param = e.add_parameter(Type::blob(Type::int(64), total_cells));

            // Witness[0] is the constant one
            let one = e.field_const(e.field().constant(1u64));
            Self::emit_write_group(&mut e, vec![one], &[Type::field()], true, EntrySlot::One);

            let input_hints: Vec<Option<ValueId>> = layout
                .params
                .iter()
                .map(|slot| {
                    (slot.len != 0).then(|| {
                        let cell = e.int_const(IntBits::from_u128(32, slot.offset as u128));
                        Self::emit_read_hint(&mut e, blob_param, &slot.typ, cell)
                    })
                })
                .collect();

            let written_inputs: Vec<Option<ValueId>> = layout
                .params
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    input_hints[index].map(|hint| {
                        Self::emit_write_group(
                            &mut e,
                            vec![hint],
                            std::slice::from_ref(&slot.typ),
                            slot.public,
                            EntrySlot::Param(index),
                        )[0]
                    })
                })
                .collect();

            let mut arg_values = Vec::new();
            for (typ, written) in param_types.iter().zip(&written_inputs) {
                let value = match written {
                    Some(written) => Self::emit_narrow_ints::<Input>(&mut e, *written, typ),
                    None => Self::emit_default_witness_value(&mut e, typ),
                };
                arg_values.push(value);
            }

            if let Some(init_fn) = globals_init_fn {
                e.call(init_fn, vec![], 0);
            }

            let results = if main_is_unconstrained {
                e.call_unconstrained(original_main_id, arg_values, return_types.len())
            } else {
                e.call(original_main_id, arg_values, return_types.len())
            };
            if has_return {
                Self::bind_return(&mut e, &results, &return_types);
            }

            if let Some(deinit_fn) = globals_deinit_fn {
                e.call(deinit_fn, vec![], 0);
            }

            e.terminate_return(vec![]);
        });
        ssa.set_unique_entrypoint(wrapper_id);
        layout
    }

    /// Writes the whole return in one group, then constrains each write equal to the value it was written from.
    fn bind_return(e: &mut HLBlockEmitter<'_>, results: &[ValueId], types: &[Type]) {
        let field = e.field();
        let return_hints: Vec<ValueId> = results
            .iter()
            .zip(types)
            .map(|(result, typ)| Self::emit_narrow_ints::<Return>(e, *result, typ))
            .collect();
        let written_returns =
            Self::emit_write_group(e, return_hints.clone(), types, true, EntrySlot::Return);
        for ((hint, written), typ) in return_hints.iter().zip(written_returns).zip(types) {
            Self::emit_assert_deep(e, *hint, written, &typ.hint_type(field));
        }
    }

    /// Writes `hints`, the [`Type::hint_type`] values of `types` values, as one group for `slot`.
    fn emit_write_group(
        e: &mut HLBlockEmitter<'_>,
        hints: Vec<ValueId>,
        types: &[Type],
        pinned: bool,
        slot: EntrySlot,
    ) -> Vec<ValueId> {
        let field = e.field();
        let layout = types.iter().map(|typ| typ.hint_type(field)).collect();
        e.write_witnesses(hints, layout, pinned, slot)
    }

    /// `value`, a `typ` value seen from `P`, with each narrow integer converted as `P` says.
    /// Returns `value` itself where `typ` holds none.
    fn emit_narrow_ints<P: Param>(
        e: &mut HLBlockEmitter<'_>,
        value: ValueId,
        typ: &Type,
    ) -> ValueId {
        let field = e.field();
        if !Self::has_narrow_int(typ, field) {
            return value;
        }
        match &typ.expr {
            TypeExpr::Int(bits) => P::emit_narrow_int(e, value, *bits),
            TypeExpr::Array(inner, size) => Self::emit_mapped_array(
                e,
                value,
                *size,
                &P::output_type(inner, field),
                |e, element| Self::emit_narrow_ints::<P>(e, element, inner),
            ),
            TypeExpr::Tuple(element_types) => {
                let elements = element_types
                    .iter()
                    .enumerate()
                    .map(|(index, element_type)| {
                        let element = e.tuple_proj(value, index);
                        Self::emit_narrow_ints::<P>(e, element, element_type)
                    })
                    .collect();
                let output_types = element_types
                    .iter()
                    .map(|typ| P::output_type(typ, field))
                    .collect();
                e.mk_tuple(elements, output_types)
            }
            TypeExpr::WitnessOf(inner) => {
                let value = Self::emit_narrow_ints::<P>(e, value, inner);
                P::emit_witness_of(e, value)
            }
            _ => todo!("Not implemented yet"),
        }
    }

    /// `lhs == rhs` for two `typ` values, leaf by leaf, in a counted loop over a long array.
    fn emit_assert_deep(e: &mut HLBlockEmitter<'_>, lhs: ValueId, rhs: ValueId, typ: &Type) {
        match &typ.strip_witness().expr {
            TypeExpr::Array(inner, size) if *size >= MIN_LOOPED_RUN => {
                e.build_counted_loop(*size, vec![], |e, index, _| {
                    let lhs = e.array_get(lhs, index);
                    let rhs = e.array_get(rhs, index);
                    Self::emit_assert_deep(e, lhs, rhs, inner);
                    vec![]
                });
            }
            TypeExpr::Array(inner, size) => {
                for index in 0..*size {
                    let index = e.int_const(IntBits::from_u128(32, index as u128));
                    let lhs_element = e.array_get(lhs, index);
                    let rhs_element = e.array_get(rhs, index);
                    Self::emit_assert_deep(e, lhs_element, rhs_element, inner);
                }
            }
            TypeExpr::Tuple(element_types) => {
                for (index, element_type) in element_types.iter().enumerate() {
                    let lhs_element = e.tuple_proj(lhs, index);
                    let rhs_element = e.tuple_proj(rhs, index);
                    Self::emit_assert_deep(e, lhs_element, rhs_element, element_type);
                }
            }
            _ => e.assert_eq(lhs, rhs),
        }
    }

    /// The `size`-element array of `element(array[i])`, an `element_type` each, built in a counted
    /// loop over an accumulator witness-typed from the start.
    fn emit_mapped_array(
        e: &mut HLBlockEmitter<'_>,
        array: ValueId,
        size: usize,
        element_type: &Type,
        element: impl FnOnce(&mut HLBlockEmitter<'_>, ValueId) -> ValueId,
    ) -> ValueId {
        let initial = Self::emit_default_witness_array(e, element_type, size);
        if size == 0 {
            return initial;
        }
        e.build_counted_loop(
            size,
            vec![(initial, element_type.clone().array_of(size))],
            |e, index, accumulators| {
                let value = e.array_get(array, index);
                let value = element(e, value);
                vec![e.array_set(accumulators[0], index, value)]
            },
        )[0]
    }

    /// Lower reference arguments and prepare witness results in one call-site sweep.
    fn process_unconstrained_calls(ssa: &mut HLSSA) {
        // Collect distinct callees once, including those without reference parameters.
        // Snapshot callers before adding wrappers and result preparation functions.
        let func_ids: Vec<FunctionId> = ssa.get_function_ids().collect();
        let callees: BTreeSet<_> = ssa
            .iter_functions()
            .flat_map(|(_, function)| function.get_blocks())
            .flat_map(|(_, block)| block.get_instructions())
            .filter_map(|instruction| match instruction {
                OpCode::Call {
                    function: CallTarget::Static(callee),
                    unconstrained: true,
                    ..
                } => Some(*callee),
                _ => None,
            })
            .collect();
        let mut callee_return_types: HashMap<FunctionId, Vec<Type>> = HashMap::default();
        let mut ref_wrappers = HashMap::default();
        for callee in callees {
            callee_return_types.insert(callee, ssa.get_function(callee).get_returns().to_vec());
            if let Some(wrapper) = ReferenceArgumentWrapper::new(ssa, callee) {
                ref_wrappers.insert(callee, wrapper);
            }
        }

        let mut prepare_fns = Vec::new();
        for return_types in callee_return_types.values() {
            for return_type in return_types {
                if !Self::is_leafless_result(return_type) {
                    Self::get_or_create_prepare_fn(return_type, ssa, &mut prepare_fns);
                }
            }
        }

        // Process each function/block: single pass over instructions, handling
        // all unconstrained calls inline so indices never go stale.
        let mut sb = HLSSABuilder::new(ssa);
        for fid in func_ids {
            let block_ids: Vec<BlockId> = sb
                .ssa()
                .get_function(fid)
                .get_blocks()
                .map(|(id, _)| *id)
                .collect();
            sb.modify_function(fid, |fb| {
                for bid in block_ids {
                    let block = fb.function.get_block_mut(bid);
                    let old_instructions = block.take_instructions();

                    let mut new_instructions = Vec::new();

                    for mut instr in old_instructions {
                        let location = instr.location().clone();
                        if let OpCode::Call {
                            unconstrained: true,
                            results,
                            function: CallTarget::Static(callee_id),
                            args,
                        } = &mut *instr
                        {
                            let return_types = callee_return_types
                                .get(callee_id)
                                .expect("unconstrained static call return types should be known");
                            assert_eq!(
                                results.len(),
                                return_types.len(),
                                "ICE: unconstrained call result count does not match callee return count"
                            );

                            if let Some(wrapper) = ref_wrappers.get(callee_id) {
                                if args.len() != wrapper.ref_params.len() {
                                    ice!(
                                        "Unconstrained call to {callee_id:?} has {} arguments, \
                                         but its reference wrapper expects {}",
                                        args.len(),
                                        wrapper.ref_params.len(),
                                    );
                                }
                                for (arg, is_ref) in args.iter_mut().zip(&wrapper.ref_params) {
                                    if *is_ref {
                                        let result = fb.fresh_value();
                                        new_instructions.push(
                                            OpCode::Load { result, ptr: *arg }
                                                .locate(location.clone()),
                                        );
                                        *arg = result;
                                    }
                                }
                                *callee_id = wrapper.function;
                            }

                            let original_results = results.clone();
                            let fresh_results = original_results
                                .iter()
                                .zip(return_types)
                                .map(|(original, typ)| {
                                    if Self::is_leafless_result(typ) {
                                        *original
                                    } else {
                                        fb.fresh_value()
                                    }
                                })
                                .collect::<Vec<_>>();
                            *results = fresh_results.clone();

                            new_instructions.push(instr);
                            for ((original_result, fresh_result), return_type) in original_results
                                .into_iter()
                                .zip(fresh_results)
                                .zip(return_types.iter())
                            {
                                // Keep the original call result for leafless values:
                                // it is already defined, and has no witness fields to prepare.
                                if Self::is_leafless_result(return_type) {
                                    continue;
                                }
                                let prepare_fn = Self::find_prepare_fn(return_type, &prepare_fns);
                                new_instructions.push(Located::new(
                                    OpCode::Call {
                                        results: vec![original_result],
                                        function: CallTarget::Static(prepare_fn),
                                        args: vec![fresh_result],
                                        unconstrained: false,
                                    },
                                    location.clone(),
                                ));
                            }
                        } else {
                            new_instructions.push(instr);
                        }
                    }

                    let block = fb.function.get_block_mut(bid);
                    block.put_instructions(new_instructions);
                }
            });
        }
    }

    /// Whether tuple elision will erase this result entirely. Array length does
    /// not affect the number of SSA leaves: `[Field; 0]` still has one array leaf.
    /// Slices retain their length through `LowerZstSlices`, so they need preparation.
    fn is_leafless_result(typ: &Type) -> bool {
        match &typ.expr {
            TypeExpr::Tuple(fields) => fields.iter().all(Self::is_leafless_result),
            TypeExpr::Array(inner, _) => Self::is_leafless_result(inner),
            TypeExpr::WitnessOf(inner) => Self::is_leafless_result(inner),
            _ => false,
        }
    }

    fn find_prepare_fn(typ: &Type, prepare_fns: &[PrepareFnEntry]) -> FunctionId {
        prepare_fns
            .iter()
            .find(|entry| entry.hlssa_type == *typ)
            .map(|entry| entry.fn_id)
            .expect("prepare function should have been pre-created")
    }

    fn unique_prepare_fn_name(prepare_fns: &[PrepareFnEntry]) -> String {
        format!("prepare_{}", prepare_fns.len())
    }

    /// Witness columns are not derived from blob offsets: the wrapper writes public parameters
    /// before private ones, and DCE may elide an unused private parameter.
    pub(crate) fn entry_blob_layout(
        param_types: &[Type],
        return_types: &[Type],
        has_return: bool,
        param_is_public: &[bool],
        field: FieldConfig,
    ) -> EntryBlobLayout {
        let mut offset = 0usize;
        let params = param_types
            .iter()
            .zip(param_is_public)
            .map(|(typ, public)| {
                let len = typ.blob_cells(field);
                let slot = BlobSlot {
                    typ: typ.clone(),
                    offset,
                    len,
                    public: *public,
                };
                offset += len;
                slot
            })
            .collect();
        EntryBlobLayout {
            params,
            returns: has_return.then(|| return_types.to_vec()),
            total: offset,
            field,
        }
    }

    /// The [`Type::hint_type`] value of a `typ` parameter stored in `blob` from `cell`.
    fn emit_read_hint(
        e: &mut HLBlockEmitter<'_>,
        blob: ValueId,
        typ: &Type,
        cell: ValueId,
    ) -> ValueId {
        let field = e.field();
        match &typ.expr {
            TypeExpr::Field => e.blob_read(blob, cell, Type::field()),
            TypeExpr::Int(bits) if *bits > multi_cell_int_bits(field) => {
                e.blob_read(blob, cell, Type::int(*bits))
            }
            TypeExpr::Int(bits) => {
                let value = e.blob_read(blob, cell, Type::int(*bits));
                e.cast_to_field(value)
            }
            TypeExpr::Array(inner, size) => {
                let inner_cells = inner.blob_cells(field);
                let elem_type = inner.hint_type(field);
                let read_at = |e: &mut HLBlockEmitter<'_>, index: ValueId| {
                    let cell = Self::emit_strided_index(e, cell, index, inner_cells);
                    Self::emit_read_hint(e, blob, inner, cell)
                };
                if *size >= MIN_LOOPED_RUN {
                    e.build_array_loop(*size, elem_type, read_at)
                } else {
                    let elements = (0..*size)
                        .map(|index| {
                            let index = e.int_const(IntBits::from_u128(32, index as u128));
                            read_at(e, index)
                        })
                        .collect();
                    e.mk_seq(elements, SequenceTargetType::Array(*size), elem_type)
                }
            }
            TypeExpr::Tuple(element_types) => {
                let mut cells = 0;
                let mut elements = Vec::with_capacity(element_types.len());
                for element_type in element_types {
                    let element_cell = Self::emit_offset_index(e, cell, cells);
                    elements.push(Self::emit_read_hint(e, blob, element_type, element_cell));
                    cells += element_type.blob_cells(field);
                }
                let hint_types = element_types
                    .iter()
                    .map(|typ| typ.hint_type(field))
                    .collect();
                e.mk_tuple(elements, hint_types)
            }
            TypeExpr::WitnessOf(inner) => Self::emit_read_hint(e, blob, inner, cell),
            _ => todo!("Not implemented yet"),
        }
    }

    /// Whether a `typ` value holds an integer [`Type::hint_type`] writes as a field element.
    fn has_narrow_int(typ: &Type, field: FieldConfig) -> bool {
        match &typ.expr {
            TypeExpr::Int(bits) => *bits <= multi_cell_int_bits(field),
            TypeExpr::Array(inner, _) | TypeExpr::WitnessOf(inner) => {
                Self::has_narrow_int(inner, field)
            }
            TypeExpr::Tuple(element_types) => element_types
                .iter()
                .any(|typ| Self::has_narrow_int(typ, field)),
            _ => false,
        }
    }

    /// `base + offset`.
    fn emit_offset_index(e: &mut HLBlockEmitter<'_>, base: ValueId, offset: usize) -> ValueId {
        if offset == 0 {
            return base;
        }
        let offset = e.int_const(IntBits::from_u128(32, offset as u128));
        e.uadd(base, offset)
    }

    /// `base + index * stride`.
    fn emit_strided_index(
        e: &mut HLBlockEmitter<'_>,
        base: ValueId,
        index: ValueId,
        stride: usize,
    ) -> ValueId {
        let stride = e.int_const(IntBits::from_u128(32, stride as u128));
        let scaled = e.umul(index, stride);
        e.uadd(base, scaled)
    }

    /// How many field elements a value of `typ` flattens to on `field`, a wide integer cut into
    /// limbs at the field's default width.
    ///
    /// An integer up to [`multi_cell_int_bits`] takes one; a wider one takes one per limb. This is
    /// a value's elements at the default cut, not its witness columns: those follow the cut
    /// `WideWitnessInts` chose, and `lay_out_entry_columns` takes them from the program.
    pub fn flattened_field_count(typ: &Type, field: FieldConfig) -> usize {
        match &typ.expr {
            TypeExpr::Field => 1,
            TypeExpr::Int(size) if *size > multi_cell_int_bits(field) => {
                int_limb_widths(*size, field).len()
            }
            TypeExpr::Int(_) => 1,
            TypeExpr::Array(inner, size) => Self::flattened_field_count(inner, field) * size,
            TypeExpr::Tuple(element_types) => element_types
                .iter()
                .map(|typ| Self::flattened_field_count(typ, field))
                .sum(),
            TypeExpr::WitnessOf(inner) => Self::flattened_field_count(inner, field),
            _ => todo!("Not implemented yet"),
        }
    }

    fn get_or_create_prepare_fn(
        typ: &Type,
        ssa: &mut HLSSA,
        prepare_fns: &mut Vec<PrepareFnEntry>,
    ) -> FunctionId {
        if let Some(entry) = prepare_fns.iter().find(|entry| entry.hlssa_type == *typ) {
            return entry.fn_id;
        }

        let fn_id = ssa.add_function(Self::unique_prepare_fn_name(prepare_fns));
        prepare_fns.push(PrepareFnEntry {
            hlssa_type: typ.clone(),
            fn_id,
        });

        let child_fns = match &typ.expr {
            TypeExpr::Array(inner, _) => {
                vec![Some(Self::get_or_create_prepare_fn(
                    inner,
                    ssa,
                    prepare_fns,
                ))]
            }
            TypeExpr::Tuple(element_types) => element_types
                .iter()
                .map(|elem_type| {
                    (!Self::is_leafless_result(elem_type))
                        .then(|| Self::get_or_create_prepare_fn(elem_type, ssa, prepare_fns))
                })
                .collect(),
            _ => Vec::new(),
        };

        let mut sb = HLSSABuilder::new(ssa);
        sb.modify_function(fn_id, |b| {
            b.function.add_return_type(typ.clone());
            let entry_block = b.function.get_entry_id();
            let location = SourceLocation::synthetic(b.function.get_name());
            let mut e = b.block(entry_block).with_source_location(location);
            let param = e.add_parameter(typ.clone());
            let result = Self::emit_prepare_body(&mut e, param, typ, &child_fns);
            e.terminate_return(vec![result]);
        });

        fn_id
    }

    fn emit_prepare_body(
        e: &mut HLBlockEmitter<'_>,
        value_id: ValueId,
        typ: &Type,
        child_fns: &[Option<FunctionId>],
    ) -> ValueId {
        match &typ.expr {
            TypeExpr::Field => e.write_witness(value_id),
            // `WideWitnessInts` splits a whole value written this wide into range-checked limbs.
            TypeExpr::Int(size) if *size > multi_cell_int_bits(e.field()) => {
                e.write_witness(value_id)
            }
            TypeExpr::Int(size) => {
                let as_field = e.cast_to_field(value_id);
                let witness = e.write_witness(as_field);
                Self::emit_bounded_int(e, witness, *size)
            }
            TypeExpr::Array(inner, size) => {
                let child_fn = child_fns
                    .first()
                    .copied()
                    .flatten()
                    .expect("array prepare function should have child function");
                let initial_array = Self::emit_default_witness_array(e, inner, *size);
                let prepared_array = e.build_counted_loop(
                    *size,
                    vec![(initial_array, typ.clone())],
                    |e, index, accumulators| {
                        let current_array = accumulators[0];
                        let elem = e.array_get(value_id, index);
                        let prepared = e.call(child_fn, vec![elem], 1);
                        let updated_array = e.array_set(current_array, index, prepared[0]);
                        vec![updated_array]
                    },
                );
                prepared_array[0]
            }
            TypeExpr::Tuple(element_types) => {
                let mut elems = Vec::with_capacity(element_types.len());
                for (i, child_fn) in child_fns.iter().enumerate() {
                    let elem = e.tuple_proj(value_id, i);
                    let prepared = match child_fn {
                        Some(child_fn) => e.call(*child_fn, vec![elem], 1)[0],
                        None => elem,
                    };
                    elems.push(prepared);
                }
                e.mk_tuple(elems, element_types.clone())
            }
            TypeExpr::WitnessOf(_) => value_id,
            _ => e.write_witness(value_id),
        }
    }

    /// `element` read as an `int(size)`, bounded here: by a boolean constraint at one bit, by a
    /// range check otherwise.
    fn emit_bounded_int(e: &mut HLBlockEmitter<'_>, element: ValueId, size: usize) -> ValueId {
        if size == 1 {
            let zero = e.field_const(e.field().constant(0));
            let one = e.field_const(e.field().constant(1));
            let x_sub_1 = e.usub(element, one);
            let x_times_x_sub_1 = e.umul(element, x_sub_1);
            e.assert_eq(x_times_x_sub_1, zero);
        } else {
            e.rangecheck(element, size);
        }

        // Unchecked: the range check (or boolean constraint) above bounds the element.
        e.cast_to(CastTarget::IntUnchecked(size), element)
    }

    /// Build a placeholder value that is witness-typed at the leaves. These
    /// seed the fill-loop accumulators of this pass, whose every slot is
    /// overwritten with a witness-leaved value before use. Making the
    /// placeholders witness-typed up front keeps the accumulator's inferred
    /// type stable across the loop, so untaint does not have to emit an
    /// (unrolled) pure→witness array conversion at the loop boundary.
    fn emit_default_witness_value(e: &mut HLBlockEmitter<'_>, typ: &Type) -> ValueId {
        match &typ.expr {
            TypeExpr::Field => {
                let zero = e.field_const(e.field().constant(0));
                e.cast_to_witness_of(zero)
            }
            TypeExpr::Int(size) => {
                let zero = e.int_const(IntBits::zero(*size));
                e.cast_to_witness_of(zero)
            }
            TypeExpr::Array(inner, size) => Self::emit_default_witness_array(e, inner, *size),
            TypeExpr::WitnessOf(inner) => Self::emit_default_witness_value(e, inner),
            TypeExpr::Tuple(element_types) => {
                let mut elems = Vec::with_capacity(element_types.len());
                for elem_type in element_types {
                    elems.push(Self::emit_default_witness_value(e, elem_type));
                }
                e.mk_tuple(elems, element_types.clone())
            }
            _ => todo!("Not implemented yet"),
        }
    }

    fn emit_default_witness_array(
        e: &mut HLBlockEmitter<'_>,
        inner: &Type,
        size: usize,
    ) -> ValueId {
        if size == 0 {
            return e.mk_seq(Vec::new(), SequenceTargetType::Array(0), inner.clone());
        }
        let default_elem = Self::emit_default_witness_value(e, inner);
        e.mk_repeated(
            default_elem,
            SequenceTargetType::Array(size),
            size,
            inner.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compiler::{
            Field,
            ssa::{DefaultSSAAnnotator, Terminator, hlssa::Constant},
        },
        driver::Driver,
        forgery,
    };
    use mavros_artifacts::{Bn254, InputValueOrdered};

    fn add_sink(ssa: &mut HLSSA, params: &[Type]) -> FunctionId {
        HLSSABuilder::new(ssa)
            .add_function("sink".to_string(), |fb| {
                let entry = fb.function.get_entry_id();
                let mut e = fb.test_block(entry);
                for ty in params {
                    e.add_parameter(ty.clone());
                }
                e.terminate_return(vec![]);
            })
            .0
    }

    fn snapshot(ssa: &HLSSA) -> String {
        ssa.to_string(&DefaultSSAAnnotator)
    }

    #[test]
    fn reference_arguments_preserve_mixed_order_and_call_location() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let params = vec![Type::field().ref_of(), Type::int(8), Type::int(32).ref_of()];
        let callee = add_sink(&mut ssa, &params);
        let location = SourceLocation::synthetic("reference boundary test");
        let args = HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.block(entry).with_source_location(location.clone());
            let args: Vec<_> = params
                .iter()
                .map(|ty| e.add_parameter(ty.clone()))
                .collect();
            e.call_unconstrained(callee, args.clone(), 0);
            e.terminate_return(vec![]);
            args
        });

        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);

        let entry = ssa.get_function(main).get_entry();
        let instructions: Vec<_> = entry.get_instructions().collect();
        let [
            OpCode::Load {
                result: first,
                ptr: first_ptr,
            },
            OpCode::Load {
                result: last,
                ptr: last_ptr,
            },
            OpCode::Call {
                function: CallTarget::Static(wrapper),
                args: lowered,
                unconstrained: true,
                ..
            },
        ] = instructions.as_slice()
        else {
            panic!("expected two loads followed by the boundary call: {instructions:?}")
        };
        assert_eq!((*first_ptr, *last_ptr), (args[0], args[2]));
        assert_eq!(*lowered, vec![*first, args[1], *last]);
        assert!(
            entry
                .get_instructions_with_source_locations()
                .all(|(_, source)| source == &location)
        );

        let wrapper = ssa.get_function(*wrapper);
        assert_eq!(
            wrapper.get_param_types(),
            vec![Type::field(), Type::int(8), Type::int(32)]
        );
        let values: Vec<_> = wrapper
            .get_entry()
            .get_parameter_values()
            .copied()
            .collect();
        let instructions: Vec<_> = wrapper.get_entry().get_instructions().collect();
        let [
            OpCode::Alloc {
                result: first_ref,
                value: first_value,
            },
            OpCode::Alloc {
                result: last_ref,
                value: last_value,
            },
            OpCode::Call {
                function: CallTarget::Static(target),
                args: reconstructed,
                unconstrained: false,
                ..
            },
        ] = instructions.as_slice()
        else {
            panic!("expected local refs and an ordinary call: {instructions:?}")
        };
        assert_eq!((*first_value, *last_value), (values[0], values[2]));
        assert_eq!(*target, callee);
        assert_eq!(*reconstructed, vec![*first_ref, values[1], *last_ref]);
        assert_eq!(ssa.get_function(callee).get_param_types(), params);
    }

    #[test]
    fn reference_wrapper_is_shared_across_callers_and_ordinary_calls_stay_intact() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let callee = add_sink(&mut ssa, &[Type::field().ref_of()]);
        let other = ssa.add_function("other".to_string());
        for caller in [main, other] {
            HLSSABuilder::new(&mut ssa).modify_function(caller, |fb| {
                let entry = fb.function.get_entry_id();
                let mut e = fb.test_block(entry);
                let arg = e.add_parameter(Type::field().ref_of());
                e.call_unconstrained(callee, vec![arg], 0);
                e.call(callee, vec![arg], 0);
                e.call_unconstrained(callee, vec![arg], 0);
                e.terminate_return(vec![]);
            });
        }
        let functions_before = ssa.get_function_ids().count();
        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
        assert_eq!(ssa.get_function_ids().count(), functions_before + 1);

        let mut wrappers = Vec::new();
        for caller in [main, other] {
            let entry = ssa.get_function(caller).get_entry();
            let original_arg = *entry.get_parameter_values().next().unwrap();
            let mut ordinary_calls = 0;
            for instruction in entry.get_instructions() {
                if let OpCode::Call {
                    function: CallTarget::Static(target),
                    args,
                    unconstrained,
                    ..
                } = instruction
                {
                    if *unconstrained {
                        wrappers.push(*target);
                        assert_ne!(*target, callee);
                        assert_ne!(args[0], original_arg);
                    } else {
                        ordinary_calls += 1;
                        assert_eq!(*target, callee);
                        assert_eq!(*args, vec![original_arg]);
                    }
                }
            }
            assert_eq!(ordinary_calls, 1);
        }
        assert_eq!(wrappers.len(), 4);
        assert!(wrappers.iter().all(|wrapper| *wrapper == wrappers[0]));
    }

    #[test]
    fn ordinary_reference_calls_are_unchanged() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let callee = add_sink(&mut ssa, &[Type::field().ref_of()]);
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let arg = e.add_parameter(Type::field().ref_of());
            e.call(callee, vec![arg], 0);
            e.terminate_return(vec![]);
        });
        let before = snapshot(&ssa);
        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
        assert_eq!(snapshot(&ssa), before);
    }

    #[test]
    fn reference_free_boundary_calls_need_no_wrapper_or_loads() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let callee = add_sink(&mut ssa, &[Type::field(), Type::int(8).array_of(3)]);
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let field = e.add_parameter(Type::field());
            let array = e.add_parameter(Type::int(8).array_of(3));
            e.call_unconstrained(callee, vec![field, array], 0);
            e.call_unconstrained(callee, vec![field, array], 0);
            e.terminate_return(vec![]);
        });
        // Void returns isolate argument lowering from the independent result preparation.
        let before = snapshot(&ssa);
        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
        assert_eq!(snapshot(&ssa), before);
    }

    #[test]
    fn reference_wrapper_preserves_returns_and_witness_preparation() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let callee = HLSSABuilder::new(&mut ssa)
            .add_function("read".to_string(), |fb| {
                fb.function.add_return_type(Type::field());
                let entry = fb.function.get_entry_id();
                let mut e = fb.test_block(entry);
                let arg = e.add_parameter(Type::field().ref_of());
                let value = e.load(arg);
                e.terminate_return(vec![value]);
            })
            .0;
        let result = HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            fb.function.add_return_type(Type::field());
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            let arg = e.add_parameter(Type::field().ref_of());
            let result = e.call_unconstrained(callee, vec![arg], 1)[0];
            e.terminate_return(vec![result]);
            result
        });
        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
        let entry = ssa.get_function(main).get_entry();
        let instructions: Vec<_> = entry.get_instructions().collect();
        let [
            OpCode::Load { .. },
            OpCode::Call {
                function: CallTarget::Static(wrapper),
                results: raw_results,
                unconstrained: true,
                ..
            },
            OpCode::Call {
                results: prepared,
                args: prepare_args,
                unconstrained: false,
                ..
            },
        ] = instructions.as_slice()
        else {
            panic!("expected load, boundary call, and result preparation: {instructions:?}")
        };
        assert_eq!(*prepared, vec![result]);
        assert_eq!(prepare_args, raw_results);
        assert_ne!(raw_results[0], result);
        assert_eq!(ssa.get_function(*wrapper).get_returns(), &[Type::field()]);
        assert!(matches!(
            entry.get_terminator(),
            Some(Terminator::Return(values)) if *values == vec![result]
        ));
    }

    #[test]
    #[should_panic(expected = "reference wrapper expects 1")]
    fn malformed_reference_call_reports_arity_as_an_ice() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let callee = add_sink(&mut ssa, &[Type::field().ref_of()]);
        HLSSABuilder::new(&mut ssa).modify_function(main, |fb| {
            let entry = fb.function.get_entry_id();
            let mut e = fb.test_block(entry);
            e.call_unconstrained(callee, vec![], 0);
            e.terminate_return(vec![]);
        });
        PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
    }
    #[test]
    fn only_leafless_unconstrained_results_skip_preparation() {
        let unit = Type::tuple_of(vec![]);
        for (return_type, needs_preparation) in [
            (unit.clone(), false),
            (unit.clone().array_of(2), false),
            (Type::field().array_of(0), true),
            (unit.clone().slice_of(), true),
            (Type::field().slice_of(), true),
            (Type::tuple_of(vec![unit, Type::field()]), true),
        ] {
            let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".into());
            let main = ssa.get_unique_entrypoint_id();
            let callee = ssa.add_function("callee".into());
            let mut sb = HLSSABuilder::new(&mut ssa);
            sb.modify_function(callee, |b| {
                b.function.add_return_type(return_type.clone());
                let entry = b.function.get_entry_id();
                let mut e = b
                    .block(entry)
                    .with_source_location(SourceLocation::synthetic("test"));
                let value = e.add_parameter(return_type.clone());
                e.terminate_return(vec![value]);
            });
            let mut result = None;
            sb.modify_function(main, |b| {
                b.function.add_return_type(return_type.clone());
                let entry = b.function.get_entry_id();
                let mut e = b
                    .block(entry)
                    .with_source_location(SourceLocation::synthetic("test"));
                let arg = e.add_parameter(return_type.clone());
                let value = e.call_unconstrained(callee, vec![arg], 1)[0];
                result = Some(value);
                e.terminate_return(vec![value]);
            });
            PrepareEntryPoint::process_unconstrained_calls(&mut ssa);
            let ops: Vec<_> = ssa
                .get_function(main)
                .get_entry()
                .get_instructions()
                .collect();
            assert_eq!(ops.len(), if needs_preparation { 2 } else { 1 });
            let OpCode::Call {
                results,
                function: CallTarget::Static(target),
                unconstrained: true,
                ..
            } = ops[0]
            else {
                panic!("original unconstrained call must survive");
            };
            assert_eq!(*target, callee);
            if !needs_preparation {
                assert_eq!(results, &[result.unwrap()]);
            }
            let Some(Terminator::Return(values)) =
                ssa.get_function(main).get_entry().get_terminator()
            else {
                panic!("missing return");
            };
            assert_eq!(values, &[result.unwrap()]);
            for (_, f) in ssa.iter_functions() {
                if f.get_name().starts_with("prepare_") {
                    assert!(!PrepareEntryPoint::is_leafless_result(
                        &f.get_param_types()[0]
                    ));
                }
            }
        }
    }

    #[test]
    fn absent_abi_return_has_no_slots_or_return_reconstruction() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".into());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            b.function.add_return_type(Type::tuple_of(vec![]));
            let entry = b.function.get_entry_id();
            let mut e = b
                .block(entry)
                .with_source_location(SourceLocation::synthetic("test"));
            let value = e.mk_tuple(vec![], vec![]);
            e.terminate_return(vec![value]);
        });
        PrepareEntryPoint::wrap_main(&mut ssa, false, Some(false), None);
        assert_eq!(
            ssa.get_unique_entrypoint().get_param_types(),
            vec![Type::blob(Type::int(64), 0)]
        );
        assert_eq!(
            ssa.iter_functions().count(),
            2,
            "unused return reconstruction should not be generated"
        );
    }

    /// Every witness write of the wrapper, as `(slot, pinned)` with no slot for a single write, in
    /// control-flow order: a loop body before the block after the loop.
    fn wrapper_writes(ssa: &HLSSA) -> Vec<(Option<EntrySlot>, bool)> {
        let function = ssa.get_unique_entrypoint();
        let mut writes = Vec::new();
        let mut seen = BTreeSet::new();
        let mut pending = vec![function.get_entry_id()];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let block = function.get_block(id);
            writes.extend(
                block
                    .get_instructions()
                    .filter_map(|instruction| match instruction {
                        OpCode::WriteWitness { .. } => Some((None, false)),
                        OpCode::WriteWitnesses { pinned, slot, .. } => Some((Some(*slot), *pinned)),
                        _ => None,
                    }),
            );
            match block.get_terminator() {
                Some(Terminator::Jmp(target, _)) => pending.push(*target),
                // The taken branch, a loop body, is visited before the fall-through.
                Some(Terminator::JmpIf(_, then_block, else_block)) => {
                    pending.push(*else_block);
                    pending.push(*then_block);
                }
                Some(Terminator::Return(_)) | None => {}
            }
        }
        writes
    }

    /// The constant one comes first; each parameter is one group naming its slot, pinned exactly
    /// when it is public. Where they land is `lay_out_entry_columns`'s to say, not their order here.
    #[test]
    fn each_parameter_is_one_group_pinned_when_public() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".into());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            for typ in [Type::field(), Type::int(8).array_of(2), Type::field()] {
                e.add_parameter(typ);
            }
            e.terminate_return(vec![]);
        });
        PrepareEntryPoint::wrap_main(&mut ssa, false, Some(false), Some(&[false, true, false]));

        let writes = wrapper_writes(&ssa);
        assert_eq!(
            writes[0],
            (Some(EntrySlot::One), true),
            "the constant one comes first, pinned"
        );
        let by_slot = |index: usize| -> Vec<bool> {
            writes
                .iter()
                .filter(|(slot, _)| *slot == Some(EntrySlot::Param(index)))
                .map(|(_, pinned)| *pinned)
                .collect()
        };
        assert_eq!(by_slot(1), vec![true], "the public parameter is pinned");
        assert_eq!(by_slot(0), vec![false], "a private parameter is unpinned");
        assert_eq!(by_slot(2), vec![false]);
    }

    #[test]
    fn absent_abi_return_rejects_live_ssa_results() {
        for typ in [Type::int(8), Type::field().array_of(0)] {
            let failure = std::panic::catch_unwind(|| {
                let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".into());
                let main = ssa.get_unique_entrypoint_id();
                HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
                    b.function.add_return_type(typ.clone());
                    let entry = b.function.get_entry_id();
                    let mut e = b.test_block(entry);
                    let value = e.add_parameter(typ);
                    e.terminate_return(vec![value]);
                });
                PrepareEntryPoint::wrap_main(&mut ssa, false, Some(false), None);
            })
            .expect_err("the wrapper must reject a nonempty result without an ABI return");
            let message = failure
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| failure.downcast_ref::<&str>().copied())
                .unwrap();
            assert!(message.contains("ABI without a return cannot discard nonempty SSA results"));
        }
    }

    #[test]
    fn a_parameter_column_above_its_width_is_refused() {
        let field = FieldConfig::bn254();
        for width in [129usize, 200] {
            let mut ssa = HLSSA::with_main(field, "main".to_string());
            let main = ssa.get_unique_entrypoint_id();
            HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
                b.function.add_return_type(Type::field());
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);
                let x = e.add_parameter(Type::int(width));
                let x = e.cast_to_field(x);
                e.terminate_return(vec![x]);
            });

            let accepts = |column: Field| {
                let input = InputValueOrdered::Int(IntBits::zero(width));
                forgery::accepts_the_forgery::<Bn254>(ssa.clone(), &[input], |ssa| {
                    let column = ssa.add_const(Constant::Field(column));
                    let value_from_blob = forgery::all_ops(ssa)
                        .find_map(|op| match op {
                            OpCode::BlobRead { result, .. } => Some(result),
                            _ => None,
                        })
                        .unwrap();
                    let num_forged_ops = forgery::replace_hints(ssa, |op| match *op {
                        OpCode::Cast {
                            result,
                            value,
                            target: CastTarget::Field,
                        } if value == value_from_blob => Some(OpCode::Cast {
                            result,
                            value: column,
                            target: CastTarget::Nop,
                        }),
                        _ => None,
                    });
                    assert_eq!(num_forged_ops, 1, "int{width}: the read is cast only once");
                })
            };
            let smallest_rejected_value = field.two_pow(width);
            let largest_accepted_value = smallest_rejected_value - field.constant(1u64);
            assert!(
                accepts(largest_accepted_value),
                "int{width}: its largest value is refused"
            );
            assert!(
                !accepts(smallest_rejected_value),
                "int{width}: 2^{width} is accepted"
            );
        }
    }

    /// A prover that adds `2^w` to one limb of a wide parameter and takes one from the next keeps
    /// the integer the limbs spell. Only the limb's range check refuses it, so each limb's check is
    /// load-bearing.
    #[test]
    fn a_wide_parameter_limb_out_of_range_is_refused() {
        let field = FieldConfig::bn254();
        let bits = 300;
        let mut ssa = HLSSA::with_main(field, "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            b.function.add_return_type(Type::field());
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let x = e.add_parameter(Type::int(bits));
            let x = e.cast_to_field(x);
            e.terminate_return(vec![x]);
        });
        // Every limb is all ones, so each forgery leaves only the limb under test out of range.
        let input = InputValueOrdered::Int(IntBits::all_ones(bits));
        let widths = int_limb_widths(bits, field);
        let all_ones = |width: usize| field.two_pow(width) - field.constant(1u64);

        let accepts = |forged: Vec<(usize, Field)>| {
            forgery::accepts_the_forgery::<Bn254>(ssa.clone(), &[input.clone()], |ssa| {
                // The parameter's limbs are the columns after the constant one.
                let column_of = |column: ValueId| match ssa.get_const(column).as_deref() {
                    Some(Constant::Int(bits)) => bits.limbs()[0] as usize,
                    _ => panic!("an entry column is constant outside a loop"),
                };
                let mut limbs: Vec<(usize, ValueId)> = ssa
                    .get_unique_entrypoint()
                    .get_entry()
                    .get_instructions()
                    .filter_map(|op| match op {
                        OpCode::WriteWitness {
                            result: Some(result),
                            column: Some(column),
                            ..
                        } => Some((column_of(*column), *result)),
                        _ => None,
                    })
                    .filter(|(column, _)| (1..=widths.len()).contains(column))
                    .collect();
                limbs.sort();
                assert_eq!(limbs.len(), widths.len(), "one column per limb");
                for (index, value) in forged {
                    let value = ssa.add_const(Constant::Field(value));
                    let replaced = forgery::replace_hints(ssa, |op| match *op {
                        OpCode::WriteWitness {
                            result: Some(result),
                            column: Some(column),
                            ..
                        } if result == limbs[index].1 => Some(OpCode::WriteWitness {
                            result: Some(result),
                            value,
                            column: Some(column),
                        }),
                        _ => None,
                    });
                    assert_eq!(replaced, 1, "limb {index} is written once");
                }
            })
        };

        assert!(accepts(vec![]), "the honest limbs are refused");
        for (index, width) in widths.iter().enumerate() {
            let mut forged = vec![(index, all_ones(*width) + field.two_pow(*width))];
            if let Some(next) = widths.get(index + 1) {
                forged.push((index + 1, all_ones(*next) - field.constant(1u64)));
            }
            assert!(
                !accepts(forged),
                "limb {index} of {} past 2^{width} is accepted",
                widths.len()
            );
        }
    }

    /// A wide parameter cut narrower than the field's default limb takes a column per limb of the
    /// cut `WideWitnessInts` chose, which its type alone does not say: the layout reads it from the
    /// program.
    #[test]
    fn a_wide_parameter_cut_narrower_than_the_default_is_laid_out_at_its_cut() {
        let field = FieldConfig::bn254();
        let bits = 300;
        let mut ssa = HLSSA::with_main(field, "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            b.function.add_return_type(Type::field());
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let x = e.add_parameter(Type::int(bits));
            let x = e.cast_to_field(x);
            e.terminate_return(vec![x]);
        });
        let narrower = int_limb_widths(bits, field)[0] / 2;
        let input = InputValueOrdered::Int(IntBits::all_ones(bits));

        let dumps = tempfile::TempDir::new().unwrap();
        let mut driver = Driver::from_ssa(ssa.clone(), dumps.path().to_path_buf(), false);
        driver.set_max_limb_bits(narrower);
        driver.make_struct_access_static().unwrap();
        driver.monomorphize().unwrap();
        driver.spill_witness().unwrap();
        let layout = driver.entry_column_layout().unwrap().clone();
        assert_eq!(
            layout.columns(EntrySlot::Param(0)),
            Some(1..1 + bits.div_ceil(narrower)),
            "one column per limb of the narrower cut"
        );

        assert!(
            forgery::accepts_the_forgery_with::<Bn254>(
                ssa,
                &[input],
                |driver| driver.set_max_limb_bits(narrower),
                |_| {}
            ),
            "the honest limbs of the narrower cut are refused"
        );
    }
}
