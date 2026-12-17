//! The code generation path from HLSSA to Mavros VM bytecode.

pub mod layout;

use mavros_artifacts::FieldConfig;
use mavros_int_semantics::int_bits::HOST_LIMB_BITS;

use crate::{
    collections::HashMap,
    compiler::{
        analysis::{
            flow_analysis::{CFG, FlowAnalysis},
            types::{FunctionTypeInfo, TypeInfo},
        },
        codegen::{
            CodeGenOptions,
            bytecode::layout::{
                ConstantPoolInterner, DOUBLE_LANE_BITS, FrameLayouter, GlobalFrameLayouter, Lane,
                SPREAD_MAX_BITS, for_each_constant_word, int_cell_count, int_lane,
            },
        },
        passes::wide_witness_ints::multi_cell_int_bits,
        ssa::{
            BlockId, FunctionId, Instruction, SourceLocation, Terminator, ValueId,
            hlssa::{
                self, BinaryArithOpKind, CmpKind, DMatrix, Endianness, HLBlock, HLFunction, HLSSA,
                HLSSAConstantsSnapshot, LookupTarget, Radix, RefCountOp, Type, TypeExpr,
            },
        },
        util::ice_non_elided_tuple,
    },
    vm::{self, bytecode},
};

/// Panic on a binary arithmetic operation whose operands do not cover the cells it will read.
///
/// Integer opcodes read operands as [`int_cell_count`] cells of the **result's** width, so an
/// operand with a different cell count would be read across the neighboring frame slot.
fn check_operand_extents(
    kind: BinaryArithOpKind,
    type_info: &FunctionTypeInfo,
    result: ValueId,
    lhs: ValueId,
    rhs: ValueId,
) {
    let TypeExpr::Int(bits) = type_info.get_value_type(result).expr else {
        return;
    };
    let cells = int_cell_count(bits);
    for (operand, side) in [(lhs, "left"), (rhs, "right")] {
        let TypeExpr::Int(operand_bits) = type_info.get_value_type(operand).expr else {
            continue;
        };
        assert!(
            int_cell_count(operand_bits) == cells,
            "ICE: {kind:?}'s {side} operand is an int{operand_bits}, which does not cover the \
             {cells} frame cell(s) this opcode reads for an int{bits} result"
        );
    }
}

fn vm_source_location(location: &SourceLocation) -> bytecode::SourceLocation {
    bytecode::SourceLocation::new(
        location.file.to_string(),
        location.start.line,
        location.start.column,
    )
}

/// Materialize every constant `ValueId` referenced by `function` into the function's frame at
/// entry.
///
/// Multi-cell constants are interned into the program-global constant pool (`pool`) and loaded with
/// a single `MovConstPool`, so one copy is shared across every function that references them.
/// Single-cell scalars are spilled inline as a `MovConst`, which is already as compact as a pool
/// load.
fn materialize_constants(
    function: &HLFunction,
    constants: &HLSSAConstantsSnapshot,
    pool: &mut ConstantPoolInterner,
    layouter: &mut FrameLayouter,
    emitter: &mut EmitterState,
) {
    let mut referenced: crate::collections::HashSet<ValueId> =
        crate::collections::HashSet::default();
    for (_, block) in function.get_blocks() {
        for instr in block.get_instructions() {
            for vid in instr.get_inputs() {
                if constants.contains_key(vid) {
                    referenced.insert(*vid);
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

    // Sort for determinism: HashSet iteration order is non-deterministic but the emitted bytecode
    // must be stable across runs.
    let mut referenced: Vec<ValueId> = referenced.into_iter().collect();
    referenced.sort_by_key(|v| v.0);

    for vid in referenced {
        let constant = constants.get(&vid).expect("vid is in constants").as_ref();
        let cells = constant_cell_count(constant, layouter);
        let res = match constant {
            hlssa::Constant::Int(v) => layouter.alloc_int(vid, v.bits()),
            hlssa::Constant::Field(_) => layouter.alloc_field(vid),
            hlssa::Constant::Blob(_) => layouter.alloc_long_data(vid, cells),
            hlssa::Constant::FnPtr(_) => ice!("FnPtr constants not supported in codegen"),
        };

        // Multi-cell constants (fields, u128s, blobs) are interned into the program-global constant
        // pool and loaded with a single `MovConstPool`, sharing one copy across every function that
        // references them. Single-cell scalars stay inline: a `MovConst` is already as small as a
        // pool load, so pooling them would only add indirection.
        if cells >= 2 {
            let pool_offset = pool.intern(vid, constant);
            emitter.push_op(bytecode::OpCode::MovConstPool {
                res,
                pool_offset,
                size: cells,
            });
        } else {
            spill_constant_to_frame(constant, res, emitter);
        }
    }
}

/// The number of words [`for_each_constant_word`] emits for `value`, checked to fill the frame slot
/// `layouter` gives it.
///
/// It is also the `mov_const_pool` copy size, so the copy and the words cannot drift apart.
fn constant_cell_count(value: &hlssa::Constant, layouter: &FrameLayouter) -> usize {
    let mut count = 0usize;
    for_each_constant_word(value, &mut |_| count += 1);
    assert_eq!(
        count,
        constant_slot_cells(value, layouter),
        "a constant's words fill its frame slot"
    );
    count
}

/// The cells the frame layout gives `value`, which its words must fill exactly.
fn constant_slot_cells(value: &hlssa::Constant, layouter: &FrameLayouter) -> usize {
    match value {
        hlssa::Constant::Int(v) => int_cell_count(v.bits()),
        hlssa::Constant::Field(_) => layouter.type_size(&Type::field()),
        hlssa::Constant::Blob(blob) => blob
            .elements
            .iter()
            .map(|element| constant_slot_cells(element, layouter))
            .sum(),
        hlssa::Constant::FnPtr(_) => ice!("FnPtr constants not supported in codegen"),
    }
}

/// Spill `value` into `res` inline, one `MovConst` per word, in the layout defined by
/// [`for_each_constant_word`] (the same layout the constant pool uses).
fn spill_constant_to_frame(
    value: &hlssa::Constant,
    res: bytecode::FramePosition,
    emitter: &mut EmitterState,
) {
    let mut offset = 0isize;
    for_each_constant_word(value, &mut |word| {
        emitter.push_op(bytecode::OpCode::MovConst {
            res: res.offset(offset),
            val: word,
        });
        offset += 1;
    });
}

// CODE GENERATOR
// ================================================================================================

/// Representation of witness values in generated bytecode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessMode {
    Ad,
    Verifier,
}

/// The code generator that lowers HLSSA to Mavros bytecode.
pub struct CodeGen {
    options: CodeGenOptions,
    mode: WitnessMode,
}

impl CodeGen {
    pub fn new(options: CodeGenOptions, mode: WitnessMode) -> Self {
        Self { options, mode }
    }

    pub fn run(&self, ssa: &HLSSA, cfg: &FlowAnalysis, type_info: &TypeInfo) -> bytecode::Program {
        let global_layouter = GlobalFrameLayouter::new(ssa, self.mode);
        let mut const_pool = ConstantPoolInterner::new();
        let constants = ssa.const_snapshot();

        // Entry points are emitted first, in entry-table order; the remaining functions follow.
        let entry_ids: Vec<FunctionId> = if self.mode == WitnessMode::Verifier {
            vec![ssa.get_entry_points()[bytecode::ENTRY_AD]]
        } else {
            ssa.get_entry_points().to_vec()
        };
        let mut reachable = crate::collections::HashSet::default();
        if self.mode == WitnessMode::Verifier {
            let mut pending = entry_ids.clone();
            while let Some(id) = pending.pop() {
                if reachable.insert(id) {
                    pending.extend(cfg.get_call_graph().get_callees(id));
                }
            }
        }
        let function_order: Vec<FunctionId> = entry_ids
            .iter()
            .copied()
            .chain(ssa.get_function_ids().filter(|id| {
                !entry_ids.contains(id)
                    && (self.mode != WitnessMode::Verifier || reachable.contains(id))
            }))
            .collect();

        let mut functions = Vec::new();
        let mut function_ids = HashMap::default();
        let mut cur_fn_begin = 0;

        for function_id in function_order {
            let mut function = self.run_function(
                ssa.field(),
                ssa.get_function(function_id),
                cfg.get_function_cfg(function_id),
                type_info.get_function(function_id),
                &global_layouter,
                &constants,
                &mut const_pool,
            );
            function_ids.insert(function_id, cur_fn_begin);
            cur_fn_begin += function.code.len();
            if self.mode == WitnessMode::Verifier {
                function.name = format!("verifier_{}", function.name);
            }
            functions.push(function);
        }

        let mut cur_fun_off = 0;
        for function in functions.iter_mut() {
            for op in function.code.iter_mut() {
                match op {
                    bytecode::OpCode::Call { func, .. } => {
                        func.0 = *function_ids.get(&FunctionId(func.0 as u64)).unwrap() as isize;
                    }
                    bytecode::OpCode::Jmp { target } => {
                        target.0 += cur_fun_off as isize;
                    }
                    bytecode::OpCode::JmpIf { if_t, if_f, .. } => {
                        if_t.0 += cur_fun_off as isize;
                        if_f.0 += cur_fun_off as isize;
                    }
                    _ => {}
                }
            }
            cur_fun_off += function.code.len();
        }

        let entry_blob_cell_count = if self.mode == WitnessMode::Verifier {
            0
        } else {
            let witgen_entry = *ssa
                .get_entry_points()
                .get(bytecode::ENTRY_WITGEN)
                .expect("SSA has no witgen entry point");
            match ssa.get_function(witgen_entry).get_param_types().as_slice() {
                [
                    Type {
                        expr: TypeExpr::Blob(elem, len),
                    },
                ] => len * elem.blob_cells(ssa.field()),
                // A program with no inputs and no declared return gets a zero-length blob.
                // Since nothing reads it, the blob gets DCE-d away.
                [] => 0,
                // An entry that is neither has not been through `PrepareEntryPoint`, so it has no
                // input blob width. Codegen still runs (disassembling a hand-built function is how
                // tests read back the width-to-opcode choice), but the program is inspectable, not
                // runnable: the interpreter checks the supplied input count against this field
                // before executing, and for a Noir program the driver checks it against the ABI.
                _ => 0,
            }
        };

        bytecode::Program {
            constraint_layouts: None,
            functions,
            field: ssa.field().id(),
            entry_points: if self.mode == WitnessMode::Verifier {
                vec![bytecode::NO_ENTRY_POINT, bytecode::NO_ENTRY_POINT, 0]
            } else {
                (0..entry_ids.len()).collect()
            },
            entry_blob_cell_count,
            global_frame_size: global_layouter.total_size,
            constant_pool: const_pool.into_pool(),
        }
    }

    fn is_heap_allocated(&self, ty: &Type) -> bool {
        ty.is_heap_allocated() && !(self.mode == WitnessMode::Verifier && ty.is_witness_of())
    }

    fn run_function(
        &self,
        field: FieldConfig,
        function: &HLFunction,
        cfg: &CFG,
        type_info: &FunctionTypeInfo,
        global_layouter: &GlobalFrameLayouter,
        constants: &HLSSAConstantsSnapshot,
        pool: &mut ConstantPoolInterner,
    ) -> bytecode::Function {
        let mut layouter = FrameLayouter::new(field, self.mode);
        let entry = function.get_entry();
        let fallback_location = function
            .get_entry()
            .first_location()
            .cloned()
            .unwrap_or_else(|| SourceLocation::synthetic(function.get_name()));
        let mut emitter =
            EmitterState::new(field, self.mode, vm_source_location(&fallback_location));

        // Entry block params need to be allocated at the beginning of the frame (after return
        // address and return data pointer)
        for (param, tp) in entry.get_parameters() {
            layouter.alloc_value(*param, tp);
        }

        materialize_constants(function, constants, pool, &mut layouter, &mut emitter);

        self.run_block_body(
            function,
            function.get_entry_id(),
            entry,
            type_info,
            cfg,
            &mut layouter,
            &mut emitter,
            global_layouter,
        );

        for block_id in cfg.get_domination_pre_order() {
            if block_id == function.get_entry_id() {
                continue;
            }
            let block = function.get_block(block_id);
            for (param, tp) in block.get_parameters() {
                layouter.alloc_value(*param, tp);
            }
            self.run_block_body(
                function,
                block_id,
                block,
                type_info,
                cfg,
                &mut layouter,
                &mut emitter,
                global_layouter,
            );
        }

        // Reserve scratch for loop back-edge.
        let max_loop_scratch = function
            .get_blocks()
            .filter(|(block_id, _)| cfg.is_loop_entry(**block_id))
            .map(|(_, block)| {
                block
                    .get_parameters()
                    .map(|(_, tp)| layouter.type_size(tp))
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0);
        let scratch_base = layouter.alloc_scratch(max_loop_scratch);

        for (block_id, block) in function.get_blocks() {
            let mut exit_instruction_cursor: usize = emitter.block_exits[&block_id];
            match block.get_terminator().unwrap() {
                Terminator::Jmp(tgt, args) => {
                    if cfg.dominates(*tgt, *block_id) {
                        // Back-edge: an argument that sits in the slot of another parameter of
                        // the loop header is copied to scratch first, so that no move reads a
                        // slot an earlier move wrote. Every other argument is moved directly, and
                        // one that already sits in its parameter's slot is left there. Slots are
                        // compared rather than values because a cast that costs nothing shares
                        // the slot of its operand. The slots reserved for the moves this skips
                        // stay behind the jump.
                        let header_slots: crate::collections::HashSet<usize> = function
                            .get_block(*tgt)
                            .get_parameters()
                            .map(|(param, _)| layouter.get_value(*param).0)
                            .collect();
                        let mut scratch_frame_offset = 0isize;
                        for (arg, (param, tp)) in
                            args.iter().zip(function.get_block(*tgt).get_parameters())
                        {
                            let size = layouter.type_size(tp);
                            let source = layouter.get_value(*arg);
                            let target = layouter.get_value(*param);
                            if source.0 != target.0 && header_slots.contains(&source.0) {
                                emitter.code[exit_instruction_cursor] =
                                    bytecode::OpCode::MovFrame {
                                        size,
                                        target: scratch_base.offset(scratch_frame_offset),
                                        source,
                                    };
                                exit_instruction_cursor += 1;
                            }
                            scratch_frame_offset += size as isize;
                        }
                        let mut scratch_frame_offset = 0isize;
                        for (arg, (param, tp)) in
                            args.iter().zip(function.get_block(*tgt).get_parameters())
                        {
                            let size = layouter.type_size(tp);
                            let source = layouter.get_value(*arg);
                            let target = layouter.get_value(*param);
                            if source.0 != target.0 {
                                let source = if header_slots.contains(&source.0) {
                                    scratch_base.offset(scratch_frame_offset)
                                } else {
                                    source
                                };
                                emitter.code[exit_instruction_cursor] =
                                    bytecode::OpCode::MovFrame {
                                        size,
                                        target,
                                        source,
                                    };
                                exit_instruction_cursor += 1;
                            }
                            scratch_frame_offset += size as isize;
                        }
                    } else {
                        for (arg, (param, tp)) in
                            args.iter().zip(function.get_block(*tgt).get_parameters())
                        {
                            let size = layouter.type_size(tp);
                            emitter.code[exit_instruction_cursor] = bytecode::OpCode::MovFrame {
                                size,
                                target: layouter.get_value(*param),
                                source: layouter.get_value(*arg),
                            };
                            exit_instruction_cursor += 1;
                        }
                    }
                    emitter.code[exit_instruction_cursor] = bytecode::OpCode::Jmp {
                        target: bytecode::JumpTarget(
                            *emitter.block_entrances.get(&tgt).unwrap() as isize
                        ),
                    };
                }
                Terminator::JmpIf(cond, if_t, if_f) => {
                    emitter.code[exit_instruction_cursor] = bytecode::OpCode::JmpIf {
                        cond: layouter.get_value(*cond),
                        if_t: bytecode::JumpTarget(
                            *emitter.block_entrances.get(&if_t).unwrap() as isize
                        ),
                        if_f: bytecode::JumpTarget(
                            *emitter.block_entrances.get(&if_f).unwrap() as isize
                        ),
                    };
                }
                Terminator::Return(_) => {
                    // Nothing to do, returns are correct right away
                }
            }
        }

        bytecode::Function {
            name: function.get_name().to_string(),
            frame_size: layouter.next_free,
            code: emitter.code,
            source_locations: emitter.source_locations,
        }
    }

    fn run_block_body(
        &self,
        function: &HLFunction,
        block_id: BlockId,
        block: &HLBlock,
        type_info: &FunctionTypeInfo,
        cfg: &CFG,
        layouter: &mut FrameLayouter,
        emitter: &mut EmitterState,
        global_layouter: &GlobalFrameLayouter,
    ) {
        let block_location = block
            .first_location()
            .or_else(|| function.get_entry().first_location())
            .cloned()
            .unwrap_or_else(|| SourceLocation::synthetic(function.get_name()));
        emitter.set_source_location(vm_source_location(&block_location));
        emitter.enter_block(block_id);

        // Two arm shapes appear below.
        //
        // An operation whose two signed forms emit the **same** opcode lists both variants in the
        // pattern — `UAdd | SAdd`, `UMul | SMul`, `UShl | SShl` — so that adding a
        // `BinaryArithOpKind` is a compile error here rather than a silent fall-through to the
        // catch-all panic.
        //
        // One whose forms emit **different** opcodes binds the kind instead
        // (`kind @ (UDiv | SDiv)`) and matches on `kind.is_signed()` alongside the operand type,
        // because then the opcode choice is a joint fact about both the reading and the width.
        for (instruction, source_location) in block.get_instructions_with_source_locations() {
            emitter.set_source_location(vm_source_location(source_location));

            if let hlssa::OpCode::BinaryArithOp {
                kind,
                result,
                lhs,
                rhs,
            } = instruction
            {
                check_operand_extents(*kind, type_info, *result, *lhs, *rhs);
            }

            match instruction {
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UAdd | BinaryArithOpKind::SAdd,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Field => {
                        let result = layouter.alloc_field(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::AddField {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::AddInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::AddInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::AddIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    TypeExpr::WitnessOf(_) if self.mode == WitnessMode::Verifier => {
                        let result = layouter.alloc_field(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::AddField {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    TypeExpr::WitnessOf(_) => {
                        let result = layouter.alloc_ptr(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::AddBoxed {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    t => ice!("Unsupported type for addition: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::USub | BinaryArithOpKind::SSub,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Field => {
                        let result = layouter.alloc_field(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::SubField {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::SubInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::SubInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::SubIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for subtraction: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: kind @ (BinaryArithOpKind::UDiv | BinaryArithOpKind::SDiv),
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match (kind.is_signed(), &type_info.get_value_type(*val).expr) {
                    (false, TypeExpr::Field) => {
                        let result = layouter.alloc_field(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::DivField {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    (false, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::UdivInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::UdivInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::UdivIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    (true, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::SdivInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::SdivInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::SdivIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    (signed, t) => ice!(
                        "Unsupported type for {} division: {:?}",
                        if signed { "signed" } else { "unsigned" },
                        t
                    ),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: kind @ (BinaryArithOpKind::URem | BinaryArithOpKind::SRem),
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match (kind.is_signed(), &type_info.get_value_type(*val).expr) {
                    (_, TypeExpr::Field) => {
                        ice!("Modulo is not defined on field elements")
                    }
                    (false, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::UremInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::UremInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::UremIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    (true, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::SremInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::SremInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::SremIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    (signed, t) => ice!(
                        "Unsupported type for {} modulo: {:?}",
                        if signed { "signed" } else { "unsigned" },
                        t
                    ),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UMul | BinaryArithOpKind::SMul,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Field => {
                        let result = layouter.alloc_field(*val);
                        emitter.push_field_op(bytecode::FieldOpCode::MulField {
                            res: result,
                            a: layouter.get_value(*op1),
                            b: layouter.get_value(*op2),
                        });
                    }
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::MulInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::MulInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::MulIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for multiplication: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::And,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Field => {
                        ice!("Unsupported: field and");
                    }
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::AndInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::AndInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::AndIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for bitwise and: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::Or,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::OrInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::OrInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::OrIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for bitwise or: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::Xor,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::XorInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::XorInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::XorIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for bitwise xor: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UShl | BinaryArithOpKind::SShl,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match &type_info.get_value_type(*val).expr {
                    TypeExpr::Int(bits) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::ShlInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::ShlInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::ShlIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    t => ice!("Unsupported type for shift left: {:?}", t),
                },
                hlssa::OpCode::BinaryArithOp {
                    kind: kind @ (BinaryArithOpKind::UShr | BinaryArithOpKind::SShr),
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => match (kind.is_signed(), &type_info.get_value_type(*val).expr) {
                    (false, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                // `bits` only masks the amount, as LLVM does; a logical shift
                                // cannot exceed the width, so nothing is re-masked.
                                emitter.push_op(bytecode::OpCode::UshrInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::UshrInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::UshrIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    // Sign-fill, matching Noir and `IntArithOp::AShr` on the LLVM side. Needs
                    // `bits` both to reduce the amount and because the sign lives at `bits - 1`.
                    (true, TypeExpr::Int(bits)) => {
                        let result = layouter.alloc_int(*val, *bits);
                        match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_op(bytecode::OpCode::AshrInt {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Double => {
                                emitter.push_op(bytecode::OpCode::AshrInt128 {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                            Lane::Wide => {
                                emitter.push_op(bytecode::OpCode::AshrIntn {
                                    res: result,
                                    a: layouter.get_value(*op1),
                                    b: layouter.get_value(*op2),
                                    bits: *bits as u64,
                                });
                            }
                        }
                    }
                    (signed, t) => ice!(
                        "Unsupported type for {} shift right: {:?}",
                        if signed { "signed" } else { "unsigned" },
                        t
                    ),
                },
                hlssa::OpCode::Cmp {
                    kind: kind @ (CmpKind::ULt | CmpKind::SLt),
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => {
                    let result_bits = match &type_info.get_value_type(*val).expr {
                        TypeExpr::Int(bits) => *bits,
                        t => ice!("Unsupported result type for comparison: {:?}", t),
                    };
                    let result = layouter.alloc_int(*val, result_bits);
                    let lhs_type = type_info.get_value_type(*op1);
                    let rhs_type = type_info.get_value_type(*op2);
                    match (kind.is_signed(), &lhs_type.expr, &rhs_type.expr) {
                        // Unequal operand widths fall through to the catch-all below, as a
                        // comparison the elaborator should never have produced.
                        (signed, TypeExpr::Int(lhs_bits), TypeExpr::Int(rhs_bits))
                            if *lhs_bits == *rhs_bits =>
                        {
                            emitter.push_op(int_ordering(
                                signed,
                                *lhs_bits,
                                result,
                                layouter.get_value(*op1),
                                layouter.get_value(*op2),
                            ));
                        }
                        (false, TypeExpr::Field, TypeExpr::Field) => {
                            emitter.push_field_op(bytecode::FieldOpCode::LtField {
                                res: result,
                                a: layouter.get_value(*op1),
                                b: layouter.get_value(*op2),
                            })
                        }
                        _ => ice!(
                            "unsupported args for `{}`: {} {}",
                            kind.symbol(),
                            lhs_type,
                            rhs_type
                        ),
                    }
                }
                hlssa::OpCode::Cmp {
                    kind: CmpKind::Eq,
                    result: val,
                    lhs: op1,
                    rhs: op2,
                } => {
                    let result_bits = match &type_info.get_value_type(*val).expr {
                        TypeExpr::Int(bits) => *bits,
                        t => ice!("Unsupported result type for comparison: {:?}", t),
                    };
                    let result = layouter.alloc_int(*val, result_bits);
                    let lhs_type = type_info.get_value_type(*op1);
                    let rhs_type = type_info.get_value_type(*op2);
                    match (&lhs_type.expr, &rhs_type.expr) {
                        // Equality is a comparison of raw patterns, so one arm serves both readings
                        (TypeExpr::Int(lhs_bits), TypeExpr::Int(rhs_bits))
                            if *lhs_bits == *rhs_bits =>
                        {
                            match int_lane(*lhs_bits) {
                                Lane::Cell => {
                                    emitter.push_op(bytecode::OpCode::EqInt {
                                        res: result,
                                        a: layouter.get_value(*op1),
                                        b: layouter.get_value(*op2),
                                    });
                                }
                                Lane::Double => {
                                    emitter.push_op(bytecode::OpCode::EqInt128 {
                                        res: result,
                                        a: layouter.get_value(*op1),
                                        b: layouter.get_value(*op2),
                                    });
                                }
                                Lane::Wide => {
                                    emitter.push_op(bytecode::OpCode::EqIntn {
                                        res: result,
                                        a: layouter.get_value(*op1),
                                        b: layouter.get_value(*op2),
                                        bits: *lhs_bits as u64,
                                    });
                                }
                            }
                        }
                        (TypeExpr::Field, TypeExpr::Field) => {
                            emitter.push_field_op(bytecode::FieldOpCode::EqField {
                                res: result,
                                a: layouter.get_value(*op1),
                                b: layouter.get_value(*op2),
                            });
                        }
                        _ => ice!("unsupported args {} {}", lhs_type, rhs_type),
                    }
                }
                hlssa::OpCode::Cast {
                    result: r,
                    value: v,
                    target: tgt,
                } => {
                    let l_type = type_info.get_value_type(*v);
                    let r_type = type_info.get_value_type(*r);
                    if matches!(
                        tgt,
                        hlssa::CastTarget::Map(_)
                            | hlssa::CastTarget::ValueOf
                            | hlssa::CastTarget::FieldLimbs
                            | hlssa::CastTarget::IntUnchecked(_)
                    ) {
                        ice!(
                            "{} cast should have been lowered before bytecode codegen",
                            tgt
                        );
                    }
                    if matches!(tgt, hlssa::CastTarget::WitnessOf) {
                        // PureToWitnessRef reads a Field from the frame.
                        // If the source is not Field-sized, cast to Field first.
                        let field_pos = if l_type.expr != TypeExpr::Field {
                            let tmp = layouter.alloc_temp_field();
                            match &l_type.expr {
                                TypeExpr::Int(bits) => match int_lane(*bits) {
                                    Lane::Cell => {
                                        emitter.push_field_op(
                                            bytecode::FieldOpCode::CastIntToField {
                                                res: tmp,
                                                a: layouter.get_value(*v),
                                            },
                                        );
                                    }
                                    Lane::Double => {
                                        emitter.push_field_op(
                                            bytecode::FieldOpCode::CastInt128ToField {
                                                res: tmp,
                                                a: layouter.get_value(*v),
                                            },
                                        );
                                    }
                                    Lane::Wide => {
                                        emitter.push_field_op(
                                            bytecode::FieldOpCode::CastIntnToField {
                                                res: tmp,
                                                a: layouter.get_value(*v),
                                                bits: *bits as u64,
                                            },
                                        );
                                    }
                                },
                                t => ice!("Unsupported witness cast source: {:?}", t),
                            }
                            tmp
                        } else {
                            layouter.get_value(*v)
                        };
                        emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                            bytecode::FieldOpCode::VerifierConstant {
                                res: layouter.alloc_field(*r),
                                v: field_pos,
                            }
                        } else {
                            bytecode::FieldOpCode::PureToWitnessRef {
                                res: layouter.alloc_ptr(*r),
                                v: field_pos,
                            }
                        });
                        continue;
                    }
                    let is_nop = matches!(
                        tgt,
                        hlssa::CastTarget::Nop | hlssa::CastTarget::ArrayToSlice
                    ) || l_type.expr == r_type.expr
                        || (l_type.is_witness_of() && r_type.is_witness_of());
                    if is_nop {
                        let pos = layouter.variables[v];
                        layouter.variables.insert(*r, pos);
                        continue;
                    }
                    let result = layouter.alloc_value(*r, &r_type);
                    match (&l_type.expr, &r_type.expr) {
                        (TypeExpr::Int(source_bits), TypeExpr::Int(target_bits)) => {
                            match (int_lane(*source_bits), int_lane(*target_bits)) {
                                (Lane::Cell, Lane::Cell) => {
                                    // Both sides are one cell, so the copy is one cell and there
                                    // is nothing above it to fill: only the width can narrow.
                                    emitter.push_op(bytecode::OpCode::MovFrame {
                                        target: result,
                                        source: layouter.get_value(*v),
                                        size: 1,
                                    });
                                    if target_bits < source_bits {
                                        emitter.push_op(bytecode::OpCode::TruncateInt {
                                            res: result,
                                            a: result,
                                            to_bits: *target_bits as u64,
                                        });
                                    }
                                }
                                (Lane::Double, Lane::Cell) => {
                                    // A prefix copy, so no `target_bits < source_bits` test.
                                    let target_cells = int_cell_count(*target_bits);
                                    emitter.push_op(bytecode::OpCode::MovFrame {
                                        target: result,
                                        source: layouter.get_value(*v),
                                        size: target_cells,
                                    });
                                    if *target_bits % HOST_LIMB_BITS != 0 {
                                        emitter.push_op(bytecode::OpCode::TruncateInt {
                                            res: result,
                                            a: result,
                                            to_bits: *target_bits as u64,
                                        });
                                    }
                                }
                                (Lane::Cell, Lane::Double) => {
                                    let source_cells = int_cell_count(*source_bits);
                                    let target_cells = int_cell_count(*target_bits);
                                    emitter.push_op(bytecode::OpCode::MovFrame {
                                        target: result,
                                        source: layouter.get_value(*v),
                                        size: source_cells,
                                    });
                                    for cell in source_cells..target_cells {
                                        emitter.push_op(bytecode::OpCode::MovConst {
                                            res: result.offset(cell as isize),
                                            val: 0,
                                        });
                                    }
                                }
                                (Lane::Double, Lane::Double) => {
                                    emitter.push_op(bytecode::OpCode::MovFrame {
                                        target: result,
                                        source: layouter.get_value(*v),
                                        size: int_cell_count(*target_bits),
                                    });
                                    if target_bits < source_bits {
                                        emitter.push_op(bytecode::OpCode::TruncateInt128 {
                                            res: result,
                                            a: result,
                                            to_bits: *target_bits as u64,
                                        });
                                    }
                                }

                                // One opcode covers both widening and narrowing.
                                (Lane::Wide, _) | (_, Lane::Wide) => {
                                    emitter.push_op(bytecode::OpCode::CastIntn {
                                        res: result,
                                        a: layouter.get_value(*v),
                                        from_bits: *source_bits as u64,
                                        to_bits: *target_bits as u64,
                                    });
                                }
                            }
                        }
                        (TypeExpr::Field, TypeExpr::Int(bits)) => match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastFieldToInt {
                                    res: result,
                                    a: layouter.get_value(*v),
                                });
                                if *bits < 64 {
                                    emitter.push_op(bytecode::OpCode::TruncateInt {
                                        res: result,
                                        a: result,
                                        to_bits: *bits as u64,
                                    });
                                }
                            }
                            Lane::Double => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastFieldToInt128 {
                                    res: result,
                                    a: layouter.get_value(*v),
                                });

                                // The opcode writes the element's low two cells, so a target
                                // narrower than the pair needs the bits above it cleared.
                                if *bits < DOUBLE_LANE_BITS {
                                    emitter.push_op(bytecode::OpCode::TruncateInt128 {
                                        res: result,
                                        a: result,
                                        to_bits: *bits as u64,
                                    });
                                }
                            }
                            // The opcode masks the result's top cell to the width, so a target
                            // that is not a whole number of cells needs no truncation after it.
                            Lane::Wide => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastFieldToIntn {
                                    res: result,
                                    a: layouter.get_value(*v),
                                    bits: *bits as u64,
                                });
                            }
                        },
                        (TypeExpr::Int(bits), TypeExpr::Field) => match int_lane(*bits) {
                            Lane::Cell => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastIntToField {
                                    res: result,
                                    a: layouter.get_value(*v),
                                });
                            }
                            Lane::Double => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastInt128ToField {
                                    res: result,
                                    a: layouter.get_value(*v),
                                });
                            }
                            Lane::Wide => {
                                emitter.push_field_op(bytecode::FieldOpCode::CastIntnToField {
                                    res: result,
                                    a: layouter.get_value(*v),
                                    bits: *bits as u64,
                                });
                            }
                        },
                        _ => ice!("unsupported args {} {}", l_type, r_type),
                    }
                }

                // Only a pure `Not` reaches here: `LowerWitnessBitwiseOps::lower_not` rewrites the
                // witnessed ones during `spill_witness`.
                hlssa::OpCode::Not {
                    result: r,
                    value: v,
                } => {
                    let result_type = type_info.get_value_type(*r);
                    match &result_type.expr {
                        TypeExpr::Int(bits) => {
                            let result = layouter.alloc_value(*r, result_type);
                            let a = layouter.get_value(*v);
                            let lane = int_lane(*bits);
                            let bits = *bits as u64;
                            emitter.push_op(match lane {
                                Lane::Cell => bytecode::OpCode::NotInt {
                                    res: result,
                                    a,
                                    bits,
                                },
                                Lane::Double => bytecode::OpCode::NotInt128 {
                                    res: result,
                                    a,
                                    bits,
                                },
                                Lane::Wide => bytecode::OpCode::NotIntn {
                                    res: result,
                                    a,
                                    bits,
                                },
                            });
                        }
                        t => ice!("Unsupported type for not: {:?}", t),
                    }
                }
                hlssa::OpCode::Constrain { a, b, c } => {
                    let a_type = type_info.get_value_type(*a);
                    let b_type = type_info.get_value_type(*b);
                    let c_type = type_info.get_value_type(*c);
                    if !a_type.is_field() || !b_type.is_field() || !c_type.is_field() {
                        ice!(
                            "Unsupported type for constrain: {:?}, {:?}, {:?}",
                            a_type,
                            b_type,
                            c_type
                        );
                    }
                    if self.options.check_constraints {
                        emit_assert_r1c(layouter, emitter, *a, *b, *c);
                    }
                    emitter.push_field_op(bytecode::FieldOpCode::R1C {
                        a: layouter.get_value(*a),
                        b: layouter.get_value(*b),
                        c: layouter.get_value(*c),
                    });
                }
                hlssa::OpCode::WriteWitness {
                    result: None,
                    value: v,
                    column: None,
                } => {
                    emitter.push_field_op(bytecode::FieldOpCode::WriteWitness {
                        val: layouter.get_value(*v),
                    });
                }
                hlssa::OpCode::WriteWitness {
                    result: None,
                    value,
                    column: Some(column),
                } => {
                    emitter.push_field_op(bytecode::FieldOpCode::WriteWitnessAt {
                        val: layouter.get_value(*value),
                        column: layouter.get_value(*column),
                    });
                }
                hlssa::OpCode::ReserveEntryColumns {
                    count,
                    fresh: false,
                } => {
                    emitter.push_field_op(bytecode::FieldOpCode::ReserveEntryColumns {
                        count: *count,
                    });
                }
                hlssa::OpCode::ReserveEntryColumns { count, fresh: true } => {
                    emitter.push_op(if self.mode == WitnessMode::Verifier {
                        bytecode::OpCode::VerifierReserveEntryColumns { count: *count }
                    } else {
                        bytecode::OpCode::AdReserveEntryColumns { count: *count }
                    });
                }
                hlssa::OpCode::ArrayGet {
                    result: r,
                    array: arr,
                    index: idx,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let arr_type = type_info.get_value_type(*arr);
                    match &arr_type.expr {
                        // Blobs live inline in the frame, not behind a boxed
                        // pointer, so element reads are frame-relative.
                        TypeExpr::Blob(elem, len) => {
                            emitter.push_op(bytecode::OpCode::BlobGet {
                                res,
                                source: layouter.get_value(*arr),
                                index: layouter.get_value(*idx),
                                stride: layouter.type_size(elem),
                                len: *len,
                            });
                        }
                        _ => {
                            emitter.push_op(bytecode::OpCode::ArrayGet {
                                res,
                                array: layouter.get_value(*arr),
                                index: layouter.get_value(*idx),
                                stride: layouter.type_size(&arr_type.get_array_element()),
                            });
                        }
                    }
                }
                hlssa::OpCode::BlobRead {
                    result,
                    blob,
                    offset,
                    result_type,
                } => {
                    let res = layouter.alloc_value(*result, result_type);
                    let source = layouter.get_value(*blob);
                    let offset = layouter.get_value(*offset);
                    let len = layouter.type_size(&type_info.get_value_type(*blob));
                    match result_type.expr {
                        TypeExpr::Int(bits) => emitter.push_op(bytecode::OpCode::BlobReadInt {
                            res,
                            source,
                            offset,
                            bits,
                            len,
                        }),
                        TypeExpr::Field => {
                            emitter.push_field_op(bytecode::FieldOpCode::BlobReadField {
                                res,
                                source,
                                offset,
                                len,
                            })
                        }
                        _ => ice!("a blob holds field and integer leaves, not {result_type}"),
                    }
                }
                hlssa::OpCode::TupleProj { .. } | hlssa::OpCode::TupleRefProj { .. } => {
                    ice_non_elided_tuple()
                }
                hlssa::OpCode::ArraySet {
                    result: r,
                    array: arr,
                    index: idx,
                    value: val,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    emitter.push_op(bytecode::OpCode::ArraySet {
                        res,
                        array: layouter.get_value(*arr),
                        index: layouter.get_value(*idx),
                        source: layouter.get_value(*val),
                        stride: layouter
                            .type_size(&type_info.get_value_type(*arr).get_array_element()),
                    });
                }
                hlssa::OpCode::SlicePush {
                    result: r,
                    slice: sl,
                    values: vals,
                    dir,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let slice_type = type_info.get_value_type(*sl);
                    let elem_type = slice_type.get_array_element();
                    let stride = layouter.type_size(&elem_type);
                    let value_positions = vals
                        .iter()
                        .map(|v| layouter.get_value(*v))
                        .collect::<Vec<_>>();
                    let is_push_front = matches!(dir, hlssa::SliceOpDir::Front) as usize;
                    emitter.push_op(bytecode::OpCode::SlicePush {
                        res,
                        slice: layouter.get_value(*sl),
                        stride,
                        is_push_front,
                        values: value_positions,
                    });
                }
                hlssa::OpCode::SliceLen {
                    result: r,
                    slice: sl,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let slice_type = type_info.get_value_type(*sl);
                    let elem_type = slice_type.get_array_element();
                    let stride = layouter.type_size(&elem_type);
                    emitter.push_op(bytecode::OpCode::SliceLen {
                        res,
                        array: layouter.get_value(*sl),
                        stride,
                    });
                }
                hlssa::OpCode::MkSeq {
                    result: r,
                    elems: vals,
                    seq_type: _,
                    elem_type: eltype,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let args = vals
                        .iter()
                        .map(|a| layouter.get_value(*a))
                        .collect::<Vec<_>>();
                    let is_ptr = self.is_heap_allocated(eltype);
                    let stride = layouter.type_size(eltype);
                    emitter.push_op(bytecode::OpCode::ArrayAlloc {
                        res,
                        stride: layouter.type_size(eltype),
                        meta: vm::array::BoxedLayout::array(args.len() * stride, is_ptr),
                        items: args,
                    });
                }
                hlssa::OpCode::MkSeqOfBlob {
                    result: r,
                    element_type: eltype,
                    blob,
                } => {
                    assert!(
                        !self.is_heap_allocated(eltype),
                        "MkSeqOfBlob only supports scalar element types"
                    );
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let stride = layouter.type_size(eltype);
                    let len = match &type_info.get_value_type(*r).expr {
                        TypeExpr::Array(_, len) => *len,
                        other => ice!("MkSeqOfBlob result must be an array, got {:?}", other),
                    };
                    let blob_start = layouter.get_value(*blob);
                    emitter.push_op(bytecode::OpCode::ArrayAllocFromFrame {
                        res,
                        stride,
                        meta: vm::array::BoxedLayout::array(len * stride, false),
                        count: len,
                        source: blob_start,
                    });
                }
                hlssa::OpCode::MkRepeated {
                    result: r,
                    element,
                    seq_type: _,
                    count,
                    elem_type: eltype,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let item = layouter.get_value(*element);
                    let is_ptr = self.is_heap_allocated(eltype);
                    let stride = layouter.type_size(eltype);
                    emitter.push_op(bytecode::OpCode::ArrayAllocRepeated {
                        res,
                        stride,
                        meta: vm::array::BoxedLayout::array(*count * stride, is_ptr),
                        count: *count,
                        item,
                    });
                }
                hlssa::OpCode::MkTuple { .. } => ice_non_elided_tuple(),
                hlssa::OpCode::Call {
                    results: r,
                    function: hlssa::CallTarget::Static(fnid),
                    args: params,
                    unconstrained: _,
                } => {
                    let r = layouter.alloc_many_contiguous(
                        r.iter()
                            .map(|a| (*a, type_info.get_value_type(*a)))
                            .collect(),
                    );
                    let args = params
                        .iter()
                        .map(|a| {
                            (
                                layouter.type_size(&type_info.get_value_type(*a)),
                                layouter.get_value(*a),
                            )
                        })
                        .collect::<Vec<_>>();
                    emitter.push_op(bytecode::OpCode::Call {
                        func: bytecode::JumpTarget(fnid.0 as isize),
                        args,
                        ret: r,
                    });
                }
                hlssa::OpCode::Call {
                    function: hlssa::CallTarget::Dynamic(_),
                    ..
                } => {
                    ice!("Dynamic call targets are not supported in codegen")
                }
                hlssa::OpCode::MemOp { value, .. }
                    if self.mode == WitnessMode::Verifier
                        && type_info.get_value_type(*value).is_witness_of() => {}
                hlssa::OpCode::MemOp {
                    kind: RefCountOp::Drop,
                    value: r,
                } => {
                    emitter.push_op(bytecode::OpCode::DecRc {
                        array: layouter.get_value(*r),
                    });
                }
                hlssa::OpCode::MemOp {
                    kind: RefCountOp::Bump(size),
                    value: r,
                } => {
                    emitter.push_op(bytecode::OpCode::IncRc {
                        array: layouter.get_value(*r),
                        amount: *size as u64,
                    });
                }
                hlssa::OpCode::AssertCmp { kind, lhs, rhs } => match kind {
                    hlssa::CmpKind::Eq => {
                        let lhs_type = type_info.get_value_type(*lhs);
                        let rhs_type = type_info.get_value_type(*rhs);
                        match (&lhs_type.expr, &rhs_type.expr) {
                            (TypeExpr::Field, TypeExpr::Field) => {
                                emitter.push_field_op(bytecode::FieldOpCode::AssertEqField {
                                    a: layouter.get_value(*lhs),
                                    b: layouter.get_value(*rhs),
                                });
                            }
                            // As for `Cmp`/`Eq` above: one arm, raw patterns.
                            (TypeExpr::Int(lhs_bits), TypeExpr::Int(rhs_bits))
                                if *lhs_bits == *rhs_bits =>
                            {
                                match int_lane(*lhs_bits) {
                                    Lane::Cell => {
                                        emitter.push_op(bytecode::OpCode::AssertEqInt {
                                            a: layouter.get_value(*lhs),
                                            b: layouter.get_value(*rhs),
                                        });
                                    }
                                    Lane::Double => {
                                        emitter.push_op(bytecode::OpCode::AssertEqInt128 {
                                            a: layouter.get_value(*lhs),
                                            b: layouter.get_value(*rhs),
                                        });
                                    }
                                    Lane::Wide => {
                                        emitter.push_op(bytecode::OpCode::AssertEqIntn {
                                            a: layouter.get_value(*lhs),
                                            b: layouter.get_value(*rhs),
                                            bits: *lhs_bits as u64,
                                        });
                                    }
                                }
                            }
                            _ => ice!("unsupported args {} {}", lhs_type, rhs_type),
                        }
                    }
                    kind @ (hlssa::CmpKind::ULt | hlssa::CmpKind::SLt) => {
                        let lhs_type = type_info.get_value_type(*lhs);
                        let rhs_type = type_info.get_value_type(*rhs);
                        let cmp_result = layouter.alloc_scratch(1);
                        match (kind.is_signed(), &lhs_type.expr, &rhs_type.expr) {
                            (signed, TypeExpr::Int(lhs_bits), TypeExpr::Int(rhs_bits))
                                if *lhs_bits == *rhs_bits =>
                            {
                                emitter.push_op(int_ordering(
                                    signed,
                                    *lhs_bits,
                                    cmp_result,
                                    layouter.get_value(*lhs),
                                    layouter.get_value(*rhs),
                                ));
                            }
                            (false, TypeExpr::Field, TypeExpr::Field) => {
                                emitter.push_field_op(bytecode::FieldOpCode::LtField {
                                    res: cmp_result,
                                    a: layouter.get_value(*lhs),
                                    b: layouter.get_value(*rhs),
                                });
                            }
                            _ => ice!(
                                "unsupported args for `{}`: {} {}",
                                kind.symbol(),
                                lhs_type,
                                rhs_type
                            ),
                        }
                        let one = layouter.alloc_scratch(1);
                        emitter.push_op(bytecode::OpCode::MovConst { res: one, val: 1 });
                        emitter.push_op(bytecode::OpCode::AssertEqInt {
                            a: cmp_result,
                            b: one,
                        });
                    }
                },
                hlssa::OpCode::Assert { value } => {
                    let one = layouter.alloc_scratch(1);
                    emitter.push_op(bytecode::OpCode::MovConst { res: one, val: 1 });
                    emitter.push_op(bytecode::OpCode::AssertEqInt {
                        a: layouter.get_value(*value),
                        b: one,
                    });
                }
                hlssa::OpCode::AssertR1C { a, b, c } => {
                    emit_assert_r1c(layouter, emitter, *a, *b, *c);
                }
                hlssa::OpCode::ToBits {
                    result: r,
                    value,
                    endianness,
                    count,
                } => {
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    let val = layouter.get_value(*value);
                    let count = *count as u64;
                    let op = match endianness {
                        Endianness::Big => bytecode::FieldOpCode::ToBitsBe { res, val, count },
                        Endianness::Little => bytecode::FieldOpCode::ToBitsLe { res, val, count },
                    };
                    emitter.push_field_op(op);
                }
                hlssa::OpCode::ToRadix {
                    result: r,
                    value: v,
                    radix: Radix::Bytes,
                    endianness,
                    count: c,
                } => {
                    assert!(
                        type_info.get_value_type(*v).is_field(),
                        "TODO: Implement toRadix for U-values"
                    );
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    match endianness {
                        Endianness::Big => {
                            emitter.push_field_op(bytecode::FieldOpCode::ToBytesBe {
                                val: layouter.get_value(*v),
                                count: *c as u64,
                                res,
                            })
                        }
                        Endianness::Little => {
                            emitter.push_field_op(bytecode::FieldOpCode::ToBytesLe {
                                val: layouter.get_value(*v),
                                count: *c as u64,
                                res,
                            })
                        }
                    }
                }
                hlssa::OpCode::ToRadix {
                    result: _,
                    value: v,
                    radix,
                    endianness,
                    count,
                } => {
                    ice!(
                        "ToRadix not yet implemented: radix={:?} endianness={:?} count={} value_type={:?}",
                        radix,
                        endianness,
                        count,
                        type_info.get_value_type(*v),
                    );
                }
                hlssa::OpCode::NextDCoeff { result: out } => {
                    let v = layouter.alloc_field(*out);
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::VerifierNextCoeff { v }
                    } else {
                        bytecode::FieldOpCode::NextDCoeff { v }
                    });
                }
                hlssa::OpCode::BumpD {
                    matrix: m,
                    variable: var,
                    sensitivity: coeff,
                } => {
                    let v = layouter.get_value(*var);
                    let coeff = layouter.get_value(*coeff);
                    if self.mode == WitnessMode::Verifier {
                        emitter.push_field_op(bytecode::FieldOpCode::VerifierAccumulate {
                            v,
                            coeff,
                            matrix: match m {
                                DMatrix::A => 0,
                                DMatrix::B => 1,
                                DMatrix::C => 2,
                            },
                        });
                        continue;
                    }
                    emitter.push_field_op(match m {
                        DMatrix::A => bytecode::FieldOpCode::BumpDa { v, coeff },
                        DMatrix::B => bytecode::FieldOpCode::BumpDb { v, coeff },
                        DMatrix::C => bytecode::FieldOpCode::BumpDc { v, coeff },
                    });
                }
                hlssa::OpCode::FreshWitness {
                    result: r,
                    result_type: _,
                    column: None,
                } => {
                    if self.mode == WitnessMode::Verifier {
                        emitter.push_field_op(bytecode::FieldOpCode::VerifierReadWitness {
                            res: layouter.alloc_field(*r),
                        });
                    } else {
                        emitter.push_op(bytecode::OpCode::FreshWitness {
                            res: layouter.alloc_ptr(*r),
                        });
                    }
                }
                hlssa::OpCode::FreshWitness {
                    result,
                    result_type: _,
                    column: Some(column),
                } => {
                    let column = layouter.get_value(*column);
                    if self.mode == WitnessMode::Verifier {
                        emitter.push_field_op(bytecode::FieldOpCode::VerifierReadWitnessAt {
                            res: layouter.alloc_field(*result),
                            column,
                        });
                    } else {
                        emitter.push_op(bytecode::OpCode::FreshWitnessAt {
                            res: layouter.alloc_ptr(*result),
                            column,
                        });
                    }
                }
                hlssa::OpCode::MulConst {
                    result: r,
                    const_val: c,
                    var: v,
                } => {
                    // MulConst reads coeff as Field. Cast if needed.
                    let c_type = type_info.get_value_type(*c);
                    let coeff_pos = match &c_type.expr {
                        TypeExpr::Field => layouter.get_value(*c),
                        TypeExpr::Int(bits) => {
                            let tmp = layouter.alloc_temp_field();
                            let a = layouter.get_value(*c);
                            emitter.push_field_op(match int_lane(*bits) {
                                Lane::Cell => bytecode::FieldOpCode::CastIntToField { res: tmp, a },
                                Lane::Double => {
                                    bytecode::FieldOpCode::CastInt128ToField { res: tmp, a }
                                }
                                Lane::Wide => bytecode::FieldOpCode::CastIntnToField {
                                    res: tmp,
                                    a,
                                    bits: *bits as u64,
                                },
                            });
                            tmp
                        }
                        t => ice!("Unsupported MulConst coefficient type: {:?}", t),
                    };
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::MulField {
                            res: layouter.alloc_field(*r),
                            a: coeff_pos,
                            b: layouter.get_value(*v),
                        }
                    } else {
                        bytecode::FieldOpCode::MulConst {
                            res: layouter.alloc_ptr(*r),
                            coeff: coeff_pos,
                            v: layouter.get_value(*v),
                        }
                    });
                }
                hlssa::OpCode::Rangecheck {
                    value: val,
                    max_bits,
                } => {
                    emitter.push_field_op(bytecode::FieldOpCode::Rangecheck {
                        val: layouter.get_value(*val),
                        max_bits: *max_bits,
                    });
                }
                hlssa::OpCode::Lookup {
                    target: LookupTarget::Rangecheck(bits),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 1);
                    assert!(type_info.get_value_type(args[0]).is_field());
                    emitter.push_field_op(bytecode::FieldOpCode::RngchkField {
                        val: layouter.get_value(args[0]),
                        flag: layouter.get_value(*flag),
                        bits: *bits as usize,
                    });
                }
                hlssa::OpCode::Lookup {
                    target: LookupTarget::Array(arr),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    let arr_type = type_info.get_value_type(*arr);
                    let elem_type = arr_type.get_array_element();
                    let (stride, elem_kind) =
                        lookup_elem_kind(&elem_type, emitter.field, self.mode);
                    emitter.push_field_op(bytecode::FieldOpCode::ArrayLookupField {
                        array: layouter.get_value(*arr),
                        index: layouter.get_value(args[0]),
                        result: layouter.get_value(args[1]),
                        flag: layouter.get_value(*flag),
                        stride,
                        elem_kind,
                    });
                }
                hlssa::OpCode::DLookup {
                    target: LookupTarget::Rangecheck(bits),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 1);
                    assert!(type_info.get_value_type(args[0]).is_witness_of());
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::VerifierRngchkField {
                            val: layouter.get_value(args[0]),
                            flag: layouter.get_value(*flag),
                            bits: *bits as usize,
                        }
                    } else {
                        bytecode::FieldOpCode::DrngchkField {
                            val: layouter.get_value(args[0]),
                            flag: layouter.get_value(*flag),
                            bits: *bits as usize,
                        }
                    });
                }
                hlssa::OpCode::DLookup {
                    target: LookupTarget::Array(arr),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    let arr_type = type_info.get_value_type(*arr);
                    let elem_type = arr_type.get_array_element();
                    let (stride, elem_kind) =
                        lookup_elem_kind(&elem_type, emitter.field, self.mode);
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::VerifierArrayLookupField {
                            array: layouter.get_value(*arr),
                            index: layouter.get_value(args[0]),
                            result: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            stride,
                            elem_kind,
                        }
                    } else {
                        bytecode::FieldOpCode::DarrayLookupField {
                            array: layouter.get_value(*arr),
                            index: layouter.get_value(args[0]),
                            result: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            stride,
                            elem_kind,
                        }
                    });
                }
                hlssa::OpCode::Lookup {
                    target: LookupTarget::Spread(bits),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    emitter.push_field_op(bytecode::FieldOpCode::SpreadLookupField {
                        val: layouter.get_value(args[0]),
                        result: layouter.get_value(args[1]),
                        flag: layouter.get_value(*flag),
                        bits: *bits as usize,
                    });
                }
                hlssa::OpCode::DLookup {
                    target: LookupTarget::Spread(bits),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::VerifierSpreadLookupField {
                            val: layouter.get_value(args[0]),
                            result: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            bits: *bits as usize,
                        }
                    } else {
                        bytecode::FieldOpCode::DspreadLookupField {
                            val: layouter.get_value(args[0]),
                            result: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            bits: *bits as usize,
                        }
                    });
                }
                hlssa::OpCode::Lookup {
                    target: LookupTarget::Pow2(size),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    emitter.push_field_op(bytecode::FieldOpCode::Pow2LookupField {
                        amount: layouter.get_value(args[0]),
                        factor: layouter.get_value(args[1]),
                        flag: layouter.get_value(*flag),
                        size: *size as usize,
                    });
                }
                hlssa::OpCode::DLookup {
                    target: LookupTarget::Pow2(size),
                    args,
                    flag,
                } => {
                    assert!(args.len() == 2);
                    emitter.push_field_op(if self.mode == WitnessMode::Verifier {
                        bytecode::FieldOpCode::VerifierPow2LookupField {
                            amount: layouter.get_value(args[0]),
                            factor: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            size: *size as usize,
                        }
                    } else {
                        bytecode::FieldOpCode::Dpow2LookupField {
                            amount: layouter.get_value(args[0]),
                            factor: layouter.get_value(args[1]),
                            flag: layouter.get_value(*flag),
                            size: *size as usize,
                        }
                    });
                }
                hlssa::OpCode::Spread {
                    result,
                    value,
                    value_bits,
                } => {
                    let from_bits = spread_width(type_info, *value);
                    let to_bits = spread_width(type_info, *result);
                    let res = layouter.alloc_int(*result, to_bits);
                    let a = layouter.get_value(*value);
                    let bits = *value_bits as u64;
                    if from_bits <= SPREAD_MAX_BITS {
                        emitter.push_op(bytecode::OpCode::SpreadU32ToU64 { res, val: a, bits });
                    } else {
                        emitter.push_op(bytecode::OpCode::SpreadIntn {
                            res,
                            a,
                            from_bits: from_bits as u64,
                            to_bits: to_bits as u64,
                            bits,
                        });
                    }
                }
                hlssa::OpCode::Unspread {
                    result_odd,
                    result_even,
                    value,
                    value_bits,
                } => {
                    let from_bits = spread_width(type_info, *value);
                    let odd_bits = spread_width(type_info, *result_odd);
                    let even_bits = spread_width(type_info, *result_even);
                    let odd = layouter.alloc_int(*result_odd, odd_bits);
                    let even = layouter.alloc_int(*result_even, even_bits);
                    let a = layouter.get_value(*value);
                    let bits = *value_bits as u64;
                    if from_bits <= 2 * SPREAD_MAX_BITS {
                        emitter.push_op(bytecode::OpCode::UnspreadU64ToU32 {
                            res_odd: odd,
                            res_even: even,
                            val: a,
                            bits,
                        });
                    } else {
                        emitter.push_op(bytecode::OpCode::UnspreadIntn {
                            odd,
                            even,
                            a,
                            from_bits: from_bits as u64,
                            odd_bits: odd_bits as u64,
                            even_bits: even_bits as u64,
                            bits,
                        });
                    }
                }
                hlssa::OpCode::Todo { payload, .. } => {
                    ice!("Todo opcode encountered in Codegen: {}", payload);
                }
                hlssa::OpCode::InitGlobal { global, value } => {
                    emitter.push_op(bytecode::OpCode::InitGlobal {
                        src: layouter.get_value(*value),
                        global_offset: global_layouter.get_offset(*global),
                        size: global_layouter.get_size(*global),
                    });
                }
                hlssa::OpCode::DropGlobal { global } => {
                    if self.mode == WitnessMode::Verifier && global_layouter.is_witness(*global) {
                        continue;
                    }
                    emitter.push_op(bytecode::OpCode::DropGlobal {
                        global_offset: global_layouter.get_offset(*global),
                    });
                }
                hlssa::OpCode::ReadGlobal {
                    result: r,
                    offset,
                    result_type: _,
                } => {
                    let global_idx = *offset as usize;
                    let res = layouter.alloc_value(*r, &type_info.get_value_type(*r));
                    emitter.push_op(bytecode::OpCode::ReadGlobal {
                        res,
                        global_offset: global_layouter.get_offset(global_idx),
                        size: global_layouter.get_size(global_idx),
                    });
                }
                hlssa::OpCode::Alloc { result, value } => {
                    let elem_type = type_info.get_value_type(*value);
                    let res = layouter.alloc_ptr(*result);
                    let elem_size = layouter.type_size(elem_type);
                    let elem_rc = self.is_heap_allocated(&elem_type);
                    let meta = vm::array::BoxedLayout::ref_cell(elem_size, elem_rc);
                    emitter.push_op(bytecode::OpCode::RefAlloc { res, meta });
                    emitter.push_op(bytecode::OpCode::RefStore {
                        cell: layouter.get_value(*result),
                        source: layouter.get_value(*value),
                        stride: elem_size,
                        elem_rc: 0,
                    });
                }
                hlssa::OpCode::Store { ptr, value } => {
                    let ptr_type = type_info.get_value_type(*ptr);
                    let elem_type = ptr_type.get_pointed();
                    let stride = layouter.type_size(&elem_type);
                    let elem_rc = if self.is_heap_allocated(&elem_type) {
                        1usize
                    } else {
                        0usize
                    };
                    emitter.push_op(bytecode::OpCode::RefStore {
                        cell: layouter.get_value(*ptr),
                        source: layouter.get_value(*value),
                        stride,
                        elem_rc,
                    });
                }
                hlssa::OpCode::Load { result, ptr } => {
                    let ptr_type = type_info.get_value_type(*ptr);
                    let elem_type = ptr_type.get_pointed();
                    let stride = layouter.type_size(&elem_type);
                    let res = layouter.alloc_value(*result, &elem_type);
                    emitter.push_op(bytecode::OpCode::RefLoad {
                        res,
                        cell: layouter.get_value(*ptr),
                        stride,
                    });
                }
                other => ice!("Unsupported instruction: {:?}", other),
            }
        }
        emitter.exit_block(block_id);
        match block.get_terminator().unwrap() {
            Terminator::Jmp(tgt, params) => {
                emitter.push_op(bytecode::OpCode::Nop {});
                // A back-edge (a jump to a loop header) may need a scratch copy as well as a
                // move for each parameter
                let nop_count = if cfg.dominates(*tgt, block_id) {
                    2 * params.len()
                } else {
                    params.len()
                };
                for _ in 0..nop_count {
                    emitter.push_op(bytecode::OpCode::Nop {});
                }
            }
            Terminator::JmpIf(_, _, _) => {
                emitter.push_op(bytecode::OpCode::Nop {});
            }
            Terminator::Return(params) => {
                let mut offset = 0;
                for param in params {
                    let size = layouter.type_size(&type_info.get_value_type(*param));
                    emitter.push_op(bytecode::OpCode::WritePtr {
                        ptr: bytecode::FramePosition::return_data_ptr(),
                        offset,
                        src: layouter.get_value(*param),
                        size,
                    });
                    offset += size as isize;
                }
                emitter.push_op(bytecode::OpCode::Ret {});
            }
        }
    }
}

// EMITTER STATE
// ================================================================================================

struct EmitterState {
    mode: WitnessMode,
    /// The field whose opcodes [`EmitterState::push_field_op`] emits.
    field: FieldConfig,
    code: Vec<bytecode::OpCode>,
    source_locations: Vec<bytecode::SourceLocation>,
    current_source_location: bytecode::SourceLocation,
    block_entrances: HashMap<BlockId, usize>,
    block_exits: HashMap<BlockId, usize>,
}

impl EmitterState {
    fn new(
        field: FieldConfig,
        mode: WitnessMode,
        current_source_location: bytecode::SourceLocation,
    ) -> Self {
        Self {
            field,
            mode,
            code: Vec::new(),
            source_locations: Vec::new(),
            current_source_location,
            block_entrances: HashMap::default(),
            block_exits: HashMap::default(),
        }
    }

    fn push_op(&mut self, op: bytecode::OpCode) {
        if self.mode == WitnessMode::Verifier {
            assert!(
                !op.is_field_opcode()
                    && !matches!(
                        op,
                        bytecode::OpCode::FreshWitness { .. }
                            | bytecode::OpCode::FreshWitnessAt { .. }
                            | bytecode::OpCode::AdReserveEntryColumns { .. }
                    ),
                "opcode requires a prover execution mode: {op}"
            );
        }
        self.emit(op);
    }

    fn push_field_op(&mut self, op: bytecode::FieldOpCode) {
        use bytecode::FieldOpCode::*;
        if self.mode == WitnessMode::Verifier {
            // Only pure arithmetic and verifier operations may access the verifier's frames/tapes.
            assert!(
                matches!(
                    op,
                    EqField { .. }
                        | LtField { .. }
                        | AddField { .. }
                        | SubField { .. }
                        | MulField { .. }
                        | DivField { .. }
                        | AssertEqField { .. }
                        | CastFieldToInt { .. }
                        | CastFieldToInt128 { .. }
                        | CastFieldToIntn { .. }
                        | CastIntToField { .. }
                        | CastInt128ToField { .. }
                        | CastIntnToField { .. }
                        | ToBitsBe { .. }
                        | ToBitsLe { .. }
                        | ToBytesBe { .. }
                        | ToBytesLe { .. }
                        | VerifierReadWitness { .. }
                        | VerifierReadWitnessAt { .. }
                        | VerifierConstant { .. }
                        | VerifierNextCoeff { .. }
                        | VerifierAccumulate { .. }
                        | VerifierRngchkField { .. }
                        | VerifierSpreadLookupField { .. }
                        | VerifierPow2LookupField { .. }
                        | VerifierArrayLookupField { .. }
                ),
                "field opcode requires a prover execution mode"
            );
        }
        self.emit(op.for_field(self.field.id()));
    }

    fn emit(&mut self, op: bytecode::OpCode) {
        self.code.push(op);
        self.source_locations
            .push(self.current_source_location.clone());
    }

    fn set_source_location(&mut self, source_location: bytecode::SourceLocation) {
        self.current_source_location = source_location;
    }

    fn enter_block(&mut self, block: BlockId) {
        self.block_entrances.insert(block, self.code.len());
    }

    fn exit_block(&mut self, block: BlockId) {
        self.block_exits.insert(block, self.code.len());
    }
}

/// The opcode writing `a < b` into `res` for two integers of `bits`, under the signed reading where
/// necessary, in the lane that holds `bits`.
fn int_ordering(
    signed: bool,
    bits: usize,
    res: bytecode::FramePosition,
    a: bytecode::FramePosition,
    b: bytecode::FramePosition,
) -> bytecode::OpCode {
    let width = bits as u64;
    match (signed, int_lane(bits)) {
        (true, Lane::Cell) => bytecode::OpCode::SltInt {
            res,
            a,
            b,
            bits: width,
        },
        (false, Lane::Cell) => bytecode::OpCode::UltInt { res, a, b },
        (true, Lane::Double) => bytecode::OpCode::SltInt128 {
            res,
            a,
            b,
            bits: width,
        },
        (false, Lane::Double) => bytecode::OpCode::UltInt128 { res, a, b },
        (true, Lane::Wide) => bytecode::OpCode::SltIntn {
            res,
            a,
            b,
            bits: width,
        },
        (false, Lane::Wide) => bytecode::OpCode::UltIntn {
            res,
            a,
            b,
            bits: width,
        },
    }
}

fn emit_assert_r1c(
    layouter: &mut FrameLayouter,
    emitter: &mut EmitterState,
    a: ValueId,
    b: ValueId,
    c: ValueId,
) {
    let product = layouter.alloc_temp_field();
    emitter.push_field_op(bytecode::FieldOpCode::MulField {
        res: product,
        a: layouter.get_value(a),
        b: layouter.get_value(b),
    });
    emitter.push_field_op(bytecode::FieldOpCode::AssertEqField {
        a: product,
        b: layouter.get_value(c),
    });
}

// UTILITY FUNCTIONS
// ================================================================================================

/// The width of a spread's or an unspread's operand or result.
fn spread_width(type_info: &FunctionTypeInfo, value: ValueId) -> usize {
    type_info
        .get_value_type(value)
        .int_width()
        .unwrap_or_else(|| ice!("a spread's operand and results are integers"))
}

/// Returns (stride, elem_kind) for an array element type in a lookup opcode.
fn lookup_elem_kind(elem_type: &Type, field: FieldConfig, mode: WitnessMode) -> (usize, usize) {
    match &elem_type.expr {
        TypeExpr::Field => (field.storage_cells(), bytecode::ELEM_FIELD),
        TypeExpr::Int(bits) => {
            // The tape holds each element as one field element, which must denote it injectively.
            // `passes::wide_witness_ints` splits a sequence of wider elements into one sequence per
            // limb, so a wider element never reaches here.
            assert!(
                *bits <= multi_cell_int_bits(field),
                "ICE: an int{bits} sequence element is wider than the {} bits one field element \
                 carries injectively; such a sequence is transposed into one sequence per limb \
                 before codegen",
                multi_cell_int_bits(field)
            );
            match int_lane(*bits) {
                // One `ELEM_WORD` per element.
                Lane::Cell => (1, bytecode::ELEM_WORD),
                // The tag names a cell count and a reading: it makes the tape read two cells as
                // one unsigned value.
                Lane::Double => (2, bytecode::ELEM_U128),
                // Wider than either narrow lane: its cells read as one little-endian integer.
                Lane::Wide => (int_cell_count(*bits), bytecode::ELEM_CELLS),
            }
        }
        TypeExpr::WitnessOf(inner) => {
            let inner_kind = lookup_elem_kind(inner, field, mode);
            assert!(
                inner_kind.1 != bytecode::ELEM_WITNESS && inner_kind.1 != bytecode::ELEM_VERIFIER,
                "Nested WitnessOf in array lookup element type: {elem_type}"
            );
            match mode {
                WitnessMode::Ad => (1, bytecode::ELEM_WITNESS),
                WitnessMode::Verifier => (field.storage_cells(), bytecode::ELEM_VERIFIER),
            }
        }
        TypeExpr::Array(inner, _) | TypeExpr::Slice(inner) => lookup_elem_kind(inner, field, mode),
        _ => ice!("Unsupported array element type in lookup: {elem_type}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_emitter_rejects_prover_opcodes() {
        use bytecode::{FieldOpCode as Op, FramePosition as P};
        let p = P(2);
        let emitter = || {
            EmitterState::new(
                FieldConfig::bn254(),
                WitnessMode::Verifier,
                bytecode::SourceLocation::new("<test>", 1, 1),
            )
        };
        for op in [
            Op::WriteWitness { val: p },
            Op::R1C { a: p, b: p, c: p },
            Op::NextDCoeff { v: p },
            Op::PureToWitnessRef { res: p, v: p },
            Op::AddBoxed { res: p, a: p, b: p },
            Op::MulConst {
                res: p,
                coeff: p,
                v: p,
            },
            Op::BumpDa { v: p, coeff: p },
            Op::BumpDb { v: p, coeff: p },
            Op::BumpDc { v: p, coeff: p },
            Op::Rangecheck {
                val: p,
                max_bits: 8,
            },
            Op::RngchkField {
                val: p,
                flag: p,
                bits: 8,
            },
            Op::DrngchkField {
                val: p,
                flag: p,
                bits: 8,
            },
        ] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || emitter().push_field_op(op)
                ))
                .is_err()
            );
        }
        for op in [
            bytecode::OpCode::FreshWitness { res: p },
            Op::WriteWitness { val: p }.bn254(),
        ] {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emitter().push_op(op)))
                    .is_err()
            );
        }
    }

    #[test]
    fn both_modes_reject_nested_witness_lookup_elements() {
        let ty = Type {
            expr: TypeExpr::WitnessOf(Box::new(Type::witness_of(Type::field()))),
        };
        for mode in [WitnessMode::Ad, WitnessMode::Verifier] {
            assert!(
                std::panic::catch_unwind(|| lookup_elem_kind(&ty, FieldConfig::bn254(), mode))
                    .is_err()
            );
        }
    }

    #[test]
    fn a_constants_words_fill_its_frame_slot() {
        let layouter = FrameLayouter::new(FieldConfig::bn254(), WitnessMode::Ad);
        let field = hlssa::Constant::Field(FieldConfig::bn254().one());
        let blob = hlssa::Constant::Blob(hlssa::Blob::new(
            Type::field(),
            vec![field.clone(), field.clone()],
        ));
        for (constant, cells) in [
            (hlssa::Constant::int(8, 7), 1),
            (hlssa::Constant::int(128, 7), 2),
            (field, 4),
            (blob, 8),
        ] {
            assert_eq!(constant_cell_count(&constant, &layouter), cells);
        }
    }

    #[test]
    #[should_panic(expected = "a constant's words fill its frame slot")]
    fn a_field_constant_wider_than_its_slot_is_refused() {
        // Three cells, which no field has: bn254's four words overrun the slot.
        let layouter = FrameLayouter::with_field_cells(3, WitnessMode::Ad);
        constant_cell_count(
            &hlssa::Constant::Field(FieldConfig::bn254().one()),
            &layouter,
        );
    }

    #[test]
    fn a_sequence_element_is_at_most_as_wide_as_the_field_carries() {
        let field = FieldConfig::bn254();
        let widest = multi_cell_int_bits(field);
        assert_eq!(
            lookup_elem_kind(&Type::int(widest), field, WitnessMode::Ad),
            (int_cell_count(widest), bytecode::ELEM_CELLS)
        );
        assert_eq!(
            lookup_elem_kind(&Type::field(), field, WitnessMode::Ad),
            (field.storage_cells(), bytecode::ELEM_FIELD)
        );
    }

    #[test]
    #[should_panic(expected = "wider than the 253 bits")]
    fn a_sequence_element_wider_than_the_field_carries_is_refused() {
        // 254 bits fit in bn254's four canonical limbs and are past the widest integer one element
        // holds injectively.
        lookup_elem_kind(&Type::int(254), FieldConfig::bn254(), WitnessMode::Ad);
    }
}
