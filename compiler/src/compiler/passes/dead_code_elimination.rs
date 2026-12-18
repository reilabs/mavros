//! Performs dead-code elimination using a standard mark-and-sweep liveness algorithm with
//! cross-function propagation.
//!
//! It is capable of dropping dead blocks, dead instructions, and dead block parameters. It also
//! prunes arguments and results in call instructions to live parameters, and rewrites terminators.
//!
//! TODO Refactor to use the existing liveness analysis (#157).

use mavros_artifacts::FieldConfig;
use num_bigint::BigUint;

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::{
            flow_analysis::{CFG, FlowAnalysis},
            types::{FunctionTypeInfo, TypeInfo, Types},
            value_range_analysis::{ValueRangeAnalysis, ValueRanges},
        },
        pass_manager::{AnalysisId, AnalysisStore, Pass, PassResult},
        passes::shared::{
            divmod_guard::{
                divisor_checked_by_its_lowering, divmod_can_fail, divmod_provably_defined,
                emit_divmod_is_defined_assert,
            },
            overflow_guard::{overflow_operand_bits, overflow_provably_impossible},
            seq_bounds::{SeqBoundsCheck, emit_bounds_assert, failable_bounds},
            shift_guard::{
                emit_shift_amount_is_valid_assert, shift_amount_provably_in_range,
                shift_operand_bits,
            },
        },
        ssa::{
            BlockId, FunctionId, Instruction, SourceLocation, Terminator, ValueId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, CallTarget, CastTarget, Constant, EntrySlot,
                HLFunction, HLSSA, LocatedOpCode, OpCode, Type, TypeExpr, builder::HLEmitter,
            },
        },
        util::ice_non_elided_tuple,
    },
};

pub struct DCE {
    config: Config,
}

#[derive(Debug)]
enum WorkItem {
    LiveBlock(FunctionId, BlockId),
    LiveValue(FunctionId, ValueId),
    LiveInstruction(FunctionId, BlockId, usize),
    LiveReturnSlot(FunctionId, usize),
}

enum ValueDefinition {
    Param(BlockId, usize),
    Instruction(BlockId, usize),
}

#[derive(Clone, Copy)]
pub struct Config {
    pub witness_shape_frozen: bool,

    /// When true, all blocks are marked as live, preventing removal of empty intermediate blocks.
    ///
    /// This is a workaround for untaint_control_flow not handling multiple merge predecessors.
    /// Remove this option once untaint_control_flow properly handles multiple jumps into merge
    /// blocks.
    pub preserve_all_blocks: bool,

    /// Whether a dead unguarded partial op (a failable `Div`/`Mod`, a `Shl`/`Shr`, or a
    /// `SlicePop`/`SliceInsert`/`SliceRemove`) is replaced by its failure check, not deleted.
    ///
    /// **Only before witness lowering.** From `spill_witness` on, the IR also holds partial ops the
    /// compiler generated (`lower_unsigned_divmod`'s hints, `lower_constant_amount_shift`'s
    /// `1 << n`), which must not be rewritten. Nothing is lost: every user partial op exists in
    /// `initial_ssa`, and one surviving to `spill_witness` gets its check from `LowerPureGuards` or
    /// from its lowering, which [`owes_witness_check`] keeps it alive for.
    ///
    /// It also keeps every `Spread`/`Unspread`, pure or not. A run this early cannot tell a witness
    /// from a pure value, and a witnessed spread's lookup can be its operand's only range check, as
    /// with the unconstrained hints `mavros_stdlib`'s SHA-256 spreads.
    pub rewrite_dead_partial_ops: bool,

    /// Whether an `ArrayGet` or `ArraySet` on an array or vector whose result is dead is
    /// replaced by its bounds check instead of being deleted outright.
    ///
    /// A witness-indexed array access does not get a bounds check until `LowerWitnessArrayOps`,
    /// which runs in `Driver::spill_witness`. Deleting the access before that takes the only thing that
    /// could ever fail with it, and nothing downstream puts it back; a program whose out-of-range
    /// write happens to be unread would verify. Rewriting the dead access into the check keeps it.
    ///
    /// **Only ever true before witness lowering**. From `spill_witness` onward the IR also holds
    /// array writes the compiler generated itself (the per-slot `array_set` of every rebuild scan)
    /// which carry no Noir-level failure semantics, so a check on one is wasted work. Its index is
    /// a loop counter and its bound the array's static length, so the assert folds away having
    /// bought nothing. Doing that at every slot of every scan is the cost this avoids.
    ///
    /// Restricting it that way keeps the guarantee that matters. A *user* array access is present
    /// from `initial_ssa` onward and is dead from the start if nothing ever reads it, so the early
    /// runs see it and leave the check behind as an ordinary `AssertCmp` — which is
    /// `is_initially_live`, so every later run preserves it.
    ///
    /// What is **not** covered is an access that is live pre-untaint and only becomes dead
    /// afterwards; that is the same residual the divmod rewrite carries, and closing it needs a
    /// check emitted before `UntaintControlFlow` in `Driver::monomorphize` rather than a different DCE configuration.
    ///
    /// Cheap where it does not matter: a check on an in-range constant index folds away downstream,
    /// and with a pure index and no guard `LowerWitnessAssertOps` leaves the `AssertCmp` alone, so
    /// it stays a witness-generation-time check and costs no R1CS row.
    ///
    /// This mirrors Noir, which re-inserts the bounds check when DIE drops an unused array access
    /// rather than losing it (`ssa/opt/die.rs`, `insert_out_of_bounds_checks`).
    ///
    /// A witness-*conditional* dead write is covered, and needs nothing extra from
    /// `failable_bounds` matching only at the top level. Every run that rewrites is pre-untaint —
    /// each `Config::preserve_blocks()` site is in `make_struct_access_static` or `pre_wti` — while
    /// `Guard` is introduced by `untaint_control_flow`, whose own type-application step panics on
    /// any it meets on input. So a rewriting run never sees a guarded access in the first place: at
    /// that point the condition is still ordinary control flow, the `AssertCmp` lands in the branch
    /// block, and untaint predicates it along with everything else there. That is what keeps the
    /// guard-off world satisfiable rather than rejecting on an index it never uses; both worlds are
    /// pinned by `array_witness_set_dead_guarded_{true,false}`.
    ///
    /// The top-level match would only need revisiting to close the residual above, since *there*
    /// the dead access is `Guard`-wrapped and the assert would have to be re-wrapped in the same
    /// condition to keep an inactive branch from failing.
    pub rewrite_dead_seq_access: bool,

    /// Keeps the VM's entry blob parameter even when unused, preserving its calling convention.
    /// Disabled by [`Config::r1cs_gen`], whose symbolic executor requires a parameterless entry.
    pub preserve_entry_params: bool,
}

impl Config {
    pub fn pre_r1c() -> Self {
        Self {
            witness_shape_frozen: false,
            preserve_all_blocks: false,
            rewrite_dead_partial_ops: false,
            rewrite_dead_seq_access: false,
            preserve_entry_params: true,
        }
    }

    pub fn post_r1c() -> Self {
        Self {
            witness_shape_frozen: true,
            preserve_all_blocks: false,
            rewrite_dead_partial_ops: false,
            rewrite_dead_seq_access: false,
            preserve_entry_params: true,
        }
    }

    pub fn r1cs_gen() -> Self {
        Self {
            preserve_entry_params: false,
            ..Self::post_r1c()
        }
    }

    /// The pre-untaint configuration, used by the phases that still hold purely user-level IR.
    /// This is the only one that rewrites dead partial ops — see
    /// [`Config::rewrite_dead_partial_ops`].
    pub fn preserve_blocks() -> Self {
        Self {
            witness_shape_frozen: false,
            preserve_all_blocks: true,
            rewrite_dead_partial_ops: true,
            rewrite_dead_seq_access: true,
            preserve_entry_params: true,
        }
    }
}

impl Pass for DCE {
    fn name(&self) -> &'static str {
        "dce"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![FlowAnalysis::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        self.do_run(ssa, store.get::<FlowAnalysis>());
        Ok(())
    }
}

impl DCE {
    // Discharge bounds before marking operands live; otherwise a redundant check can
    // retain an entire computation and interfere with specialization/witness inference.
    fn bounds_proven(
        sequence_lengths: &HashMap<ValueId, usize>,
        ranges: Option<&ValueRanges>,
        function: FunctionId,
        block: BlockId,
        seq: ValueId,
        index: ValueId,
        seq_type: Option<&Type>,
    ) -> bool {
        let (Some(ranges), Some(seq_type)) = (ranges, seq_type) else {
            return false;
        };
        let len = match &seq_type.strip_witness().expr {
            TypeExpr::Array(_, len) => *len,
            TypeExpr::Slice(_) => match sequence_lengths.get(&seq) {
                Some(len) => *len,
                None => return false,
            },
            _ => return false,
        };
        let range = ranges.get_function(function).get_at(block, index);
        range.unsigned().hi().is_some_and(|hi| hi < &len.into())
            && range.unsigned().lo().is_some_and(|lo| lo >= &0.into())
    }

    /// Source slice lengths in dominance order, so cast/push chains see their definitions.
    /// Block parameters and unknown lengths stay unknown rather than confusing capacity with
    /// logical length. Arrays (including blobs) already carry their length in the type.
    fn sequence_lengths(
        ssa: &HLSSA,
        cfg: &FlowAnalysis,
        types: &TypeInfo,
    ) -> HashMap<ValueId, usize> {
        let mut lengths = HashMap::default();
        for (id, function) in ssa.iter_functions() {
            let types = types.get_function(*id);
            for block in cfg.get_function_cfg(*id).get_domination_pre_order() {
                for op in function.get_block(block).get_instructions() {
                    let (result, len) = match op {
                        OpCode::MkSeq { result, elems, .. } => (*result, Some(elems.len())),
                        OpCode::MkRepeated { result, count, .. } => (*result, Some(*count)),
                        OpCode::Cast {
                            result,
                            value,
                            target: CastTarget::ArrayToSlice,
                        } => {
                            let len = types.try_get_value_type(*value).and_then(|ty| {
                                match ty.strip_witness().expr {
                                    TypeExpr::Array(_, len) => Some(len),
                                    _ => None,
                                }
                            });
                            (*result, len)
                        }
                        OpCode::SlicePush {
                            result,
                            slice,
                            values,
                            ..
                        } => (
                            *result,
                            lengths
                                .get(slice)
                                .and_then(|len: &usize| len.checked_add(values.len())),
                        ),
                        _ => continue,
                    };
                    if let Some(len) = len {
                        lengths.insert(result, len);
                    }
                }
            }
        }
        lengths
    }

    pub fn new(config: Config) -> Self {
        Self { config }
    }

    /// Whether this run may replace a dead unguarded partial op with its failure check.
    fn rewrites_dead_partial_ops(&self) -> bool {
        debug_assert!(
            !(self.config.rewrite_dead_partial_ops && self.config.witness_shape_frozen),
            "rewriting dead partial ops would add constraints after the witness shape is frozen"
        );
        self.config.rewrite_dead_partial_ops
    }

    /// Whether a dead unguarded `Div`/`Mod` still has to leave its failure check behind.
    ///
    /// `None` means this run does not rewrite at all, so the question does not arise. Otherwise the
    /// range domain gets to discharge it: a division it proves defined has nothing left to fail, so
    /// the instruction can simply be deleted — which is the ordinary DCE outcome and the reason the
    /// mark phase consults this too. Keeping the check would otherwise resurrect the entire chain
    /// that computes the operands, purely to assert something already known.
    ///
    /// The type this asks about is the _stripped_ operand type, matching `LowerPureGuards`.
    ///
    /// `None` means [`Config::rewrite_dead_partial_ops`] is off: the ranges are only calculated
    /// when the flag is set. This avoids being able to turn it back on by accident.
    fn divmod_check_survives(
        &self,
        analyses: Option<(&TypeInfo, &ValueRanges)>,
        function_id: FunctionId,
        block_id: BlockId,
        kind: BinaryArithOpKind,
        lhs: ValueId,
        rhs: ValueId,
    ) -> bool {
        let Some((types, ranges)) = analyses else {
            return false;
        };

        let lhs_type = types.get_function(function_id).get_value_type(lhs);
        if !divmod_can_fail(lhs_type) {
            return false;
        }

        // The division's own signedness. `divmod_guard` takes the resulting flag rather than the
        // type so that this discharge, the check it elides, and the one the sweep emits below are
        // all decided by one source.
        let signed = kind.is_signed();
        let function_ranges = ranges.get_function(function_id);

        !divmod_provably_defined(
            &function_ranges.get_at(block_id, lhs),
            &function_ranges.get_at(block_id, rhs),
            lhs_type.peel_witness(),
            signed,
        )
    }

    /// Whether a dead unguarded `Shl`/`Shr` still has to leave its amount check behind, returning
    /// the width to build it at.
    ///
    /// The shift counterpart of [`Self::divmod_check_survives`], and it answers the same three
    /// questions in the same order: is the rewrite on at all, can this operand type fail, and does
    /// the range domain discharge it. An amount the domain pins below the width has nothing left to
    /// fail, so the shift is simply deleted.
    ///
    /// `None` means no check: either [`Config::rewrite_dead_partial_ops`] is off (the ranges are
    /// only computed when the flag is set, so this cannot silently re-enable itself), the operand
    /// is not an integer, or the amount is provably in range.
    fn shift_check_survives(
        &self,
        analyses: Option<(&TypeInfo, &ValueRanges)>,
        function_id: FunctionId,
        block_id: BlockId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<usize> {
        let (types, ranges) = analyses?;
        let bits = shift_operand_bits(types.get_function(function_id).get_value_type(lhs))?;
        let amount = ranges.get_function(function_id).get_at(block_id, rhs);
        (!shift_amount_provably_in_range(&amount, bits)).then_some(bits)
    }

    /// The width of the overflow check a dead unguarded `Add`/`Sub`/`Mul` still owes, if any; an
    /// operation that owes one is kept.
    ///
    /// As [`Self::shift_check_survives`], plus: **both operands must be pure**. A witness operand's
    /// check is `LowerWitnessIntegerArithOps`' range check on the field result.
    ///
    /// `None` when [`Config::rewrite_dead_partial_ops`] is off (the ranges exist only when it is
    /// on), an operand is a witness, the type cannot overflow, or the domain proves it does not.
    fn overflow_check_survives(
        &self,
        analyses: Option<(&TypeInfo, &ValueRanges)>,
        function_id: FunctionId,
        block_id: BlockId,
        kind: BinaryArithOpKind,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<usize> {
        let (types, ranges) = analyses?;
        let function_types = types.get_function(function_id);
        let lhs_type = function_types.get_value_type(lhs);
        if lhs_type.is_witness_of() || function_types.get_value_type(rhs).is_witness_of() {
            return None;
        }
        let bits = overflow_operand_bits(lhs_type)?;

        let function_ranges = ranges.get_function(function_id);
        let discharged = overflow_provably_impossible(
            &function_ranges.get_at(block_id, lhs),
            &function_ranges.get_at(block_id, rhs),
            kind.group(),
            bits,
            kind.is_signed(),
        );
        (!discharged).then_some(bits)
    }

    /// Whether this run may replace a dead array access with its bounds check.
    fn rewrites_dead_seq_access(&self) -> bool {
        debug_assert!(
            !(self.config.rewrite_dead_seq_access && self.config.witness_shape_frozen),
            "rewriting dead array accesses would add constraints after the witness shape is frozen"
        );
        debug_assert!(
            !(self.config.rewrite_dead_seq_access && !self.config.preserve_all_blocks),
            "rewriting dead array accesses is only sound before witness lowering, where every array access is still a user one — see `Config::rewrite_dead_seq_access`"
        );
        self.config.rewrite_dead_seq_access
    }

    /// Whether either dead-op rewrite is enabled, and so whether the sweep needs type information.
    fn needs_rewrite_types(&self) -> bool {
        self.rewrites_dead_partial_ops() || self.rewrites_dead_seq_access()
    }

    /// Whether this run rewrites this particular dead bounds-checked op. The two families are
    /// enabled by different flags because they get their checks back at different points in the
    /// pipeline — see [`Config::rewrite_dead_seq_access`].
    fn rewrites_bounds_of(&self, check: &SeqBoundsCheck) -> bool {
        match check {
            SeqBoundsCheck::Pop { .. }
            | SeqBoundsCheck::Insert { .. }
            | SeqBoundsCheck::Remove { .. } => self.rewrites_dead_partial_ops(),
            SeqBoundsCheck::SeqAccess { .. } => self.rewrites_dead_seq_access(),
        }
    }

    fn is_initially_live(&self, instruction: &OpCode) -> bool {
        match instruction {
            OpCode::Call {
                unconstrained: true,
                ..
            } => false,
            OpCode::Call { .. } | OpCode::Store { .. } => true,
            OpCode::Assert { .. } | OpCode::AssertConstant { .. } | OpCode::AssertCmp { .. } => {
                true
            }
            OpCode::AssertR1C { .. }
            | OpCode::Constrain { .. }
            | OpCode::Lookup { .. }
            | OpCode::DLookup { .. }
            | OpCode::NextDCoeff { .. }
            | OpCode::BumpD { .. }
            | OpCode::MemOp { .. }
            | OpCode::Rangecheck { .. }
            | OpCode::Todo { .. }
            | OpCode::InitGlobal { .. }
            | OpCode::DropGlobal { .. } => true,
            OpCode::WriteWitness {
                column: Some(_), ..
            }
            | OpCode::FreshWitness {
                column: Some(_), ..
            }
            | OpCode::ReserveEntryColumns { .. } => true,
            OpCode::WriteWitnesses {
                pinned,
                slot,
                layout,
                ..
            } => {
                // Private integers should keep their slot
                self.config.witness_shape_frozen
                    || *pinned
                    || (matches!(slot, EntrySlot::Param(_))
                        && layout.iter().any(Type::has_int_leaf))
            }
            OpCode::WriteWitness { column: None, .. }
            | OpCode::FreshWitness { column: None, .. } => self.config.witness_shape_frozen,
            OpCode::ToBits { .. } | OpCode::ToRadix { .. } => !self.config.witness_shape_frozen,
            OpCode::Load { .. }
            | OpCode::BinaryArithOp { .. }
            | OpCode::Cmp { .. }
            | OpCode::Alloc { .. }
            | OpCode::Select { .. }
            | OpCode::ArrayGet { .. }
            | OpCode::ArraySet { .. }
            | OpCode::SlicePush { .. }
            | OpCode::SlicePop { .. }
            | OpCode::SliceInsert { .. }
            | OpCode::SliceRemove { .. }
            | OpCode::SliceLen { .. }
            | OpCode::MkSeq { .. }
            | OpCode::MkSeqOfBlob { .. }
            | OpCode::MkRepeated { .. }
            | OpCode::Cast { .. }
            | OpCode::SExt { .. }
            | OpCode::BitRange { .. }
            | OpCode::Not { .. }
            | OpCode::MulConst { .. }
            | OpCode::ReadGlobal { .. } => false,
            OpCode::BlobRead { .. } => self.config.preserve_entry_params,
            OpCode::Spread { .. } | OpCode::Unspread { .. } => self.rewrites_dead_partial_ops(),
            OpCode::ModularExpression { .. } => true,
            OpCode::TupleProj { .. } | OpCode::TupleRefProj { .. } | OpCode::MkTuple { .. } => {
                ice_non_elided_tuple()
            }
            OpCode::Guard { inner, .. } => self.is_initially_live(inner.as_ref()),
        }
    }

    pub fn do_run(&self, ssa: &mut HLSSA, cfg: &FlowAnalysis) {
        assert!(
            !self.rewrites_dead_seq_access() || !ssa.witness_slices_purified(),
            "cannot rewrite source sequence accesses after witness-slice purification"
        );
        let function_ids: Vec<FunctionId> = ssa.get_function_ids().collect();

        // A rewriting run types and ranges the whole module up front; checking first whether
        // anything needs rewriting would cost the same walk.
        //
        // Both are computed before the mark phase, which reads them to decide whether a dead
        // division's operands are seeded live, and before anything mutates the module: `Types`
        // walks dead instructions too, and panics once `retain_constants` has pruned a constant
        // only a dead instruction used. Nothing between here and the sweep touches the SSA.
        //
        // The ranges discharge arithmetic and known-length sequence bounds checks.
        //
        // A run before the witness shape is frozen is typed even when not rewriting: the operand
        // types tell whether a witnessed operation still owes its check (see
        // [`owes_witness_check`]).
        let types: Option<TypeInfo> = (self.needs_rewrite_types()
            || !self.config.witness_shape_frozen)
            .then(|| Types::new().run(ssa, cfg));
        let rewrite_types = types.as_ref().filter(|_| self.needs_rewrite_types());
        let witness_types = types.as_ref().filter(|_| !self.config.witness_shape_frozen);
        let rewrite_ranges: Option<ValueRanges> = rewrite_types
            .filter(|_| self.rewrites_dead_partial_ops() || self.rewrites_dead_seq_access())
            .map(|types| ValueRangeAnalysis::new().run(ssa, cfg, types));
        let partial_op_analyses = rewrite_types
            .zip(rewrite_ranges.as_ref())
            .filter(|_| self.rewrites_dead_partial_ops());

        debug_assert_eq!(
            partial_op_analyses.is_some(),
            self.rewrites_dead_partial_ops(),
            "`divmod_check_survives` and `shift_check_survives` read `None` as 'the partial-op rewrite is off'; the two must agree exactly or it silently re-enables itself"
        );

        let sequence_lengths = rewrite_types
            .filter(|_| self.rewrites_dead_seq_access())
            .map(|types| Self::sequence_lengths(ssa, cfg, types))
            .unwrap_or_default();
        let mut proven_bounds = HashSet::default();
        let mut definitions_by_function: HashMap<FunctionId, HashMap<ValueId, ValueDefinition>> =
            HashMap::default();
        let mut static_calls_by_callee: HashMap<FunctionId, Vec<(FunctionId, BlockId, usize)>> =
            HashMap::default();

        for function_id in &function_ids {
            let function = ssa.get_function(*function_id);
            definitions_by_function.insert(*function_id, self.generate_definitions(function));

            for (block_id, block) in function.get_blocks() {
                for (i, instruction) in block.get_instructions().enumerate() {
                    if let OpCode::Call {
                        function: CallTarget::Static(callee),
                        ..
                    } = instruction
                    {
                        static_calls_by_callee.entry(*callee).or_default().push((
                            *function_id,
                            *block_id,
                            i,
                        ));
                    }
                }
            }
        }

        let mut live_values: HashMap<FunctionId, HashSet<ValueId>> = HashMap::default();
        let mut live_blocks: HashMap<FunctionId, HashSet<BlockId>> = HashMap::default();
        let mut live_instructions: HashMap<FunctionId, HashMap<BlockId, HashSet<usize>>> =
            HashMap::default();
        let mut live_params: HashMap<FunctionId, HashMap<BlockId, HashSet<usize>>> =
            HashMap::default();
        let mut live_entry_params: HashMap<FunctionId, HashSet<usize>> = HashMap::default();
        let mut live_branches: HashMap<FunctionId, HashSet<BlockId>> = HashMap::default();
        let mut live_return_slots: HashMap<FunctionId, HashSet<usize>> = HashMap::default();

        let mut worklist: Vec<WorkItem> = vec![];

        if self.config.preserve_entry_params {
            for entry_point in ssa.get_entry_points() {
                let param_count = ssa
                    .get_function(*entry_point)
                    .get_entry()
                    .get_parameters()
                    .count();
                live_entry_params
                    .entry(*entry_point)
                    .or_default()
                    .extend(0..param_count);
            }
        }

        for function_id in &function_ids {
            let function = ssa.get_function(*function_id);
            worklist.push(WorkItem::LiveBlock(*function_id, function.get_entry_id()));

            if self.config.preserve_all_blocks {
                for (block_id, _) in function.get_blocks() {
                    worklist.push(WorkItem::LiveBlock(*function_id, *block_id));
                }
            }

            for (block_id, block) in function.get_blocks() {
                for (i, instruction) in block.get_instructions().enumerate() {
                    if self.is_initially_live(instruction) {
                        worklist.push(WorkItem::LiveInstruction(*function_id, *block_id, i));
                    }

                    // An unguarded partial op keeps its operands alive even when its results are
                    // dead, because the sweep replaces such an op with a check *on those
                    // operands* rather than deleting it. Note this deliberately does not mark the
                    // op itself live: `live_instructions` staying false for it is precisely
                    // the signal the sweep uses to know it should rewrite.
                    //
                    // Nothing is pessimised for an op that stays: its operands were already
                    // live. Where the rewrite does fire, an operand the check turns out not to need
                    // — `lhs`, for everything but signed division — is held live one run longer
                    // than it has to be, because the seeding runs before there is any type
                    // information to tell the cases apart. It goes dead again immediately and the
                    // *next* DCE run drops it, which at the `pre_wti` site is a later pass in the
                    // same phase; at the `make_struct_access_static` site (the last pass of that
                    // phase) it instead carries into the next phase's input, where the first DCE
                    // reclaims it.
                    //
                    // A division the range domain proves defined is exempt: no check will be left
                    // behind for it, so holding its operands live would keep the chain that
                    // computes them alive for nothing. This is where most of the saving is — the
                    // sweep only ever *avoids emitting* a few instructions, while the mark phase
                    // decides whether an entire dependency chain survives. There is no matching
                    // exemption for unknown vector lengths; known-length bounds use the same
                    // range-based discharge before seeding their operands below.
                    if let Some((kind, lhs, rhs)) = unguarded_divmod_operands(instruction)
                        && self.divmod_check_survives(
                            partial_op_analyses,
                            *function_id,
                            *block_id,
                            kind,
                            lhs,
                            rhs,
                        )
                    {
                        worklist.push(WorkItem::LiveValue(*function_id, lhs));
                        worklist.push(WorkItem::LiveValue(*function_id, rhs));
                    }

                    // A dead shift needs only its *amount* kept live. The width it is checked
                    // against comes from the shifted value's type rather than from the value, so
                    // `lhs` and everything feeding it stay dead.
                    if let Some((_, lhs, rhs)) = unguarded_shift_operands(instruction)
                        && self
                            .shift_check_survives(
                                partial_op_analyses,
                                *function_id,
                                *block_id,
                                lhs,
                                rhs,
                            )
                            .is_some()
                    {
                        worklist.push(WorkItem::LiveValue(*function_id, rhs));
                    }

                    // A dead `Add`/`Sub`/`Mul` keeps its result live, so the instruction stays
                    // verbatim and its lowering builds the check; see
                    // [`unguarded_overflow_operands`].
                    if let Some((kind, result, lhs, rhs)) = unguarded_overflow_operands(instruction)
                        && self
                            .overflow_check_survives(
                                partial_op_analyses,
                                *function_id,
                                *block_id,
                                kind,
                                lhs,
                                rhs,
                            )
                            .is_some()
                    {
                        worklist.push(WorkItem::LiveValue(*function_id, result));
                    }

                    if let Some(types) = &witness_types
                        && owes_witness_check(
                            ssa,
                            function,
                            &definitions_by_function[function_id],
                            instruction,
                            types.get_function(*function_id),
                        )
                    {
                        worklist.push(WorkItem::LiveInstruction(*function_id, *block_id, i));
                    }

                    if self.rewrites_dead_partial_ops()
                        && let Some(
                            check @ (SeqBoundsCheck::Pop { .. }
                            | SeqBoundsCheck::Insert { .. }
                            | SeqBoundsCheck::Remove { .. }),
                        ) = failable_bounds(instruction)
                    {
                        let (slice, index) = check.operands();
                        worklist.push(WorkItem::LiveValue(*function_id, slice));
                        if let Some(index) = index {
                            worklist.push(WorkItem::LiveValue(*function_id, index));
                        }
                    }

                    // Arrays need only the index; vectors also need the value supplying their
                    // logical length. Keep it alive until the sweep emits the check.
                    if self.rewrites_dead_seq_access()
                        && let Some(SeqBoundsCheck::SeqAccess { seq, index }) =
                            failable_bounds(instruction)
                    {
                        // Types omit unreachable blocks. A missing type is no proof of safety,
                        // and seeding the sequence conservatively avoids a second unchecked lookup.
                        let ty = rewrite_types
                            .map(|types| types.get_function(*function_id))
                            .and_then(|types| types.try_get_value_type(seq));
                        if Self::bounds_proven(
                            &sequence_lengths,
                            rewrite_ranges.as_ref(),
                            *function_id,
                            *block_id,
                            seq,
                            index,
                            ty,
                        ) {
                            proven_bounds.insert((*function_id, *block_id, i));
                        } else {
                            worklist.push(WorkItem::LiveValue(*function_id, index));
                            if ty.is_none_or(|ty| {
                                matches!(ty.strip_witness().expr, TypeExpr::Slice(_))
                            }) {
                                worklist.push(WorkItem::LiveValue(*function_id, seq));
                            }
                        }
                    }
                }

                if matches!(block.get_terminator(), Some(Terminator::Return(_))) {
                    worklist.push(WorkItem::LiveBlock(*function_id, *block_id));
                }
            }
        }

        while let Some(item) = worklist.pop() {
            match item {
                WorkItem::LiveBlock(function_id, block_id) => {
                    if self.block_live(&live_blocks, function_id, block_id) {
                        continue;
                    }
                    live_blocks.entry(function_id).or_default().insert(block_id);

                    let function_cfg = cfg.get_function_cfg(function_id);
                    let function = ssa.get_function(function_id);

                    if let Some(Terminator::JmpIf(condition, _, _)) =
                        function.get_block(block_id).get_terminator()
                    {
                        worklist.push(WorkItem::LiveValue(function_id, *condition));
                    }

                    for pd in function_cfg.get_post_dominance_frontier(block_id) {
                        worklist.push(WorkItem::LiveBlock(function_id, pd));
                        live_branches.entry(function_id).or_default().insert(pd);

                        // This is an invariant enforced by Flow Analysis.
                        match function.get_block(pd).get_terminator() {
                            Some(Terminator::JmpIf(condition, _, _)) => {
                                worklist.push(WorkItem::LiveValue(function_id, *condition));
                            }
                            _ => ice!("It's a frontier, must end with a conditional"),
                        }
                    }

                    if function.get_block(block_id).has_parameters() {
                        for predecessor in function_cfg.get_jumps_into(block_id) {
                            worklist.push(WorkItem::LiveBlock(function_id, predecessor));
                        }
                    }
                }
                WorkItem::LiveValue(function_id, value_id) => {
                    if live_values
                        .entry(function_id)
                        .or_default()
                        .contains(&value_id)
                    {
                        continue;
                    }
                    live_values.entry(function_id).or_default().insert(value_id);

                    let definitions = definitions_by_function
                        .get(&function_id)
                        .expect("function definitions missing");
                    let Some(definition) = definitions.get(&value_id) else {
                        continue;
                    };

                    match definition {
                        ValueDefinition::Param(block_id, i) => {
                            if self.param_live(&live_params, function_id, *block_id, *i) {
                                continue;
                            }

                            live_params
                                .entry(function_id)
                                .or_default()
                                .entry(*block_id)
                                .or_default()
                                .insert(*i);

                            let function = ssa.get_function(function_id);
                            if *block_id == function.get_entry_id() {
                                if live_entry_params.entry(function_id).or_default().insert(*i) {
                                    if let Some(callsites) =
                                        static_calls_by_callee.get(&function_id)
                                    {
                                        for (caller_fn, caller_block, caller_i) in callsites {
                                            // Only propagate callee param liveness to callsite args
                                            // if the callsite instruction is already live. Constrained
                                            // calls are always initially live so this passes immediately.
                                            // Unconstrained calls may be dead; when they later become
                                            // live, LiveInstruction handling will propagate at that point.
                                            if !self.instruction_live(
                                                &live_instructions,
                                                *caller_fn,
                                                *caller_block,
                                                *caller_i,
                                            ) {
                                                continue;
                                            }
                                            let caller = ssa.get_function(*caller_fn);
                                            if let OpCode::Call { args, .. } = caller
                                                .get_block(*caller_block)
                                                .get_instruction(*caller_i)
                                                .as_ref()
                                            {
                                                assert!(
                                                    *i < args.len(),
                                                    "ICE: live callee entry param index out of bounds at callsite"
                                                );
                                                worklist.push(WorkItem::LiveValue(
                                                    *caller_fn, args[*i],
                                                ));
                                            }
                                        }
                                    }
                                }
                            }

                            worklist.push(WorkItem::LiveBlock(function_id, *block_id));

                            let function_cfg = cfg.get_function_cfg(function_id);
                            for pred in function_cfg.get_jumps_into(*block_id) {
                                let jumpin_block = function.get_block(pred);
                                match jumpin_block.get_terminator() {
                                    Some(Terminator::Jmp(_, params)) => {
                                        assert!(
                                            *i < params.len(),
                                            "ICE: phi param index out of bounds in predecessor jump"
                                        );
                                        worklist.push(WorkItem::LiveValue(function_id, params[*i]));
                                    }
                                    _ => ice!("the block has phis, so jumps into it must be Jmps"),
                                }
                            }
                        }
                        ValueDefinition::Instruction(block_id, i) => {
                            let function = ssa.get_function(function_id);
                            let instruction = function.get_block(*block_id).get_instruction(*i);

                            if let OpCode::Call {
                                results,
                                function: CallTarget::Static(callee),
                                ..
                            } = instruction.as_ref()
                            {
                                if let Some(result_idx) =
                                    results.iter().position(|result| *result == value_id)
                                {
                                    worklist.push(WorkItem::LiveReturnSlot(*callee, result_idx));
                                }
                            }

                            worklist.push(WorkItem::LiveInstruction(function_id, *block_id, *i));
                        }
                    }
                }
                WorkItem::LiveInstruction(function_id, block_id, i) => {
                    if self.instruction_live(&live_instructions, function_id, block_id, i) {
                        continue;
                    }

                    live_instructions
                        .entry(function_id)
                        .or_default()
                        .entry(block_id)
                        .or_default()
                        .insert(i);

                    worklist.push(WorkItem::LiveBlock(function_id, block_id));

                    let function = ssa.get_function(function_id);
                    let instruction = function.get_block(block_id).get_instruction(i);

                    if let OpCode::Call {
                        function: CallTarget::Static(callee),
                        args,
                        ..
                    } = instruction.as_ref()
                    {
                        // When a Call becomes live, propagate already-live callee entry
                        // params back to the corresponding callsite args. Other callee
                        // params may become live later; ValueDefinition::Param handles
                        // those by revisiting already-live callsites.
                        if let Some(live_params) = live_entry_params.get(callee) {
                            for param_idx in live_params.iter() {
                                if *param_idx < args.len() {
                                    worklist
                                        .push(WorkItem::LiveValue(function_id, args[*param_idx]));
                                }
                            }
                        }
                    } else {
                        for input in instruction.get_inputs() {
                            worklist.push(WorkItem::LiveValue(function_id, *input));
                        }
                    }
                }
                WorkItem::LiveReturnSlot(function_id, slot) => {
                    if !live_return_slots
                        .entry(function_id)
                        .or_default()
                        .insert(slot)
                    {
                        continue;
                    }

                    let function = ssa.get_function(function_id);
                    for (block_id, block) in function.get_blocks() {
                        if let Some(Terminator::Return(values)) = block.get_terminator() {
                            assert!(
                                slot < values.len(),
                                "ICE: return slot index out of bounds for return terminator"
                            );
                            worklist.push(WorkItem::LiveBlock(function_id, *block_id));
                            worklist.push(WorkItem::LiveValue(function_id, values[slot]));
                        }
                    }
                }
            }
        }

        // Sweep the module-level constant storage: a constant is live iff some live instruction
        // (in any function) references its `ValueId`.
        let all_live: HashSet<ValueId> = live_values
            .values()
            .flat_map(|set| set.iter().copied())
            .collect();
        ssa.retain_constants(|vid, _| all_live.contains(vid));

        for function_id in function_ids {
            let function_cfg = cfg.get_function_cfg(function_id);
            let mut function = ssa.take_function(function_id);
            let entry_id = function.get_entry_id();

            for block_id in function_cfg.get_domination_pre_order() {
                let mut block = function.take_block(block_id);
                if !self.block_live(&live_blocks, function_id, block_id) {
                    continue;
                }

                let instructions = block.take_instructions();
                let mut new_instructions = vec![];

                for (i, mut instruction) in instructions.into_iter().enumerate() {
                    if !self.instruction_live(&live_instructions, function_id, block_id, i) {
                        // The pipeline contract behind [`Config::rewrite_dead_partial_ops`], which
                        // nothing else enforces: a run that does *not* rewrite must never be the
                        // one that deletes a failable slice op, because the only other thing that
                        // ever emits its bounds check is `InstructionLowering::slice_ops`, which
                        // replaces the op rather than surviving alongside it. Dropping one here
                        // would silently take the check with it, and an out-of-range witness index
                        // in a program that never reads the result would verify.
                        //
                        // It holds today because every DCE that can still see one of these carries
                        // `preserve_blocks()` (the two direct runs, plus SCS's and
                        // `PRE::pre_untaint`'s), untaint runs none, and `slice_ops` is the first
                        // pass of `witness_spilling`. Moving that lowering later, or adding a
                        // `pre_r1c()` run before it, breaks the contract — and fails here rather
                        // than in whichever program happens to have the unread out-of-range op.
                        //
                        // Guarded ops are deliberately out of scope, matching `failable_bounds`:
                        // inside an inactive branch they are required not to fail, so deleting one
                        // loses nothing. So is `SeqAccess` — its check comes back from
                        // `LowerWitnessArrayOps` rather than from a lowering of its own, and
                        // [`Config::rewrite_dead_seq_access`] documents the live-then-dead residual
                        // that leaves, so a non-rewriting run dropping one is expected.
                        debug_assert!(
                            self.rewrites_dead_partial_ops()
                                || !matches!(
                                    failable_bounds(&instruction),
                                    Some(
                                        SeqBoundsCheck::Pop { .. }
                                            | SeqBoundsCheck::Insert { .. }
                                            | SeqBoundsCheck::Remove { .. }
                                    )
                                ),
                            "DCE deleted a failable slice op without leaving its bounds check \
                             behind: {instruction:?}"
                        );

                        // There is deliberately no matching assertion for a `Shl`/`Shr` as partial
                        // op whose results are dead must not vanish. Noir treats a bad division, a
                        // shift by an out-of-range amount and an out-of-bounds slice op as
                        // execution failures whether or not anything reads the result, and mavros
                        // never sees Noir's SSA-level check, so deleting the op here would delete
                        // the only thing that could ever fail. Replace it with the check alone: the
                        // arithmetic still goes, which is the whole point of eliminating it.
                        if let Some(types) = rewrite_types {
                            if let Some((kind, lhs, rhs)) = unguarded_divmod_operands(&instruction)
                            {
                                // `divmod_check_survives` subsumes the `divmod_can_fail` type gate
                                // and additionally lets the range domain discharge the check, in
                                // which case the division just goes.
                                if self.divmod_check_survives(
                                    partial_op_analyses,
                                    function_id,
                                    block_id,
                                    kind,
                                    lhs,
                                    rhs,
                                ) {
                                    // The same resolution the mark phase made for this
                                    // instruction, so the check that survives there is the check
                                    // emitted here.
                                    let signed = kind.is_signed();
                                    let lhs_type = types
                                        .get_function(function_id)
                                        .get_value_type(lhs)
                                        .strip_witness()
                                        .clone();
                                    let mut emitter = VecEmitter {
                                        ssa,
                                        out: &mut new_instructions,
                                        location: instruction.location().clone(),
                                    };
                                    emit_divmod_is_defined_assert(
                                        &mut emitter,
                                        lhs,
                                        rhs,
                                        &lhs_type,
                                        signed,
                                    );
                                }
                            } else if let Some((kind, lhs, rhs)) =
                                unguarded_shift_operands(&instruction)
                            {
                                // `shift_check_survives` carries the width as well as the verdict,
                                // so the assert is built at the same width the mark phase decided
                                // the check against.
                                if let Some(bits) = self.shift_check_survives(
                                    partial_op_analyses,
                                    function_id,
                                    block_id,
                                    lhs,
                                    rhs,
                                ) {
                                    let mut emitter = VecEmitter {
                                        ssa,
                                        out: &mut new_instructions,
                                        location: instruction.location().clone(),
                                    };
                                    emit_shift_amount_is_valid_assert(
                                        &mut emitter,
                                        rhs,
                                        bits,
                                        kind.is_signed(),
                                    );
                                }
                            } else if let Some(check) = failable_bounds(&instruction)
                                && self.rewrites_bounds_of(&check)
                                && !proven_bounds.contains(&(function_id, block_id, i))
                            {
                                // Unlike arithmetic partial ops, bounds depend on the index and
                                // the sequence's logical length, not just operand types. Keep any
                                // check the mark phase could not prove safe. Downstream constant
                                // folding and SimplifyAsserts can still remove tautologies once
                                // lengths/indices become known, keeping safe constant accesses free.
                                let (seq, index) = check.operands();
                                let function_types = types.get_function(function_id);
                                let seq_ty = function_types.get_value_type(seq).clone();
                                let index_ty =
                                    index.map(|index| function_types.get_value_type(index).clone());
                                let mut emitter = VecEmitter {
                                    ssa,
                                    out: &mut new_instructions,
                                    location: instruction.location().clone(),
                                };
                                emit_bounds_assert(
                                    ssa,
                                    &mut emitter,
                                    &check,
                                    Some(&seq_ty),
                                    index_ty.as_ref(),
                                );
                            }
                        }
                        continue;
                    }

                    if let OpCode::Call {
                        results,
                        function: CallTarget::Static(callee),
                        args,
                        unconstrained: _,
                    } = &mut *instruction
                    {
                        let mut new_args = vec![];
                        for (arg_i, arg) in args.iter().enumerate() {
                            if self.entry_param_live(&live_entry_params, *callee, arg_i) {
                                new_args.push(*arg);
                            }
                        }
                        *args = new_args;

                        let mut new_results = vec![];
                        for (ret_i, result) in results.iter().enumerate() {
                            if self.return_slot_live(&live_return_slots, *callee, ret_i) {
                                new_results.push(*result);
                            }
                        }
                        *results = new_results;
                    }

                    new_instructions.push(instruction);
                }

                block.put_instructions(new_instructions);

                let new_terminator = match block.take_terminator() {
                    Some(Terminator::Jmp(target, params)) => {
                        if self.block_live(&live_blocks, function_id, target) {
                            let mut new_params = vec![];
                            for (i, param) in params.into_iter().enumerate() {
                                if self.block_param_live(
                                    &live_params,
                                    &live_entry_params,
                                    function_id,
                                    entry_id,
                                    target,
                                    i,
                                ) {
                                    new_params.push(param);
                                }
                            }
                            Terminator::Jmp(target, new_params)
                        } else {
                            let new_target = self.closest_live_post_dominator(
                                function_cfg,
                                block_id,
                                live_blocks.get(&function_id).unwrap_or(&HashSet::default()),
                            );
                            Terminator::Jmp(new_target, vec![])
                        }
                    }
                    Some(Terminator::JmpIf(condition, then, otherwise)) => {
                        if live_branches
                            .get(&function_id)
                            .unwrap_or(&HashSet::default())
                            .contains(&block_id)
                        {
                            Terminator::JmpIf(
                                condition,
                                self.closest_live_block(
                                    function_cfg,
                                    then,
                                    live_blocks.get(&function_id).unwrap_or(&HashSet::default()),
                                ),
                                self.closest_live_block(
                                    function_cfg,
                                    otherwise,
                                    live_blocks.get(&function_id).unwrap_or(&HashSet::default()),
                                ),
                            )
                        } else {
                            Terminator::Jmp(
                                self.closest_live_post_dominator(
                                    function_cfg,
                                    block_id,
                                    live_blocks.get(&function_id).unwrap_or(&HashSet::default()),
                                ),
                                vec![],
                            )
                        }
                    }
                    Some(Terminator::Return(values)) => {
                        let mut new_values = vec![];
                        for (i, value) in values.into_iter().enumerate() {
                            if self.return_slot_live(&live_return_slots, function_id, i) {
                                new_values.push(value);
                            }
                        }
                        Terminator::Return(new_values)
                    }
                    None => ice!("block has no terminator"),
                };

                block.set_terminator(new_terminator);

                let params = block.take_parameters();
                let mut new_params = vec![];
                for (i, param) in params.into_iter().enumerate() {
                    if self.block_param_live(
                        &live_params,
                        &live_entry_params,
                        function_id,
                        entry_id,
                        block_id,
                        i,
                    ) {
                        new_params.push(param);
                    }
                }
                block.put_parameters(new_params);

                function.put_block(block_id, block);
            }

            let old_returns = function.take_returns();
            for (i, return_type) in old_returns.into_iter().enumerate() {
                if self.return_slot_live(&live_return_slots, function_id, i) {
                    function.add_return_type(return_type);
                }
            }

            ssa.put_function(function_id, function);
        }
    }

    fn generate_definitions(&self, function: &HLFunction) -> HashMap<ValueId, ValueDefinition> {
        let mut definitions = HashMap::default();

        for (block_id, block) in function.get_blocks() {
            for (i, (val, _)) in block.get_parameters().enumerate() {
                definitions.insert(*val, ValueDefinition::Param(*block_id, i));
            }

            for (i, instruction) in block.get_instructions().enumerate() {
                for val in instruction.get_results() {
                    definitions.insert(*val, ValueDefinition::Instruction(*block_id, i));
                }
            }
        }

        definitions
    }

    fn block_live(
        &self,
        live_blocks: &HashMap<FunctionId, HashSet<BlockId>>,
        function_id: FunctionId,
        block_id: BlockId,
    ) -> bool {
        live_blocks
            .get(&function_id)
            .unwrap_or(&HashSet::default())
            .contains(&block_id)
    }

    fn instruction_live(
        &self,
        live_instructions: &HashMap<FunctionId, HashMap<BlockId, HashSet<usize>>>,
        function_id: FunctionId,
        block_id: BlockId,
        i: usize,
    ) -> bool {
        live_instructions
            .get(&function_id)
            .and_then(|blocks| blocks.get(&block_id))
            .unwrap_or(&HashSet::default())
            .contains(&i)
    }

    fn param_live(
        &self,
        live_params: &HashMap<FunctionId, HashMap<BlockId, HashSet<usize>>>,
        function_id: FunctionId,
        block_id: BlockId,
        i: usize,
    ) -> bool {
        live_params
            .get(&function_id)
            .and_then(|blocks| blocks.get(&block_id))
            .unwrap_or(&HashSet::default())
            .contains(&i)
    }

    fn entry_param_live(
        &self,
        live_entry_params: &HashMap<FunctionId, HashSet<usize>>,
        function_id: FunctionId,
        i: usize,
    ) -> bool {
        live_entry_params
            .get(&function_id)
            .unwrap_or(&HashSet::default())
            .contains(&i)
    }

    fn return_slot_live(
        &self,
        live_return_slots: &HashMap<FunctionId, HashSet<usize>>,
        function_id: FunctionId,
        i: usize,
    ) -> bool {
        live_return_slots
            .get(&function_id)
            .unwrap_or(&HashSet::default())
            .contains(&i)
    }

    fn block_param_live(
        &self,
        live_params: &HashMap<FunctionId, HashMap<BlockId, HashSet<usize>>>,
        live_entry_params: &HashMap<FunctionId, HashSet<usize>>,
        function_id: FunctionId,
        entry_id: BlockId,
        block_id: BlockId,
        i: usize,
    ) -> bool {
        if block_id == entry_id {
            return self.entry_param_live(live_entry_params, function_id, i);
        }
        self.param_live(live_params, function_id, block_id, i)
    }

    fn closest_live_block(
        &self,
        cfg: &CFG,
        block_id: BlockId,
        live_blocks: &HashSet<BlockId>,
    ) -> BlockId {
        if live_blocks.contains(&block_id) {
            return block_id;
        }
        self.closest_live_post_dominator(cfg, block_id, live_blocks)
    }

    fn closest_live_post_dominator(
        &self,
        cfg: &CFG,
        block_id: BlockId,
        live_blocks: &HashSet<BlockId>,
    ) -> BlockId {
        let mut current_block = cfg.get_post_dominator(block_id);
        while !live_blocks.contains(&current_block) {
            current_block = cfg.get_post_dominator(current_block);
        }
        current_block
    }
}

// FAILURE-CHECK HELPERS
// ================================================================================================

/// An [`HLEmitter`] that appends into a plain instruction vector.
///
/// DCE's sweep builds instruction lists by hand, but a failure check must be built as every other
/// pass builds it (`passes::shared`'s `divmod_guard` and `seq_bounds`); this lets the sweep reuse
/// those builders.
struct VecEmitter<'a, 'b> {
    ssa: &'a HLSSA,
    out: &'b mut Vec<LocatedOpCode>,
    location: SourceLocation,
}

impl HLEmitter for VecEmitter<'_, '_> {
    fn fresh_value(&mut self) -> ValueId {
        self.ssa.fresh_value()
    }

    fn emit(&mut self, instruction: OpCode) {
        let located = instruction.locate(self.location.clone());
        self.out.push(located);
    }

    fn emit_located(&mut self, instruction: LocatedOpCode) {
        self.out.push(instruction);
    }

    fn emit_constant(&mut self, value: Constant) -> ValueId {
        self.ssa.add_const(value)
    }

    fn field(&self) -> FieldConfig {
        self.ssa.field()
    }
}

/// The operands of an unguarded `Div`/`Mod`, which cannot be deleted when their results go dead.
///
/// Matches only at the top level: a guarded division must not fail in an inactive branch, which
/// `lower_divmod_guard` handles.
fn unguarded_divmod_operands(
    instruction: &OpCode,
) -> Option<(BinaryArithOpKind, ValueId, ValueId)> {
    match instruction {
        OpCode::BinaryArithOp { kind, lhs, rhs, .. }
            if matches!(kind.group(), ArithGroup::Div | ArithGroup::Rem) =>
        {
            Some((*kind, *lhs, *rhs))
        }
        _ => None,
    }
}

/// The operands of an unguarded `Shl`/`Shr`. A dead one is replaced by its check, which reads only
/// the amount.
///
/// Matches only at the top level: a guarded shift must _not_ fail in an inactive branch, which
/// `lower_shift_guard` handles.
fn unguarded_shift_operands(instruction: &OpCode) -> Option<(BinaryArithOpKind, ValueId, ValueId)> {
    match instruction {
        OpCode::BinaryArithOp { kind, lhs, rhs, .. }
            if matches!(kind.group(), ArithGroup::Shl | ArithGroup::Shr) =>
        {
            Some((*kind, *lhs, *rhs))
        }
        _ => None,
    }
}

/// The operands of an unguarded `Add`/`Sub`/`Mul`, which Noir rejects on overflow whether or not
/// anything reads the result.
///
/// Matches only at the top level: a guarded operation must _not_ fail in an inactive branch, which
/// `lower_overflow_guard` handles.
///
/// A dead one is kept by holding its **result** live, so it reaches the lowering that builds its
/// check. Building the check here would need the operands' domain, unknown before taint
/// inference, and the pure check is `MAX / rhs < lhs`, a division that costs far more as a witness
/// than the multiply it checks.
fn unguarded_overflow_operands(
    instruction: &OpCode,
) -> Option<(BinaryArithOpKind, ValueId, ValueId, ValueId)> {
    match instruction {
        OpCode::BinaryArithOp {
            kind,
            result,
            lhs,
            rhs,
        } if matches!(
            kind.group(),
            ArithGroup::Add | ArithGroup::Sub | ArithGroup::Mul
        ) =>
        {
            Some((*kind, *result, *lhs, *rhs))
        }
        _ => None,
    }
}

/// Whether `instruction` is an integer operation with a witnessed operand, guarded or not, whose
/// failure check its witness lowering has yet to emit.
///
/// Five kinds of operation need one:
///
/// - A witnessed `Spread`/`Unspread` rejects an operand with bits above its read through the
///   lookup `LowerWitnessSpreadOps` builds. That lookup is also the only bound some operands have:
///   `mavros_stdlib`'s SHA-256 spreads unconstrained hints to range-check them, and
///   `WideWitnessInts` cuts a wide spread's operand into pieces bounded only by their spreads. A
///   pure one masks and fails nothing.
/// - A checked `Add`/`Sub`/`Mul` rejects an overflow through the range check that
///   `LowerWitnessIntegerArithOps` puts on its result.
/// - A `Shl`/`Shr` rejects an amount at or past the width in its lowering (`LowerWitnessBitwiseOps`
///   or `WideWitnessInts`); `LowerPureGuards` gives a shift with a witness operand no check. A
///   shift by a literal below the width cannot fail, and is left to be deleted.
/// - A `Div`/`Rem` by a witness rejects a zero divisor, and a signed one `INT_MIN / -1`, in its
///   lowering, and gets no check from `LowerPureGuards` ([`divisor_checked_by_its_lowering`]).
///   `LowerPureGuards` decides this from the divisor's type when it runs, but a later pass can make
///   a witnessed divisor pure: a `Select` between two equal values becomes that value, and a fold
///   leaves a literal. So a division with a witnessed operand is kept whatever its divisor has
///   become, unless that is a literal it cannot fail on ([`divisor_cannot_fail`]). Deleting it
///   could leave no check anywhere; keeping it is safe, as the lowering rejects a pure zero divisor
///   too. A divisor that was pure all along has its check from `LowerPureGuards` as well, so
///   keeping such a division costs only its lowering.
/// - A `Guard`-wrapped `Div`/`Rem` with any witness operand gets no check either, whatever its
///   sign. `LowerPureGuards` builds a guarded division's check as a branch on its operands, which
///   needs them all pure; otherwise it leaves the check to the lowering, which rejects a zero
///   divisor and `INT_MIN / -1` under the guard.
///
/// These lowerings run long after taint inference, behind several runs of this pass. A run in
/// between that deleted a dead one would delete its rejection too, and an overflowing
/// `let _ = a + b`, or a `let _ = a / b` by zero, would verify. Until the lowering replaces it, the
/// operation **is** its check, so every run that can still see one keeps it. A `Guard`-wrapped
/// `Add`/`Sub`/`Mul` is kept too, since its check still has to reject in the branch taken.
///
/// Field arithmetic has no lowering-built check and can be deleted: `LowerPureGuards` builds a
/// field division's check as an assertion, guarded or not, which is never dead. An integer
/// operation with no witnessed operand, from `LowerPureGuards` on, can be deleted too: its check is
/// an assertion `LowerPureGuards` built beside it.
///
/// That last argument has a gap. A fold after `LowerPureGuards` that leaves _every_ operand pure,
/// such as a witnessed divisor over a pure dividend becoming pure, leaves an operation whose check
/// neither pass builds, and VM arithmetic is total, so it goes unchecked whether or not it is dead.
/// Keeping it here would not close that; the folds would have to keep the witness, or the pure
/// checks be built after them.
fn owes_witness_check(
    ssa: &HLSSA,
    function: &HLFunction,
    definitions: &HashMap<ValueId, ValueDefinition>,
    instruction: &OpCode,
    types: &FunctionTypeInfo,
) -> bool {
    let (guarded, instruction) = match instruction {
        OpCode::Guard { inner, .. } => (true, inner.as_ref()),
        other => (false, other),
    };
    if let OpCode::Spread { value, .. } | OpCode::Unspread { value, .. } = instruction {
        return types
            .try_get_value_type(*value)
            .is_some_and(Type::is_witness_of);
    }
    let OpCode::BinaryArithOp { kind, lhs, rhs, .. } = instruction else {
        return false;
    };
    let (Some(lhs_type), Some(rhs_type)) = (
        types.try_get_value_type(*lhs),
        types.try_get_value_type(*rhs),
    ) else {
        return false;
    };
    let witnessed_int = matches!(lhs_type.strip_witness().expr, TypeExpr::Int(_))
        && (lhs_type.is_witness_of() || rhs_type.is_witness_of());
    match kind.group() {
        ArithGroup::Mul if *kind == BinaryArithOpKind::UMul => {
            witnessed_int
                && !unsigned_product_cannot_overflow(
                    ssa,
                    function,
                    definitions,
                    types,
                    lhs_type,
                    (*lhs, *rhs),
                )
        }
        ArithGroup::Add | ArithGroup::Sub | ArithGroup::Mul => witnessed_int,
        ArithGroup::Div | ArithGroup::Rem if guarded => witnessed_int,
        ArithGroup::Div | ArithGroup::Rem => {
            divisor_checked_by_its_lowering(*kind, rhs_type)
                || (witnessed_int && !divisor_cannot_fail(ssa, *kind, *rhs))
        }
        ArithGroup::Shl | ArithGroup::Shr => {
            witnessed_int && !shift_amount_is_a_legal_literal(ssa, lhs_type, *rhs)
        }
        ArithGroup::And | ArithGroup::Or | ArithGroup::Xor => false,
    }
}

/// Whether an unsigned product of `factors`, of type `factor_type`, cannot overflow.
///
/// The product of two operands whose widths sum to less than that of product type
/// does not need to be kept alive for range-checking.
fn unsigned_product_cannot_overflow(
    ssa: &HLSSA,
    function: &HLFunction,
    definitions: &HashMap<ValueId, ValueDefinition>,
    types: &FunctionTypeInfo,
    factor_type: &Type,
    (lhs, rhs): (ValueId, ValueId),
) -> bool {
    let Some(multiplicand_width) = factor_type.int_width() else {
        return false;
    };
    let num_significant_bits = |value: ValueId| {
        if let Some(Constant::Int(pattern)) = ssa.get_const(value).as_deref() {
            return (BigUint::from(pattern).bits() as usize).min(multiplicand_width);
        }
        match definitions.get(&value) {
            Some(ValueDefinition::Instruction(block_id, i)) => {
                match function.get_block(*block_id).get_instruction(*i).as_ref() {
                    OpCode::Cast {
                        value,
                        target: CastTarget::Int(_),
                        ..
                    } => types
                        .try_get_value_type(*value)
                        .and_then(Type::int_width)
                        .map_or(multiplicand_width, |width| width.min(multiplicand_width)),
                    _ => multiplicand_width,
                }
            }
            _ => multiplicand_width,
        }
    };
    num_significant_bits(lhs) + num_significant_bits(rhs) <= multiplicand_width
}

/// Whether a division by `rhs` is by a literal it cannot fail on: anything but zero, and for a
/// signed one anything but `-1` as well, which fails on `INT_MIN`.
fn divisor_cannot_fail(ssa: &HLSSA, kind: BinaryArithOpKind, rhs: ValueId) -> bool {
    match ssa.get_const(rhs).as_deref() {
        Some(Constant::Int(pattern)) => {
            !pattern.is_zero() && !(kind.is_signed() && pattern.is_all_ones())
        }
        _ => false,
    }
}

/// Whether a shift of an `lhs` by `rhs` is by a literal below `lhs`'s width, so that it cannot fail.
fn shift_amount_is_a_legal_literal(ssa: &HLSSA, lhs: &Type, rhs: ValueId) -> bool {
    let Some(bits) = shift_operand_bits(lhs) else {
        return false;
    };
    match ssa.get_const(rhs).as_deref() {
        Some(Constant::Int(pattern)) => usize::try_from(pattern).is_ok_and(|amount| amount < bits),
        _ => false,
    }
}

// TESTS
// ================================================================================================

#[cfg(test)]
mod bounds_tests {
    use super::*;
    use crate::compiler::ssa::hlssa::{SequenceTargetType, Type, builder::HLSSABuilder};

    #[test]
    fn cast_and_push_lengths_discharge_bounds_independently_of_partial_ops() {
        use crate::compiler::ssa::hlssa::SliceOpDir;
        for partial_ops in [false, true] {
            for (initial_len, push, safe) in [
                (4, false, true),
                (3, false, false),
                (3, true, true),
                (2, true, false),
            ] {
                let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
                let main = ssa.get_unique_entrypoint_id();
                HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
                    // Allocate the consumer block first to make block-map order unsuitable for
                    // length propagation. Definitions still dominate their uses.
                    let consumer = b.add_block(|_| {});
                    let producer = b.add_block(|_| {});
                    b.test_block(b.function.get_entry_id())
                        .terminate_jmp(producer, vec![]);
                    let (slice, index, element) = {
                        let mut e = b.test_block(producer);
                        let input = e.emit_constant(Constant::int(32, 3));
                        let array = e.mk_seq(
                            vec![input; initial_len],
                            SequenceTargetType::Array(initial_len),
                            Type::int(32),
                        );
                        let slice = e.cast_to(CastTarget::ArrayToSlice, array);
                        e.terminate_jmp(consumer, vec![]);
                        (slice, input, input)
                    };
                    let mut e = b.test_block(consumer);
                    let slice = if push {
                        e.slice_push(slice, vec![element], SliceOpDir::Back)
                    } else {
                        slice
                    };
                    e.array_get(slice, index);
                    e.terminate_return(vec![]);
                });
                let mut config = Config::preserve_blocks();
                config.rewrite_dead_partial_ops = partial_ops;
                let flow = FlowAnalysis::run(&ssa);
                DCE::new(config).do_run(&mut ssa, &flow);
                let ops: Vec<_> = ssa
                    .get_unique_entrypoint()
                    .get_blocks()
                    .flat_map(|(_, b)| b.get_instructions())
                    .collect();
                assert_eq!(
                    ops.iter().any(|op| matches!(op, OpCode::AssertCmp { .. })),
                    !safe
                );
                if safe {
                    assert!(
                        ops.is_empty(),
                        "a safe access must not pin the vector construction"
                    );
                }
            }
        }
    }

    #[test]
    fn entry_params_survive_unless_r1cs_gen_drops_them() {
        for (config, kept) in [(Config::post_r1c(), 2), (Config::r1cs_gen(), 0)] {
            let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
            let main = ssa.get_unique_entrypoint_id();
            HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
                let mut e = b.test_block(b.function.get_entry_id());
                let x = e.add_parameter(Type::int(32));
                let y = e.add_parameter(Type::int(32));
                // Never used: the parameters die with it.
                e.uadd(x, y);
                e.terminate_return(vec![]);
            });
            let flow = FlowAnalysis::run(&ssa);
            DCE::new(config).do_run(&mut ssa, &flow);
            let entry = ssa.get_unique_entrypoint().get_entry();
            assert_eq!(entry.get_parameters().count(), kept);
            assert_eq!(
                entry.get_instructions().count(),
                0,
                "the dead add goes either way"
            );
        }
    }

    #[test]
    fn unreachable_sequence_definitions_do_not_require_types() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            b.test_block(b.function.get_entry_id())
                .terminate_return(vec![]);
            let dead = b.add_block(|_| {});
            let mut e = b.test_block(dead);
            let zero = e.emit_constant(Constant::int(32, 0));
            let array = e.mk_seq(vec![zero], SequenceTargetType::Array(1), Type::int(32));
            e.array_get(array, zero);
            e.terminate_return(vec![]);
        });
        let flow = FlowAnalysis::run(&ssa);
        DCE::new(Config::preserve_blocks()).do_run(&mut ssa, &flow);
    }

    #[test]
    #[should_panic(
        expected = "cannot rewrite source sequence accesses after witness-slice purification"
    )]
    fn rejects_sequence_rewriting_after_purification_even_after_rebuild() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        ssa.get_unique_entrypoint_mut()
            .get_entry_mut()
            .set_terminator(Terminator::Return(vec![]));
        ssa.mark_witness_slices_purified();
        let (mut rebuilt, functions, _) = ssa.clone().prepare_rebuild();
        for (id, function) in functions {
            rebuilt.put_function(id, function);
        }
        let flow = FlowAnalysis::run(&rebuilt);
        DCE::new(Config::preserve_blocks()).do_run(&mut rebuilt, &flow);
    }

    #[test]
    fn discard_proven_safe_read_but_keep_possible_boundary_failure() {
        for (len, vector) in [(3, false), (4, false), (3, true), (4, true)] {
            let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
            let main = ssa.get_unique_entrypoint_id();
            HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
                let mut e = b.test_block(b.function.get_entry_id());
                let input = e.add_parameter(Type::int(32));
                let mask = e.emit_constant(Constant::int(32, 3));
                let index = e.and(input, mask);
                let array = e.mk_seq(
                    vec![mask; len],
                    if vector {
                        SequenceTargetType::Slice
                    } else {
                        SequenceTargetType::Array(len)
                    },
                    Type::int(32),
                );
                e.array_get(array, index);
                e.terminate_return(vec![]);
            });
            let flow = FlowAnalysis::run(&ssa);
            DCE::new(Config::preserve_blocks()).do_run(&mut ssa, &flow);
            let ops: Vec<_> = ssa
                .get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .collect();
            assert!(!ops.iter().any(|op| matches!(op, OpCode::ArrayGet { .. })));
            assert_eq!(
                ops.iter().any(|op| matches!(op, OpCode::AssertCmp { .. })),
                len == 3
            );
            if len == 4 {
                assert!(
                    ops.is_empty(),
                    "safe check must not retain its operand chain"
                );
            }
        }
    }
}

#[cfg(test)]
mod witness_overflow_tests {
    use super::*;
    use crate::compiler::ssa::hlssa::builder::HLSSABuilder;
    use mavros_int_semantics::IntBits;

    /// What a non-rewriting run leaves of a dead operation of each kind, by result.
    fn survivors_of_a_run_after_taint_inference() -> (Vec<ValueId>, Vec<(&'static str, ValueId)>) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let mut dead = Vec::new();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let witness = e.add_parameter(Type::witness_of(Type::int(8)));
            let pure = e.add_parameter(Type::int(8));
            let field = e.add_parameter(Type::witness_of(Type::field()));
            let condition = e.add_parameter(Type::witness_of(Type::int(1)));

            for kind in [
                BinaryArithOpKind::UAdd,
                BinaryArithOpKind::USub,
                BinaryArithOpKind::UMul,
            ] {
                dead.push(("witnessed", e.bin(kind, witness, pure)));
            }
            let guarded = e.fresh_value();
            e.emit(OpCode::Guard {
                condition,
                inner: Box::new(OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UAdd,
                    result: guarded,
                    lhs: witness,
                    rhs: witness,
                }),
            });
            dead.push(("guarded witnessed", guarded));
            dead.push(("field", e.bin(BinaryArithOpKind::UAdd, field, field)));
            dead.push(("pure", e.bin(BinaryArithOpKind::UAdd, pure, pure)));

            for kind in [
                BinaryArithOpKind::UDiv,
                BinaryArithOpKind::URem,
                BinaryArithOpKind::SDiv,
                BinaryArithOpKind::SRem,
            ] {
                dead.push(("witnessed-divisor", e.bin(kind, pure, witness)));
                dead.push(("two witnessed", e.bin(kind, witness, witness)));
                dead.push(("witnessed over a pure divisor", e.bin(kind, witness, pure)));
                let three = e.int_const(IntBits::from_u128(8, 3));
                dead.push(("witness-by-literal", e.bin(kind, witness, three)));
                let zero = e.int_const(IntBits::zero(8));
                dead.push(("witnessed over a zero literal", e.bin(kind, witness, zero)));
            }
            let minus_one = e.int_const(IntBits::all_ones(8));
            for kind in [BinaryArithOpKind::SDiv, BinaryArithOpKind::SRem] {
                dead.push((
                    "signed witnessed over minus one",
                    e.bin(kind, witness, minus_one),
                ));
            }
            for kind in [BinaryArithOpKind::UDiv, BinaryArithOpKind::URem] {
                dead.push((
                    "unsigned witness-by-all-ones",
                    e.bin(kind, witness, minus_one),
                ));
            }
            let guarded = e.fresh_value();
            e.emit(OpCode::Guard {
                condition,
                inner: Box::new(OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UDiv,
                    result: guarded,
                    lhs: witness,
                    rhs: witness,
                }),
            });
            dead.push(("guarded witnessed-divisor", guarded));
            for kind in [
                BinaryArithOpKind::UDiv,
                BinaryArithOpKind::SDiv,
                BinaryArithOpKind::SRem,
            ] {
                let guarded = e.fresh_value();
                e.emit(OpCode::Guard {
                    condition,
                    inner: Box::new(OpCode::BinaryArithOp {
                        kind,
                        result: guarded,
                        lhs: witness,
                        rhs: pure,
                    }),
                });
                dead.push(("guarded witnessed-dividend", guarded));
            }
            dead.push(("field", e.bin(BinaryArithOpKind::UDiv, field, field)));
            let guarded = e.fresh_value();
            e.emit(OpCode::Guard {
                condition,
                inner: Box::new(OpCode::BinaryArithOp {
                    kind: BinaryArithOpKind::UDiv,
                    result: guarded,
                    lhs: field,
                    rhs: field,
                }),
            });
            dead.push(("guarded field", guarded));

            let witness_pair = e.add_parameter(Type::witness_of(Type::int(16)));
            let pure_pair = e.add_parameter(Type::int(16));
            dead.push(("witnessed spread", e.spread(witness, 8)));
            dead.push(("witnessed unspread", e.unspread(witness_pair, 16).0));
            dead.push(("pure spread", e.spread(pure, 8)));
            dead.push(("pure unspread", e.unspread(pure_pair, 16).0));
            let guarded = e.fresh_value();
            e.emit(OpCode::Guard {
                condition,
                inner: Box::new(OpCode::Spread {
                    result: guarded,
                    value: witness,
                    value_bits: 8,
                }),
            });
            dead.push(("guarded witnessed spread", guarded));
            e.terminate_return(vec![]);
        });

        let flow = FlowAnalysis::run(&ssa);
        DCE::new(Config::pre_r1c()).do_run(&mut ssa, &flow);
        let survivors = ssa
            .get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .flat_map(|op| op.get_results().copied().collect::<Vec<_>>())
            .collect();
        (survivors, dead)
    }

    /// A dead integer operation with a witnessed operand survives a run after taint inference,
    /// guarded or not, because its overflow check is still to be built from it. Field arithmetic
    /// has no check, and a pure operation has had its check built by then, so both go.
    ///
    /// A division is kept only where `LowerPureGuards` leaves its check to the lowering: unguarded
    /// with a witness divisor, or guarded with any witness integer operand. Every other division
    /// already carries its check. A division with a witnessed operand is kept whatever its divisor
    /// has become, unless that is a literal it cannot fail on.
    ///
    /// A witnessed spread or unspread is a range check until it is lowered, guarded or not; a pure
    /// one masks and checks nothing.
    #[test]
    fn a_dead_witnessed_integer_operation_keeps_its_check() {
        let (survivors, dead) = survivors_of_a_run_after_taint_inference();
        for (what, result) in dead {
            let kept = what.contains("witnessed");
            assert_eq!(
                survivors.contains(&result),
                kept,
                "a dead {what} operation {}",
                if kept { "was deleted" } else { "survived" }
            );
        }
    }
}
