//! Implements a defunctionalization pass that eliminates first-class function values from the SSA,
//! ensuring that the rest of the compiler only has to deal with calls that can be resolved
//! statically.
//!
//! It does this as follows:
//!
//! 1. Drops disconnected blocks and computes function targets through aggregates, calls, globals
//!    and mutable aliases, pruning uncallable functions to a fixed point.
//! 2. Synthesizes dispatch functions for each call target that takes the function identifier and
//!    params, dispatches to the right call, and then merges into a single return.
//! 3. Rewrites the original call site to use this dispatch function.
//! 4. Replaces function values and types with integer dispatch tags, even in empty containers.
//!
//! An empty target set produces a failing dispatcher at the original call location, with typed
//! placeholder returns. This preserves code that never executes the call. The transfer match is
//! exhaustive: unsupported function-producing operations must fail internally, not silently turn
//! an incomplete analysis into an empty-set proof.

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::{
            flow_analysis::FlowAnalysis,
            types::{TypeInfo, Types},
        },
        pass_manager::{AnalysisStore, Pass, PassResult},
        passes::{
            remove_unreachable_blocks::remove_unreachable_blocks,
            shared::value_replacements::ValueReplacements,
        },
        ssa::{
            BlockId, FunctionId, Instruction, Located, SourceLocation, Terminator, ValueId,
            hlssa::{
                CallTarget, CastTarget, Constant, HLFunction, HLSSA, OpCode, SequenceTargetType,
                Type, TypeExpr,
                builder::{HLBlockEmitter, HLEmitter, HLSSABuilder},
            },
        },
    },
};
use mavros_int_semantics::IntBits;

pub struct Defunctionalize {}

impl Defunctionalize {
    pub fn new() -> Self {
        Self {}
    }
}

impl Pass for Defunctionalize {
    fn name(&self) -> &'static str {
        "defunctionalize"
    }

    fn run(&self, ssa: &mut HLSSA, _store: &AnalysisStore) -> PassResult {
        run_defunctionalize(ssa);
        Ok(())
    }
}

/// For each SSA value that may hold a function pointer, a map from paths to the set of concrete
/// FunctionIds it can point to.
type ReachingFns = HashMap<(FunctionId, ValueId), Reach>;

fn run_defunctionalize(ssa: &mut HLSSA) {
    // The frontend leaves disconnected blocks after break/continue. Drop them before
    // gathering calls or requesting types, which only exist in reachable blocks.
    remove_unreachable_blocks(ssa, &FlowAnalysis::run(ssa));
    if !ssa
        .const_snapshot()
        .values()
        .any(|value| value.contains_fn_ptr())
        && !ssa
            .iter_functions()
            .any(|(_, function)| has_dynamic_calls(function))
    {
        rewrite_function_types(ssa);
        return;
    }
    let mut types = None;

    // Phase 1: Compute reaching definitions (which FnPtrs can reach each value) and delete the
    // functions nothing can call, to a fixpoint.

    // Termination: `retain_functions` only removes functions. We break when the function count
    // stays the same. After each iteration, the function count strictly decreases. Thus, the
    // number of loops can't the initial number of functions plus one times.

    let reaching = loop {
        let mut reaching = compute_reaching_fn_ptrs(ssa, types.as_ref());
        // Request types in the first round that needs empty-call signatures or precise
        // alias edges for stores carrying function values. Earlier rounds may already have
        // pruned functions. Reuse the snapshot in later rounds: pruning removes functions
        // but does not rewrite values in surviving functions.
        if types.is_none() {
            let needs_types = ssa.iter_functions().any(|(fid, function)| {
                let has_targets = |value| {
                    reaching
                        .get(&(*fid, value))
                        .is_some_and(|reach| reach.0.values().any(|targets| !targets.is_empty()))
                };
                function.get_blocks().any(|(_, block)| {
                    block.get_instructions().any(|op| match op {
                        OpCode::Call {
                            function: CallTarget::Dynamic(value),
                            ..
                        } => !has_targets(*value),
                        OpCode::Store { ptr, value } => has_targets(*ptr) || has_targets(*value),
                        _ => false,
                    })
                })
            });
            if needs_types {
                types = Some(Types::new().run(ssa, &FlowAnalysis::run(ssa)));
                reaching = compute_reaching_fn_ptrs(ssa, types.as_ref());
            }
        }
        let callable = compute_callable_functions(ssa, &reaching);
        let previous_function_count = ssa.get_function_ids().count();
        ssa.retain_functions(|id, _| callable.contains(&id));
        let function_count = ssa.get_function_ids().count();
        if function_count == previous_function_count {
            break reaching;
        }
        debug_assert!(
            function_count < previous_function_count,
            "retain_functions must never add functions"
        );
    };

    // Phase 2: For each dynamic call site, build a dispatch function
    // with exactly the reachable targets
    let mut call_site_dispatch: HashMap<(FunctionId, ValueId), FunctionId> = HashMap::default();
    let mut dispatch_counter = 0u32;

    let func_ids: Vec<FunctionId> = ssa.get_function_ids().collect();
    // Collect all call sites first, then build dispatch functions
    let mut call_sites: Vec<(FunctionId, ValueId, Vec<ValueId>, SourceLocation)> = Vec::new();
    for &fid in &func_ids {
        let func = ssa.get_function(fid);
        for (_bid, block) in func.get_blocks() {
            for (instr, location) in block.get_instructions_with_source_locations() {
                if let OpCode::Call {
                    function: CallTarget::Dynamic(fn_ptr_val),
                    args,
                    ..
                } = instr
                {
                    call_sites.push((fid, *fn_ptr_val, args.clone(), location.clone()));
                }
            }
        }
    }

    for (fid, fn_ptr_val, args, location) in &call_sites {
        // Skip if we already built a dispatch for this exact (func, value) pair
        if call_site_dispatch.contains_key(&(*fid, *fn_ptr_val)) {
            continue;
        }
        let mut targets: Vec<FunctionId> = reaching
            .get(&(*fid, *fn_ptr_val))
            .map(Reach::flatten)
            .unwrap_or_default()
            .into_iter()
            .collect();
        targets.sort_by_key(|f| f.0);

        let (param_types, return_types) = if let Some(target) = targets.first() {
            let representative = ssa.get_function(*target);
            (
                representative.get_param_types(),
                representative.get_returns().to_vec(),
            )
        } else {
            let function_types = types
                .as_ref()
                .expect("empty call requires types")
                .get_function(*fid);
            let TypeExpr::Function(returns) = &function_types.get_value_type(*fn_ptr_val).expr
            else {
                ice!("dynamic call target v{} is not a function", fn_ptr_val.0);
            };
            (
                args.iter()
                    .map(|arg| function_types.get_value_type(*arg).clone())
                    .collect(),
                returns.clone(),
            )
        };
        // All signatures must match
        for &target in targets.iter().skip(1) {
            let candidate = ssa.get_function(target);
            if candidate.get_param_types() != param_types
                || candidate.get_returns() != return_types.as_slice()
            {
                ice!(
                    "signature mismatch between {target:?} and {:?} at v{} in {fid:?} at \
                     defunctionalization",
                    targets[0],
                    fn_ptr_val.0,
                );
            }
        }

        let dispatch_fn_id = build_dispatch_function(
            ssa,
            dispatch_counter,
            &param_types,
            &return_types,
            &targets,
            Some(location),
        );
        call_site_dispatch.insert((*fid, *fn_ptr_val), dispatch_fn_id);
        dispatch_counter += 1;
    }

    // Phase 3: Transformation

    // 3a. Intern a `U(32, fn_id)` constant for every FnPtr in storage and build a remap from each
    // FnPtr `ValueId` to its canonical U-typed `ValueId`. The FnPtr entries themselves stay in the
    // constants table. Once the remap leaves them unreferenced, a later DCE removes them. The
    // remap is applied globally in phase 3d below, after `Call::Dynamic` rewriting in 3b has
    // run on the still-original operands.
    let mut fnptr_entries: Vec<(ValueId, FunctionId)> = ssa
        .const_snapshot()
        .iter()
        .filter_map(|(vid, cv)| match cv.as_ref() {
            Constant::FnPtr(fn_id) => Some((*vid, *fn_id)),
            _ => None,
        })
        .collect();
    // Sort so the canonical-constant interning order (and thus the assigned ValueIds) does not
    // depend on the snapshot's iteration order.
    fnptr_entries.sort_by_key(|(vid, _)| vid.0);
    let mut fnptr_remap = ValueReplacements::new();
    for (fnptr_vid, fn_id) in &fnptr_entries {
        let canon = ssa.add_const(Constant::int(32, fn_id.0 as u128));
        fnptr_remap.insert(*fnptr_vid, canon);
    }

    // 3b. Replace CallTarget::Dynamic → CallTarget::Static(dispatch_fn). The lookup uses the
    // original FnPtr vid (still present in the IR at this point); the emitted dispatcher Call
    // carries `fn_ptr_val` as args[0], which is remapped to the canonical vid by phase 3d.
    let func_ids: Vec<FunctionId> = ssa.get_function_ids().collect();
    for fid in func_ids {
        let func = ssa.get_function(fid);
        if !has_dynamic_calls(func) {
            continue;
        }

        let func = ssa.get_function(fid);
        let block_ids: Vec<BlockId> = func.get_blocks().map(|(bid, _)| *bid).collect();
        let func = ssa.get_function_mut(fid);
        for bid in block_ids {
            let block = func.get_block_mut(bid);
            let instructions = block.take_instructions();
            let mut new_instructions = Vec::new();

            for instr in instructions {
                let location = instr.location().clone();
                match instr.payload() {
                    OpCode::Call {
                        results,
                        function: CallTarget::Dynamic(fn_ptr_val),
                        args,
                        unconstrained,
                    } => {
                        let dispatch_fn = *call_site_dispatch
                            .get(&(fid, fn_ptr_val))
                            .unwrap_or_else(|| {
                                ice!(
                                    "no dispatch function for v{} in {fid:?} at \
                                     defunctionalization",
                                    fn_ptr_val.0
                                )
                            });
                        let mut new_args = Vec::with_capacity(args.len() + 1);
                        new_args.push(fn_ptr_val);
                        new_args.extend(args);

                        new_instructions.push(Located::new(
                            OpCode::Call {
                                results,
                                function: CallTarget::Static(dispatch_fn),
                                args: new_args,
                                unconstrained,
                            },
                            location,
                        ));
                    }
                    other => new_instructions.push(Located::new(other, location)),
                }
            }

            let block = func.get_block_mut(bid);
            block.put_instructions(new_instructions);
        }
    }

    // 3d. Apply the FnPtr → U(32, ...) operand remap globally. The canonical constant is minted
    // at a fresh vid rather than rebound in place, so every operand has to be rewritten explicitly.
    for (_, func) in ssa.iter_functions_mut() {
        for (_, block) in func.get_blocks_mut() {
            for instr in block.get_instructions_mut() {
                fnptr_remap.replace_inputs(instr);
            }
            fnptr_remap.replace_terminator(block.get_terminator_mut());
        }
    }

    // 3c. Normalize types even when no concrete function values were present.
    rewrite_function_types(ssa);
}

fn has_dynamic_calls(function: &HLFunction) -> bool {
    function.get_blocks().any(|(_, block)| {
        block.get_instructions().any(|op| {
            matches!(
                op,
                OpCode::Call {
                    function: CallTarget::Dynamic(_),
                    ..
                }
            )
        })
    })
}

fn rewrite_function_types(ssa: &mut HLSSA) {
    let func_ids: Vec<FunctionId> = ssa.get_function_ids().collect();
    for fid in func_ids {
        let func = ssa.get_function_mut(fid);

        let mut returns = func.take_returns();
        for ret_type in returns.iter_mut() {
            replace_function_type(ret_type);
        }
        for ret_type in returns {
            func.add_return_type(ret_type);
        }

        let block_ids: Vec<BlockId> = func.get_blocks().map(|(bid, _)| *bid).collect();
        for bid in block_ids {
            let block = func.get_block_mut(bid);

            let mut params = block.take_parameters();
            for (_vid, typ) in params.iter_mut() {
                replace_function_type(typ);
            }
            block.put_parameters(params);

            let mut instructions = block.take_instructions();
            for instr in instructions.iter_mut() {
                replace_function_types_in_instruction(&mut *instr);
            }
            block.put_instructions(instructions);
        }
    }

    #[cfg(debug_assertions)]
    if let Some(site) = surviving_function_type(ssa) {
        ice!("a function type survived defunctionalization at {site}");
    }
}

/// Where a `TypeExpr::Function` still appears.
#[cfg(debug_assertions)]
fn surviving_function_type(ssa: &HLSSA) -> Option<String> {
    fn holds_function(typ: &Type) -> bool {
        match &typ.expr {
            TypeExpr::Function(_) => true,
            TypeExpr::Array(inner, _)
            | TypeExpr::Slice(inner)
            | TypeExpr::Ref(inner)
            | TypeExpr::WitnessOf(inner) => holds_function(inner),
            TypeExpr::Blob(inner, _) => holds_function(inner),
            TypeExpr::Tuple(elements) => elements.iter().any(holds_function),
            TypeExpr::Field | TypeExpr::Int(_) => false,
        }
    }

    // The same three places `replace_function_type` reaches, read rather than rewritten.
    for (fid, function) in ssa.iter_functions() {
        if function.get_returns().iter().any(holds_function) {
            return Some(format!("the return types of {fid:?}"));
        }
        for (bid, block) in function.get_blocks() {
            if block.get_parameters().any(|(_, typ)| holds_function(typ)) {
                return Some(format!("a parameter of {fid:?} {bid:?}"));
            }
            for instruction in block.get_instructions() {
                if instruction_type_annotations(instruction)
                    .into_iter()
                    .any(holds_function)
                {
                    return Some(format!("an annotation in {fid:?} {bid:?}: {instruction:?}"));
                }
            }
        }
    }

    None
}

/// The types [`replace_function_types_in_instruction`] rewrites, for reading.
#[cfg(debug_assertions)]
fn instruction_type_annotations(instr: &OpCode) -> Vec<&Type> {
    match instr {
        OpCode::MkSeq { elem_type, .. } => vec![elem_type],
        OpCode::MkSeqOfBlob { element_type, .. } => vec![element_type],
        OpCode::MkRepeated { elem_type, .. } => vec![elem_type],
        OpCode::MkTuple { element_types, .. } => element_types.iter().collect(),
        OpCode::FreshWitness { result_type, .. } => vec![result_type],
        OpCode::ReadGlobal { result_type, .. } => vec![result_type],
        OpCode::Todo { result_types, .. } => result_types.iter().collect(),
        _ => Vec::new(),
    }
}

/// Compute callable functions using BFS. If `reaching` overestimates, it will overestimate too.
fn compute_callable_functions(ssa: &HLSSA, reaching: &ReachingFns) -> HashSet<FunctionId> {
    let mut callable: HashSet<FunctionId> = HashSet::default();
    let mut worklist: Vec<FunctionId> = ssa.get_entry_points().to_vec();
    worklist.extend(ssa.get_globals_init_fn());
    worklist.extend(ssa.get_globals_deinit_fn());

    while let Some(fid) = worklist.pop() {
        if !callable.insert(fid) {
            continue;
        }
        let func = ssa.get_function(fid);
        for (_bid, block) in func.get_blocks() {
            for instr in block.get_instructions() {
                let OpCode::Call { function, .. } = instr else {
                    continue;
                };
                match function {
                    CallTarget::Static(callee) => worklist.push(*callee),
                    CallTarget::Dynamic(fn_ptr_val) => {
                        if let Some(targets) = reaching.get(&(fid, *fn_ptr_val)) {
                            worklist.extend(targets.flatten());
                        }
                    }
                }
            }
        }
    }

    callable
}

fn collect_fn_ptrs_in_const(constant: &Constant, out: &mut HashSet<FunctionId>) {
    match constant {
        Constant::FnPtr(fn_id) => {
            out.insert(*fn_id);
        }
        Constant::Blob(blob) => {
            for element in &blob.elements {
                collect_fn_ptrs_in_const(element, out);
            }
        }
        Constant::Int(_) | Constant::Field(_) => {}
    }
}

/// A path is bounded by the tuple nesting depth. Exceeding this limit means a cyclic or deeply
/// nested shape. Once a path would exceed it, `inject` truncates the path to this length.
const MAX_PATH_LEN: usize = 32;

/// Tuple field indices from a value's root. The empty path is the root. Containers are erased.
type Path = Vec<usize>;

/// Correctness rests on the following invariants, which every method and every transfer function
/// in `compute_reaching_fn_ptrs` must preserve:
///
/// - An entry `(p, s)` means every function-typed position at or below `p` may hold any function
///   in `s`.
/// - Over-approximating is safe; under-approximating is a miscompile.
/// - No operation ever drops a function from a set.
/// - Consumers must never read a single key: `project` keeps root entries alongside the projected
///   field, and `flatten` unions everything.
/// - Paths are capped at [`MAX_PATH_LEN`] and the function set is finite, which is what makes the
///   `while changed` fixpoint terminate.
/// - `join_set` and `join_into` return `true` iff a function was actually added. The fixpoint
///   loop stops on `false`, so a spurious `true` would never settle.
#[derive(Clone, Debug, Default)]
struct Reach(HashMap<Path, HashSet<FunctionId>>);

impl Reach {
    fn empty() -> Self {
        Reach::default()
    }

    /// Every function that may sit anywhere in the value.
    fn flatten(&self) -> HashSet<FunctionId> {
        self.0.values().flatten().copied().collect()
    }

    /// The reach of field `idx` of a tuple with this reach. Entries under `[idx, ..]` lose the
    /// leading index; root entries survive unchanged.
    fn project(&self, idx: usize) -> Reach {
        let mut out = Reach::empty();
        for (path, set) in &self.0 {
            match path.split_first() {
                None => out.join_set(Vec::new(), set),
                Some((first, rest)) if *first == idx => out.join_set(rest.to_vec(), set),
                Some(_) => false,
            };
        }
        out
    }

    /// Every path gains `idx` in front. A path that would exceed [`MAX_PATH_LEN`] is widened by
    /// dropping its last.
    fn inject(&self, idx: usize) -> Reach {
        let mut out = Reach::empty();
        for (path, set) in &self.0 {
            let path_prefix = if path.len() + 1 > MAX_PATH_LEN {
                &path[..path.len() - 1]
            } else {
                path.as_slice()
            };
            let mut new_path = Vec::with_capacity(path_prefix.len() + 1);
            new_path.push(idx);
            new_path.extend_from_slice(path_prefix);
            out.join_set(new_path, set);
        }
        out
    }

    /// Union `set` into the entry at `path`.
    fn join_set(&mut self, path: Path, set: &HashSet<FunctionId>) -> bool {
        extend_set(self.0.entry(path).or_default(), set)
    }

    /// Per-key union of `other` into `self`.
    fn join_into(&mut self, other: &Reach) -> bool {
        let mut changed = false;
        for (path, set) in &other.0 {
            match self.0.get_mut(path) {
                Some(dest) => changed |= extend_set(dest, set),
                None => {
                    if !set.is_empty() {
                        self.0.insert(path.clone(), set.clone());
                        changed = true;
                    }
                }
            }
        }
        changed
    }
}

fn extend_set(dest: &mut HashSet<FunctionId>, set: &HashSet<FunctionId>) -> bool {
    let initial_length = dest.len();
    dest.extend(set.iter().copied());
    dest.len() > initial_length
}

/// Compute possible function targets to a fixed point, preserving tuple-field paths and erasing
/// sequence indices. Constants seed the analysis; block arguments, calls (including dynamically
/// resolved arguments and returns), all sequence operations, references and globals transport it.
/// Reference-containing values carry stores back across alias edges. When supplied, `types`
/// identifies references even inside aggregates. It is computed in the first pruning round
/// that needs types and reused in subsequent rounds.
/// Unsupported operations that might produce functions are errors, so an empty set is meaningful.
fn compute_reaching_fn_ptrs(ssa: &HLSSA, types: Option<&TypeInfo>) -> ReachingFns {
    let mut reaching: ReachingFns = HashMap::default();
    let func_ids: Vec<FunctionId> = ssa.get_function_ids().collect();

    // Check if a type contains Function anywhere (for alias-aware propagation)
    fn contains_function(typ: &Type) -> bool {
        match &typ.expr {
            TypeExpr::Function(_) => true,
            TypeExpr::Array(inner, _)
            | TypeExpr::Slice(inner)
            | TypeExpr::Ref(inner)
            | TypeExpr::WitnessOf(inner)
            | TypeExpr::Blob(inner, _) => contains_function(inner),
            TypeExpr::Tuple(elems) => elems.iter().any(contains_function),
            TypeExpr::Field | TypeExpr::Int(_) => false,
        }
    }

    // Pre-compute which values are Refs containing Functions (need bidirectional propagation)
    // These come from: Alloc results, `TupleRefProj` results, block parameters with
    // Ref<...Function...> type
    let mut is_ref_with_fn: HashSet<(FunctionId, ValueId)> = HashSet::default();
    for &fid in &func_ids {
        let func = ssa.get_function(fid);
        for (_bid, block) in func.get_blocks() {
            for instr in block.get_instructions() {
                match instr {
                    OpCode::Alloc { result, .. } => {
                        is_ref_with_fn.insert((fid, *result));
                    }
                    OpCode::TupleRefProj { result, .. } => {
                        is_ref_with_fn.insert((fid, *result));
                    }
                    _ => {}
                }
            }
        }
        // Check block parameters
        for (_bid, block) in func.get_blocks() {
            for (vid, typ) in block.get_parameters() {
                if let TypeExpr::Ref(inner) = &typ.expr {
                    if contains_function(inner) {
                        is_ref_with_fn.insert((fid, *vid));
                    }
                }
            }
        }
    }

    // A store can update an allocation through references retrieved from arrays, tuples,
    // calls or globals. Include aggregates containing references, not just direct Refs.
    // Exact types avoid confusing an immutable function snapshot with its mutable source.
    if let Some(types) = types {
        fn contains_function_ref(typ: &Type) -> bool {
            match &typ.expr {
                TypeExpr::Ref(inner) => contains_function(inner),
                TypeExpr::Array(inner, _)
                | TypeExpr::Slice(inner)
                | TypeExpr::WitnessOf(inner)
                | TypeExpr::Blob(inner, _) => contains_function_ref(inner),
                TypeExpr::Tuple(fields) => fields.iter().any(contains_function_ref),
                TypeExpr::Function(_) | TypeExpr::Field | TypeExpr::Int(_) => false,
            }
        }
        is_ref_with_fn.clear();
        for &fid in &func_ids {
            let function_types = types.get_function(fid);
            for (_, block) in ssa.get_function(fid).get_blocks() {
                let values = block
                    .get_parameters()
                    .map(|(value, _)| value)
                    .chain(block.get_instructions().flat_map(Instruction::get_results));
                for value in values {
                    if function_types
                        .try_get_value_type(*value)
                        .is_some_and(contains_function_ref)
                    {
                        is_ref_with_fn.insert((fid, *value));
                    }
                }
            }
        }
    }

    // Seed from FnPtr constants in storage. They are module-level — visible to every function
    // that references them — so seed under each function id. Skip constants whose functions a
    // phase-1 round has already deleted.
    let fnptr_constants: Vec<(ValueId, HashSet<FunctionId>)> = ssa
        .const_snapshot()
        .iter()
        .filter_map(|(vid, cv)| {
            let mut targets = HashSet::default();
            collect_fn_ptrs_in_const(cv.as_ref(), &mut targets);
            targets.retain(|target| func_ids.contains(target));
            (!targets.is_empty()).then_some((*vid, targets))
        })
        .collect();
    for &fid in &func_ids {
        for (vid, targets) in &fnptr_constants {
            reaching
                .entry((fid, *vid))
                .or_default()
                .join_set(Vec::new(), targets);
        }
    }

    // Pre-compute return values per function
    let mut return_values: HashMap<FunctionId, Vec<ValueId>> = HashMap::default();
    for &fid in &func_ids {
        let func = ssa.get_function(fid);
        for (_bid, block) in func.get_blocks() {
            // It is safe to stop here as Noir doesn't have early return.
            if let Some(Terminator::Return(vals)) = block.get_terminator() {
                return_values.insert(fid, vals.clone());
                break;
            }
        }
    }

    // Helper: merge src reach into dest, return true if anything new was added
    fn propagate(
        reaching: &mut ReachingFns,
        src: (FunctionId, ValueId),
        dest: (FunctionId, ValueId),
    ) -> bool {
        if src == dest {
            return false;
        }
        let Some(sources) = reaching.remove(&src) else {
            return false;
        };
        let changed = reaching.entry(dest).or_default().join_into(&sources);
        reaching.insert(src, sources);
        changed
    }

    fn propagate_with_inject(
        reaching: &mut ReachingFns,
        src: (FunctionId, ValueId),
        dest: (FunctionId, ValueId),
        index: usize,
    ) -> bool {
        let Some(sources) = reaching.get(&src) else {
            return false;
        };
        let injected = sources.inject(index);
        reaching.entry(dest).or_default().join_into(&injected)
    }

    fn propagate_with_project(
        reaching: &mut ReachingFns,
        src: (FunctionId, ValueId),
        dest: (FunctionId, ValueId),
        index: usize,
    ) -> bool {
        let Some(sources) = reaching.get(&src) else {
            return false;
        };
        let projected = sources.project(index);
        reaching.entry(dest).or_default().join_into(&projected)
    }

    // Track fn_ptrs stored in global slots (keyed by global offset)
    let mut global_slots: HashMap<usize, Reach> = HashMap::default();

    // Fixpoint: propagate reaching sets through edges
    // Backward propagation only happens when source is_ref_with_fn (pointer aliasing)
    let mut changed = true;
    while changed {
        changed = false;
        for &fid in &func_ids {
            let func = ssa.get_function(fid);

            for (_bid, block) in func.get_blocks() {
                if let Some(Terminator::Jmp(dest, args)) = block.get_terminator() {
                    let dest_params: Vec<ValueId> = func
                        .get_block(*dest)
                        .get_parameters()
                        .map(|(vid, _)| *vid)
                        .collect();
                    for (i, arg) in args.iter().enumerate() {
                        if i < dest_params.len() {
                            changed |= propagate(&mut reaching, (fid, *arg), (fid, dest_params[i]));
                            if is_ref_with_fn.contains(&(fid, dest_params[i])) {
                                changed |=
                                    propagate(&mut reaching, (fid, dest_params[i]), (fid, *arg));
                            }
                        }
                    }
                }

                for instr in block.get_instructions() {
                    match instr {
                        OpCode::Call {
                            function,
                            args,
                            results,
                            unconstrained: _,
                        } => {
                            let target_fns: Vec<FunctionId> = match function {
                                CallTarget::Static(callee_id) => vec![*callee_id],
                                CallTarget::Dynamic(fn_ptr_val) => reaching
                                    .get(&(fid, *fn_ptr_val))
                                    .map(Reach::flatten)
                                    .unwrap_or_default()
                                    .into_iter()
                                    .collect(),
                            };
                            for target_fn in target_fns {
                                let callee = ssa.get_function(target_fn);
                                let callee_params: Vec<ValueId> = callee
                                    .get_entry()
                                    .get_parameters()
                                    .map(|(vid, _)| *vid)
                                    .collect();
                                for (i, arg) in args.iter().enumerate() {
                                    if i < callee_params.len() {
                                        changed |= propagate(
                                            &mut reaching,
                                            (fid, *arg),
                                            (target_fn, callee_params[i]),
                                        );
                                        if is_ref_with_fn.contains(&(target_fn, callee_params[i])) {
                                            changed |= propagate(
                                                &mut reaching,
                                                (target_fn, callee_params[i]),
                                                (fid, *arg),
                                            );
                                        }
                                    }
                                }
                                if let Some(ret_vals) = return_values.get(&target_fn) {
                                    for (i, ret_val) in ret_vals.iter().enumerate() {
                                        if i < results.len() {
                                            changed |= propagate(
                                                &mut reaching,
                                                (target_fn, *ret_val),
                                                (fid, results[i]),
                                            );
                                            if is_ref_with_fn.contains(&(fid, results[i])) {
                                                changed |= propagate(
                                                    &mut reaching,
                                                    (fid, results[i]),
                                                    (target_fn, *ret_val),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        OpCode::MkTuple { result, elems, .. } => {
                            for (i, elem) in elems.iter().enumerate() {
                                changed |= propagate_with_inject(
                                    &mut reaching,
                                    (fid, *elem),
                                    (fid, *result),
                                    i,
                                );
                                if is_ref_with_fn.contains(&(fid, *elem)) {
                                    changed |= propagate_with_project(
                                        &mut reaching,
                                        (fid, *result),
                                        (fid, *elem),
                                        i,
                                    );
                                }
                            }
                        }
                        OpCode::MkSeq { result, elems, .. } => {
                            for elem in elems {
                                changed |= propagate(&mut reaching, (fid, *elem), (fid, *result));
                                if is_ref_with_fn.contains(&(fid, *elem)) {
                                    changed |=
                                        propagate(&mut reaching, (fid, *result), (fid, *elem));
                                }
                            }
                        }
                        // The blob is a constant, never a ref, so there is no back edge.
                        OpCode::MkSeqOfBlob { result, blob, .. } => {
                            changed |= propagate(&mut reaching, (fid, *blob), (fid, *result));
                        }
                        // Array-to-slice conversion preserves the elements, including the
                        // tuple paths that distinguish closure entry points and environments.
                        OpCode::Cast {
                            result,
                            value,
                            target:
                                CastTarget::ArrayToSlice
                                | CastTarget::Nop
                                | CastTarget::WitnessOf
                                | CastTarget::ValueOf
                                | CastTarget::Map(_),
                        } => {
                            changed |= propagate(&mut reaching, (fid, *value), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *value)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *value));
                            }
                        }
                        OpCode::MkRepeated {
                            result, element, ..
                        } => {
                            changed |= propagate(&mut reaching, (fid, *element), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *element)) {
                                changed |=
                                    propagate(&mut reaching, (fid, *result), (fid, *element));
                            }
                        }
                        OpCode::ArrayGet { result, array, .. } => {
                            changed |= propagate(&mut reaching, (fid, *array), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *result)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *array));
                            }
                        }
                        OpCode::ArraySet {
                            result,
                            array,
                            value,
                            ..
                        }
                        | OpCode::SliceInsert {
                            result,
                            slice: array,
                            value,
                            ..
                        } => {
                            changed |= propagate(&mut reaching, (fid, *array), (fid, *result));
                            changed |= propagate(&mut reaching, (fid, *value), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *array)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *array));
                            }
                            if is_ref_with_fn.contains(&(fid, *value)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *value));
                            }
                        }
                        OpCode::TupleProj { result, tuple, idx }
                        | OpCode::TupleRefProj {
                            result,
                            tuple_ref: tuple,
                            idx,
                        } => {
                            changed |= propagate_with_project(
                                &mut reaching,
                                (fid, *tuple),
                                (fid, *result),
                                *idx,
                            );
                            if is_ref_with_fn.contains(&(fid, *result)) {
                                changed |= propagate_with_inject(
                                    &mut reaching,
                                    (fid, *result),
                                    (fid, *tuple),
                                    *idx,
                                );
                            }
                        }
                        OpCode::Load { result, ptr } => {
                            changed |= propagate(&mut reaching, (fid, *ptr), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *result)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *ptr));
                            }
                        }
                        OpCode::Alloc { result, value, .. } => {
                            changed |= propagate(&mut reaching, (fid, *value), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *value)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *value));
                            }
                        }
                        OpCode::Store { ptr, value } => {
                            changed |= propagate(&mut reaching, (fid, *value), (fid, *ptr));
                            if is_ref_with_fn.contains(&(fid, *value)) {
                                changed |= propagate(&mut reaching, (fid, *ptr), (fid, *value));
                            }
                        }
                        OpCode::SlicePop {
                            result_slice,
                            result_elem,
                            slice,
                            ..
                        }
                        | OpCode::SliceRemove {
                            result_slice,
                            result_elem,
                            slice,
                            ..
                        } => {
                            for result in [result_slice, result_elem] {
                                changed |= propagate(&mut reaching, (fid, *slice), (fid, *result));
                                if is_ref_with_fn.contains(&(fid, *result)) {
                                    changed |=
                                        propagate(&mut reaching, (fid, *result), (fid, *slice));
                                }
                            }
                        }
                        OpCode::SlicePush {
                            result,
                            slice,
                            values,
                            ..
                        } => {
                            changed |= propagate(&mut reaching, (fid, *slice), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *slice)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *slice));
                            }
                            for v in values {
                                changed |= propagate(&mut reaching, (fid, *v), (fid, *result));
                                if is_ref_with_fn.contains(&(fid, *v)) {
                                    changed |= propagate(&mut reaching, (fid, *result), (fid, *v));
                                }
                            }
                        }
                        OpCode::Select {
                            result, if_t, if_f, ..
                        } => {
                            changed |= propagate(&mut reaching, (fid, *if_t), (fid, *result));
                            changed |= propagate(&mut reaching, (fid, *if_f), (fid, *result));
                            if is_ref_with_fn.contains(&(fid, *if_t)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *if_t));
                            }
                            if is_ref_with_fn.contains(&(fid, *if_f)) {
                                changed |= propagate(&mut reaching, (fid, *result), (fid, *if_f));
                            }
                        }
                        OpCode::InitGlobal { global, value } => {
                            if let Some(targets) = reaching.get(&(fid, *value)) {
                                changed |=
                                    global_slots.entry(*global).or_default().join_into(targets);
                            }
                            if is_ref_with_fn.contains(&(fid, *value)) {
                                if let Some(targets) = global_slots.get(global) {
                                    changed |= reaching
                                        .entry((fid, *value))
                                        .or_default()
                                        .join_into(targets);
                                }
                            }
                        }
                        OpCode::ReadGlobal { result, offset, .. } => {
                            if let Some(targets) = global_slots.get(&(*offset as usize)) {
                                changed |= reaching
                                    .entry((fid, *result))
                                    .or_default()
                                    .join_into(targets);
                            }
                            if is_ref_with_fn.contains(&(fid, *result)) {
                                if let Some(targets) = reaching.get(&(fid, *result)) {
                                    changed |= global_slots
                                        .entry(*offset as usize)
                                        .or_default()
                                        .join_into(targets);
                                }
                            }
                        }
                        // These source operations cannot produce or transfer function values.
                        OpCode::Cmp { .. }
                        | OpCode::BinaryArithOp { .. }
                        | OpCode::BlobRead { .. }
                        | OpCode::Cast {
                            target:
                                CastTarget::Field
                                | CastTarget::FieldLimbs
                                | CastTarget::Int(_)
                                | CastTarget::IntUnchecked(_),
                            ..
                        }
                        | OpCode::SExt { .. }
                        | OpCode::BitRange { .. }
                        | OpCode::Not { .. }
                        | OpCode::Assert { .. }
                        | OpCode::AssertConstant { .. }
                        | OpCode::AssertCmp { .. }
                        | OpCode::SliceLen { .. }
                        | OpCode::ToBits { .. }
                        | OpCode::ToRadix { .. }
                        | OpCode::MemOp { .. }
                        | OpCode::MulConst { .. }
                        | OpCode::Rangecheck { .. }
                        | OpCode::DropGlobal { .. }
                        | OpCode::Spread { .. }
                        | OpCode::Unspread { .. } => {}
                        OpCode::MulMod { .. } => ice_unreachable!("unexpected MulMod"),
                        OpCode::Todo { result_types, .. } => {
                            if result_types.iter().any(contains_function) {
                                ice!(
                                    "unsupported function-valued instruction before defunctionalization: {instr:?}"
                                );
                            }
                        }
                        // Later-pipeline operations have no transfer rule here. Never treat an
                        // analysis gap as proof that a call has an empty target set.
                        OpCode::Guard { .. }
                        | OpCode::AssertR1C { .. }
                        | OpCode::WriteWitness { .. }
                        | OpCode::WriteWitnesses { .. }
                        | OpCode::FreshWitness { .. }
                        | OpCode::ReserveEntryColumns { .. }
                        | OpCode::NextDCoeff { .. }
                        | OpCode::BumpD { .. }
                        | OpCode::Constrain { .. }
                        | OpCode::Lookup { .. }
                        | OpCode::DLookup { .. } => {
                            ice!("unexpected instruction before defunctionalization: {instr:?}");
                        }
                    }
                }
            }
        }
    }

    reaching
}

/// Build a dispatch function for a specific call site's reachable targets.
fn build_dispatch_function(
    ssa: &mut HLSSA,
    counter: u32,
    param_types: &[Type],
    return_types: &[Type],
    variants: &[FunctionId],
    call_location: Option<&SourceLocation>,
) -> FunctionId {
    let name = format!("apply_dispatch@{counter}");
    // Counter-free on purpose: merge_identical_functions compares locations, so dispatchers with
    // identical bodies must not differ in a per-call-site location string.
    let location = SourceLocation::synthetic("apply_dispatch");
    let dispatch_fn_id = ssa.add_function(name);
    let mut sb = HLSSABuilder::new(ssa);
    sb.modify_function(dispatch_fn_id, |b| {
        for ret_type in return_types {
            b.function.add_return_type(ret_type.clone());
        }

        let entry_block = b.function.get_entry_id();

        let fn_id_param;
        let mut forwarded_params: Vec<ValueId> = Vec::new();
        {
            let mut entry = b.block(entry_block);
            fn_id_param = entry.add_parameter(Type::int32());
            for param_type in param_types {
                forwarded_params.push(entry.add_parameter(param_type.clone()));
            }
        }

        if variants.is_empty() {
            // No function value can reach this call (for example, it was read from an empty
            // array). Fail only if executed; rejecting the whole program would also reject
            // valid code whose branch skips the call. Placeholder returns keep the IR typed.
            let mut entry = b
                .block(entry_block)
                .with_source_location(call_location.unwrap_or(&location).clone());
            let false_value = entry.int_const(IntBits::zero(1));
            entry.emit(OpCode::Assert { value: false_value });
            let results = return_types
                .iter()
                .map(|typ| {
                    let mut typ = typ.clone();
                    replace_function_type(&mut typ);
                    unreachable_default(&mut entry, &typ)
                })
                .collect();
            entry.terminate_return(results);
            return;
        }

        let mut merge_results: Vec<ValueId> = Vec::new();
        let merge_block = b.add_block(|merge| {
            for ret_type in return_types {
                merge_results.push(merge.add_parameter(ret_type.clone()));
            }
            merge.terminate_return(merge_results.clone());
        });

        let mut current_block = entry_block;
        let mut current_merge = merge_block;

        if variants.len() == 1 {
            let variant_id = variants[0];
            let mut cb = b
                .block(current_block)
                .with_source_location(location.clone());
            let const_val = cb.int_const(IntBits::from_u128(32, variant_id.0 as u128));
            cb.assert_eq(fn_id_param, const_val);
            let call_results = cb.call(variant_id, forwarded_params.clone(), return_types.len());
            cb.terminate_jmp(current_merge, call_results);
        } else {
            for (i, &variant_id) in variants.iter().enumerate() {
                let is_last = i == variants.len() - 1;

                if is_last {
                    let mut cb = b
                        .block(current_block)
                        .with_source_location(location.clone());
                    let const_val = cb.int_const(IntBits::from_u128(32, variant_id.0 as u128));
                    cb.assert_eq(fn_id_param, const_val);
                    let call_results =
                        cb.call(variant_id, forwarded_params.clone(), return_types.len());
                    cb.terminate_jmp(current_merge, call_results);
                } else {
                    let call_block = b.add_block(|_| {});
                    let next_check_block = b.add_block(|_| {});

                    {
                        let mut cb = b
                            .block(current_block)
                            .with_source_location(location.clone());
                        let const_val = cb.int_const(IntBits::from_u128(32, variant_id.0 as u128));
                        let eq_result = cb.eq(fn_id_param, const_val);
                        cb.terminate_jmp_if(eq_result, call_block, next_check_block);
                    }

                    {
                        let mut cb = b.block(call_block).with_source_location(location.clone());
                        let call_results =
                            cb.call(variant_id, forwarded_params.clone(), return_types.len());
                        cb.terminate_jmp(current_merge, call_results);
                    }

                    if variants.len() - (i + 1) >= 2 {
                        let mut inner_results: Vec<ValueId> = Vec::new();
                        let enclosing_merge = current_merge;
                        current_merge = b.add_block(|inner| {
                            for ret_type in return_types {
                                inner_results.push(inner.add_parameter(ret_type.clone()));
                            }
                            inner.terminate_jmp(enclosing_merge, inner_results.clone());
                        });
                    }

                    current_block = next_check_block;
                }
            }
        }
    });

    dispatch_fn_id
}

/// Placeholder for a return that follows an unconditional failure. This deliberately stays
/// local: ordinary lowering must not invent empty slices or allocate references as defaults.
fn unreachable_default(entry: &mut HLBlockEmitter<'_>, typ: &Type) -> ValueId {
    match &typ.expr {
        TypeExpr::Slice(inner) => {
            entry.mk_seq(Vec::new(), SequenceTargetType::Slice, *inner.clone())
        }
        TypeExpr::Ref(inner) => {
            let value = unreachable_default(entry, inner);
            entry.alloc(value)
        }
        TypeExpr::Tuple(fields) => {
            let values = fields
                .iter()
                .map(|field| unreachable_default(entry, field))
                .collect();
            entry.mk_tuple(values, fields.clone())
        }
        TypeExpr::Array(inner, len) => {
            if *len == 0 {
                entry.mk_seq(Vec::new(), SequenceTargetType::Array(0), *inner.clone())
            } else {
                let value = unreachable_default(entry, inner);
                entry.mk_repeated(value, SequenceTargetType::Array(*len), *len, *inner.clone())
            }
        }
        _ => entry.default_value(typ),
    }
}

/// Recursively replace `TypeExpr::Function` with `TypeExpr::Int(32)` in a type.
///
/// The return types it carries are dropped rather than rewritten: after this pass a function value
/// is an `int32` tag consumed by a dispatcher, and every call through it is `CallTarget::Static`,
/// so nothing downstream has a dynamic call left to type.
fn replace_function_type(typ: &mut Type) {
    match &mut typ.expr {
        TypeExpr::Function(_) => {
            typ.expr = TypeExpr::Int(32);
        }
        TypeExpr::Array(inner, _)
        | TypeExpr::Slice(inner)
        | TypeExpr::Ref(inner)
        | TypeExpr::WitnessOf(inner)
        | TypeExpr::Blob(inner, _) => replace_function_type(inner),
        TypeExpr::Tuple(elements) => {
            for elem in elements.iter_mut() {
                replace_function_type(elem);
            }
        }
        TypeExpr::Field | TypeExpr::Int(_) => {}
    }
}

/// Replace `TypeExpr::Function` in all type annotations within an instruction.
fn replace_function_types_in_instruction(instr: &mut OpCode) {
    match instr {
        OpCode::MkSeq { elem_type, .. } => replace_function_type(elem_type),
        OpCode::MkSeqOfBlob { element_type, .. } => replace_function_type(element_type),
        OpCode::MkRepeated { elem_type, .. } => replace_function_type(elem_type),
        OpCode::MkTuple { element_types, .. } => {
            for t in element_types.iter_mut() {
                replace_function_type(t);
            }
        }
        OpCode::FreshWitness { result_type, .. } => replace_function_type(result_type),
        OpCode::ReadGlobal { result_type, .. } => replace_function_type(result_type),
        OpCode::Todo { result_types, .. } => {
            for t in result_types.iter_mut() {
                replace_function_type(t);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mavros_artifacts::FieldConfig;

    #[test]
    fn function_types_are_normalized_without_any_function_values_or_calls() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let function_type = Type::function_returning(vec![Type::field()]);
            b.function
                .add_return_type(function_type.clone().array_of(0));
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            e.add_parameter(function_type.clone().ref_of());
            let empty = e.mk_seq(vec![], SequenceTargetType::Array(0), function_type);
            e.terminate_return(vec![empty]);
        });
        run_defunctionalize(&mut ssa);
        assert_eq!(
            ssa.get_function(main).get_returns(),
            &[Type::int32().array_of(0)]
        );
        assert_eq!(
            ssa.get_function(main).get_param_types(),
            vec![Type::int32().ref_of()]
        );
        #[cfg(debug_assertions)]
        assert!(surviving_function_type(&ssa).is_none());
    }

    #[test]
    fn storing_through_a_dynamically_indexed_reference_updates_the_original_target() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let f = ssa.add_function("f".into());
        let g = ssa.add_function("g".into());
        let callee = HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let index = e.add_parameter(Type::int32());
            let f = e.emit_constant(Constant::FnPtr(f));
            let g = e.emit_constant(Constant::FnPtr(g));
            let original = e.alloc(f);
            let array = e.mk_seq(
                vec![original],
                SequenceTargetType::Array(1),
                Type::function_returning(vec![]).ref_of(),
            );
            let alias = e.array_get(array, index);
            e.store(alias, g);
            let callee = e.load(original);
            e.call_indirect(callee, vec![], 0);
            e.terminate_return(vec![]);
            callee
        });
        let types = Types::new().run(&ssa, &FlowAnalysis::run(&ssa));
        let reaching = compute_reaching_fn_ptrs(&ssa, Some(&types));
        assert_eq!(
            reaching[&(main, callee)].flatten(),
            HashSet::from_iter([f, g])
        );
    }

    #[test]
    #[should_panic(expected = "unsupported function-valued instruction")]
    fn an_unsupported_producer_is_not_mistaken_for_an_empty_target_set() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let result = e.fresh_value();
            e.emit(OpCode::Todo {
                payload: "unsupported function producer".to_string(),
                results: vec![result],
                result_types: vec![Type::function_returning(vec![])],
            });
            e.call_indirect(result, vec![], 0);
            e.terminate_return(vec![]);
        });
        run_defunctionalize(&mut ssa);
    }

    #[test]
    fn array_to_slice_preserves_function_targets_by_tuple_field() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        let f = ssa.add_function("f".to_string());
        let g = ssa.add_function("g".to_string());
        let other = ssa.add_function("other".to_string());
        let mut sb = HLSSABuilder::new(&mut ssa);
        let (first, second) = sb.modify_function(main_id, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let index = e.add_parameter(Type::int32());
            let fn_type = Type::function_returning(vec![]);
            let field_types = vec![fn_type.clone(), fn_type];
            let f = e.emit_constant(Constant::FnPtr(f));
            let g = e.emit_constant(Constant::FnPtr(g));
            let other = e.emit_constant(Constant::FnPtr(other));
            let pair_a = e.mk_tuple(vec![f, other], field_types.clone());
            let pair_b = e.mk_tuple(vec![g, other], field_types.clone());
            let array = e.mk_seq(
                vec![pair_a, pair_b],
                SequenceTargetType::Array(2),
                Type::tuple_of(field_types),
            );
            let slice = e.cast_to(CastTarget::ArrayToSlice, array);
            let pair = e.array_get(slice, index);
            let first = e.tuple_proj(pair, 0);
            let second = e.tuple_proj(pair, 1);
            e.call_indirect(first, vec![], 0);
            e.call_indirect(second, vec![], 0);
            e.terminate_return(vec![]);
            (first, second)
        });

        let reaching = compute_reaching_fn_ptrs(&ssa, None);
        assert_eq!(
            reaching.get(&(main_id, first)).map(Reach::flatten),
            Some(HashSet::from_iter([f, g])),
        );
        assert_eq!(
            reaching.get(&(main_id, second)).map(Reach::flatten),
            Some(HashSet::from_iter([other])),
        );
    }

    #[test]
    fn inject_widens_paths_at_threshold_by_truncation() {
        let f = FunctionId(0);

        // A path at the widening threshold is truncated to a prefix.
        let mut long_reach = Reach::empty();
        let mut long = vec![0; MAX_PATH_LEN - 1];
        long.push(1);
        long_reach.join_set(long, &HashSet::from_iter([f]));

        let widened = long_reach.inject(2);

        let mut long_expected = vec![0; MAX_PATH_LEN];
        long_expected[0] = 2;
        assert_eq!(widened.0[&long_expected], HashSet::from_iter([f]));

        // Below the threshold the path grows as usual, to the same length.
        let mut short_reach = Reach::empty();
        let mut short = vec![0; MAX_PATH_LEN - 2];
        short.push(1);
        short_reach.join_set(short, &HashSet::from_iter([f]));

        let grown = short_reach.inject(2);

        let mut short_expected = vec![0; MAX_PATH_LEN];
        short_expected[0] = 2;
        short_expected[MAX_PATH_LEN - 1] = 1;
        assert_eq!(grown.0[&short_expected], HashSet::from_iter([f]));
    }

    /// Dispatch stubs have no user-source anchor: every instruction they contain must carry the
    /// shared synthetic location. It must not embed the per-call-site counter, or byte-identical
    /// dispatchers would never fold in merge_identical_functions.
    #[test]
    fn dispatch_function_is_located_at_its_synthetic_source() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let f = ssa.add_function("f".to_string());
        let g = ssa.add_function("g".to_string());

        let dispatch_id = build_dispatch_function(
            &mut ssa,
            7,
            &[Type::field()],
            &[Type::field()],
            &[f, g],
            None,
        );

        let dispatch = ssa.get_function(dispatch_id);
        let expected = SourceLocation::synthetic("apply_dispatch");
        let mut located_instructions = 0;
        for (_, block) in dispatch.get_blocks() {
            for (_, location) in block.get_instructions_with_source_locations() {
                assert_eq!(location, &expected);
                located_instructions += 1;
            }
        }
        assert!(located_instructions > 0);
    }

    /// Two dispatchers over the same variants differ only in name and counter — both excluded
    /// from the canonical form — so merge_identical_functions must fold them.
    #[test]
    fn identical_dispatchers_fold_in_merge_identical_functions() {
        use crate::compiler::passes::merge_identical_functions::MergeIdenticalFunctions;

        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let f = ssa.add_function("f".to_string());
        let g = ssa.add_function("g".to_string());

        let d1 = build_dispatch_function(
            &mut ssa,
            7,
            &[Type::field()],
            &[Type::field()],
            &[f, g],
            None,
        );
        let d2 = build_dispatch_function(
            &mut ssa,
            8,
            &[Type::field()],
            &[Type::field()],
            &[f, g],
            None,
        );

        MergeIdenticalFunctions::new().do_run(&mut ssa);

        assert!(ssa.get_function_ids().any(|id| id == d1));
        assert!(!ssa.get_function_ids().any(|id| id == d2));
    }

    /// A pointer nested inside a `Blob` constant must seed the reaching analysis like a bare one,
    /// and flow through `MkSeqOfBlob`.
    #[test]
    fn fn_ptr_nested_in_blob_constant_reaches_its_call_site() {
        use crate::compiler::ssa::hlssa::Blob;

        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        let callee;
        let mut elem = None;
        {
            let mut sb = HLSSABuilder::new(&mut ssa);
            let f = sb.ssa().add_function("f".to_string());
            callee = f;
            sb.modify_function(f, |b| {
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);
                e.terminate_return(vec![]);
            });
            sb.modify_function(main_id, |b| {
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);
                let blob = e.emit_constant(Constant::Blob(Blob::new(
                    Type::function_returning(vec![]),
                    vec![Constant::FnPtr(f)],
                )));
                let arr = e.mk_seq_of_blob(Type::function_returning(vec![]), blob);
                let idx = e.int_const(IntBits::zero(32));
                let fp = e.array_get(arr, idx);
                elem = Some(fp);
                e.call_indirect(fp, vec![], 0);
                e.terminate_return(vec![]);
            });
        }
        let (f, fp) = (callee, elem.unwrap());

        let reaching = compute_reaching_fn_ptrs(&ssa, None);
        assert!(reaching[&(main_id, fp)].flatten().contains(&f));
        assert!(compute_callable_functions(&ssa, &reaching).contains(&f));
    }

    #[test]
    fn fn_ptr_stored_through_a_field_reference_reaches_its_call_site() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        let (bar, qux, callee) = {
            let mut sb = HLSSABuilder::new(&mut ssa);
            let bar = sb.ssa().add_function("bar".to_string());
            let qux = sb.ssa().add_function("qux".to_string());
            let callee = sb.modify_function(main_id, |b| {
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);

                let bar_ptr = e.emit_constant(Constant::FnPtr(bar));
                let context = e.mk_tuple(vec![bar_ptr], vec![Type::function_returning(vec![])]);
                let context_ref = e.alloc(context);

                let qux_ptr = e.emit_constant(Constant::FnPtr(qux));
                let field_ref = e.tuple_ref_proj(context_ref, 0);
                e.store(field_ref, qux_ptr);

                let loaded = e.load(context_ref);
                let callee = e.tuple_proj(loaded, 0);
                e.call_indirect(callee, vec![], 0);
                e.terminate_return(vec![]);
                callee
            });
            (bar, qux, callee)
        };

        let targets = compute_reaching_fn_ptrs(&ssa, None)[&(main_id, callee)].flatten();
        assert!(targets.contains(&bar));
        assert!(targets.contains(&qux));
    }

    #[test]
    #[should_panic(expected = "Guard")]
    fn guarded_instruction_is_rejected() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        {
            let mut sb = HLSSABuilder::new(&mut ssa);
            let f = sb.ssa().add_function("f".to_string());
            sb.modify_function(f, |b| {
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);
                e.terminate_return(vec![]);
            });
            sb.modify_function(main_id, |b| {
                let entry = b.function.get_entry_id();
                let mut e = b.test_block(entry);
                let fp = e.emit_constant(Constant::FnPtr(f));
                let cond = e.int_const(IntBits::one(1));
                e.emit(OpCode::Guard {
                    condition: cond,
                    inner: Box::new(OpCode::Call {
                        results: vec![],
                        function: CallTarget::Dynamic(fp),
                        args: vec![],
                        unconstrained: false,
                    }),
                });
                e.terminate_return(vec![]);
            });
        }

        run_defunctionalize(&mut ssa);
    }
}
