//! Computes the set of SSA values that are live-in and live-out for each block in the SSA using the
//! conventional, block-based approach. [`FunctionLastUses`] uses the result to find where each
//! value is last used.

use itertools::Itertools;
use std::collections::VecDeque;
use tracing::{Level, instrument, trace};

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        analysis::flow_analysis::{CFG, FlowAnalysis},
        ssa::{
            BlockId, FunctionId, Instruction, Terminator, ValueId,
            hlssa::{HLFunction, HLSSA},
        },
    },
};

pub struct BlockLiveness {
    pub live_in: HashSet<ValueId>,
    pub live_out: HashSet<ValueId>,
}

pub struct FunctionLiveness {
    pub block_liveness: HashMap<BlockId, BlockLiveness>,
}

pub struct Liveness {
    pub function_liveness: HashMap<FunctionId, FunctionLiveness>,
}

pub struct LivenessAnalysis {}

impl LivenessAnalysis {
    pub fn new() -> Self {
        Self {}
    }

    #[instrument(skip_all, name = "LivenessAnalysis::run")]
    pub fn run(&self, ssa: &HLSSA, cfg: &FlowAnalysis) -> Liveness {
        let mut result = Liveness {
            function_liveness: HashMap::default(),
        };

        for (function_id, function) in ssa.iter_functions() {
            trace!("Function {}", function.get_name());
            let function_liveness = self.run_function(function, cfg.get_function_cfg(*function_id));
            result
                .function_liveness
                .insert(*function_id, function_liveness);
        }

        result
    }

    #[instrument(skip_all, level = Level::TRACE, name = "LivenessAnalysis::run_function", fields(function = function.get_name()))]
    fn run_function(&self, function: &HLFunction, flow: &impl BlockFlow) -> FunctionLiveness {
        let mut gens = HashMap::<BlockId, HashSet<ValueId>>::default();
        let mut kills = HashMap::<BlockId, HashSet<ValueId>>::default();

        for (block_id, block) in function.get_blocks() {
            let mut k = HashSet::default();
            let mut g = HashSet::default();
            for v in terminator_uses(block.get_terminator().unwrap()) {
                g.insert(*v);
            }

            for instr in block.get_instructions().rev() {
                for value_id in instr.get_inputs() {
                    g.insert(*value_id);
                }
                for value_id in instr.get_results() {
                    k.insert(*value_id);
                    g.remove(value_id);
                }
            }

            for (value_id, _) in block.get_parameters() {
                k.insert(*value_id);
            }

            gens.insert(*block_id, g);
            kills.insert(*block_id, k);
        }

        let mut result = HashMap::<BlockId, BlockLiveness>::default();
        let mut queue = VecDeque::new();

        for ret in flow.return_blocks() {
            queue.push_back(ret);
        }

        while let Some(block_id) = queue.pop_front() {
            let visited = result.contains_key(&block_id);
            result.entry(block_id).or_insert(BlockLiveness {
                live_in: HashSet::default(),
                live_out: HashSet::default(),
            });
            let original_live_in = &result.get(&block_id).unwrap().live_in;

            let mut new_live_out: HashSet<ValueId> = HashSet::default();

            for block_id in flow.successors(block_id) {
                new_live_out.extend(
                    &result
                        .get(&block_id)
                        .unwrap_or(&BlockLiveness {
                            live_in: HashSet::default(),
                            live_out: HashSet::default(),
                        })
                        .live_in,
                );
            }

            let mut new_live_in = new_live_out.clone();
            new_live_in.extend(gens.get(&block_id).unwrap_or(&HashSet::default()));
            let kills = kills.get(&block_id).unwrap();
            new_live_in.retain(|v| !kills.contains(v));

            if !visited || original_live_in != &new_live_in {
                for pred in flow.predecessors(block_id) {
                    queue.push_back(pred);
                }
            }

            result.insert(
                block_id,
                BlockLiveness {
                    live_in: new_live_in,
                    live_out: new_live_out,
                },
            );
        }

        for (block_id, block_liveness) in result.iter().sorted_by_key(|(block_id, _)| block_id.0) {
            trace!("block {}", block_id.0);
            trace!(
                "  live_in: {}",
                block_liveness
                    .live_in
                    .iter()
                    .map(|v| v.0.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            trace!(
                "  live_out: {}",
                block_liveness
                    .live_out
                    .iter()
                    .map(|v| v.0.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }

        FunctionLiveness {
            block_liveness: result,
        }
    }
}

/// The control flow that liveness follows.
trait BlockFlow {
    /// The blocks that end in a return.
    fn return_blocks(&self) -> impl Iterator<Item = BlockId>;

    /// The blocks that `block_id` can jump to.
    fn successors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId>;

    /// The blocks that can jump to `block_id`.
    fn predecessors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId>;
}

impl BlockFlow for CFG {
    fn return_blocks(&self) -> impl Iterator<Item = BlockId> {
        self.get_return_blocks()
    }

    fn successors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId> {
        self.get_successors(block_id)
    }

    fn predecessors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId> {
        self.get_predecessors(block_id)
    }
}

/// A function's jumps and returns, read from its terminators.
///
/// Liveness needs nothing more, so this skips the dominator trees that building a [`CFG`] computes.
struct BlockEdges {
    successors: HashMap<BlockId, Vec<BlockId>>,
    predecessors: HashMap<BlockId, Vec<BlockId>>,
    returns: Vec<BlockId>,
}

impl BlockEdges {
    fn of(function: &HLFunction) -> Self {
        let mut edges = Self {
            successors: HashMap::default(),
            predecessors: HashMap::default(),
            returns: vec![],
        };
        for (block_id, block) in function.get_blocks() {
            let targets = match block.get_terminator().unwrap() {
                Terminator::Jmp(target, _) => vec![*target],
                Terminator::JmpIf(_, if_true, if_false) => vec![*if_true, *if_false],
                Terminator::Return(_) => {
                    edges.returns.push(*block_id);
                    vec![]
                }
            };
            for target in &targets {
                edges
                    .predecessors
                    .entry(*target)
                    .or_default()
                    .push(*block_id);
            }
            edges.successors.insert(*block_id, targets);
        }
        edges
    }
}

impl BlockFlow for BlockEdges {
    fn return_blocks(&self) -> impl Iterator<Item = BlockId> {
        self.returns.iter().copied()
    }

    fn successors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId> {
        self.successors[&block_id].iter().copied()
    }

    fn predecessors(&self, block_id: BlockId) -> impl Iterator<Item = BlockId> {
        self.predecessors
            .get(&block_id)
            .into_iter()
            .flatten()
            .copied()
    }
}

/// The values kept alive by a block terminator.
fn terminator_uses(terminator: &Terminator) -> &[ValueId] {
    match terminator {
        Terminator::Return(values) | Terminator::Jmp(_, values) => values,
        Terminator::JmpIf(cond, _, _) => std::slice::from_ref(cond),
    }
}

/// Adds `uses` to `live` and returns those that are in `defined` but were not already live.
///
/// When walking a block backwards, these are the values last used at the specified point.
fn newly_live<'a>(
    live: &mut HashSet<ValueId>,
    defined: &HashSet<ValueId>,
    uses: impl IntoIterator<Item = &'a ValueId>,
) -> Vec<ValueId> {
    let mut dying = vec![];
    for id in uses {
        if live.insert(*id) && defined.contains(id) {
            dying.push(*id);
        }
    }
    dying
}

/// Where each value of a function is last used: at an instruction, at a block's terminator, or on
/// the branch of a `JmpIf` to a target that doesn't read it.
///
/// Only parameters and instruction results are listed, never constants. A value that is defined but
/// never used is not listed.
pub struct FunctionLastUses {
    /// The last uses in each block, or [`None`] if the function lists none.
    blocks: Option<HashMap<BlockId, BlockLastUses>>,
}

/// Where values are last used within one block.
pub struct BlockLastUses {
    /// The values each instruction is the last use of, in instruction order.
    at_instruction: Vec<Vec<ValueId>>,

    /// The values the terminator is the last use of.
    at_terminator: Vec<ValueId>,

    /// The values live out of a block ending in a `JmpIf` that are not live into the target, for
    /// each target.
    on_branch: Vec<(BlockId, Vec<ValueId>)>,
}

/// The last uses of every block of a function that lists none.
static NO_LAST_USES: BlockLastUses = BlockLastUses {
    at_instruction: Vec::new(),
    at_terminator: Vec::new(),
    on_branch: Vec::new(),
};

impl FunctionLastUses {
    /// Finds the last uses of the values in `function`.
    ///
    /// Liveness covers only blocks that can reach a return. Any other block appears to read
    /// nothing, so its predecessors would drop values that it may still need. A function with such
    /// a block therefore lists no last uses at all.
    #[instrument(skip_all, level = Level::TRACE, name = "FunctionLastUses::of", fields(function = function.get_name()))]
    pub fn of(function: &HLFunction) -> Self {
        let liveness = LivenessAnalysis::new().run_function(function, &BlockEdges::of(function));
        if liveness.block_liveness.len() < function.get_blocks().count() {
            return Self { blocks: None };
        }

        let mut defined = HashSet::default();
        for (_, block) in function.get_blocks() {
            defined.extend(block.get_parameter_values().copied());
            for instr in block.get_instructions() {
                defined.extend(instr.get_results().copied());
            }
        }

        let mut blocks = HashMap::default();
        for (block_id, block) in function.get_blocks() {
            let terminator = block.get_terminator().unwrap();
            let mut live = liveness.block_liveness[block_id].live_out.clone();
            let on_branch = match terminator {
                Terminator::JmpIf(_, if_true, if_false) => [*if_true, *if_false]
                    .into_iter()
                    .map(|target| {
                        let target_live = &liveness.block_liveness[&target].live_in;
                        let dead = live
                            .iter()
                            .filter(|id| defined.contains(*id) && !target_live.contains(*id))
                            .copied()
                            .collect();
                        (target, dead)
                    })
                    .collect(),
                Terminator::Jmp(..) | Terminator::Return(_) => vec![],
            };

            let at_terminator = newly_live(&mut live, &defined, terminator_uses(terminator));
            let instructions: Vec<_> = block.get_instructions().collect();

            let mut at_instruction = vec![vec![]; instructions.len()];
            for (index, instr) in instructions.iter().enumerate().rev() {
                for id in instr.get_results() {
                    live.remove(id);
                }
                at_instruction[index] = newly_live(&mut live, &defined, instr.get_inputs());
            }

            blocks.insert(
                *block_id,
                BlockLastUses {
                    at_instruction,
                    at_terminator,
                    on_branch,
                },
            );
        }
        Self {
            blocks: Some(blocks),
        }
    }

    /// The last uses in the block `block_id`.
    pub fn block(&self, block_id: BlockId) -> &BlockLastUses {
        self.blocks
            .as_ref()
            .map_or(&NO_LAST_USES, |blocks| &blocks[&block_id])
    }
}

impl BlockLastUses {
    /// The values that die at the block's instruction `index`.
    pub fn dying_at(&self, index: usize) -> &[ValueId] {
        // Only [`NO_LAST_USES`] has no entry for an instruction that exists, so an index past the
        // end of any other block's entries still panics.
        if self.at_instruction.is_empty() {
            return &[];
        }
        &self.at_instruction[index]
    }

    /// The values that die at the block's terminator.
    pub fn dying_at_terminator(&self) -> &[ValueId] {
        &self.at_terminator
    }

    /// The values that die when the block's `JmpIf` branches to `target`.
    pub fn dead_on_branch_to(&self, target: BlockId) -> &[ValueId] {
        self.on_branch
            .iter()
            .find(|(to, _)| *to == target)
            .map_or(&[], |(_, dead)| dead)
    }
}

#[cfg(test)]
mod tests {
    use mavros_artifacts::FieldConfig;

    use super::*;
    use crate::compiler::{
        analysis::symbolic_executor::tests::{CopyLoop, copy_loop},
        ssa::{
            SourceLocation,
            hlssa::{
                OpCode, Type,
                builder::{HLBlockEmitter, HLEmitter, HLSSABuilder},
            },
        },
    };

    /// Builds `main(cond, x)`, which branches on `cond`. The `then` block reads `x` and is ended by
    /// `then_end`; the `else` block returns. Returns the program and `x`.
    fn branch_reading_x_in_then(
        then_end: impl FnOnce(&mut HLBlockEmitter<'_>, BlockId),
    ) -> (HLSSA, ValueId) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let x = HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let (then_block, else_block) = (b.function.add_block(), b.function.add_block());
            let x = {
                let mut e = b.block(entry).with_source_location(SourceLocation::test());
                let cond = e.add_parameter(Type::bool());
                let x = e.add_parameter(Type::field());
                e.terminate_jmp_if(cond, then_block, else_block);
                x
            };
            {
                let mut e = b
                    .block(then_block)
                    .with_source_location(SourceLocation::test());
                e.uadd(x, x);
                then_end(&mut e, then_block);
            }
            b.block(else_block)
                .with_source_location(SourceLocation::test())
                .terminate_return(vec![]);
            x
        });
        (ssa, x)
    }

    fn main_function(ssa: &HLSSA) -> &HLFunction {
        ssa.get_function(ssa.get_unique_entrypoint_id())
    }

    /// A value read on every loop iteration stays live around the loop, so it dies only on the
    /// branch that leaves the loop.
    #[test]
    fn a_value_read_on_every_iteration_dies_on_the_branch_out_of_the_loop() {
        let ssa = copy_loop(CopyLoop::Plain);
        let function = main_function(&ssa);
        let read = *function.get_entry().get_parameter_values().next().unwrap();
        let last_uses = FunctionLastUses::of(function);
        let mut branches_out = 0;
        for (block_id, block) in function.get_blocks() {
            let block_last_uses = last_uses.block(*block_id);
            assert!(!block_last_uses.dying_at_terminator().contains(&read));
            for index in 0..block.get_instructions().count() {
                assert!(!block_last_uses.dying_at(index).contains(&read));
            }
            branches_out += block_last_uses
                .on_branch
                .iter()
                .filter(|(_, dead)| dead.contains(&read))
                .count();
        }
        assert_eq!(branches_out, 1);
    }

    /// The array a loop iteration writes dies at the write, so the write can happen in place.
    #[test]
    fn the_array_a_loop_iteration_writes_dies_at_that_write() {
        let ssa = copy_loop(CopyLoop::Plain);
        let function = main_function(&ssa);
        let last_uses = FunctionLastUses::of(function);
        let mut writes = 0;
        for (block_id, block) in function.get_blocks() {
            let block_last_uses = last_uses.block(*block_id);
            for (index, instr) in block.get_instructions().enumerate() {
                if let OpCode::ArraySet { array, .. } = instr {
                    assert!(block_last_uses.dying_at(index).contains(array));
                    writes += 1;
                }
            }
        }
        assert_eq!(writes, 1);
    }

    /// A value read in only one target of a branch dies on the branch to the other target.
    #[test]
    fn a_value_read_in_one_branch_target_dies_on_the_branch_to_the_other() {
        let (ssa, x) = branch_reading_x_in_then(|e, _| e.terminate_return(vec![]));
        let function = main_function(&ssa);
        let last_uses = FunctionLastUses::of(function);
        let Terminator::JmpIf(_, then_block, else_block) =
            function.get_entry().get_terminator().unwrap()
        else {
            panic!("main does not branch");
        };
        let entry = last_uses.block(function.get_entry_id());
        assert!(!entry.dead_on_branch_to(*then_block).contains(&x));
        assert!(entry.dead_on_branch_to(*else_block).contains(&x));
    }

    /// Liveness does not cover a block that cannot reach a return, so a function with such a block
    /// drops no values.
    #[test]
    fn a_function_with_a_block_that_never_returns_drops_nothing() {
        let (ssa, _) =
            branch_reading_x_in_then(|e, then_block| e.terminate_jmp(then_block, vec![]));
        let function = main_function(&ssa);
        let last_uses = FunctionLastUses::of(function);
        assert!(last_uses.blocks.is_none());
        for (block_id, block) in function.get_blocks() {
            let block_last_uses = last_uses.block(*block_id);
            for index in 0..block.get_instructions().count() {
                assert!(block_last_uses.dying_at(index).is_empty());
            }
            assert!(block_last_uses.dying_at_terminator().is_empty());
        }
    }

    /// Liveness over a function's [`BlockEdges`] is the liveness over its [`CFG`], including for a
    /// block that never returns.
    #[test]
    fn block_edges_give_the_liveness_a_cfg_gives() {
        let programs = [
            copy_loop(CopyLoop::Plain),
            copy_loop(CopyLoop::WritingThroughACall),
            branch_reading_x_in_then(|e, _| e.terminate_return(vec![])).0,
            branch_reading_x_in_then(|e, then_block| e.terminate_jmp(then_block, vec![])).0,
        ];
        for ssa in &programs {
            for (_, function) in ssa.iter_functions() {
                let analysis = LivenessAnalysis::new();
                let by_cfg = analysis.run_function(function, &FlowAnalysis::run_function(function));
                let by_edges = analysis.run_function(function, &BlockEdges::of(function));
                assert_eq!(
                    by_cfg.block_liveness.keys().sorted().collect_vec(),
                    by_edges.block_liveness.keys().sorted().collect_vec()
                );
                for (block_id, expected) in &by_cfg.block_liveness {
                    let actual = &by_edges.block_liveness[block_id];
                    assert_eq!(actual.live_in, expected.live_in);
                    assert_eq!(actual.live_out, expected.live_out);
                }
            }
        }
    }
}
