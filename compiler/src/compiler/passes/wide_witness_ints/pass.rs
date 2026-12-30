use super::{
    globals::Globals,
    limb_config::LimbConfig,
    plan::plan_function,
    rewriter::{DefermentInfo, rewrite_function},
};
use crate::{
    collections::HashMap,
    compiler::{
        analysis::{
            flow_analysis::FlowAnalysis, types::TypeInfo, value_range_analysis::ValueRangeAnalysis,
        },
        pass_manager::{Analysis, AnalysisId, AnalysisStore, Pass, PassResult},
        passes::wide_witness_ints::rewriter::lowers_a_gadget,
        ssa::{BlockId, FunctionId, ValueId, hlssa::HLSSA},
    },
};
pub struct WideWitnessInts {
    /// The widest limb a value may be cut at.
    max_limb_bits: usize,
}

impl WideWitnessInts {
    /// The pass, cutting no limb wider than `max_limb_bits`.
    pub fn new(max_limb_bits: usize) -> Self {
        WideWitnessInts { max_limb_bits }
    }
}

impl Pass for WideWitnessInts {
    fn name(&self) -> &'static str {
        "wide_witness_ints"
    }

    fn needs(&self) -> Vec<AnalysisId> {
        vec![TypeInfo::id(), FlowAnalysis::id()]
    }

    fn run(&self, ssa: &mut HLSSA, store: &AnalysisStore) -> PassResult {
        let type_info = store.get::<TypeInfo>();
        let cfg = store.get::<FlowAnalysis>();
        let limb_config = &LimbConfig::of(ssa, type_info, cfg, self.max_limb_bits);
        ssa.set_witness_limb_bits(limb_config.limb_bits());
        let field = limb_config.field();
        let globals = Globals::split(ssa, limb_config);

        let function_ids: Vec<FunctionId> = ssa.get_function_ids().collect();

        let mut plans: Vec<(FunctionId, Vec<BlockId>, HashMap<ValueId, Vec<ValueId>>)> = Vec::new();
        for fid in function_ids {
            let reachable: Vec<BlockId> = cfg
                .get_function_cfg(fid)
                .get_domination_pre_order()
                .collect();
            // Only reachable blocks are rewritten, so an orphan would keep its wide values and its
            // global slots unrenumbered. None reaches here: the pipeline reclaims orphans before
            // the lowerings just ahead of this pass, which type every block against reachable-only
            // type info.
            debug_assert_eq!(
                reachable.len(),
                ssa.get_function(fid).get_blocks().count(),
                "ICE: an unreachable block reached the multi-cell representation"
            );
            let value_map = plan_function(ssa, fid, &reachable, type_info, limb_config);
            // A function with no limbs can still hold an operation whose operands each fit an
            // element but whose sum or product does not; the chain, product and division lower
            // those too.
            let fti = type_info.get_function(fid);
            let lowers_here = || {
                reachable.iter().any(|bid| {
                    ssa.get_function(fid)
                        .get_block(*bid)
                        .get_instructions()
                        .any(|op| lowers_a_gadget(op, fti, field))
                })
            };
            let reads_a_moved_global = || {
                globals.moved
                    && reachable.iter().any(|bid| {
                        ssa.get_function(fid)
                            .get_block(*bid)
                            .get_instructions()
                            .any(|op| Globals::slot(op).is_some())
                    })
            };
            if value_map.values().all(|limbs| limbs.len() == 1)
                && !lowers_here()
                && !reads_a_moved_global()
            {
                continue;
            }
            plans.push((fid, reachable, value_map));
        }
        if plans.is_empty() {
            return Ok(());
        }

        let mut value_ranges = ValueRangeAnalysis::tracking_wide_ints().run(ssa, cfg, type_info);
        for (fid, reachable, value_map) in plans {
            let shapes = DefermentInfo::of(
                ssa,
                fid,
                &reachable,
                type_info,
                limb_config,
                value_ranges.take_function(fid),
            );
            rewrite_function(
                ssa,
                fid,
                &reachable,
                &value_map,
                type_info,
                limb_config,
                &globals,
                &shapes,
            );
        }
        Ok(())
    }

    fn preserves(&self) -> Vec<AnalysisId> {
        // Signatures, values and block parameters all change.
        vec![]
    }
}
