//! The entry point's witness columns.
//!
//! The manifest fixes where `main`'s inputs and output sit in the witness:
//!
//! ```text
//! [ 0: constant one | public parameters (ABI order) | private parameters (ABI order) | return | … ]
//! ```
//!
//! [`EntryColumnLayout`] declares that region from the entry point's witness write groups. Each
//! group names its [`EntrySlot`] and carries the slot's types, cut into limbs as `WideWitnessInts`
//! left them, so a slot's width is the columns those types flatten to and its start follows from
//! the order above. A parameter DCE elided has no group, hence no columns, and the slots after it
//! move up.
//!
//! [`lay_out_entry_columns`] runs once the groups are final, and the witness shape with them. It
//! reserves the region and splits each group into writes addressed into it, so whatever else the
//! program writes, wherever it writes it, goes after the region and leaves it whole.

use std::ops::Range;

use crate::collections::HashSet;
use crate::compiler::{
    pass_manager::{AnalysisStore, Pass},
    passes::instruction_lowering::InstructionLowering,
    ssa::{
        Located, SourceLocation,
        hlssa::{EntrySlot, HLSSA, OpCode, Type},
    },
};

/// Synthetic source location for the instructions this pass inserts
const RESERVE_ORIGIN: &str = "entry point: witness layout";

/// The entry region's column slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntryColumnLayout {
    slots: Vec<EntryColumnSlot>,
}
/// The columns of one slot of the entry region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryColumnSlot {
    pub slot: EntrySlot,
    pub start: usize,
    pub width: usize,
}

impl EntryColumnLayout {
    pub fn of<'a>(groups: impl IntoIterator<Item = (EntrySlot, bool, &'a [Type])>) -> Self {
        let mut seen = HashSet::default();
        let mut groups: Vec<_> = groups
            .into_iter()
            .map(|(slot, pinned, types)| {
                if !seen.insert(slot) {
                    ice!("two witness write groups write {}", slot);
                }
                let slot_column_count = types.iter().map(Type::column_count).sum::<usize>();
                (Self::order_slots(slot, pinned), slot, slot_column_count)
            })
            .collect();
        groups.sort_by_key(|(rank, _, _)| *rank);
        let mut next = 0;
        let slots = groups
            .into_iter()
            .map(|(_, slot, width)| {
                let start = next;
                next += width;
                EntryColumnSlot { slot, start, width }
            })
            .collect();
        Self { slots }
    }

    /// The manifest's ordering of entry slots.
    fn order_slots(slot: EntrySlot, pinned: bool) -> (u8, usize) {
        match slot {
            EntrySlot::One => (0, 0),
            EntrySlot::Param(index) if pinned => (1, index),
            EntrySlot::Param(index) => (2, index),
            EntrySlot::Return => (3, 0),
        }
    }

    /// How many columns are occupied by the entry region.
    pub fn total_columns(&self) -> usize {
        self.slots
            .last()
            .map_or(0, |columns| columns.start + columns.width)
    }

    /// The columns of `slot`, or `None` for a slot with no group.
    pub fn columns(&self, slot: EntrySlot) -> Option<Range<usize>> {
        self.slots
            .iter()
            .find(|columns| columns.slot == slot)
            .map(|columns| columns.start..columns.start + columns.width)
    }

    pub fn slots(&self) -> &[EntryColumnSlot] {
        &self.slots
    }
}

/// Reserve the entry region's columns, split the writes to those columns,
/// and return the layout of the columns.
#[tracing::instrument(skip_all)]
pub fn lay_out_entry_columns(ssa: &mut HLSSA) -> EntryColumnLayout {
    let layout = reserve(ssa);
    InstructionLowering::split_witness_writes(layout.clone())
        .run(ssa, &AnalysisStore::new())
        .unwrap_or_else(|_| ice!("splitting the witness write groups failed"));
    layout
}

/// Reserve the columns required by the entry region, and return their layout.
fn reserve(ssa: &mut HLSSA) -> EntryColumnLayout {
    let entry = ssa.get_unique_entrypoint_id();
    let main_function = ssa.get_function(entry);
    let layout = EntryColumnLayout::of(
        main_function
            .get_blocks()
            .flat_map(|(_, block)| block.get_instructions())
            .filter_map(|op| match op {
                OpCode::WriteWitnesses {
                    layout,
                    pinned,
                    slot,
                    ..
                } => Some((*slot, *pinned, layout.as_slice())),
                _ => None,
            }),
    );
    let block = ssa.get_function_mut(entry).get_entry_mut();
    let mut instructions = block.take_instructions();
    instructions.insert(
        0,
        Located::new(
            OpCode::ReserveEntryColumns {
                count: layout.total_columns(),
                fresh: false,
            },
            SourceLocation::synthetic(RESERVE_ORIGIN),
        ),
    );
    block.put_instructions(instructions);
    layout
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_laid_out_in_the_manifests_order_whatever_the_groups_order() {
        let u128_limbs = Type::tuple_of(vec![Type::int(64), Type::int(64)]);
        let element = Type::tuple_of(vec![Type::field(), u128_limbs.clone()]);
        let groups = [
            (EntrySlot::Return, true, vec![u128_limbs.clone()]),
            (EntrySlot::Param(2), false, vec![element.array_of(2)]),
            (EntrySlot::Param(1), false, vec![u128_limbs]),
            (EntrySlot::Param(0), true, vec![Type::field()]),
            (EntrySlot::One, true, vec![Type::field()]),
        ];
        let layout = EntryColumnLayout::of(
            groups
                .iter()
                .map(|(slot, pinned, types)| (*slot, *pinned, types.as_slice())),
        );
        assert_eq!(layout.columns(EntrySlot::One), Some(0..1));
        assert_eq!(layout.columns(EntrySlot::Param(0)), Some(1..2));
        assert_eq!(layout.columns(EntrySlot::Param(1)), Some(2..4));
        assert_eq!(layout.columns(EntrySlot::Param(2)), Some(4..10));
        assert_eq!(layout.columns(EntrySlot::Return), Some(10..12));
        assert_eq!(layout.total_columns(), 12);
    }

    #[test]
    fn a_slot_without_a_group_has_no_columns_and_the_next_moves_up() {
        let groups = [
            (EntrySlot::One, true, vec![Type::field()]),
            (EntrySlot::Param(1), false, vec![Type::field().array_of(3)]),
            (EntrySlot::Return, true, vec![Type::field()]),
        ];
        let layout = EntryColumnLayout::of(
            groups
                .iter()
                .map(|(slot, pinned, types)| (*slot, *pinned, types.as_slice())),
        );
        assert_eq!(layout.columns(EntrySlot::Param(0)), None);
        assert_eq!(layout.columns(EntrySlot::Param(1)), Some(1..4));
        assert_eq!(layout.columns(EntrySlot::Return), Some(4..5));
    }

    /// A pinned and an unpinned group for one slot sort apart, with another slot between them.
    #[test]
    #[should_panic(expected = "two witness write groups write")]
    fn two_groups_for_one_slot_are_refused_even_sorted_apart() {
        let field = [Type::field()];
        EntryColumnLayout::of([
            (EntrySlot::Param(0), true, field.as_slice()),
            (EntrySlot::Param(1), true, field.as_slice()),
            (EntrySlot::Param(0), false, field.as_slice()),
        ]);
    }
}
