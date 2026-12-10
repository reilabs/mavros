//! Splits every `WriteWitnesses` group into one entry `WriteWitness` per scalar.
use crate::compiler::{
    passes::{entry_columns::EntryColumnLayout, shared::MIN_LOOPED_RUN},
    ssa::{
        ValueId,
        hlssa::{
            CastTarget, EntrySlot, OpCode, SequenceTargetType, Type, TypeExpr,
            builder::{HLBlockEmitter, HLEmitter},
        },
    },
};
use mavros_int_semantics::IntBits;

use super::{InstructionLoweringRule, LoweringContext};

pub struct SplitWitnessWrites {
    pub layout: EntryColumnLayout,
}

impl InstructionLoweringRule for SplitWitnessWrites {
    fn needs_value_ranges(&self) -> bool {
        false
    }

    fn lower_instruction(
        &self,
        b: &mut HLBlockEmitter<'_>,
        _context: &LoweringContext<'_>,
        instruction: &OpCode,
    ) -> bool {
        if let OpCode::Guard { inner, .. } = instruction
            && matches!(**inner, OpCode::WriteWitnesses { .. })
        {
            ice!("a witness write group under a guard");
        }
        let OpCode::WriteWitnesses {
            results,
            values,
            layout,
            pinned: _,
            slot,
        } = instruction
        else {
            return false;
        };
        let Some(columns) = self.layout.columns(*slot) else {
            ice!("the entry region has no columns for {slot}");
        };
        let mut rest = &values[..];
        let mut written = Vec::with_capacity(values.len());
        let mut column = Column {
            base: None,
            offset: columns.start,
        };
        let bounded = !matches!(slot, EntrySlot::Return);
        for typ in layout {
            let (these, others) = rest.split_at(typ.leaf_count());
            written.extend(write(b, typ, these, column, bounded));
            rest = others;
            column.offset += typ.column_count();
        }
        if !rest.is_empty() {
            ice!(
                "a witness write group has {} values its layout holds no leaf for",
                rest.len()
            );
        }
        for (result, written) in results.iter().zip(written) {
            b.emit(OpCode::Cast {
                result: *result,
                value: written,
                target: CastTarget::Nop,
            });
        }
        true
    }
}

/// A column of the entry region.
#[derive(Clone, Copy)]
struct Column {
    base: Option<ValueId>,
    offset: usize,
}

impl Column {
    fn plus(self, by: usize) -> Self {
        Self {
            offset: self.offset + by,
            ..self
        }
    }

    fn emit(self, b: &mut HLBlockEmitter<'_>) -> ValueId {
        if let Some(base) = self.base
            && self.offset == 0
        {
            return base;
        }
        let offset = b.int_const(IntBits::from_u128(32, self.offset as u128));
        match self.base {
            Some(base) => b.uadd(base, offset),
            None => offset,
        }
    }
}

/// Writes the `leaves` of a `typ` value in its element order from `column` on, returning each
/// leaf's result.
fn write(
    b: &mut HLBlockEmitter<'_>,
    typ: &Type,
    leaves: &[ValueId],
    column: Column,
    bounded: bool,
) -> Vec<ValueId> {
    match &typ.expr {
        TypeExpr::Tuple(fields) => {
            let mut rest = leaves;
            let mut column = column;
            let mut written = Vec::with_capacity(leaves.len());
            for field in fields {
                let (these, others) = rest.split_at(field.leaf_count());
                written.extend(write(b, field, these, column, bounded));
                rest = others;
                column = column.plus(field.column_count());
            }
            written
        }
        TypeExpr::WitnessOf(inner) => write(b, inner, leaves, column, bounded),
        TypeExpr::Array(inner, size) if *size < MIN_LOOPED_RUN => {
            let element_types = inner.witness_leaf_types();
            let mut written_elements = vec![Vec::with_capacity(*size); element_types.len()];
            for index in 0..*size {
                let at = b.int_const(IntBits::from_u128(32, index as u128));
                let elements: Vec<ValueId> =
                    leaves.iter().map(|leaf| b.array_get(*leaf, at)).collect();
                let element = column.plus(index * inner.column_count());
                let written = write(b, inner, &elements, element, bounded);
                for (per_leaf, written) in written_elements.iter_mut().zip(written) {
                    per_leaf.push(written);
                }
            }
            written_elements
                .into_iter()
                .zip(element_types)
                .map(|(elements, element_type)| {
                    b.mk_seq(elements, SequenceTargetType::Array(*size), element_type)
                })
                .collect()
        }
        TypeExpr::Array(inner, size) => {
            let initial: Vec<(ValueId, Type)> = inner
                .witness_leaf_types()
                .into_iter()
                .map(|element| {
                    let typ = element.array_of(*size);
                    (default_value(b, &typ), typ)
                })
                .collect();
            let start = column.emit(b);
            let stride = b.int_const(IntBits::from_u128(32, inner.column_count() as u128));
            b.build_counted_loop(*size, initial, |b, index, accumulators| {
                let elements: Vec<ValueId> = leaves
                    .iter()
                    .map(|leaf| b.array_get(*leaf, index))
                    .collect();
                let scaled = b.umul(index, stride);
                let element = Column {
                    base: Some(b.uadd(start, scaled)),
                    offset: 0,
                };
                let written = write(b, inner, &elements, element, bounded);
                accumulators
                    .iter()
                    .zip(written)
                    .map(|(accumulator, written)| b.array_set(*accumulator, index, written))
                    .collect()
            })
        }
        _ => {
            let [leaf] = leaves else {
                ice!(
                    "a scalar of a witness write group has {} values",
                    leaves.len()
                );
            };
            let column = column.emit(b);
            let written = match typ.int_width() {
                Some(width) => {
                    let value = b.cast_to_field(*leaf);
                    let written = b.write_witness_at(value, column);
                    if bounded {
                        b.rangecheck(written, width);
                    }
                    b.cast_to(CastTarget::IntUnchecked(width), written)
                }
                None => b.write_witness_at(*leaf, column),
            };
            vec![written]
        }
    }
}

/// A placeholder of `typ`.
fn default_value(b: &mut HLBlockEmitter<'_>, typ: &Type) -> ValueId {
    match &typ.expr {
        TypeExpr::WitnessOf(inner) => {
            let value = default_value(b, inner);
            b.cast_to_witness_of(value)
        }
        TypeExpr::Field => b.field_const(b.field().constant(0)),
        TypeExpr::Int(bits) => b.int_const(IntBits::zero(*bits)),
        TypeExpr::Array(inner, size) => {
            if *size == 0 {
                return b.mk_seq(Vec::new(), SequenceTargetType::Array(0), (**inner).clone());
            }
            let element = default_value(b, inner);
            b.mk_repeated(
                element,
                SequenceTargetType::Array(*size),
                *size,
                (**inner).clone(),
            )
        }
        _ => ice!("a witness write group writes no {typ}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{
        passes::entry_columns::lay_out_entry_columns,
        ssa::hlssa::{Constant, EntrySlot, HLSSA, builder::HLSSABuilder},
    };
    use mavros_artifacts::FieldConfig;

    /// `main(a: Field, b: u8)` writes both witnesses in one `WriteWitnesses` instruction.
    fn grouped_write(
        use_first_parameter: bool,
        pinned: bool,
        slot: EntrySlot,
    ) -> (HLSSA, Vec<ValueId>) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let main = ssa.get_unique_entrypoint_id();
        let mut results = Vec::new();
        HLSSABuilder::new(&mut ssa).modify_function(main, |b| {
            let entry = b.function.get_entry_id();
            let mut e = b.test_block(entry);
            let a = e.add_parameter(Type::field());
            let byte = e.add_parameter(Type::int(8));
            results = e.write_witnesses(
                vec![a, byte],
                vec![Type::field(), Type::int(8)],
                pinned,
                slot,
            );
            if use_first_parameter {
                e.constrain(results[0], results[0], results[0]);
            }
            e.terminate_return(vec![]);
        });
        (ssa, results)
    }

    fn entry_ops(ssa: &HLSSA) -> Vec<OpCode> {
        ssa.get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .cloned()
            .collect()
    }

    fn split(ssa: &mut HLSSA) {
        lay_out_entry_columns(ssa);
    }

    fn all_ops(ssa: &HLSSA) -> Vec<OpCode> {
        ssa.get_unique_entrypoint()
            .get_blocks()
            .flat_map(|(_, block)| block.get_instructions())
            .cloned()
            .collect()
    }

    /// The column `column` names, a constant.
    fn constant_column(ssa: &HLSSA, column: ValueId) -> usize {
        match ssa.get_const(column).as_deref() {
            Some(Constant::Int(bits)) => bits.limbs()[0] as usize,
            other => panic!("column v{} is no integer constant: {other:?}", column.0),
        }
    }

    /// Every entry write of `ssa` in block order, as `(value, column)`, seeing through the `Field`
    /// cast an integer leaf is written through.
    fn writes(ssa: &HLSSA) -> Vec<(ValueId, usize)> {
        let ops = all_ops(ssa);
        ops.iter()
            .filter_map(|op| match op {
                OpCode::WriteWitness {
                    value,
                    column: Some(column),
                    ..
                } => Some((
                    before_field_cast(&ops, *value),
                    constant_column(ssa, *column),
                )),
                _ => None,
            })
            .collect()
    }

    /// The widths every `Rangecheck` of `ssa` bounds a value to.
    fn rangechecks(ssa: &HLSSA) -> Vec<usize> {
        all_ops(ssa)
            .into_iter()
            .filter_map(|op| match op {
                OpCode::Rangecheck { max_bits, .. } => Some(max_bits),
                _ => None,
            })
            .collect()
    }

    /// The operand of the `Field` cast that defines `value` among `ops`, or `value` itself.
    fn before_field_cast(ops: &[OpCode], value: ValueId) -> ValueId {
        ops.iter()
            .find_map(|op| match op {
                OpCode::Cast {
                    result,
                    value: operand,
                    target: CastTarget::Field,
                } if *result == value => Some(*operand),
                _ => None,
            })
            .unwrap_or(value)
    }

    #[test]
    fn a_group_of_scalars_splits_into_writes_to_its_columns() {
        let (mut ssa, _) = grouped_write(false, true, EntrySlot::Param(0));
        let OpCode::WriteWitnesses { values, .. } = &entry_ops(&ssa)[0] else {
            panic!("grouped write should come first");
        };
        let values = values.clone();
        split(&mut ssa);
        assert!(matches!(
            entry_ops(&ssa)[0],
            OpCode::ReserveEntryColumns {
                count: 2,
                fresh: false
            }
        ));
        assert_eq!(writes(&ssa), vec![(values[0], 0), (values[1], 1)]);
        assert_eq!(rangechecks(&ssa), vec![8]);
    }
}
