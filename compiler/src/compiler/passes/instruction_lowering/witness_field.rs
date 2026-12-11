use crate::compiler::{
    passes::{
        instruction_lowering::{InstructionLoweringRule, LoweringContext},
        shared::MIN_LOOPED_RUN,
    },
    ssa::{
        ValueId,
        hlssa::{
            ArithGroup, BinaryArithOpKind, CastTarget, CmpKind, Endianness, LookupTarget, OpCode,
            Radix, SequenceTargetType, Type, TypeExpr,
            builder::{HLBlockEmitter, HLEmitter},
        },
    },
};
use mavros_int_semantics::IntBits;

/// `digits` extended to `count` digits of `bits` bits each, with zeroes at its significant end.
///
/// A field element has no digits past the modulus's own, so a decomposition into more of them
/// witnesses only those, and the rest are this constant.
fn zero_extend_digits(
    b: &mut HLBlockEmitter<'_>,
    digits: Vec<ValueId>,
    bits: usize,
    count: usize,
    endianness: Endianness,
) -> Vec<ValueId> {
    let padding = count - digits.len();
    if padding == 0 {
        return digits;
    }
    let zero = b.int_const(IntBits::zero(bits));
    let zero = b.cast_to_witness_of(zero);
    let zeroes = vec![zero; padding];
    match endianness {
        Endianness::Little => digits.into_iter().chain(zeroes).collect(),
        Endianness::Big => zeroes.into_iter().chain(digits).collect(),
    }
}

pub struct LowerWitnessFieldOps {}

impl InstructionLoweringRule for LowerWitnessFieldOps {
    fn lower_instruction(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        instruction: &OpCode,
    ) -> bool {
        if let OpCode::Guard { condition, inner } = instruction {
            self.process_op(b, context, Some(*condition), inner.as_ref())
        } else {
            self.process_op(b, context, None, instruction)
        }
    }
}

impl LowerWitnessFieldOps {
    pub fn new() -> Self {
        Self {}
    }

    fn process_op(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        guard: Option<ValueId>,
        op: &OpCode,
    ) -> bool {
        match op {
            OpCode::BinaryArithOp {
                kind,
                result,
                lhs,
                rhs,
            } if matches!(kind.group(), ArithGroup::Div | ArithGroup::Rem) => {
                self.lower_divmod(b, context, guard, *kind, *result, *lhs, *rhs)
            }
            OpCode::Select {
                result,
                cond,
                if_t,
                if_f,
            } if context.types().get_value_type(*cond).is_witness_of() => {
                self.lower_select(b, context, *result, *cond, *if_t, *if_f);
                true
            }
            OpCode::ToBits {
                result,
                value,
                endianness,
                count,
            } => self.lower_to_bits(b, context, guard, *result, *value, *endianness, *count),
            OpCode::ToRadix {
                result,
                value,
                radix,
                endianness,
                count,
            } => self.lower_to_radix(
                b,
                context,
                guard,
                *result,
                *value,
                *radix,
                *endianness,
                *count,
            ),
            // Radix normalization can introduce a pure fit check after the pure-guard phase.
            // Lower only this check with the existing rule, leaving raw arithmetic hints alone.
            OpCode::Rangecheck { value, .. }
                if guard.is_some() && !context.types().get_value_type(*value).is_witness_of() =>
            {
                super::pure_guards::LowerPureGuards::new().lower_instruction(
                    b,
                    context,
                    &OpCode::Guard {
                        condition: guard.unwrap(),
                        inner: Box::new(op.clone()),
                    },
                )
            }
            OpCode::Rangecheck { value, max_bits }
                if context.types().get_value_type(*value).is_witness_of() =>
            {
                self.lower_rangecheck(b, context, guard, *value, *max_bits);
                true
            }
            _ => false,
        }
    }

    fn lower_divmod(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        guard: Option<ValueId>,
        kind: BinaryArithOpKind,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> bool {
        let lhs_type = context.types().get_value_type(lhs);
        if !lhs_type.strip_witness().is_field() {
            return false;
        }

        let lhs_witness = lhs_type.is_witness_of();
        let rhs_witness = context.types().get_value_type(rhs).is_witness_of();
        if !lhs_witness && !rhs_witness {
            return false;
        }

        assert!(
            kind.group() == ArithGroup::Div,
            "Modulo is not defined on field elements"
        );

        if let Some(condition) = guard {
            self.lower_field_div_guarded(
                b,
                context,
                condition,
                result,
                lhs,
                rhs,
                lhs_witness,
                rhs_witness,
            );
            return true;
        }

        self.lower_field_div(b, result, lhs, rhs, lhs_witness, rhs_witness)
    }

    fn lower_field_div(
        &self,
        b: &mut HLBlockEmitter<'_>,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        lhs_witness: bool,
        rhs_witness: bool,
    ) -> bool {
        if lhs_witness && !rhs_witness {
            return false;
        }

        let lhs_pure = if lhs_witness { b.value_of(lhs) } else { lhs };
        let rhs_pure = if rhs_witness { b.value_of(rhs) } else { rhs };
        let quotient_hint = b.udiv(lhs_pure, rhs_pure);
        let quotient_hint_field = b.cast_to_field(quotient_hint);
        b.emit(OpCode::WriteWitness {
            result: Some(result),
            value: quotient_hint_field,
            pinned: false,
        });
        b.constrain(result, rhs, lhs);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_field_div_guarded(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        condition: ValueId,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        lhs_witness: bool,
        rhs_witness: bool,
    ) {
        if lhs_witness && !rhs_witness {
            b.emit(OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UDiv,
                result,
                lhs,
                rhs,
            });
            return;
        }

        let condition_type = context.types().get_value_type(condition);
        let condition_field = b.ensure_field(condition, condition_type);
        let condition_pure = if condition_type.is_witness_of() {
            b.value_of(condition_field)
        } else {
            condition_field
        };
        let lhs_pure = if lhs_witness { b.value_of(lhs) } else { lhs };
        let rhs_pure = if rhs_witness { b.value_of(rhs) } else { rhs };

        let lhs_gated_hint = b.umul(lhs_pure, condition_pure);
        let one = b.field_const(b.field().one());
        let one_minus_condition = b.usub(one, condition_pure);
        let rhs_when_active = b.umul(rhs_pure, condition_pure);
        let safe_rhs_hint = b.uadd(rhs_when_active, one_minus_condition);
        let quotient_hint = b.udiv(lhs_gated_hint, safe_rhs_hint);
        let quotient_hint_field = b.cast_to_field(quotient_hint);
        b.emit(OpCode::WriteWitness {
            result: Some(result),
            value: quotient_hint_field,
            pinned: false,
        });

        let lhs_gated = if lhs_witness && condition_type.is_witness_of() {
            let lhs_gated_witness = b.write_witness(lhs_gated_hint);
            b.constrain(lhs, condition_field, lhs_gated_witness);
            lhs_gated_witness
        } else {
            b.umul(lhs, condition_field)
        };
        b.constrain(result, rhs, lhs_gated);
    }

    fn lower_select(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        result: ValueId,
        cond: ValueId,
        if_t: ValueId,
        if_f: ValueId,
    ) {
        let l_type = context.types().get_value_type(if_t);
        let r_type = context.types().get_value_type(if_f);
        let l_field = if l_type.strip_witness().is_field() {
            if_t
        } else {
            b.cast_to_field(if_t)
        };
        let r_field = if r_type.strip_witness().is_field() {
            if_f
        } else {
            b.cast_to_field(if_f)
        };

        let l_sub_r = b.usub(l_field, r_field);
        let cond_field = b.ensure_field(cond, context.types().get_value_type(cond));
        let cond_times_diff = b.umul(l_sub_r, cond_field);
        let result_type = context.types().get_value_type(result);
        if result_type.strip_witness().is_field() {
            b.emit(OpCode::BinaryArithOp {
                kind: BinaryArithOpKind::UAdd,
                result,
                lhs: cond_times_diff,
                rhs: r_field,
            });
        } else {
            let selected = b.uadd(cond_times_diff, r_field);
            b.emit(OpCode::Cast {
                result,
                value: selected,
                target: cast_target_for_integer_type(result_type),
            });
        }
    }

    /// Lower the bit-decomposition builtin. The builtin is designed to provide a raw decomposition,
    /// so this intentionally adds no canonicity check. That check is provided in unconstrained Noir
    /// code by the user-facing `to_le_bits`/`to_be_bits` wrappers.
    ///
    /// A `count` past the bits of a field element decomposes the element into its own bits and
    /// zero-extends them, as the pure decomposition does.
    fn lower_to_bits(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        guard: Option<ValueId>,
        result: ValueId,
        value: ValueId,
        endianness: Endianness,
        count: usize,
    ) -> bool {
        if !context.types().get_value_type(value).is_witness_of() {
            return false;
        }
        // The bits the element has. Any others asked for are zero, and take no witness.
        let digits = count.min(b.field().field_bit_size() as usize);

        // Compute the decomposition in witgen, then bind each hinted bit to a fresh circuit
        // witness. WitnessWriteToFresh removes this hint chain from the R1CS pipeline later.
        let pure_value = b.value_of(value);
        let hint = b.to_bits(pure_value, endianness, digits);
        let mut witnesses = vec![ValueId(0); digits];

        let guard_field = guard
            .map(|condition| b.ensure_field(condition, context.types().get_value_type(condition)));
        let flag = guard_field.unwrap_or_else(|| b.field_const(b.field().one()));
        let rangecheck_type = LookupTarget::Rangecheck(1);
        let two = b.field_const(b.field().constant(2));
        let mut recomposed = b.field_const(b.field().zero());

        // Horner evaluation must visit the most-significant output bit first. The output array
        // itself retains the endianness requested by the source program.
        let visit_order: Box<dyn Iterator<Item = usize>> = match endianness {
            Endianness::Little => Box::new((0..digits).rev()),
            Endianness::Big => Box::new(0..digits),
        };
        for i in visit_order {
            let idx = b.int_const(IntBits::from_u128(32, i as u128));
            let bit = b.array_get(hint, idx);
            let bit_field = b.cast_to_field(bit);
            let bit_witness = b.write_witness(bit_field);
            b.lookup_rngchk(rangecheck_type, bit_witness, flag);
            let shifted = b.umul(recomposed, two);
            recomposed = b.uadd(shifted, bit_witness);
            witnesses[i] = bit_witness;
        }

        // Bind the decomposition to the input. Under a guard, the equality and one-bit lookups
        // are active only when the guarded operation executes.
        if let Some(flag) = guard_field {
            let diff = b.usub(recomposed, value);
            let zero = b.field_const(b.field().zero());
            b.constrain(diff, flag, zero);
        } else {
            let one = b.field_const(b.field().one());
            b.constrain(recomposed, one, value);
        }

        let bit_elems = witnesses
            .into_iter()
            .map(|bit| b.cast_to(CastTarget::Int(1), bit))
            .collect();
        let bit_elems = zero_extend_digits(b, bit_elems, 1, count, endianness);
        b.emit(OpCode::MkSeq {
            result,
            elems: bit_elems,
            seq_type: SequenceTargetType::Array(count),
            elem_type: Type::witness_of(Type::int(1)),
        });
        true
    }

    /// Lower the radix-decomposition builtin. Like `lower_to_bits`, this is designed to provide a
    /// raw decomposition with no canonicity check; unconstrained Noir code in the user-facing
    /// `to_le_bytes`/`to_be_bytes` wrappers provides that check. A `count` past the bytes of a
    /// field element zero-extends its own bytes too.
    fn lower_to_radix(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        guard: Option<ValueId>,
        result: ValueId,
        value: ValueId,
        radix: Radix<ValueId>,
        endianness: Endianness,
        count: usize,
    ) -> bool {
        let radix = match radix {
            Radix::Dyn(rv) => {
                let const_256 = b.int_const(IntBits::from_u128(32, 256));
                if let Some(condition) = guard {
                    b.emit(OpCode::Guard {
                        condition,
                        inner: Box::new(OpCode::AssertCmp {
                            kind: CmpKind::Eq,
                            lhs: rv,
                            rhs: const_256,
                        }),
                    });
                } else {
                    b.assert_eq(rv, const_256);
                }
                Radix::Bytes
            }
            Radix::Bytes if !context.types().get_value_type(value).is_witness_of() => {
                return false;
            }
            Radix::Bytes => Radix::Bytes,
        };

        if !context.types().get_value_type(value).is_witness_of() {
            let decomposition = OpCode::ToRadix {
                result,
                value,
                radix,
                endianness,
                count,
            };
            let decomposition = match guard {
                Some(condition) => OpCode::Guard {
                    condition,
                    inner: Box::new(decomposition),
                },
                None => decomposition,
            };
            // The assertion above establishes radix 256, so each digit contributes exactly eight
            // bits. This is the source conversion, before any raw witness hint is emitted.
            super::pure_decompositions::emit_fit_check(
                b,
                context,
                guard,
                value,
                count.saturating_mul(8),
            );
            b.emit(decomposition);
            return true;
        }

        // The bytes the element occupies, the top one possibly in part. Any others asked for are
        // zero, and take no witness.
        let digits = count.min((b.field().field_bit_size() as usize).div_ceil(8));
        let padding = count - digits;

        let pure_value = b.value_of(value);
        let hint = b.to_radix(pure_value, radix, endianness, digits);
        let no_sum = b.field_const(b.field().zero());
        let guard_field = guard
            .map(|condition| b.ensure_field(condition, context.types().get_value_type(condition)));
        let flag = guard_field.unwrap_or_else(|| b.field_const(b.field().one()));

        // `radix` is always `Bytes` here: a dynamic radix was asserted `== 256` and normalized to
        // `Bytes` above, so each digit is a static 8-bit rangecheck. No `DynRangecheck` is emitted.
        let radix_val = b.field_const(b.field().constant(256));
        let rangecheck_type = LookupTarget::Rangecheck(8);

        // Each byte is taken most significant first, so the sum ends as the integer they spell.
        let take_byte = |b: &mut HLBlockEmitter<'_>, idx: ValueId, sum: ValueId| {
            let byte = b.array_get(hint, idx);
            let byte_field = b.cast_to_field(byte);
            let byte_wit = b.write_witness(byte_field);
            b.lookup_rngchk(rangecheck_type, byte_wit, flag);
            let shift_prev_res = b.umul(sum, radix_val);
            (byte_wit, b.uadd(shift_prev_res, byte_wit))
        };

        // Where a byte of the hint goes in the output: past the zeroes, which come first when the
        // most significant byte does.
        let shift = match endianness {
            Endianness::Big if padding > 0 => {
                Some(b.int_const(IntBits::from_u128(32, padding as u128)))
            }
            _ => None,
        };
        let place = |b: &mut HLBlockEmitter<'_>, idx: ValueId| match shift {
            Some(shift) => b.uadd(idx, shift),
            None => idx,
        };

        // The sum of the bytes, and the instruction that binds `result` to them.
        let (sum, binding) = if digits >= MIN_LOOPED_RUN {
            // The first byte is taken before the loop, so the sum enters it already a witness: a
            // zero cast to a witness would leave a zero term in the recomposition. The array starts
            // witness-typed for the same reason, so entering the loop converts nothing. It starts
            // as zeroes, which is what the bytes past the element's own stay.
            let (first, next) = match endianness {
                Endianness::Little => (digits - 1, digits - 2),
                Endianness::Big => (0, 1),
            };
            let first = b.int_const(IntBits::from_u128(32, first as u128));
            let next = b.int_const(IntBits::from_u128(32, next as u128));
            let (first_byte, first_sum) = take_byte(b, first, no_sum);

            let byte_type = Type::witness_of(Type::int(8));
            let bytes_type = byte_type.clone().array_of(count);
            let zero = b.int_const(IntBits::zero(8));
            let zero = b.cast_to_witness_of(zero);
            let no_bytes = b.mk_repeated(zero, SequenceTargetType::Array(count), count, byte_type);
            let first_byte = b.cast_to(CastTarget::Int(8), first_byte);
            let first_place = place(b, first);
            let bytes = b.array_set(no_bytes, first_place, first_byte);

            let results = b.build_counted_loop(
                digits - 1,
                vec![
                    (first_sum, Type::witness_of(Type::field())),
                    (bytes, bytes_type),
                ],
                |b, k, state| {
                    let idx = match endianness {
                        Endianness::Little => b.usub(next, k),
                        Endianness::Big => b.uadd(next, k),
                    };
                    let (byte_wit, sum) = take_byte(b, idx, state[0]);
                    let byte = b.cast_to(CastTarget::Int(8), byte_wit);
                    let place = place(b, idx);
                    vec![sum, b.array_set(state[1], place, byte)]
                },
            );
            let binding = OpCode::Cast {
                result,
                value: results[1],
                target: CastTarget::Nop,
            };
            (results[0], binding)
        } else {
            // Padding takes as many bytes as the element occupies, and every field's element
            // occupies at least `MIN_LOOPED_RUN`, so a padded decomposition is looped.
            assert_eq!(
                padding, 0,
                "A byte decomposition padded past the element is too short to loop"
            );
            let visit_order: Box<dyn Iterator<Item = usize>> = match endianness {
                Endianness::Little => Box::new((0..digits).rev()),
                Endianness::Big => Box::new(0..digits),
            };
            let mut witnesses = vec![ValueId(0); digits];
            let mut sum = no_sum;
            for i in visit_order {
                let idx = b.int_const(IntBits::from_u128(32, i as u128));
                (witnesses[i], sum) = take_byte(b, idx, sum);
            }
            let elems = witnesses
                .iter()
                .map(|&w| b.cast_to(CastTarget::Int(8), w))
                .collect();
            let binding = OpCode::MkSeq {
                result,
                elems,
                seq_type: SequenceTargetType::Array(count),
                elem_type: Type::witness_of(Type::int(8)),
            };
            (sum, binding)
        };

        if let Some(flag) = guard_field {
            let diff = b.usub(sum, value);
            let zero = b.field_const(b.field().zero());
            b.constrain(diff, flag, zero);
        } else {
            let constrain_one = b.field_const(b.field().one());
            b.constrain(sum, constrain_one, value);
        }
        b.emit(binding);
        true
    }

    fn lower_rangecheck(
        &self,
        b: &mut HLBlockEmitter<'_>,
        context: &LoweringContext<'_>,
        guard: Option<ValueId>,
        value: ValueId,
        max_bits: usize,
    ) {
        let value_field = b.ensure_field(value, context.types().get_value_type(value));
        let flag = guard
            .map(|condition| b.ensure_field(condition, context.types().get_value_type(condition)))
            .unwrap_or_else(|| b.field_const(b.field().one()));

        if max_bits == 0 {
            let zero = b.field_const(b.field().zero());
            b.constrain(flag, value_field, zero);
            return;
        }

        let max_bits: u8 = max_bits
            .try_into()
            .expect("rangecheck width must fit in LookupTarget::Rangecheck");
        b.lookup_rngchk(LookupTarget::Rangecheck(max_bits), value_field, flag);
    }
}

fn cast_target_for_integer_type(ty: &Type) -> CastTarget {
    match ty.strip_witness().expr {
        // A `CastTarget` is a raw-bits conversion, so there is one target per width and no sign to
        // choose: `TypeExpr::Int(n)` says only "an n-bit integer", and `CastTarget::Int(n)` says
        // only "reinterpret at n bits". Sign extension is the separate `SExt` opcode.
        TypeExpr::Int(bits) => CastTarget::Int(bits),
        other => ice!("expected integer type, got {:?}", other),
    }
}

#[cfg(test)]
mod tests {
    use mavros_artifacts::{Bn254, FieldConfig, Goldilocks, InputValueOrdered, MavrosField};

    use super::*;
    use crate::{
        compiler::{
            pass_manager::{AnalysisStore, Pass},
            passes::instruction_lowering::InstructionLowering,
            ssa::{
                SourceLocation, Terminator,
                hlssa::{Constant, HLSSA, builder::HLSSABuilder},
            },
        },
        forgery::{accepts_the_forgery, forge_radix_byte_hints},
    };

    /// Each byte of a witnessed `to_radix` long enough to be decomposed in a loop is held to a byte,
    /// guarded or not. Moving 256 from a byte to the one below it keeps the sum, so only the lower
    /// byte's check refuses it. The top byte has no byte above it, so it is written as the element
    /// that makes the sum 1 with every other byte zero, which only the top byte's check refuses.
    #[test]
    fn every_byte_of_a_looped_radix_decomposition_is_held_to_a_byte() {
        for endianness in [Endianness::Little, Endianness::Big] {
            for count in [MIN_LOOPED_RUN, 8] {
                for guarded in [false, true] {
                    check_every_radix_byte_is_held_to_a_byte::<Bn254>(
                        FieldConfig::bn254(),
                        endianness,
                        count,
                        guarded,
                    );
                    check_every_radix_byte_is_held_to_a_byte::<Goldilocks>(
                        FieldConfig::goldilocks(),
                        endianness,
                        count,
                        guarded,
                    );
                }
            }
        }
    }

    fn check_every_radix_byte_is_held_to_a_byte<F: MavrosField>(
        field: FieldConfig,
        endianness: Endianness,
        count: usize,
        guarded: bool,
    ) {
        let mut ssa = HLSSA::with_main(field, "main".to_string());
        let main_id = ssa.get_unique_entrypoint_id();
        let bytes = ssa.fresh_value();

        // The bytes are not returned: a return is bound to its value as the VM computes it, which
        // would refuse a forged byte before the byte's check could.
        HLSSABuilder::new(&mut ssa).modify_function(main_id, |b| {
            let location = SourceLocation::synthetic("to_radix");
            let entry = b.function.get_entry_id();
            let decomposition = |x| OpCode::ToRadix {
                result: bytes,
                value: x,
                radix: Radix::Bytes,
                endianness,
                count,
            };
            if !guarded {
                let mut e = b.block(entry).with_source_location(location);
                let x = e.add_parameter(Type::field());
                e.emit(decomposition(x));
                e.terminate_return(vec![]);
                return;
            }
            // A guarded decomposition is one under a witnessed branch, which untaint guards.
            let (taken, after) = (b.function.add_block(), b.function.add_block());
            let x = {
                let mut e = b.block(entry).with_source_location(location.clone());
                let x = e.add_parameter(Type::field());
                let condition = e.add_parameter(Type::bool());
                e.terminate_jmp_if(condition, taken, after);
                x
            };
            {
                let mut e = b.block(taken).with_source_location(location.clone());
                e.emit(decomposition(x));
                e.terminate_jmp(after, vec![]);
            }
            b.block(after)
                .with_source_location(location)
                .terminate_return(vec![]);
        });

        let index = |place: usize| match endianness {
            Endianness::Little => place,
            Endianness::Big => count - 1 - place,
        };
        // Whether `value`'s decomposition accepts the bytes `forged`, each named by its place.
        let accepts = |value: crate::compiler::Field,
                       forged: &[(usize, crate::compiler::Field)]| {
            let mut table = vec![field.zero(); count];
            for &(place, byte) in forged {
                table[index(place)] = byte;
            }
            let mut inputs = vec![InputValueOrdered::Field(F::from_element(value))];
            if guarded {
                inputs.push(InputValueOrdered::Field(F::ONE));
            }
            accepts_the_forgery::<F>(ssa.clone(), &inputs, |ssa| {
                forge_radix_byte_hints(ssa, &table)
            })
        };
        let constant = |byte: u64| field.constant(byte);
        let at = format!("{:?} {endianness:?} count {count} guarded {guarded}", F::ID);

        for place in 0..count - 1 {
            let value = field.two_pow(8 * (place + 1));
            assert!(
                accepts(value, &[(place + 1, constant(1))]),
                "{at}: the honest bytes of 2^{}, written as elements, are refused",
                8 * (place + 1)
            );
            assert!(
                !accepts(value, &[(place, constant(256))]),
                "{at}: 2^{} is accepted with a byte of 256 at place {place}",
                8 * (place + 1)
            );
        }

        let top = field
            .two_pow(8 * (count - 1))
            .inverse()
            .expect("a power of two is invertible");
        assert!(
            accepts(constant(1), &[(0, constant(1))]),
            "{at}: the honest bytes of 1 are refused"
        );
        assert!(
            !accepts(constant(1), &[(count - 1, top)]),
            "{at}: 1 is accepted with its top byte as 256^-{}",
            count - 1
        );
    }

    fn lowered_to_bits(guarded: bool, endianness: Endianness) -> (HLSSA, ValueId) {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let value = ssa.fresh_value();
        let condition = guarded.then(|| ssa.fresh_value());
        let result = ssa.fresh_value();
        let function = ssa.get_unique_entrypoint_mut();
        function.add_return_type(Type::witness_of(Type::int(1)).array_of(3));
        let entry = function.get_entry_mut();
        entry.push_parameter(value, Type::witness_of(Type::field()));
        if let Some(condition) = condition {
            entry.push_parameter(condition, Type::witness_of(Type::int(1)));
        }
        let to_bits = OpCode::ToBits {
            result,
            value,
            endianness,
            count: 3,
        };
        entry.push_test_instruction(if let Some(condition) = condition {
            OpCode::Guard {
                condition,
                inner: Box::new(to_bits),
            }
        } else {
            to_bits
        });
        entry.set_terminator(Terminator::Return(vec![result]));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        (ssa, result)
    }

    fn assert_constrained_bit_decomposition(ssa: &HLSSA, result: ValueId) {
        let instructions: Vec<_> = ssa
            .get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .collect();
        assert_eq!(
            instructions
                .iter()
                .filter(|op| matches!(op, OpCode::ToBits { .. }))
                .count(),
            1,
            "the pure witgen hint must remain"
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|op| matches!(op, OpCode::WriteWitness { .. }))
                .count(),
            3
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|op| matches!(
                    op,
                    OpCode::Lookup {
                        target: LookupTarget::Rangecheck(1),
                        ..
                    }
                ))
                .count(),
            3
        );
        assert_eq!(
            instructions
                .iter()
                .filter(|op| matches!(op, OpCode::Constrain { .. }))
                .count(),
            1
        );
        assert!(instructions.iter().any(|op| matches!(
            op,
            OpCode::MkSeq {
                result: r,
                elems,
                seq_type: SequenceTargetType::Array(3),
                elem_type,
            } if *r == result && elems.len() == 3 && *elem_type == Type::witness_of(Type::int(1))
        )));
    }

    #[test]
    fn witnessed_to_bits_is_lowered_to_constrained_bit_witnesses() {
        let (ssa, result) = lowered_to_bits(false, Endianness::Little);
        assert_constrained_bit_decomposition(&ssa, result);
    }

    #[test]
    fn witnessed_big_endian_to_bits_keeps_big_endian_witgen_hint() {
        let (ssa, result) = lowered_to_bits(false, Endianness::Big);
        assert_constrained_bit_decomposition(&ssa, result);
        assert!(
            ssa.get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .any(|op| matches!(
                    op,
                    OpCode::ToBits {
                        endianness: Endianness::Big,
                        ..
                    }
                ))
        );
    }

    #[test]
    fn guarded_witnessed_to_bits_keeps_its_constraints() {
        let (ssa, result) = lowered_to_bits(true, Endianness::Little);
        assert_constrained_bit_decomposition(&ssa, result);
        assert!(
            ssa.get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .all(|op| !matches!(op, OpCode::Guard { .. }))
        );
    }

    /// The lowered decomposition of a witnessed Goldilocks element into `count` bits or bytes.
    fn lowered_on_goldilocks(
        bytes: bool,
        endianness: Endianness,
        count: usize,
    ) -> (HLSSA, ValueId) {
        let mut ssa = HLSSA::with_main(FieldConfig::goldilocks(), "main".to_string());
        let value = ssa.fresh_value();
        let result = ssa.fresh_value();
        let digit = Type::int(if bytes { 8 } else { 1 });
        let function = ssa.get_unique_entrypoint_mut();
        function.add_return_type(Type::witness_of(digit).array_of(count));
        let entry = function.get_entry_mut();
        entry.push_parameter(value, Type::witness_of(Type::field()));
        entry.push_test_instruction(if bytes {
            OpCode::ToRadix {
                result,
                value,
                radix: Radix::Bytes,
                endianness,
                count,
            }
        } else {
            OpCode::ToBits {
                result,
                value,
                endianness,
                count,
            }
        });
        entry.set_terminator(Terminator::Return(vec![result]));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        (ssa, result)
    }

    /// A decomposition into more bits than a Goldilocks element has witnesses the element's own
    /// 64, and fills the significant end of the output with one constant zero.
    #[test]
    fn bits_past_the_element_are_constant_zeroes() {
        let (count, own) = (70, 64);
        for endianness in [Endianness::Little, Endianness::Big] {
            let (ssa, result) = lowered_on_goldilocks(false, endianness, count);
            let instructions: Vec<_> = ssa
                .get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .collect();

            let written = instructions
                .iter()
                .filter(|op| matches!(op, OpCode::WriteWitness { .. }))
                .count();
            let checked = instructions
                .iter()
                .filter(|op| matches!(op, OpCode::Lookup { .. }))
                .count();
            assert_eq!((written, checked), (own, own), "{endianness:?}");
            assert!(
                instructions
                    .iter()
                    .any(|op| matches!(op, OpCode::ToBits { count, .. } if *count == own)),
                "{endianness:?}: the hint is the element's own bits"
            );

            let elems = instructions
                .iter()
                .find_map(|op| match op {
                    OpCode::MkSeq {
                        result: r, elems, ..
                    } if *r == result => Some(elems),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{endianness:?}: no output array"));
            assert_eq!(elems.len(), count, "{endianness:?}");
            let (padding, digits) = match endianness {
                Endianness::Little => (&elems[own..], &elems[..own]),
                Endianness::Big => (&elems[..count - own], &elems[count - own..]),
            };
            let zero = padding[0];
            assert!(padding.iter().all(|elem| *elem == zero), "{endianness:?}");
            assert!(!digits.contains(&zero), "{endianness:?}");
            let lifted = instructions
                .iter()
                .find_map(|op| match op {
                    OpCode::Cast {
                        result: r,
                        value,
                        target: CastTarget::WitnessOf,
                    } if *r == zero => Some(*value),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{endianness:?}: the padding is not a lifted constant"));
            assert!(
                matches!(
                    ssa.get_const(lifted).as_deref(),
                    Some(Constant::Int(pattern)) if pattern.is_zero()
                ),
                "{endianness:?}"
            );
        }
    }

    /// A decomposition into no more bits than the element has is all witnesses, with no padding.
    #[test]
    fn bits_within_the_element_get_no_padding() {
        let count = 64;
        let (ssa, result) = lowered_on_goldilocks(false, Endianness::Little, count);
        let instructions: Vec<_> = ssa
            .get_unique_entrypoint()
            .get_entry()
            .get_instructions()
            .collect();
        let written = instructions
            .iter()
            .filter(|op| matches!(op, OpCode::WriteWitness { .. }))
            .count();
        assert_eq!(written, count);
        assert!(instructions.iter().all(|op| !matches!(
            op,
            OpCode::Cast {
                target: CastTarget::WitnessOf,
                ..
            }
        )));
        assert!(instructions.iter().any(|op| matches!(
            op,
            OpCode::MkSeq { result: r, elems, .. } if *r == result && elems.len() == count
        )));
    }

    /// A decomposition into more bytes than a Goldilocks element has hints the element's own 8,
    /// and writes them into an output that starts as `count` zeroes.
    #[test]
    fn bytes_past_the_element_stay_the_zeroes_the_output_starts_as() {
        let (count, own) = (12, 8);
        for endianness in [Endianness::Little, Endianness::Big] {
            let (ssa, _) = lowered_on_goldilocks(true, endianness, count);
            let instructions: Vec<_> = ssa
                .get_unique_entrypoint()
                .get_entry()
                .get_instructions()
                .collect();
            assert!(
                instructions
                    .iter()
                    .any(|op| matches!(op, OpCode::ToRadix { count, .. } if *count == own)),
                "{endianness:?}: the hint is the element's own bytes"
            );
            let element = instructions
                .iter()
                .find_map(|op| match op {
                    OpCode::MkRepeated {
                        element, count: c, ..
                    } if *c == count => Some(*element),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{endianness:?}: no output of {count} bytes"));
            let lifted = instructions
                .iter()
                .find_map(|op| match op {
                    OpCode::Cast {
                        result: r,
                        value,
                        target: CastTarget::WitnessOf,
                    } if *r == element => Some(*value),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("{endianness:?}: the output starts unlifted"));
            assert!(
                matches!(
                    ssa.get_const(lifted).as_deref(),
                    Some(Constant::Int(pattern)) if pattern.is_zero()
                ),
                "{endianness:?}"
            );
        }
    }
}
