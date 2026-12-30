use mavros_artifacts::FieldConfig;
use mavros_int_semantics::IntBits;

use super::globals::Globals;
use super::limb_config::LimbConfig;
use super::types::{flat_limbs, int_width, limb_types, limb_widths, limbs_of, single};
use crate::collections::HashMap;
use crate::compiler::{
    Field,
    analysis::{
        types::{FunctionTypeInfo, TypeInfo},
        value_range_analysis::field_modulus,
    },
    ssa::{
        BlockId, FunctionId, Terminator, ValueId,
        builder::BlockEditor,
        hlssa::{
            BinaryArithOpKind, CastTarget, Constant, HLSSA, LocatedOpCode, OpCode, Type,
            builder::{HLBlockEmitter, HLEmitter},
        },
    },
    util::field_constant,
};

use chain::{CarryOut, chained};
use combination::Combination;
use division::{Answer, Division};
use lower::unguarded;
use modular_expression::modular_expression;
use shift::shifted;
use sign::SignedProduct;

mod cast;
mod chain;
mod combination;
mod deferred;
mod division;
mod gadgets;
mod identity;
mod lower;
mod modular_expression;
mod product;
mod shape;
mod shift;
mod sign;
mod spread;
mod terms;

use deferred::DeferredValue;
pub(super) use division::divided;
pub(super) use identity::{IdentityShape, LimbLayout};
pub(super) use modular_expression::ModularExpression;
#[cfg(test)]
pub(super) use product::division_carries;
pub(super) use product::multiplied;
pub(super) use shape::DefermentInfo;
/// One instruction's worth of rewriting, plus the minting the gadgets need.
struct Rewriter<'a, 'e> {
    emitter: &'a mut HLBlockEmitter<'e>,
    value_map: &'a HashMap<ValueId, Vec<ValueId>>,
    types: &'a FunctionTypeInfo,

    limb_config: &'a LimbConfig,

    /// The decompositions already emitted in this block, by value and width.
    decomposed: &'a mut HashMap<(ValueId, usize), Vec<ValueId>>,

    /// The top bits already cut out of a witnessed limb in this block, by limb and width.
    signs: &'a mut HashMap<(ValueId, usize), ValueId>,

    /// The divisions already built in this block, as their quotient and remainder, by dividend,
    /// divisor, guard and reading.
    divisions: &'a mut HashMap<Division, (Answer, Answer)>,

    /// The limbs a pure integer was recombined from, where it was read from a sequence or stripped
    /// from a witness in this block, keyed by the read's or the strip's result.
    ///
    /// A user that wants the limbs back, as the field image a witness-indexed lookup moves through
    /// does, takes these, so what was just joined is not split again. The split uses a logical
    /// right shift (except at offset zero) and a narrowing per limb at the value's full width,
    /// undoing the recombination the read or strip just performed.
    read_limbs: &'a mut HashMap<ValueId, Vec<ValueId>>,

    /// The values this function's rewrite has minted whose pattern is known at compile time but
    /// that are not constants themselves, by value.
    known: &'a mut HashMap<ValueId, IntBits>,

    /// Where each global's slots moved to.
    globals: &'a Globals,

    /// Information anaylsed regarding deferent of normalising integers.
    deferment_info: &'a DefermentInfo,

    /// How each deferred value is held: its limbs as field elements, and its pure value.
    combinations: &'a mut HashMap<ValueId, DeferredValue>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rewrite_function(
    ssa: &mut HLSSA,
    fid: FunctionId,
    reachable: &[BlockId],
    value_map: &HashMap<ValueId, Vec<ValueId>>,
    type_info: &TypeInfo,
    limb_config: &LimbConfig,
    globals: &Globals,
    shapes: &DefermentInfo,
) {
    let mut function = ssa.take_function(fid);
    let fti = type_info.get_function(fid);

    let old_returns = function.take_returns();
    for ty in old_returns {
        for limb in limb_types(&ty, limb_config) {
            function.add_return_type(limb);
        }
    }

    let mut known = HashMap::default();
    let mut combinations = HashMap::default();
    for bid in reachable {
        let block = function.get_block_mut(*bid);

        let old_params = block.take_parameters();
        let mut new_params = Vec::new();
        for (pid, ty) in old_params {
            let ids = limbs_of(value_map, pid);
            let types = limb_types(&ty, limb_config);
            debug_assert_eq!(ids.len(), types.len());
            for (id, ty) in ids.into_iter().zip(types) {
                new_params.push((id, ty));
            }
        }
        block.put_parameters(new_params);

        let old_instructions = block.take_instructions();
        let old_terminator = block
            .take_terminator()
            .unwrap_or_else(|| ice!("a reachable block reached the representation unterminated"));

        let mut current = *bid;
        let mut decomposed = HashMap::default();
        let mut signs = HashMap::default();
        let mut divisions = HashMap::default();
        let mut read_limbs = HashMap::default();
        for instr in &old_instructions {
            let mut emitter = BlockEditor::new(&mut function, ssa, current)
                .with_source_location(instr.location().clone());
            let mut rewriter = Rewriter {
                emitter: &mut emitter,
                value_map,
                types: fti,
                limb_config,
                decomposed: &mut decomposed,
                signs: &mut signs,
                divisions: &mut divisions,
                read_limbs: &mut read_limbs,
                known: &mut known,
                globals,
                deferment_info: shapes,
                combinations: &mut combinations,
            };
            rewriter.lower(instr.as_ref());
            current = emitter.block_id();
        }

        let terminator = match old_terminator {
            Terminator::Jmp(dest, args) => Terminator::Jmp(dest, flat_limbs(value_map, &args)),
            Terminator::JmpIf(cond, t, f) => Terminator::JmpIf(single(value_map, cond), t, f),
            Terminator::Return(values) => Terminator::Return(flat_limbs(value_map, &values)),
        };
        function.get_block_mut(current).set_terminator(terminator);
    }

    ssa.put_function(fid, function);
}

impl<'a, 'e> Rewriter<'a, 'e> {
    fn limb_config(&self) -> &'a LimbConfig {
        self.limb_config
    }

    fn limb_bits(&self) -> usize {
        self.limb_config().limb_bits()
    }

    fn field(&self) -> FieldConfig {
        self.limb_config().field()
    }

    fn injective_bits(&self) -> usize {
        self.limb_config().injective_bits()
    }

    fn limbs(&self, value: ValueId) -> Vec<ValueId> {
        limbs_of(self.value_map, value)
    }

    /// The limbs of an operand, splitting a **pure** one the plan never saw.
    ///
    /// `check_widths` makes both operands of a non-shift the same width, and a mixed pure/witness
    /// pair is legal, so one witnessed operand is sufficient to require a witness lowering. A
    /// constant is split at compile time, so its limbs are constants too. A pure value that a
    /// sequence read or a witness strip in this block recombined hands back the limbs it was
    /// recombined from.
    fn operand_limbs(&mut self, value: ValueId, expected: usize) -> Vec<ValueId> {
        let mapped = self.limbs(value);
        if mapped.len() == expected {
            return mapped;
        }
        if let Some(limbs) = self.read_limbs.get(&value)
            && limbs.len() == expected
        {
            return limbs.clone();
        }
        assert_eq!(
            mapped.len(),
            1,
            "ICE: an operand of {} limbs met one of {expected}",
            mapped.len()
        );

        let bits = self
            .types
            .get_value_type(value)
            .int_width()
            .unwrap_or_else(|| ice!("a non-integer operand met a wide witnessed integer"));
        let widths = limb_widths(bits, self.limb_bits());
        assert_eq!(
            widths.len(),
            expected,
            "ICE: an int{bits} operand met a value of {expected} limbs"
        );

        let constant = self.known(value);
        widths
            .into_iter()
            .enumerate()
            .map(|(index, width)| match &constant {
                Some(pattern) => self.int_const(pattern.bit_range(index * self.limb_bits(), width)),
                None => {
                    let shifted = self.shifted_down(value, bits, index * self.limb_bits());
                    self.cast(shifted, CastTarget::Int(width))
                }
            })
            .collect()
    }

    /// The limbs of one operation's two operands, which are the same length by construction.
    fn operand_pair(&mut self, lhs: ValueId, rhs: ValueId) -> Vec<(ValueId, ValueId)> {
        let expected = self.limbs(lhs).len().max(self.limbs(rhs).len());
        let lhs = self.operand_limbs(lhs, expected);
        let rhs = self.operand_limbs(rhs, expected);
        lhs.into_iter().zip(rhs).collect()
    }

    fn one(&self, value: ValueId) -> ValueId {
        single(self.value_map, value)
    }

    /// The guard's condition, as its one limb, and the operation it wraps, or no condition and `op`
    /// itself where there is no guard.
    fn split_guard<'o>(&self, op: &'o OpCode) -> (Option<ValueId>, &'o OpCode) {
        match op {
            OpCode::Guard { condition, inner } => (Some(self.one(*condition)), inner.as_ref()),
            other => (None, other),
        }
    }

    /// The declared width of a witnessed integer this pass represents as limbs.
    fn wide_width(&self, value: ValueId) -> Option<usize> {
        self.limb_config()
            .wide_width(self.types.get_value_type(value))
    }

    /// The declared width of an integer operand.
    fn width_of(&self, value: ValueId) -> usize {
        int_width(self.types.get_value_type(value))
    }

    fn ssa(&self) -> &HLSSA {
        self.emitter.ssa
    }

    fn fresh(&self) -> ValueId {
        self.ssa().fresh_value()
    }

    fn push(&mut self, op: OpCode) {
        if let OpCode::Cast {
            result,
            value,
            target,
        } = &op
            && let Some(pattern) = self.known(*value)
        {
            let pattern = match target {
                CastTarget::WitnessOf | CastTarget::ValueOf | CastTarget::Nop => Some(pattern),
                CastTarget::Int(bits) | CastTarget::IntUnchecked(bits) => Some(pattern.cast(*bits)),
                CastTarget::Field => field_constant(self.field(), &pattern).map(|_| pattern),
                _ => None,
            };
            if let Some(pattern) = pattern {
                self.known.insert(*result, pattern);
            }
        }
        self.emitter.emit_instruction(op);
    }

    /// The pattern of an integer known at compile time: a constant, or a value minted from one
    /// through casts that keep or cut its pattern.
    fn known(&self, value: ValueId) -> Option<IntBits> {
        match self.ssa().get_const(value).as_deref() {
            Some(Constant::Int(pattern)) => Some(pattern.clone()),
            Some(_) => None,
            None => self.known.get(&value).cloned(),
        }
    }

    fn cast(&mut self, value: ValueId, target: CastTarget) -> ValueId {
        let result = self.fresh();
        self.push(OpCode::Cast {
            result,
            value,
            target,
        });
        result
    }

    /// A field element read as an integer of `width` with no bit window in front of it, which the
    /// caller bounds where the element is witnessed.
    fn relabel(&mut self, value: ValueId, width: usize) -> ValueId {
        self.cast(value, CastTarget::IntUnchecked(width))
    }

    /// `value >> offset` on the pure side.
    ///
    /// Up to the injective width it is a division by `2^offset`: `Simplifier` turns a shift by a
    /// constant there into a `BitRange`, and it runs after the rule that lowers `BitRange`, so the
    /// window would reach codegen and be refused.
    ///
    /// Past that width it is a shift, which the simplifier leaves alone. Wasm emits it inline,
    /// where a division calls a runtime helper per limb and, at 16384 bits, makes the function too
    /// large to compile.
    fn shifted_down(&mut self, value: ValueId, bits: usize, offset: usize) -> ValueId {
        if offset == 0 {
            return value;
        }
        if bits > self.injective_bits() {
            let amount = self.int_const(IntBits::from_u128(bits, offset as u128));
            return self.bin(BinaryArithOpKind::UShr, value, amount);
        }
        let divisor = self.two_pow_const(bits, offset);
        self.bin(BinaryArithOpKind::UDiv, value, divisor)
    }

    /// `for index in 0..count { state = body(index, state) }`, as the emitter's counted loop, with
    /// a `u32` index, returning the state it exits with. Emission continues in the loop's exit
    /// block.
    fn counted_loop(
        &mut self,
        count: usize,
        state: Vec<(ValueId, Type)>,
        body: impl FnOnce(&mut Rewriter<'_, 'e>, ValueId, &[ValueId]) -> Vec<ValueId>,
    ) -> Vec<ValueId> {
        let Rewriter {
            emitter,
            value_map,
            types,
            limb_config,
            decomposed,
            signs,
            divisions,
            read_limbs,
            known,
            globals,
            deferment_info,
            combinations,
        } = self;
        emitter.build_counted_loop(count, state, |emitter, index, state| {
            let mut rewriter = Rewriter {
                emitter,
                value_map,
                types,
                limb_config,
                decomposed,
                signs,
                divisions,
                read_limbs,
                known,
                globals,
                deferment_info,
                combinations,
            };
            body(&mut rewriter, index, state)
        })
    }

    /// `op`, under `guard` where there is one.
    fn push_guarded(&mut self, guard: Option<ValueId>, op: OpCode) {
        match guard {
            Some(condition) => self.push(OpCode::Guard {
                condition,
                inner: Box::new(op),
            }),
            None => self.push(op),
        }
    }

    fn is_witness(&self, value: ValueId) -> bool {
        self.types.get_value_type(value).is_witness_of()
    }

    fn field_const(&self, value: Field) -> ValueId {
        self.ssa().add_const(Constant::Field(value))
    }

    /// A limb's pattern as a field constant.
    fn limb_const(&self, pattern: &IntBits) -> ValueId {
        self.field_const(
            field_constant(self.field(), pattern)
                .unwrap_or_else(|| ice!("a limb's pattern {pattern:?} is wider than the field")),
        )
    }

    /// `2^(index * h)` as a field element, the place value of limb `index`.
    fn place_value(&self, index: usize) -> ValueId {
        self.field_const(self.field().two_pow(index * self.limb_bits()))
    }

    /// A witnessed field element read as an integer of `to_bits` held as limbs, into `results`.
    ///
    /// An element below the modulus fits any width the representation holds, so this is its
    /// canonical value, zero-filled. It is decomposed at the field's width by
    /// [`Self::witness_limbs_of`]: limbs from the pure shadow, each range-checked at its width,
    /// constrained to sum to the element. That sum is taken modulo `p` and the limbs span past it,
    /// so `v` and `v + p` both satisfy it where `v + p` fits the limbs. The carry chain with its
    /// top borrow forced out holds the limbs below the modulus, leaving only the canonical value.
    fn lower_field_into_limbs(&mut self, value: ValueId, to_bits: usize, results: &[ValueId]) {
        let field_bits = self.field().field_bit_size() as usize;
        let widths = limb_widths(field_bits, self.limb_bits());
        let shadow = self.cast(value, CastTarget::ValueOf);
        let pure = self.cast(shadow, CastTarget::Int(field_bits));
        let (limbs, sum) = self.witness_limbs_of(pure, field_bits);
        self.constrain_equal(value, sum, None);

        let modulus = IntBits::from_biguint(
            field_bits,
            &field_modulus(self.field())
                .to_biguint()
                .expect("a modulus is positive"),
        );
        let witnessed: Vec<(ValueId, bool)> = limbs.iter().map(|limb| (*limb, true)).collect();
        let bound: Vec<(ValueId, bool)> = widths
            .iter()
            .enumerate()
            .map(|(index, width)| {
                let limb = modulus.bit_range(index * self.limb_bits(), *width);
                (self.int_const(limb), false)
            })
            .collect();
        self.carry_chain_over(true, &witnessed, &bound, widths, CarryOut::One, None);

        let target_widths = limb_widths(to_bits, self.limb_bits());
        assert_eq!(
            target_widths.len(),
            results.len(),
            "ICE: an int{to_bits} is {} limbs, not {}",
            target_widths.len(),
            results.len()
        );
        for (index, (result, width)) in results.iter().zip(target_widths).enumerate() {
            match limbs.get(index) {
                Some(limb) => self.push(OpCode::Cast {
                    result: *result,
                    value: *limb,
                    target: CastTarget::Int(width),
                }),
                None => self.define_zero(*result, width),
            }
        }
    }

    /// Limb `index` of a pure `bits`-wide `value`, at `width`, as a pure field element.
    fn limb_hint(&mut self, value: ValueId, bits: usize, index: usize, width: usize) -> ValueId {
        let narrowed = self.limb_hint_int(value, bits, index, width);
        self.cast(narrowed, CastTarget::Field)
    }

    fn limb_hint_int(
        &mut self,
        value: ValueId,
        bits: usize,
        index: usize,
        width: usize,
    ) -> ValueId {
        let hint = self.shifted_down(value, bits, index * self.limb_bits());
        self.cast(hint, CastTarget::Int(width))
    }

    /// Limb `index` of a pure `bits`-wide `value`, at `width`, written to a witness column and
    /// range-checked at `checked` bits. Returns the limb and its field element.
    ///
    /// Written from the hint, not injected: an injection keeps the pure shadow live into R1CS,
    /// where a witness strip is an ICE.
    fn witness_limb(
        &mut self,
        value: ValueId,
        bits: usize,
        index: usize,
        width: usize,
        checked: usize,
    ) -> (ValueId, ValueId) {
        let hint = self.limb_hint(value, bits, index, width);
        let written = self.write_witness(hint);
        let limb = self.relabel(written, width);
        let limb_field = self.cast(limb, CastTarget::Field);
        self.push(OpCode::Rangecheck {
            value: limb_field,
            max_bits: checked,
        });
        (limb, limb_field)
    }

    /// `sum + element · 2^(h·index)` in one field element.
    fn add_at_place(&mut self, sum: Option<ValueId>, element: ValueId, index: usize) -> ValueId {
        let scaled = if index == 0 {
            element
        } else {
            let place = self.place_value(index);
            self.bin(BinaryArithOpKind::UMul, element, place)
        };
        match sum {
            None => scaled,
            Some(acc) => self.bin(BinaryArithOpKind::UAdd, acc, scaled),
        }
    }

    /// `Σ limbᵢ · 2^(h·i)` in one field element: the integer the limbs spell, reduced modulo the
    /// field's modulus.
    fn limb_sum(&mut self, limbs: &[ValueId]) -> ValueId {
        let mut sum = None;
        for (index, limb) in limbs.iter().enumerate() {
            let limb_field = self.cast(*limb, CastTarget::Field);
            sum = Some(self.add_at_place(sum, limb_field, index));
        }
        sum.expect("an integer has at least one limb")
    }

    /// The low `width` bits of a limb, as a value **of that width**.
    ///
    /// A narrowing cast, not a `BitRange`, which keeps its source's type: a limb list at the
    /// target's widths needs each limb typed at its position's width. The cast lowers to the same
    /// mask, witness and range check.
    fn truncate_limb(&mut self, limb: ValueId, width: usize) -> ValueId {
        self.cast(limb, CastTarget::Int(width))
    }

    /// A witnessed zero of `width` bits, which is a constant and therefore pinned by being one.
    fn zero_limb(&mut self, width: usize) -> ValueId {
        let result = self.fresh();
        self.define_zero(result, width);
        result
    }

    /// The limbs of a wide value as **pure** values, cut to the shape a `to_bits` target needs.
    ///
    /// For narrowing out of the representation to a target wider than the field carries, where
    /// [`Self::recombine`] cannot serve: it sums field elements, and a sum reaching `2^to_bits`
    /// wraps once the target passes the modulus. [`Self::recombine_pure`] reads these back with
    /// integer arithmetic at the target's width.
    fn pure_limbs_at(&mut self, value: ValueId, from_bits: usize, to_bits: usize) -> Vec<ValueId> {
        assert!(
            to_bits <= from_bits,
            "ICE: an int{from_bits} held as limbs was widened to an int{to_bits} on the way out of \
             the representation"
        );
        let witnessed = self.wide_width(value).is_some();
        let source_widths = limb_widths(from_bits, self.limb_bits());
        let limbs = self.limbs(value);

        limb_widths(to_bits, self.limb_bits())
            .into_iter()
            .enumerate()
            .map(|(index, width)| {
                let limb = limbs[index];
                let pure = if witnessed {
                    self.cast(limb, CastTarget::ValueOf)
                } else {
                    limb
                };
                if width < source_widths[index] {
                    self.cast(pure, CastTarget::Int(width))
                } else {
                    pure
                }
            })
            .collect()
    }

    /// The limbs of `value` read at `to_bits`, whatever the two widths are.
    fn relimb(&mut self, value: ValueId, from_bits: usize, to_bits: usize) -> Vec<ValueId> {
        let limb_bits = self.limb_bits();
        let source_widths = limb_widths(from_bits, limb_bits);
        let source = match self.wide_width(value) {
            Some(_) => self.limbs(value),
            None => self.decompose(value, from_bits),
        };

        limb_widths(to_bits, limb_bits)
            .into_iter()
            .enumerate()
            .map(|(index, width)| match source.get(index) {
                None => self.zero_limb(width),
                Some(limb) => match width.cmp(&source_widths[index]) {
                    std::cmp::Ordering::Equal => *limb,
                    std::cmp::Ordering::Greater => self.cast(*limb, CastTarget::Int(width)),
                    std::cmp::Ordering::Less => self.truncate_limb(*limb, width),
                },
            })
            .collect()
    }

    /// `lhs == rhs` as field elements, where `guard` holds.
    fn constrain_equal(&mut self, lhs: ValueId, rhs: ValueId, guard: Option<ValueId>) {
        let difference = self.bin(BinaryArithOpKind::USub, lhs, rhs);
        let flag = match guard {
            Some(condition) => self.cast(condition, CastTarget::Field),
            None => self.field_const(self.field().one()),
        };
        let zero = self.field_const(self.field().zero());
        self.push(OpCode::Constrain {
            a: flag,
            b: difference,
            c: zero,
        });
    }
}

/// The rewriter is an emitter, so the shared lowering helpers can build into it. Everything it
/// emits goes through [`Rewriter::push`], which tracks the constants a cast carries.
impl HLEmitter for Rewriter<'_, '_> {
    fn fresh_value(&mut self) -> ValueId {
        self.fresh()
    }

    fn emit(&mut self, instruction: OpCode) {
        self.push(instruction);
    }

    fn emit_located(&mut self, instruction: LocatedOpCode) {
        // Every instruction the rewriter emits takes the location of the one it replaces.
        self.push(instruction.as_ref().clone());
    }

    fn emit_constant(&mut self, value: Constant) -> ValueId {
        self.ssa().add_const(value)
    }

    fn field(&self) -> FieldConfig {
        self.field()
    }
}

/// The operands of an operation one of the gadgets lowers, with the width it is lowered at.
pub(super) struct Operands {
    /// The width of both operands, which `check_widths` makes the same, and so of every limb list
    /// the gadget splits them into.
    pub(super) bits: usize,

    /// The left operand as the program names it: the minuend of a difference, the side an ordering
    /// asks is the smaller, and the dividend of a division. One element or limbs, witnessed or
    /// pure.
    lhs: ValueId,

    /// The right operand as the program names it, in the same forms as `lhs`.
    rhs: ValueId,
}

/// Whether `op` is one the gadgets lower even when no value in the function is limbs.
pub(super) fn lowers_a_gadget(op: &OpCode, fti: &FunctionTypeInfo, field: FieldConfig) -> bool {
    chained(op, fti, field).is_some()
        || multiplied(op, fti, field).is_some()
        || divided(op, fti, field).is_some()
        || modular_expression(op, fti, field).is_some()
        || shifted(op, fti, field).is_some()
}

/// The identity `op` lowers to, if it lowers to one, at the width of its operands.
///
/// A signed division divides the magnitudes, so it is the unsigned division's identity. A modular
/// expression's quotient is as wide as its sum, which its template lays out itself.
pub(super) fn lowered_identity(
    op: &OpCode,
    types: &FunctionTypeInfo,
    field: FieldConfig,
) -> Option<(usize, Box<dyn IdentityShape>)> {
    if let Some((bits, shape)) = modular_expression(op, types, field) {
        return Some((bits, Box::new(shape)));
    }
    let Operands { bits, .. } =
        multiplied(op, types, field).or_else(|| divided(op, types, field))?;
    let OpCode::BinaryArithOp { kind, .. } = unguarded(op) else {
        ice_unreachable!("`multiplied` and `divided` match only a binary operation");
    };
    let shape: Box<dyn IdentityShape> = match kind {
        BinaryArithOpKind::UMul => Box::new(Combination::product()),
        BinaryArithOpKind::SMul => Box::new(SignedProduct),
        BinaryArithOpKind::UDiv
        | BinaryArithOpKind::URem
        | BinaryArithOpKind::SDiv
        | BinaryArithOpKind::SRem => Box::new(ModularExpression::EUCLIDEAN),
        _ => ice_unreachable!("`multiplied` and `divided` match only products and divisions"),
    };
    Some((bits, shape))
}
