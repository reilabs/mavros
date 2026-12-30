use super::{Rewriter, identity::Polarity, shape::Twin, terms::Reads};
use crate::compiler::{
    passes::wide_witness_ints::types::limb_widths,
    ssa::{
        Instruction, ValueId,
        hlssa::{BinaryArithOpKind, CastTarget, OpCode, builder::HLEmitter},
    },
};

/// How a deferred value is represented once lowered.
pub(super) struct DeferredValue {
    /// Its limbs as field elements, and with whether it is witnessed.
    pub(super) limbs: Vec<(ValueId, bool)>,

    /// Its value on the pure side.
    pub(super) pure: ValueId,
}

impl Rewriter<'_, '_> {
    /// Lower a deferred value:
    /// A deferred value is the signed sum of its operands' combinations, padded with
    /// zeros to its width, and on the pure side the operation itself over the operands' values.
    /// Returns whether `op` defines a deferred value.
    pub(super) fn lower_deferred(&mut self, op: &OpCode) -> bool {
        let Some((result, shape)) = (op.get_results().copied())
            .find_map(|result| Some((result, self.deferment_info.shape(result)?.clone())))
        else {
            return false;
        };
        let bits = self.deferred_width(result);
        let count = limb_widths(bits, self.limb_bits()).len();
        let mut sum: Vec<Option<(ValueId, bool)>> = vec![None; count];
        for (sign, operand) in shape.linear {
            let kind = match sign {
                Polarity::Positive => BinaryArithOpKind::UAdd,
                Polarity::Negative => BinaryArithOpKind::USub,
            };
            for (index, (limb, witnessed)) in
                (self.combination_limbs(operand).into_iter()).enumerate()
            {
                sum[index] = Some(match (sum[index], sign) {
                    (None, Polarity::Positive) => (limb, witnessed),
                    (None, Polarity::Negative) => {
                        let zero = self.field_const(self.field().zero());
                        (self.field_op(kind, zero, limb), witnessed)
                    }
                    (Some((acc, acc_witnessed)), _) => {
                        (self.field_op(kind, acc, limb), acc_witnessed || witnessed)
                    }
                });
            }
        }
        let zero = self.field_const(self.field().zero());
        let limbs = (sum.into_iter())
            .map(|limb| limb.unwrap_or((zero, false)))
            .collect();
        let pure = match op {
            OpCode::BinaryArithOp { kind, lhs, rhs, .. } => {
                let lhs = self.pure_whole(*lhs);
                let rhs = self.pure_whole(*rhs);
                self.bin(*kind, lhs, rhs)
            }
            OpCode::Cast { value, target, .. } => {
                let value = self.pure_whole(*value);
                self.cast(value, target.clone())
            }
            _ => {
                ice_unreachable!("a deferred value is a sum, a difference, a product or a widening")
            }
        };
        self.combinations
            .insert(result, DeferredValue { limbs, pure });
        if self.deferment_info.is_dual_use(result) {
            match shape.twin {
                Twin::Padded(source) => self.lower_cast(result, source, &CastTarget::Int(bits)),
                Twin::Combined => self.normalise(result),
            }
        }
        true
    }

    fn deferred_width(&self, value: ValueId) -> usize {
        self.wide_width(value)
            .unwrap_or_else(|| ice!("a deferred value is held as limbs"))
    }

    /// The limbs of an operand of a deferred value as field elements, each with whether it is
    /// witnessed.
    fn combination_limbs(&mut self, value: ValueId) -> Vec<(ValueId, bool)> {
        if let Some(deferred) = self.combinations.get(&value) {
            return deferred.limbs.clone();
        }
        let bits = self.width_of(value);
        let count = limb_widths(bits, self.limb_bits()).len();
        self.chain_limbs(value, bits, count)
            .into_iter()
            .map(|(limb, witnessed)| match self.known(limb) {
                Some(pattern) => (self.limb_const(&pattern), false),
                None => (self.cast(limb, CastTarget::Field), witnessed),
            })
            .collect()
    }

    /// A deferred value's twin: its canonical limbs, witnessed and range-checked, and held to its
    /// terms by the [`Combination`] `Σ ±aᵢ·bᵢ + a = c`.
    fn normalise(&mut self, result: ValueId) {
        let bits = self.deferred_width(result);
        let widths = limb_widths(bits, self.limb_bits());
        let terms = (self.reads(true).deferred_terms(result))
            .unwrap_or_else(|| ice!("a twin is of a deferred value"));
        let answer = self.witnessed_combination(&terms, bits, None);
        self.deliver(result, answer, &widths, bits, None);
    }
}
