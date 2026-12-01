use super::{super::types::limb_widths, Rewriter};
use crate::compiler::{
    passes::shared::limbs::multi_cell_int_bits,
    ssa::{
        ValueId,
        hlssa::{BinaryArithOpKind, CastTarget, OpCode, builder::HLEmitter},
    },
};
use mavros_int_semantics::IntBits;

impl Rewriter<'_> {
    /// A single witnessed `bits`-wide value, split into range-checked limbs constrained to
    /// recombine to it.
    ///
    /// As `bits <= multi_cell_int_bits`, the source has an element and the limb sum reaches it
    /// without wrapping. A value is decomposed once per block per width; later requests reuse the
    /// limbs.
    pub(super) fn decompose(&mut self, value: ValueId, bits: usize) -> Vec<ValueId> {
        if let Some(limbs) = self.decomposed.get(&(value, bits)) {
            return limbs.clone();
        }
        let pure = self.cast(value, CastTarget::ValueOf);
        let (limbs, sum) = self.witness_limbs_of(pure, bits);
        let value_field = self.cast(value, CastTarget::Field);
        self.constrain_equal(value_field, sum, None);

        self.decomposed.insert((value, bits), limbs.clone());
        limbs
    }

    /// The limbs of a pure `bits`-wide `value` at the limb widths, each written to a witness
    /// column and range-checked at its width, with their place-weighted field sum. The caller ties
    /// that sum to the witnessed source.
    pub(super) fn witness_limbs_of(
        &mut self,
        pure: ValueId,
        bits: usize,
    ) -> (Vec<ValueId>, ValueId) {
        let widths = limb_widths(bits, self.limb_bits());
        let mut limbs = Vec::with_capacity(widths.len());
        let mut fields = Vec::with_capacity(widths.len());
        for (index, width) in widths.iter().enumerate() {
            let (limb, limb_field) = self.witness_limb(pure, bits, index, *width, *width);
            limbs.push(limb);
            fields.push(limb_field);
        }

        let mut sum = None;
        for (index, limb_field) in fields.iter().enumerate() {
            sum = Some(self.add_at_place(sum, *limb_field, index));
        }
        (limbs, sum.expect("an integer has at least one limb"))
    }

    /// Recut the bounded `limbs` of a `num_bits`-wide value from `source_limb_bits` to `target_limb_bits` instead.
    pub(super) fn recut(
        &mut self,
        limbs: &[ValueId],
        num_bits: usize,
        source_limb_bits: usize,
        target_limb_bits: usize,
    ) -> Vec<ValueId> {
        if source_limb_bits == target_limb_bits {
            return limbs.to_vec();
        }
        // A piece is a section of the wide integer, a tuple of the value, the starting bit index and the width.
        let mut pieces = Vec::new();
        for (index, (&limb, width)) in limbs
            .iter()
            .zip(limb_widths(num_bits, source_limb_bits))
            .enumerate()
        {
            let start_index = index * source_limb_bits;
            let mut boundaries = vec![0];
            boundaries.extend(
                (start_index / target_limb_bits + 1..)
                    .map(|boundary| boundary * target_limb_bits - start_index)
                    .take_while(|cut| *cut < width),
            );
            if boundaries.len() == 1 {
                // only one piece in this limb
                pieces.push((limb, start_index, width));
                continue;
            }
            boundaries.push(width);
            let pure = self.cast(limb, CastTarget::ValueOf);
            let mut sum = None;
            for cut in boundaries.windows(2) {
                let (low_index, piece_width) = (cut[0], cut[1] - cut[0]);
                let (piece, piece_field) =
                    self.witness_piece(pure, width, low_index, piece_width, piece_width);
                sum = Some(self.add_at_bit(sum, piece_field, low_index));
                pieces.push((piece, start_index + low_index, piece_width));
            }
            let limb_field = self.cast(limb, CastTarget::Field);
            self.constrain_equal(limb_field, sum.expect("a split limb has pieces"), None);
        }

        limb_widths(num_bits, target_limb_bits)
            .into_iter()
            .enumerate()
            .map(|(index, width)| {
                let start_idx = index * target_limb_bits;
                let pieces_in_target_limb: Vec<(ValueId, usize, usize)> = pieces
                    .iter()
                    .copied()
                    .filter(|(_, low, _)| (start_idx..start_idx + width).contains(low))
                    .collect();
                if let [(piece, _, piece_width)] = pieces_in_target_limb[..]
                    && piece_width == width
                {
                    return piece;
                }
                let mut sum = None;
                for (piece, piece_low_idx, _) in pieces_in_target_limb {
                    let piece_field = self.cast(piece, CastTarget::Field);
                    sum = Some(self.add_at_bit(sum, piece_field, piece_low_idx - start_idx));
                }
                self.relabel(sum.expect("a limb holds a piece"), width)
            })
            .collect()
    }

    /// A **pure** wide value injected into the representation as witnessed, range-checked limbs,
    /// written into `results`.
    ///
    /// [`Self::decompose`] cannot serve past the field's width: it ties the limbs to the source's
    /// field element, which a value wider than the modulus lacks. The source is a hint, so the
    /// limbs **are** the value, each bounded by a range check. A constant enters as one witnessed
    /// constant per limb, pinned by being one.
    pub(super) fn inject(&mut self, value: ValueId, bits: usize, results: &[ValueId]) {
        let widths = limb_widths(bits, self.limb_bits());
        assert_eq!(
            widths.len(),
            results.len(),
            "ICE: an int{bits} is {} limbs, not {}",
            widths.len(),
            results.len()
        );
        if let Some(pattern) = self.known(value) {
            for (index, (result, width)) in results.iter().zip(&widths).enumerate() {
                let limb = self.int_const(pattern.bit_range(index * self.limb_bits(), *width));
                self.push(OpCode::Cast {
                    result: *result,
                    value: limb,
                    target: CastTarget::WitnessOf,
                });
            }
            return;
        }
        for (index, (result, width)) in results.iter().zip(&widths).enumerate() {
            let low = index * self.limb_bits();
            let hint = self.shifted_down(value, bits, low);
            let narrowed = self.cast(hint, CastTarget::Int(*width));
            self.push(OpCode::Cast {
                result: *result,
                value: narrowed,
                target: CastTarget::WitnessOf,
            });
            let limb_field = self.cast(*result, CastTarget::Field);
            self.push(OpCode::Rangecheck {
                value: limb_field,
                max_bits: *width,
            });
        }
    }

    /// The low `bits` of a limb list as a single witnessed value of that width; the inverse of
    /// [`Self::decompose`].
    ///
    /// It needs no separate constraint: a linear combination of pinned values is pinned.
    ///
    /// `bits` must be at most [`multi_cell_int_bits`], and the assertion is what makes this sound:
    /// the sum is formed in **one field element**, so a target the modulus cannot carry would wrap
    /// silently. A wider target uses [`Self::pure_limbs_at`] instead.
    pub(super) fn recombine(
        &mut self,
        limbs: &[ValueId],
        widths: &[usize],
        bits: usize,
    ) -> ValueId {
        assert!(
            bits <= multi_cell_int_bits(self.field()),
            "ICE: an int{bits} recombination is summed in one field element, which cannot carry it"
        );
        let target = limb_widths(bits, self.limb_bits());
        let mut sum = None;
        for (index, target_width) in target.iter().enumerate() {
            let mut limb = limbs[index];
            if *target_width < widths[index] {
                limb = self.truncate_limb(limb, *target_width);
            }

            let limb_field = self.cast(limb, CastTarget::Field);
            sum = Some(self.add_at_place(sum, limb_field, index));
        }

        let sum = sum.expect("an integer has at least one limb");
        self.relabel(sum, bits)
    }

    /// Pure limbs shifted into place and or-ed together, as one pure value of `bits`.
    ///
    /// The **pure** counterpart of [`Self::recombine`], which sums field elements and so wraps once
    /// the value passes the modulus. This is integer arithmetic at the value's width, which both
    /// compiled backends have at every width, and costs interpreter work rather than constraints.
    /// It lets a sequence hold elements the field cannot carry.
    pub(super) fn recombine_pure(&mut self, limbs: &[ValueId], bits: usize) -> ValueId {
        self.recombine_pure_at(limbs, bits, self.limb_bits())
    }

    /// [`Self::recombine_pure`] for limbs cut at `limb_bits` rather than at this pass's limb.
    pub(super) fn recombine_pure_at(
        &mut self,
        limbs: &[ValueId],
        bits: usize,
        limb_bits: usize,
    ) -> ValueId {
        let mut sum = None;
        for (index, limb) in limbs.iter().enumerate() {
            let widened = self.cast(*limb, CastTarget::Int(bits));
            let placed = if index == 0 {
                widened
            } else {
                let amount = self.int_const(IntBits::from_u128(bits, (index * limb_bits) as u128));
                self.bin(BinaryArithOpKind::UShl, widened, amount)
            };
            sum = Some(match sum {
                None => placed,
                Some(acc) => self.bin(BinaryArithOpKind::Or, acc, placed),
            });
        }
        sum.expect("an integer has at least one limb")
    }
}
