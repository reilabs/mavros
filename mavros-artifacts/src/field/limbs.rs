//! How a witnessed integer too wide for one field element is cut into limbs.

use mavros_int_semantics::int_bits::HOST_LIMB_BITS;

/// The admissible witness limb widths, widest first: the powers of two from 2 up to [`HOST_LIMB_BITS`].
#[must_use]
pub fn witness_limb_candidates() -> Vec<usize> {
    (2..=HOST_LIMB_BITS)
        .rev()
        .filter(|width| width.is_power_of_two())
        .collect()
}

/// The admissible limbs `h` with `2h <= injective_bits`, widest first.
pub fn witness_limb_candidates_within(injective_bits: usize) -> impl Iterator<Item = usize> {
    witness_limb_candidates()
        .into_iter()
        .filter(move |&limb_bits| 2 * limb_bits <= injective_bits)
}

/// The widths a `bits`-wide integer splits into at `limb_bits`.
#[must_use]
pub fn limb_widths(bits: usize, limb_bits: usize) -> Vec<usize> {
    let count = bits.div_ceil(limb_bits);
    (0..count)
        .map(|index| {
            let low = index * limb_bits;
            (bits - low).min(limb_bits)
        })
        .collect()
}
