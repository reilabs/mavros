//! How a witnessed integer too wide for one field element is cut into limbs.

use mavros_int_semantics::int_bits::HOST_LIMB_BITS;

/// The admissible witness limb widths, widest first: the powers of two up to [`HOST_LIMB_BITS`].
#[must_use]
pub fn witness_limb_candidates() -> Vec<usize> {
    (1..=HOST_LIMB_BITS)
        .rev()
        .filter(|width| width.is_power_of_two())
        .collect()
}

/// The widest admissible limb `h` with `2h <= injective_bits`.
#[must_use]
pub fn witness_limb_bits_within(injective_bits: usize) -> Option<usize> {
    witness_limb_candidates()
        .into_iter()
        .find(|&limb_bits| 2 * limb_bits <= injective_bits)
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
