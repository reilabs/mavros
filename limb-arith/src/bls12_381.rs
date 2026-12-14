//! The BLS12-381 scalar field, `p = 0x73eda753…ffffffff00000001` (255 bits), implemented on raw
//! Montgomery-form cells of four little-endian `u64` limbs.
//!
//! This implementation backs `mavros_artifacts::Bls12_381`, which the compiler and the VM share. It
//! also backs the WASM runtime entry points, so the VM and WASM compute with the same arithmetic.
//! The arithmetic is written by hand because a second four-limb arkworks field would share
//! arkworks' limb-generic helpers with bn254. Under the release profile's `opt-level = "z"`, those
//! helpers then stop being inlined into the bn254 VM handlers, which costs bn254 programs 1–4% more
//! instructions.
//!
//! The Montgomery radix is `R = 2^256`, so a cell holds `x·R mod p` for the integer `x` it denotes.
//! These are the same limbs that arkworks stores for the element.

/// The modulus, as little-endian limbs.
pub const MODULUS: [u64; 4] = [
    0xffff_ffff_0000_0001,
    0x53bd_a402_fffe_5bfe,
    0x3339_d808_09a1_d805,
    0x73ed_a753_299d_7d48,
];

/// `R mod p`, the Montgomery form of 1.
pub const ONE: [u64; 4] = [
    0x0000_0001_ffff_fffe,
    0x5884_b7fa_0003_4802,
    0x998c_4fef_ecbc_4ff5,
    0x1824_b159_acc5_056f,
];

/// `R^2 mod p`, which takes a canonical integer into Montgomery form.
const R_SQUARED: [u64; 4] = [
    0xc999_e990_f3f2_9c6d,
    0x2b6c_edcb_8792_5c23,
    0x05d3_1496_7254_398f,
    0x0748_d9d9_9f59_ff11,
];

/// `-p^-1 mod 2^64`.
const NEG_MODULUS_INVERSE: u64 = 0xffff_fffe_ffff_ffff;

/// `a + b + carry`, as the low limb and the carry out.
#[inline(always)]
const fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let sum = a as u128 + b as u128 + carry as u128;
    (sum as u64, (sum >> 64) as u64)
}

/// `a - b - borrow`, as the low limb and the borrow out (0 or 1).
#[inline(always)]
const fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let difference = (a as u128).wrapping_sub(b as u128 + borrow as u128);
    (difference as u64, (difference >> 127) as u64)
}

/// `a·b` as a `u128`.
#[cfg(not(target_family = "wasm"))]
#[inline(always)]
const fn widening_mul(a: u64, b: u64) -> u128 {
    a as u128 * b as u128
}

/// `a·b` as a `u128`. WASM lowers a `u128` product to a call into a general 128-bit multiplication,
/// so the product is assembled from four 32-bit ones.
#[cfg(target_family = "wasm")]
#[inline(always)]
const fn widening_mul(a: u64, b: u64) -> u128 {
    widening_mul_by_halves(a, b)
}

/// `a·b` as a `u128`, assembled from the products of the 32-bit halves.
#[cfg(any(test, target_family = "wasm"))]
#[inline(always)]
const fn widening_mul_by_halves(a: u64, b: u64) -> u128 {
    let (a_low, a_high) = (a & 0xffff_ffff, a >> 32);
    let (b_low, b_high) = (b & 0xffff_ffff, b >> 32);
    let outer = (a_low * b_low) as u128 | (((a_high * b_high) as u128) << 64);
    let inner = (a_low * b_high) as u128 + (a_high * b_low) as u128;
    outer + (inner << 32)
}

/// `acc + a·b + carry`, as the low limb and the high one. The result is at most `2^128 - 1`.
#[inline(always)]
const fn mac(acc: u64, a: u64, b: u64, carry: u64) -> (u64, u64) {
    let product = acc as u128 + widening_mul(a, b) + carry as u128;
    (product as u64, (product >> 64) as u64)
}

/// `a + b` on four limbs, for a sum below `2^256`.
#[inline(always)]
const fn add_limbs(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (s0, carry) = adc(a[0], b[0], 0);
    let (s1, carry) = adc(a[1], b[1], carry);
    let (s2, carry) = adc(a[2], b[2], carry);
    let (s3, _) = adc(a[3], b[3], carry);
    [s0, s1, s2, s3]
}

/// `a - b` on four limbs, and whether it borrowed.
#[inline(always)]
const fn sub_limbs(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let (d0, borrow) = sbb(a[0], b[0], 0);
    let (d1, borrow) = sbb(a[1], b[1], borrow);
    let (d2, borrow) = sbb(a[2], b[2], borrow);
    let (d3, borrow) = sbb(a[3], b[3], borrow);
    ([d0, d1, d2, d3], borrow != 0)
}

/// `value mod p`, for a `value` below `2p`.
#[inline(always)]
const fn subtract_modulus_once(value: [u64; 4]) -> [u64; 4] {
    let (difference, borrow) = sub_limbs(value, MODULUS);
    if borrow { value } else { difference }
}

/// Whether the four-limb integer `a` is below `b`.
#[inline]
pub const fn less_than(a: [u64; 4], b: [u64; 4]) -> bool {
    sub_limbs(a, b).1
}

/// Whether the four-limb integer `value` is below the modulus and so names an element.
#[inline]
pub const fn is_canonical(value: [u64; 4]) -> bool {
    less_than(value, MODULUS)
}

/// `value mod p`, for any four-limb integer. `2^256 < 3p`, so two subtractions suffice.
#[inline]
pub const fn reduce(value: [u64; 4]) -> [u64; 4] {
    subtract_modulus_once(subtract_modulus_once(value))
}

/// `a + b` on cells below `p`. `p < 2^255`, so the sum cannot carry out of the top limb.
#[inline]
pub const fn add(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    subtract_modulus_once(add_limbs(a, b))
}

/// `a - b` on cells below `p`. A borrowed difference is `a - b + 2^256`, and adding `p` wraps it
/// back to `a - b + p`, which is below `p`.
#[inline]
pub const fn sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (difference, borrow) = sub_limbs(a, b);
    if borrow {
        add_limbs(difference, MODULUS)
    } else {
        difference
    }
}

/// `-value` on a cell below `p`.
#[inline]
pub const fn neg(value: [u64; 4]) -> [u64; 4] {
    if limbs_equal(value, [0; 4]) {
        value
    } else {
        sub_limbs(MODULUS, value).0
    }
}

/// The factor `m` for which adding `m·p` to an accumulator with the low limb `t0` clears that limb.
#[inline(always)]
const fn montgomery_factor(t0: u64) -> u64 {
    t0.wrapping_mul(NEG_MODULUS_INVERSE)
}

/// One round of the multiplication: `(t + a·b + m·p) / 2^64`, with `m` chosen so that the division
/// is exact.
///
/// The top limb of `p` is below `2^63 - 1`, so the accumulator stays below `2p` and fits four
/// limbs, and the two carries out of the round sum without overflow.
#[inline(always)]
const fn mul_round(t: [u64; 4], a: [u64; 4], b: u64) -> [u64; 4] {
    let (t0, product_carry) = mac(t[0], a[0], b, 0);
    let m = montgomery_factor(t0);
    let (_, reduction_carry) = mac(t0, m, MODULUS[0], 0);
    let (t1, product_carry) = mac(t[1], a[1], b, product_carry);
    let (r0, reduction_carry) = mac(t1, m, MODULUS[1], reduction_carry);
    let (t2, product_carry) = mac(t[2], a[2], b, product_carry);
    let (r1, reduction_carry) = mac(t2, m, MODULUS[2], reduction_carry);
    let (t3, product_carry) = mac(t[3], a[3], b, product_carry);
    let (r2, reduction_carry) = mac(t3, m, MODULUS[3], reduction_carry);
    [r0, r1, r2, product_carry + reduction_carry]
}

/// `a·b·R^-1 mod p` on cells below `p`, so `(x·R)(y·R)·R^-1 = (xy)·R`.
///
/// This is coarsely integrated operand scanning, with one [`mul_round`] for each limb of `b`. The
/// result of the last round is below `2p`, so one conditional subtraction canonicalizes it.
#[inline]
pub const fn mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let t = mul_round([0; 4], a, b[0]);
    let t = mul_round(t, a, b[1]);
    let t = mul_round(t, a, b[2]);
    let t = mul_round(t, a, b[3]);
    subtract_modulus_once(t)
}

/// The Montgomery form of the canonical integer `value < p`.
#[inline]
pub const fn to_montgomery(value: [u64; 4]) -> [u64; 4] {
    mul(value, R_SQUARED)
}

/// One round of Montgomery reduction: `(t + m·p) / 2^64`, with `m` chosen so that the division is
/// exact.
#[inline(always)]
const fn reduction_round(t: [u64; 4]) -> [u64; 4] {
    let m = montgomery_factor(t[0]);
    let (_, carry) = mac(t[0], m, MODULUS[0], 0);
    let (r0, carry) = mac(t[1], m, MODULUS[1], carry);
    let (r1, carry) = mac(t[2], m, MODULUS[2], carry);
    let (r2, carry) = mac(t[3], m, MODULUS[3], carry);
    [r0, r1, r2, carry]
}

/// The canonical integer that the four-limb cell `cell` denotes, `cell·R^-1 mod p`.
///
/// Four reduction rounds divide by `R` exactly, leaving at most `p`, so one conditional subtraction
/// canonicalizes even a cell past the modulus.
#[inline]
pub const fn from_montgomery(cell: [u64; 4]) -> [u64; 4] {
    let t = reduction_round(cell);
    let t = reduction_round(t);
    let t = reduction_round(t);
    let t = reduction_round(t);
    subtract_modulus_once(t)
}

/// `base` raised to `exp`, for a cell `base` below `p` and an exponent `exp` in little-endian
/// 64-bit limbs.
pub fn pow(base: [u64; 4], exp: &[u64]) -> [u64; 4] {
    let mut result = ONE;
    let mut started = false;
    for &limb in exp.iter().rev() {
        for bit in (0..64).rev() {
            if started {
                result = mul(result, result);
            }
            if (limb >> bit) & 1 == 1 {
                result = mul(result, base);
                started = true;
            }
        }
    }
    result
}

/// `value / 2` on four limbs.
#[inline(always)]
const fn halve(value: [u64; 4]) -> [u64; 4] {
    [
        (value[0] >> 1) | (value[1] << 63),
        (value[1] >> 1) | (value[2] << 63),
        (value[2] >> 1) | (value[3] << 63),
        value[3] >> 1,
    ]
}

/// `value / 2 mod p` on a cell below `p`. An odd cell is made even by adding `p`, and the sum stays
/// below `2^256` because `p < 2^255`.
#[inline(always)]
const fn halve_modulo(value: [u64; 4]) -> [u64; 4] {
    if value[0] & 1 == 0 {
        halve(value)
    } else {
        halve(add_limbs(value, MODULUS))
    }
}

/// Whether the four-limb integer `value` is `target`, limb by limb. WASM lowers an array
/// comparison to a call to `bcmp`.
#[inline(always)]
const fn limbs_equal(value: [u64; 4], target: [u64; 4]) -> bool {
    value[0] == target[0] && value[1] == target[1] && value[2] == target[2] && value[3] == target[3]
}

/// The multiplicative inverse of a cell, or `None` for a cell that denotes zero.
///
/// This is the binary extended Euclidean algorithm on `x = cell mod p` and `p`. It keeps
/// `b·x ≡ u·R^2` and `c·x ≡ v·R^2` modulo `p`, and halves or subtracts until `u` or `v` is 1. The
/// matching `b` or `c` is then `R^2 / x`, which is the Montgomery form of the inverse of the
/// element `x` denotes. The cell is reduced first, because the loop does not end on a multiple of
/// `p`.
pub fn inverse(cell: [u64; 4]) -> Option<[u64; 4]> {
    const ONE_INTEGER: [u64; 4] = [1, 0, 0, 0];
    let x = reduce(cell);
    if limbs_equal(x, [0; 4]) {
        return None;
    }
    let (mut u, mut v) = (x, MODULUS);
    let (mut b, mut c) = (R_SQUARED, [0; 4]);
    while !limbs_equal(u, ONE_INTEGER) && !limbs_equal(v, ONE_INTEGER) {
        while u[0] & 1 == 0 {
            u = halve(u);
            b = halve_modulo(b);
        }
        while v[0] & 1 == 0 {
            v = halve(v);
            c = halve_modulo(c);
        }
        let (difference, borrow) = sub_limbs(u, v);
        if borrow {
            v = sub_limbs(v, u).0;
            c = sub(c, b);
        } else {
            u = difference;
            b = sub(b, c);
        }
    }
    Some(if limbs_equal(u, ONE_INTEGER) { b } else { c })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_product_by_halves_is_the_wide_product() {
        let values = [
            0,
            1,
            0xffff_ffff,
            0x1_0000_0000,
            0xffff_ffff_0000_0001,
            0x8000_0000_0000_0000,
            u64::MAX - 1,
            u64::MAX,
            0x73ed_a753_299d_7d48,
            0x0123_4567_89ab_cdef,
        ];
        for &a in &values {
            for &b in &values {
                assert_eq!(
                    widening_mul_by_halves(a, b),
                    a as u128 * b as u128,
                    "{a} * {b}"
                );
            }
        }
    }

    #[test]
    fn a_cell_past_the_modulus_converts_and_inverts_as_its_residue() {
        let past = add_limbs(MODULUS, [5, 0, 0, 0]);
        assert_eq!(from_montgomery(past), from_montgomery([5, 0, 0, 0]));
        assert_eq!(from_montgomery(MODULUS), [0; 4]);
        assert_eq!(inverse(MODULUS), None);
        assert_eq!(inverse(past), inverse([5, 0, 0, 0]));
    }
}
