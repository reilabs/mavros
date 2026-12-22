// `RuntimeBigNum` for every field but bn254: an element is limbs, each in one `Field`, and a
// product is `modular_product` of the Mavros standard library, the check its ECDSA uses. Only what
// the RSA signature check needs is ported: construction, bytes and multiplication.

use std::mavros::vendor::bignum_wide::fns::modular_product;
use limbs::{CARRY_BITS, CARRY_STRIDE, LIMB_BITS};

// What `modular_product` is given: limbs of `LIMB_BITS` bits, and one carry in every
// `CARRY_STRIDE` checked to `CARRY_BITS`. A limb is whole bytes.
#[field(goldilocks)]
mod limbs {
    // A product of two limbs has 48 bits, so a 64-bit field holds the sum of all the limb products
    // of one coefficient, but not two coefficients with a carry: every carry is checked.
    pub global LIMB_BITS: u32 = 24;
    pub global CARRY_BITS: u32 = 36;
    pub global CARRY_STRIDE: u32 = 1;
}

#[field(not(goldilocks))]
mod limbs {
    // The limbs the standard library holds a wide integer in.
    pub use std::mavros::vendor::bignum_wide::layout::{CARRY_BITS, CARRY_STRIDE, LIMB_BITS};
}

global LIMB_BYTES: u32 = LIMB_BITS / 8;
// The bytes of a limb in the arrays `BigNumParams::new` takes, as the limbed implementation packs
// them: 120 bits.
global PACKED_LIMB_BYTES: u32 = 15;

pub struct BigNumParams<let N: u32, let MOD_BITS: u32> {
    pub has_multiplicative_inverse: bool,

    // @brief modulus: all BigNum operations are evaluated modulo this value
    pub modulus: [Field; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS],
}

impl<let N: u32, let MOD_BITS: u32> BigNumParams<N, MOD_BITS> {
    // Takes the modulus as `N` limbs of 120 bits, least significant first, as the limbed
    // implementation does. The product check needs no `redc_param`.
    pub fn new(
        has_multiplicative_inverse: bool,
        modulus: [u128; N],
        _redc_param: [u128; N],
    ) -> Self {
        std::static_assert(
            (8 * PACKED_LIMB_BYTES * (N - 1) < MOD_BITS) & (MOD_BITS <= 8 * PACKED_LIMB_BYTES * N),
            "N limbs of 120 bits do not match MOD_BITS",
        );
        let mut bytes: [u8; PACKED_LIMB_BYTES * N] = [0; PACKED_LIMB_BYTES * N];
        for i in 0..N {
            let limb_bytes = packed_limb_bytes(modulus[i]);
            for j in 0..PACKED_LIMB_BYTES {
                bytes[PACKED_LIMB_BYTES * i + j] = limb_bytes[j];
            }
        }
        Self { has_multiplicative_inverse, modulus: limbs_of_le_bytes(bytes) }
    }
}

impl<let N: u32, let MOD_BITS: u32> std::cmp::Eq for BigNumParams<N, MOD_BITS> {
    fn eq(self, other: Self) -> bool {
        (self.has_multiplicative_inverse == other.has_multiplicative_inverse)
            & (self.modulus == other.modulus)
    }
}

// The fifteen bytes of a packed limb of 120 bits, least significant first. The packed limb is read
// 16 bits at a time: a shift by whole 16-bit words costs nothing on a 64-bit field, where a `u128`
// is such words.
fn packed_limb_bytes(x: u128) -> [u8; PACKED_LIMB_BYTES] {
    let (b0, b1) = word_bytes(x as u16);
    let (b2, b3) = word_bytes((x >> 16) as u16);
    let (b4, b5) = word_bytes((x >> 32) as u16);
    let (b6, b7) = word_bytes((x >> 48) as u16);
    let (b8, b9) = word_bytes((x >> 64) as u16);
    let (b10, b11) = word_bytes((x >> 80) as u16);
    let (b12, b13) = word_bytes((x >> 96) as u16);
    let (b14, b15) = word_bytes((x >> 112) as u16);
    assert(b15 == 0, "BigNumParams::new: limb out of range");
    [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14]
}

// The two bytes of `word`, the low one first.
fn word_bytes(word: u16) -> (u8, u8) {
    // Safety: the bytes are bounded by their type, and are the word's once they recompose to it.
    let (low, high) = unsafe { split_word(word) };
    assert(Field::from(word) == Field::from(low) + 256 * Field::from(high));
    (low, high)
}

unconstrained fn split_word(word: u16) -> (u8, u8) {
    (word as u8, (word >> 8) as u8)
}

// The `L` limbs of the integer with these bytes, least significant first. A limb is whole bytes,
// so its bits need no range check.
fn limbs_of_le_bytes<let B: u32, let L: u32>(bytes: [u8; B]) -> [Field; L] {
    let mut limbs: [Field; L] = [0; L];
    for i in 0..L {
        let mut limb: Field = 0;
        for j in 0..LIMB_BYTES {
            // The byte's index, the most significant of the limb first.
            let k = LIMB_BYTES * i + (LIMB_BYTES - 1 - j);
            limb *= 256;
            if k < B {
                limb += Field::from(bytes[k]);
            }
        }
        limbs[i] = limb;
    }
    for k in 0..B {
        if k >= LIMB_BYTES * L {
            assert(bytes[k] == 0, "limbs_of_le_bytes: value out of range");
        }
    }
    limbs
}

pub struct RuntimeBigNum<let N: u32, let MOD_BITS: u32> {
    // Limbs of `LIMB_BITS` bits, least significant first. They stand for any residue of the
    // element: bytes may bring in a value at or above the modulus, and a product is whichever
    // residue the prover supplies.
    pub limbs: [Field; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS],
    pub params: BigNumParams<N, MOD_BITS>,
}

impl<let N: u32, let MOD_BITS: u32> RuntimeBigNum<N, MOD_BITS> {
    pub fn zero(params: BigNumParams<N, MOD_BITS>) -> Self {
        Self { limbs: [0; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS], params }
    }

    pub fn one(params: BigNumParams<N, MOD_BITS>) -> Self {
        let mut result = Self::zero(params);
        result.limbs[0] = 1;
        result
    }

    pub fn from_be_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        let mut le_x: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..len {
            le_x[i] = x[len - 1 - i];
        }
        Self::from_le_bytes(params, le_x)
    }

    pub fn from_le_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        let spare_bits = 8 * len - MOD_BITS;
        if spare_bits != 0 {
            assert(x[len - 1] >> (8 - spare_bits as u8) == 0, "from_le_bytes: value out of range");
        }
        Self { limbs: limbs_of_le_bytes(x), params }
    }

    pub fn to_le_bytes(self) -> [u8; (MOD_BITS + 7) / 8] {
        let len = (MOD_BITS + 7) / 8;
        let num_limbs = (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS;
        let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..num_limbs {
            let bytes: [u8; LIMB_BYTES] = self.limbs[i].to_le_bytes();
            for j in 0..LIMB_BYTES {
                let k = LIMB_BYTES * i + j;
                if k < len {
                    result[k] = bytes[j];
                } else {
                    assert(bytes[j] == 0, "to_le_bytes: value out of range");
                }
            }
        }
        result
    }

    pub fn to_be_bytes(self) -> [u8; (MOD_BITS + 7) / 8] {
        let len = (MOD_BITS + 7) / 8;
        let le = self.to_le_bytes();
        let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..len {
            result[i] = le[len - 1 - i];
        }
        result
    }

    pub fn modulus(self) -> Self {
        let params = self.params;
        Self { limbs: params.modulus, params }
    }

    pub fn modulus_bits() -> u32 {
        MOD_BITS
    }

    pub fn num_limbs() -> u32 {
        N
    }
}

impl<let N: u32, let MOD_BITS: u32> std::ops::Mul for RuntimeBigNum<N, MOD_BITS> {
    fn mul(self, other: Self) -> Self {
        let params = self.params;
        assert(params == other.params);
        let limbs = modular_product::<LIMB_BITS, CARRY_BITS, CARRY_STRIDE, _>(
            self.limbs,
            other.limbs,
            params.modulus,
        );
        Self { limbs, params }
    }
}
