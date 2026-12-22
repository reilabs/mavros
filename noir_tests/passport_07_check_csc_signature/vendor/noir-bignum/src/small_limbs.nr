// `RuntimeBigNum` for every field: an element is limbs, each in one `Field`, and a
// product is `modular_product` of the Mavros standard library, the check its ECDSA uses. Only what
// the RSA signature check needs is ported: construction, bytes and multiplication.

use std::mavros::vendor::bignum_wide::fns::modular_product;
use std::static_assert;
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
    // The widest limb of whole bytes that leaves a field of 254 bits room for two coefficients
    // with a carry: 2 * 80 + 90 + 1 bits. Fewer limbs make fewer points to assert a product at.
    // A carry of 90 bits serves a modulus of up to 85 limbs.
    pub global LIMB_BITS: u32 = 80;
    pub global CARRY_BITS: u32 = 90;
    pub global CARRY_STRIDE: u32 = 2;
}

global LIMB_BYTES: u32 = LIMB_BITS / 8;

pub struct BigNumParams<let MOD_BITS: u32> {
    // @brief modulus: all BigNum operations are evaluated modulo this value
    pub modulus: [Field; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS],
}

impl<let MOD_BITS: u32> BigNumParams<MOD_BITS> {
    // Takes the modulus as its bytes, most significant first. The product check needs neither the
    // packed limbs nor the `redc_param` of upstream noir-bignum.
    pub fn from_be_bytes<let B: u32>(modulus: [u8; B]) -> Self {
        static_assert(B == (MOD_BITS + 7) / 8, "The bytes do not match MOD_BITS");
        Self { modulus: limbs_of_le_bytes(reversed(modulus)) }
    }
}

impl<let MOD_BITS: u32> std::cmp::Eq for BigNumParams<MOD_BITS> {
    fn eq(self, other: Self) -> bool {
        self.modulus == other.modulus
    }
}

// The bytes in the opposite order.
fn reversed<let B: u32>(bytes: [u8; B]) -> [u8; B] {
    let mut result: [u8; B] = [0; B];
    for i in 0..B {
        result[i] = bytes[B - 1 - i];
    }
    result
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

pub struct RuntimeBigNum<let MOD_BITS: u32> {
    // Limbs of `LIMB_BITS` bits, least significant first. They stand for any residue of the
    // element: bytes may bring in a value at or above the modulus, and a product is whichever
    // residue the prover supplies.
    pub limbs: [Field; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS],
    pub params: BigNumParams<MOD_BITS>,
}

impl<let MOD_BITS: u32> RuntimeBigNum<MOD_BITS> {
    pub fn zero(params: BigNumParams<MOD_BITS>) -> Self {
        Self { limbs: [0; (MOD_BITS + LIMB_BITS - 1) / LIMB_BITS], params }
    }

    pub fn one(params: BigNumParams<MOD_BITS>) -> Self {
        let mut result = Self::zero(params);
        result.limbs[0] = 1;
        result
    }

    pub fn from_be_bytes(params: BigNumParams<MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        Self::from_le_bytes(params, reversed(x))
    }

    pub fn from_le_bytes(params: BigNumParams<MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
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
}

impl<let MOD_BITS: u32> std::ops::Mul for RuntimeBigNum<MOD_BITS> {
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
