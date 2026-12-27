// `RuntimeBigNum` for every field but bn254: an element is limbs of 24 bits, each in one `Field`.
// A product of two limbs has 48 bits, so a 64-bit field holds the sum of all the limb products of
// one coefficient. Only what the RSA signature check needs is ported: construction, bytes and
// multiplication.
//
// The arithmetic is written as loops over the limbs, which the compiler keeps as loops. A native
// wide integer of this size would be lowered into straight-line code instead, too large to compile
// beside the rest of a program.

use std::convert::UnsafeFrom;

// A limb is three bytes.
global LIMB_BITS: u32 = 24;
global LIMB_BYTES: u32 = 3;
// 2^24
global LIMB_BASE: Field = 16777216;
// The bits of a limb in the arrays `BigNumParams::new` takes, as the limbed implementation packs
// them: five limbs of 24 bits.
global PACKED_LIMB_BITS: u32 = 120;
// A carry of the product check is below 2^32 in magnitude. It is stored plus 2^32, in 33 bits.
global CARRY_OFFSET: Field = 4294967296;
global CARRY_BITS: u32 = 33;

pub struct BigNumParams<let N: u32, let MOD_BITS: u32> {
    pub has_multiplicative_inverse: bool,

    // @brief modulus: all BigNum operations are evaluated modulo this value
    pub modulus: [Field; (MOD_BITS + 23) / 24],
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
            (PACKED_LIMB_BITS * (N - 1) < MOD_BITS) & (MOD_BITS <= PACKED_LIMB_BITS * N),
            "N limbs of 120 bits do not match MOD_BITS",
        );
        let num_limbs = (MOD_BITS + 23) / 24;
        let mut limbs: [Field; (MOD_BITS + 23) / 24] = [0; (MOD_BITS + 23) / 24];
        for i in 0..N {
            let parts = split_packed_limb(modulus[i]);
            for j in 0..5 {
                let k = 5 * i + j;
                if k < num_limbs {
                    limbs[k] = parts[j];
                } else {
                    assert(parts[j] == 0, "BigNumParams::new: modulus out of range");
                }
            }
        }
        Self { has_multiplicative_inverse, modulus: limbs }
    }
}

impl<let N: u32, let MOD_BITS: u32> std::cmp::Eq for BigNumParams<N, MOD_BITS> {
    fn eq(self, other: Self) -> bool {
        (self.has_multiplicative_inverse == other.has_multiplicative_inverse)
            & (self.modulus == other.modulus)
    }
}

// The five limbs of 24 bits of a packed limb of 120 bits, least significant first. The packed limb
// is read 16 bits at a time: a shift by whole 16-bit words costs nothing on a 64-bit field, where
// a `u128` is such words.
fn split_packed_limb(x: u128) -> [Field; 5] {
    let w0 = x as u16;
    let w1 = (x >> 16) as u16;
    let w2 = (x >> 32) as u16;
    let w3 = (x >> 48) as u16;
    let w4 = (x >> 64) as u16;
    let w5 = (x >> 80) as u16;
    let w6 = (x >> 96) as u16;
    let w7 = (x >> 112) as u16;
    assert(w7 >> 8 == 0, "BigNumParams::new: limb out of range");
    let w1_low = w1 as u8;
    let w1_high = (w1 >> 8) as u8;
    let w4_low = w4 as u8;
    let w4_high = (w4 >> 8) as u8;
    [
        Field::from(w0) + 65536 * Field::from(w1_low),
        Field::from(w1_high) + 256 * Field::from(w2),
        Field::from(w3) + 65536 * Field::from(w4_low),
        Field::from(w4_high) + 256 * Field::from(w5),
        Field::from(w6) + 65536 * Field::from(w7),
    ]
}

pub struct RuntimeBigNum<let N: u32, let MOD_BITS: u32> {
    // Limbs of 24 bits, least significant first. They stand for any residue of the element: bytes
    // may bring in a value at or above the modulus, and a product is whichever residue the prover
    // supplies.
    pub limbs: [Field; (MOD_BITS + 23) / 24],
    pub params: BigNumParams<N, MOD_BITS>,
}

impl<let N: u32, let MOD_BITS: u32> RuntimeBigNum<N, MOD_BITS> {
    pub fn zero(params: BigNumParams<N, MOD_BITS>) -> Self {
        Self { limbs: [0; (MOD_BITS + 23) / 24], params }
    }

    pub fn one(params: BigNumParams<N, MOD_BITS>) -> Self {
        let mut result = Self::zero(params);
        result.limbs[0] = 1;
        result
    }

    // A limb is three of the bytes, so its bits need no range check.
    pub fn from_be_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        let num_limbs = (MOD_BITS + 23) / 24;
        let spare_bits = 8 * len - MOD_BITS;
        if spare_bits != 0 {
            assert(x[0] >> (8 - spare_bits as u8) == 0, "from_be_bytes: value out of range");
        }
        let mut limbs: [Field; (MOD_BITS + 23) / 24] = [0; (MOD_BITS + 23) / 24];
        for i in 0..num_limbs {
            let mut limb: Field = 0;
            for j in 0..LIMB_BYTES {
                // The index of the byte among the little-endian ones, most significant first.
                let k = LIMB_BYTES * i + (LIMB_BYTES - 1 - j);
                limb *= 256;
                if k < len {
                    limb += Field::from(x[len - 1 - k]);
                }
            }
            limbs[i] = limb;
        }
        Self { limbs, params }
    }

    pub fn from_le_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        let mut be_x: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..len {
            be_x[i] = x[len - 1 - i];
        }
        Self::from_be_bytes(params, be_x)
    }

    pub fn to_le_bytes(self) -> [u8; (MOD_BITS + 7) / 8] {
        let len = (MOD_BITS + 7) / 8;
        let num_limbs = (MOD_BITS + 23) / 24;
        let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..num_limbs {
            let bytes: [u8; 3] = self.limbs[i].to_le_bytes();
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
        // Safety: `assert_is_product` constrains the quotient, the remainder and the carries.
        let (quotient, remainder, low_carries, high_carries) =
            unsafe { __mul(self.limbs, other.limbs, params.modulus) };
        assert_is_product(
            self.limbs,
            other.limbs,
            params.modulus,
            quotient,
            remainder,
            low_carries,
            high_carries,
        );
        Self { limbs: remainder, params }
    }
}

// Asserts that `a * b == q * n + r` over the integers, for limbs of `a`, `b` and `n` below 2^24.
//
// With `A(x)` the polynomial whose coefficients are the limbs of `a`, and so on, the equality is
// `P(2^24) == 0` for `P = A * B - Q * N - R`, which holds exactly if `P == (2^24 - x) * C` for an
// integer polynomial `C`: the carries. `P` has degree `2 * L - 2`, so the two sides are equal as
// polynomials over the field once they agree at `2 * L - 1` points, which costs two products per
// point. Every coefficient involved is below 2^60 in magnitude, so equality over the field is
// equality over the integers.
fn assert_is_product<let L: u32>(
    a: [Field; L],
    b: [Field; L],
    n: [Field; L],
    q: [Field; L],
    r: [Field; L],
    low_carries: [Field; L],
    high_carries: [Field; L],
) {
    std::static_assert(L >= 2, "The product check needs two limbs");
    // A coefficient of `P` is below `L * 2^48` in magnitude, so a carry is at most
    // `L * (2^24 - 1) + 1`: below 2^32 up to `L = 256`. 171 limbs hold a modulus of 4096 bits.
    std::static_assert(L <= 171, "The product check takes at most 171 limbs");
    std::static_assert(
        std::field::modulus_num_bits() as u32 >= 61,
        "The field is too narrow for limbs of 24 bits",
    );
    for i in 0..L {
        q[i].assert_max_bit_size::<24>();
        r[i].assert_max_bit_size::<24>();
    }
    let num_carries = 2 * L - 2;
    for k in 0..num_carries {
        carry(low_carries, high_carries, k).assert_max_bit_size::<33>();
    }

    for point in 0..(2 * L - 1) {
        let x = Field::from(point);
        let mut a_x = 0;
        let mut b_x = 0;
        let mut n_x = 0;
        let mut q_x = 0;
        let mut r_x = 0;
        for i in 0..L {
            let k = L - 1 - i;
            a_x = a_x * x + a[k];
            b_x = b_x * x + b[k];
            n_x = n_x * x + n[k];
            q_x = q_x * x + q[k];
            r_x = r_x * x + r[k];
        }
        // The stored carries at `x`, and the offset they all hold.
        let mut stored_x = 0;
        let mut offset_x = 0;
        for i in 0..num_carries {
            let k = num_carries - 1 - i;
            stored_x = stored_x * x + carry(low_carries, high_carries, k);
            offset_x = offset_x * x + CARRY_OFFSET;
        }
        let c_x = stored_x - offset_x;
        assert_eq(a_x * b_x, q_x * n_x + r_x + (LIMB_BASE - x) * c_x);
    }
}

// Carry `k` of the `2 * L - 2` a product check takes, which two arrays of `L` hold.
fn carry<let L: u32>(low_carries: [Field; L], high_carries: [Field; L], k: u32) -> Field {
    if k < L {
        low_carries[k]
    } else {
        high_carries[k - L]
    }
}

// The quotient and remainder of `a * b` by `n`, and the carries `assert_is_product` takes: carry
// `k` is what coefficients `0..=k` of `A * B - Q * N - R` leave for coefficient `k + 1`, plus
// `CARRY_OFFSET`.
unconstrained fn __mul<let L: u32>(
    a: [Field; L],
    b: [Field; L],
    n: [Field; L],
) -> ([Field; L], [Field; L], [Field; L], [Field; L]) {
    let a = limbs_as_integers(a);
    let b = limbs_as_integers(b);
    let n = limbs_as_integers(n);

    // The product of two integers of `24 * L` bits.
    let product: u<48 * L> = integer_of(a) * integer_of(b);
    let modulus: u<48 * L> = integer_of(n);
    let mut quotient = product / modulus;
    let mut remainder = product % modulus;
    let mut q: [u64; L] = [0; L];
    let mut r: [u64; L] = [0; L];
    for i in 0..L {
        q[i] = (quotient as u32 & 0xffffff) as u64;
        r[i] = (remainder as u32 & 0xffffff) as u64;
        quotient = quotient >> 24;
        remainder = remainder >> 24;
    }

    let limb_base: u128 = 16777216;
    let offset: u128 = 4294967296;
    // A multiple of `limb_base` above any coefficient of `Q * N + R`.
    let lift: u128 = limb_base * 1099511627776;
    let mut low_carries: [Field; L] = [0; L];
    let mut high_carries: [Field; L] = [0; L];
    // The previous carry, plus `offset`.
    let mut stored = offset;
    for k in 0..(2 * L - 2) {
        let mut positive: u128 = stored + lift;
        let mut negative: u128 = offset;
        for i in 0..L {
            if i <= k {
                if k - i < L {
                    positive += (a[i] as u128) * (b[k - i] as u128);
                    negative += (q[i] as u128) * (n[k - i] as u128);
                }
            }
        }
        if k < L {
            negative += r[k] as u128;
        }
        // `carry * limb_base + lift`
        let lifted = positive - negative;
        assert(lifted % limb_base == 0, "__mul: the product does not match");
        stored = lifted / limb_base + offset - lift / limb_base;
        let carry = Field::unsafe_from(stored);
        if k < L {
            low_carries[k] = carry;
        } else {
            high_carries[k - L] = carry;
        }
    }

    let mut q_limbs: [Field; L] = [0; L];
    let mut r_limbs: [Field; L] = [0; L];
    for i in 0..L {
        q_limbs[i] = Field::unsafe_from(q[i]);
        r_limbs[i] = Field::unsafe_from(r[i]);
    }
    (q_limbs, r_limbs, low_carries, high_carries)
}

unconstrained fn limbs_as_integers<let L: u32>(limbs: [Field; L]) -> [u64; L] {
    let mut result: [u64; L] = [0; L];
    for i in 0..L {
        result[i] = u64::unsafe_from(limbs[i]);
    }
    result
}

// The integer with the limbs `limbs`, in twice its bits.
unconstrained fn integer_of<let L: u32>(limbs: [u64; L]) -> u<48 * L> {
    let mut result: u<48 * L> = 0;
    for i in 0..L {
        result = (result << 24) + (limbs[L - 1 - i] as u::<48 * L>);
    }
    result
}
