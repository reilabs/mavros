// `RuntimeBigNum` on native wide integers, for every field but bn254: an element is one
// `u<MOD_BITS>`, and the compiler lowers its arithmetic for the configured field, so nothing here
// depends on that field. Only what the RSA signature check needs is ported: construction, bytes
// and multiplication.

// The bits of a limb in the arrays `BigNumParams::new` takes, as the limbed implementation packs
// them.
global LIMB_BITS: u32 = 120;

pub struct BigNumParams<let N: u32, let MOD_BITS: u32> {
    pub has_multiplicative_inverse: bool,

    // @brief modulus: all BigNum operations are evaluated modulo this value
    pub modulus: u<MOD_BITS>,
}

impl<let N: u32, let MOD_BITS: u32> BigNumParams<N, MOD_BITS> {
    // Takes the modulus as `N` limbs of 120 bits, least significant first, as the limbed
    // implementation does. A reduction by a wide modulus needs no `redc_param`.
    pub fn new(
        has_multiplicative_inverse: bool,
        modulus: [u128; N],
        _redc_param: [u128; N],
    ) -> Self {
        std::static_assert(
            (LIMB_BITS * (N - 1) < MOD_BITS) & (MOD_BITS <= LIMB_BITS * N),
            "N limbs of 120 bits do not match MOD_BITS",
        );
        let top_bits = MOD_BITS - LIMB_BITS * (N - 1);
        let mut value: u<MOD_BITS> = 0;
        for i in 0..N {
            let limb = modulus[N - 1 - i];
            let limb_bits = if i == 0 { top_bits } else { LIMB_BITS };
            // A limb past its bits would be shifted out of the modulus below.
            assert(limb >> (limb_bits as u128) == 0, "BigNumParams::new: limb out of range");
            value = (value << (LIMB_BITS as u::<MOD_BITS>)) + (limb as u::<MOD_BITS>);
        }
        Self { has_multiplicative_inverse, modulus: value }
    }
}

impl<let N: u32, let MOD_BITS: u32> std::cmp::Eq for BigNumParams<N, MOD_BITS> {
    fn eq(self, other: Self) -> bool {
        (self.has_multiplicative_inverse == other.has_multiplicative_inverse)
            & (self.modulus == other.modulus)
    }
}

pub struct RuntimeBigNum<let N: u32, let MOD_BITS: u32> {
    // Any `u<MOD_BITS>` standing for its residue: bytes may bring in a value at or above the
    // modulus, while multiplication returns the residue below it.
    pub value: u<MOD_BITS>,
    pub params: BigNumParams<N, MOD_BITS>,
}

impl<let N: u32, let MOD_BITS: u32> RuntimeBigNum<N, MOD_BITS> {
    pub fn zero(params: BigNumParams<N, MOD_BITS>) -> Self {
        Self { value: 0, params }
    }

    pub fn one(params: BigNumParams<N, MOD_BITS>) -> Self {
        Self { value: 1, params }
    }

    // Bytes enter 64 bits at a time: a `u64` is a whole number of limbs on every field, so placing
    // one costs a shift by whole limbs.
    pub fn from_be_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        std::static_assert(MOD_BITS >= 64, "MOD_BITS is below one chunk");
        let spare_bits = 8 * len - MOD_BITS;
        if spare_bits != 0 {
            assert(x[0] >> (8 - spare_bits as u8) == 0, "from_be_bytes: value out of range");
        }
        let mut value: u<MOD_BITS> = 0;
        let mut chunk: u64 = 0;
        for i in 0..len {
            chunk = chunk * 256 + (x[i] as u64);
            // A chunk ends where 8 divides the bytes left.
            if (len - 1 - i) % 8 == 0 {
                value = (value << 64) + (chunk as u::<MOD_BITS>);
                chunk = 0;
            }
        }
        Self { value, params }
    }

    pub fn from_le_bytes(params: BigNumParams<N, MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        let len = (MOD_BITS + 7) / 8;
        let mut be_x: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        for i in 0..len {
            be_x[i] = x[len - 1 - i];
        }
        Self::from_be_bytes(params, be_x)
    }

    // Bytes leave 64 bits at a time, as they enter.
    pub fn to_le_bytes(self) -> [u8; (MOD_BITS + 7) / 8] {
        let len = (MOD_BITS + 7) / 8;
        let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        let mut rest = self.value;
        let mut chunk: u64 = 0;
        for i in 0..len {
            if i % 8 == 0 {
                chunk = rest as u64;
                // The last chunk leaves nothing to shift down.
                if i + 8 < len {
                    rest = rest >> 64;
                }
            }
            result[i] = chunk as u8;
            chunk = chunk >> 8;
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
        Self { value: params.modulus, params }
    }

    pub fn modulus_bits() -> u32 {
        MOD_BITS
    }

    pub fn num_limbs() -> u32 {
        N
    }
}

impl<let N: u32, let MOD_BITS: u32> std::ops::Mul for RuntimeBigNum<N, MOD_BITS> {
    // The product of two elements has up to `2 * MOD_BITS` bits, and its residue is below the
    // modulus.
    fn mul(self, other: Self) -> Self {
        let params = self.params;
        assert(params == other.params);
        let modulus = params.modulus as u::<2 * MOD_BITS>;
        let product = (self.value as u::<2 * MOD_BITS>) * (other.value as u::<2 * MOD_BITS>);
        Self { value: (product % modulus) as u::<MOD_BITS>, params }
    }
}
