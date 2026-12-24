// `RuntimeBigNum` on a native wide integer, with `(a * b) % n` as its product.

pub struct BigNumParams<let MOD_BITS: u32> {
    pub modulus: u<MOD_BITS>,
}

impl<let MOD_BITS: u32> BigNumParams<MOD_BITS> {
    pub fn from_be_bytes<let B: u32>(modulus: [u8; B]) -> Self {
        Self { modulus: integer_of_be_bytes(modulus) }
    }
}

impl<let MOD_BITS: u32> std::cmp::Eq for BigNumParams<MOD_BITS> {
    fn eq(self, other: Self) -> bool {
        self.modulus == other.modulus
    }
}

// The integer with the big-endian bytes `x`, a 64-bit word at a time.
fn integer_of_be_bytes<let MOD_BITS: u32, let B: u32>(x: [u8; B]) -> u<MOD_BITS> {
    std::static_assert(
        (8 * B == MOD_BITS) & (MOD_BITS % 64 == 0),
        "The bytes fill MOD_BITS, a whole number of 64-bit words",
    );
    let mut result: u<MOD_BITS> = 0;
    let mut chunk: u64 = 0;
    for i in 0..B {
        chunk = chunk * 256 + (x[i] as u64);
        if i % 8 == 7 {
            result = (result << 64) + (chunk as u::<MOD_BITS>);
            chunk = 0;
        }
    }
    result
}

pub struct RuntimeBigNum<let MOD_BITS: u32> {
    pub value: u<MOD_BITS>,
    pub params: BigNumParams<MOD_BITS>,
}

impl<let MOD_BITS: u32> RuntimeBigNum<MOD_BITS> {
    pub fn one(params: BigNumParams<MOD_BITS>) -> Self {
        Self { value: 1, params }
    }

    pub fn from_be_bytes(params: BigNumParams<MOD_BITS>, x: [u8; (MOD_BITS + 7) / 8]) -> Self {
        Self { value: integer_of_be_bytes(x), params }
    }

    // The bytes of each 64-bit word, low word first.
    pub fn to_le_bytes(self) -> [u8; (MOD_BITS + 7) / 8] {
        let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];
        let mut rest = self.value;
        for k in 0..MOD_BITS / 64 {
            let word = rest as u64;
            for j in 0..8 {
                result[8 * k + j] = (word >> ((8 * j) as u64)) as u8;
            }
            rest = rest >> 64;
        }
        result
    }
}

impl<let MOD_BITS: u32> std::ops::Mul for RuntimeBigNum<MOD_BITS> {
    fn mul(self, other: Self) -> Self {
        let params = self.params;
        assert(params == other.params);
        let modulus = params.modulus as u::<2 * MOD_BITS>;
        let product = (self.value as u::<2 * MOD_BITS>) * (other.value as u::<2 * MOD_BITS>);
        Self { value: (product % modulus) as u::<MOD_BITS>, params }
    }
}
