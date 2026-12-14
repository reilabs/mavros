//! `Fr` stands in for the BN254 scalar field in code that is compiled for more than one field.
//!
//! Under BN254 `Fr` is `Field`, and every function here is the `Field` operation it is named
//! after, so code written against `Fr` costs what the same code costs written against `Field`.
//!
//! Under any other field `Fr` is a 256-bit integer. `+`, `-` and `*` wrap at `2^256` and `/` is
//! integer division, so each field operation is one wide-integer operation on operands of the
//! field's size, but it is not the BN254 field's arithmetic: `WRONG-MATH` marks each such place.
//! A circuit built on `Fr` under such a field does the work of the BN254 circuit and computes
//! other values. It measures a prover and proves nothing about its inputs.
//!
//! A check that holds only in the BN254 field goes through [`check`], [`check_eq`] or
//! [`check_mul_eq`]. They assert under BN254. Under any other field they keep the compared values
//! in the circuit and accept every outcome: `RELAXED-CHECK` marks them.

// BN254: the native field
// ================================================================================================

#[field(bn254)]
pub type Fr = Field;

/// The type a literal has where it is handed to [`fr`].
#[field(bn254)]
pub type FrLiteral = Field;

/// The element a literal or a constant names.
#[field(bn254)]
pub fn fr(x: FrLiteral) -> Fr {
    x
}

#[field(bn254)]
pub fn fr_array<let N: u32>(x: [FrLiteral; N]) -> [Fr; N] {
    x
}

/// An entry-point integer as an element, reduced modulo the field.
#[field(bn254)]
pub fn from_u256(x: u256) -> Fr {
    std::convert::UnsafeFrom::unsafe_from(x)
}

/// The element's canonical value, for an entry point to return.
#[field(bn254)]
pub fn to_u256(x: Fr) -> u256 {
    std::convert::UnsafeFrom::unsafe_from(x)
}

#[field(bn254)]
pub fn from_u64(x: u64) -> Fr {
    Field::from(x)
}

#[field(bn254)]
pub fn from_bool(x: bool) -> Fr {
    x as Field
}

/// The element little-endian `bytes` spell, which must be below the BN254 prime.
#[field(bn254)]
pub fn from_le_bytes_checked<let N: u32>(bytes: [u8; N]) -> Fr {
    Field::from_le_bytes_checked(bytes)
}

/// The low 32 bits of the element's canonical value.
#[field(bn254)]
pub fn to_u32(x: Fr) -> u32 {
    std::convert::UnsafeFrom::unsafe_from(x)
}

#[field(bn254)]
pub fn to_le_bits<let N: u32>(x: Fr) -> [bool; N] {
    x.to_le_bits()
}

#[field(bn254)]
pub fn sgn0(x: Fr) -> bool {
    x.sgn0()
}

#[field(bn254)]
pub fn pow_32(x: Fr, exponent: Field) -> Fr {
    x.pow_32(exponent)
}

#[field(bn254)]
pub fn as_witness(x: Fr) {
    std::as_witness(x);
}

/// Asserts `a < b` as integers.
#[field(bn254)]
pub fn assert_lt(a: Fr, b: Fr) {
    std::field::bn254::assert_lt(a, b);
}

/// Asserts `condition`, which holds only where `Fr` is the BN254 field.
#[field(bn254)]
pub fn check<let N: u32>(condition: bool, message: str<N>) {
    assert(condition, message);
}

/// Asserts `a == b`, which holds only where `Fr` is the BN254 field.
#[field(bn254)]
pub fn check_eq<let N: u32>(a: Fr, b: Fr, message: str<N>) {
    assert(a == b, message);
}

/// Asserts `a * b == c`, which holds only where `Fr` is the BN254 field. The product is formed
/// here because a product and the equality it is asserted in share one constraint, which a product
/// handed to [`check_eq`] does not.
#[field(bn254)]
pub fn check_mul_eq<let N: u32>(a: Fr, b: Fr, c: Fr, message: str<N>) {
    assert(a * b == c, message);
}

// Every other field: 256-bit integers
// ================================================================================================

#[field(not(bn254))]
pub struct Fr {
    v: u256,
}

#[field(not(bn254))]
global BN254_MODULUS: u256 =
    21888242871839275222246405745257275088548364400416034343698204186575808495617;

/// The type a literal has where it is handed to [`fr`].
#[field(not(bn254))]
pub type FrLiteral = u256;

/// The element a literal or a constant names. The value is kept as written.
#[field(not(bn254))]
pub fn fr(x: FrLiteral) -> Fr {
    Fr { v: x }
}

#[field(not(bn254))]
pub fn fr_array<let N: u32>(x: [FrLiteral; N]) -> [Fr; N] {
    x.map(|v| Fr { v })
}

#[field(not(bn254))]
pub fn from_u256(x: u256) -> Fr {
    Fr { v: x }
}

#[field(not(bn254))]
pub fn to_u256(x: Fr) -> u256 {
    x.v
}

#[field(not(bn254))]
pub fn from_u64(x: u64) -> Fr {
    Fr { v: x as u256 }
}

#[field(not(bn254))]
pub fn from_bool(x: bool) -> Fr {
    Fr { v: x as u256 }
}

/// The integer little-endian `bytes` spell, which must be below the BN254 prime.
#[field(not(bn254))]
pub fn from_le_bytes_checked<let N: u32>(bytes: [u8; N]) -> Fr {
    std::static_assert(N <= 32, "an Fr holds at most 32 bytes");
    let mut v: u256 = 0;
    for i in 0..N {
        v = v * 256 + (bytes[N - 1 - i] as u256);
    }
    assert(v < BN254_MODULUS, "input bytes are not a canonical field representation");
    Fr { v }
}

#[field(not(bn254))]
pub fn to_u32(x: Fr) -> u32 {
    x.v as u32
}

/// The low `N` bits of the integer, lowest first, read off its 32-bit limbs.
///
/// RELAXED-CHECK: bits at and above `N` are dropped, where BN254 asserts the element is below
/// `2^N`. An integer that stands in for a field element fills all 256 bits.
#[field(not(bn254))]
pub fn to_le_bits<let N: u32>(x: Fr) -> [bool; N] {
    std::static_assert(N <= 256, "an Fr decomposes into at most 256 bits");
    let limbs = (N + 31) / 32;
    let mut bits = [false; N];
    let mut rest = x.v;
    for k in 0..limbs {
        let limb: [bool; 32] = Field::from(rest as u32).to_le_bits();
        for i in 0..32 {
            if 32 * k + i < N {
                bits[32 * k + i] = limb[i];
            }
        }
        if k + 1 < limbs {
            rest = rest >> 32;
        }
    }
    bits
}

#[field(not(bn254))]
pub fn sgn0(x: Fr) -> bool {
    (x.v as u8) % 2 == 1
}

/// `x` to the power `exponent`, which must be below `2^32`, by square and multiply from the
/// exponent's highest set bit: the multiplications `Field::pow_32` is left with once a constant
/// exponent is folded into it.
#[field(not(bn254))]
pub fn pow_32(x: Fr, exponent: Field) -> Fr {
    let exponent: u32 = std::convert::UnsafeFrom::unsafe_from(exponent);
    let mut r = Fr { v: 1 };
    let mut started = false;
    for i in 0..32 {
        let bit = (exponent >> (31 - i)) % 2 == 1;
        if started {
            r = r * r;
            if bit {
                r = r * x;
            }
        } else if bit {
            r = x;
            started = true;
        }
    }
    r
}

/// An integer is held in the circuit as it is, so there is nothing to do.
#[field(not(bn254))]
pub fn as_witness(_x: Fr) {}

/// Asserts `a < b` as integers.
#[field(not(bn254))]
pub fn assert_lt(a: Fr, b: Fr) {
    assert(a.v < b.v);
}

#[field(not(bn254))]
unconstrained fn copy_of(x: bool) -> bool {
    x
}

/// RELAXED-CHECK: `condition` is computed and bound to a copy of itself that the constraint system
/// cannot see through, so everything it is computed from stays in the circuit and both outcomes
/// satisfy it.
#[field(not(bn254))]
pub fn check<let N: u32>(condition: bool, _message: str<N>) {
    // Safety: the copy is constrained to equal `condition`.
    let copy = unsafe { copy_of(condition) };
    assert(condition == copy);
}

/// RELAXED-CHECK: as [`check`], on the comparison `a == b`.
#[field(not(bn254))]
pub fn check_eq<let N: u32>(a: Fr, b: Fr, message: str<N>) {
    check(a.v == b.v, message);
}

/// RELAXED-CHECK: as [`check`], on the comparison `a * b == c`.
#[field(not(bn254))]
pub fn check_mul_eq<let N: u32>(a: Fr, b: Fr, c: Fr, message: str<N>) {
    check_eq(a * b, c, message);
}

// WRONG-MATH: the sum modulo `2^256`, where BN254 reduces modulo its prime.
#[field(not(bn254))]
impl std::ops::Add for Fr {
    fn add(self, other: Self) -> Self {
        Fr { v: ((self.v as u257) + (other.v as u257)) as u256 }
    }
}

// WRONG-MATH: the difference modulo `2^256`, where BN254 reduces modulo its prime.
#[field(not(bn254))]
impl std::ops::Sub for Fr {
    fn sub(self, other: Self) -> Self {
        Fr { v: ((self.v as i258) - (other.v as i258)) as u256 }
    }
}

// WRONG-MATH: the product modulo `2^256`, where BN254 reduces modulo its prime.
#[field(not(bn254))]
impl std::ops::Mul for Fr {
    fn mul(self, other: Self) -> Self {
        Fr { v: ((self.v as u512) * (other.v as u512)) as u256 }
    }
}

// WRONG-MATH: the integer quotient, where BN254 multiplies by the inverse. Integer division by
// zero traps, so a zero divisor gives zero.
#[field(not(bn254))]
impl std::ops::Div for Fr {
    fn div(self, other: Self) -> Self {
        if other.v == 0 {
            Fr { v: 0 }
        } else {
            Fr { v: self.v / other.v }
        }
    }
}

// WRONG-MATH: `2^256 - x`, where BN254 gives its prime less `x`.
#[field(not(bn254))]
impl std::ops::Neg for Fr {
    fn neg(self) -> Self {
        Fr { v: 0 } - self
    }
}

#[field(not(bn254))]
impl std::cmp::Eq for Fr {
    fn eq(self, other: Self) -> bool {
        self.v == other.v
    }
}
