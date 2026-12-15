//! The BLS12-381 scalar field, stored as four Montgomery-form cells.
//!
//! The arithmetic is in [`mavros_limb_arith::bls12_381`], which the WASM runtime shares. It shares
//! no generic code with the arkworks field behind bn254, and that module says why. The cells are
//! the Montgomery limbs that arkworks stores for the same element.

use std::{
    cmp::Ordering,
    fmt,
    ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign},
};

use mavros_limb_arith::bls12_381 as arith;

use crate::field::{
    element::FieldElement,
    mavros_field::{FieldId, MavrosField, foreign_element},
};

// FIELD DEFINITION
// ================================================================================================

pub use mavros_limb_arith::bls12_381::MODULUS;

/// An element of the BLS12-381 scalar field, held as `x·R mod p` for the integer `x` it denotes.
///
/// Every operation keeps the cells below `p`. A value built from frame cells past the modulus
/// ([`MavrosField::from_frame_cells`]) is kept as given and denotes no element.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bls12_381([u64; 4]);

impl Bls12_381 {
    /// The additive identity.
    pub const ZERO: Bls12_381 = Bls12_381([0; 4]);

    /// The multiplicative identity.
    pub const ONE: Bls12_381 = Bls12_381(arith::ONE);

    /// The element denoting the little-endian integer `limbs`, or `None` if it is not below the
    /// modulus.
    #[inline]
    #[must_use]
    pub const fn from_canonical(limbs: [u64; 4]) -> Option<Bls12_381> {
        if arith::is_canonical(limbs) {
            Some(Bls12_381(arith::to_montgomery(limbs)))
        } else {
            None
        }
    }

    /// The canonical integer this element denotes, as little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn value(self) -> [u64; 4] {
        arith::from_montgomery(self.0)
    }

    /// The element's storage cells.
    #[inline]
    pub(crate) fn cells(&self) -> &[u64] {
        &self.0
    }

    /// Whether this is the additive identity.
    #[inline]
    #[must_use]
    pub fn is_zero(self) -> bool {
        self == Bls12_381::ZERO
    }

    /// Whether this is the multiplicative identity.
    #[inline]
    #[must_use]
    pub fn is_one(self) -> bool {
        self == Bls12_381::ONE
    }

    /// Raises this element to `exp` (little-endian 64-bit limbs).
    #[must_use]
    pub fn pow(self, exp: impl AsRef<[u64]>) -> Bls12_381 {
        Bls12_381(arith::pow(self.0, exp.as_ref()))
    }

    /// The multiplicative inverse, or `None` for zero.
    #[must_use]
    pub fn inverse(self) -> Option<Bls12_381> {
        arith::inverse(self.0).map(Bls12_381)
    }
}

// ARITHMETIC
// ================================================================================================

impl Add for Bls12_381 {
    type Output = Bls12_381;

    #[inline]
    fn add(self, rhs: Bls12_381) -> Bls12_381 {
        Bls12_381(arith::add(self.0, rhs.0))
    }
}

impl Sub for Bls12_381 {
    type Output = Bls12_381;

    #[inline]
    fn sub(self, rhs: Bls12_381) -> Bls12_381 {
        Bls12_381(arith::sub(self.0, rhs.0))
    }
}

impl Mul for Bls12_381 {
    type Output = Bls12_381;

    #[inline]
    fn mul(self, rhs: Bls12_381) -> Bls12_381 {
        Bls12_381(arith::mul(self.0, rhs.0))
    }
}

impl Div for Bls12_381 {
    type Output = Bls12_381;

    /// # Panics
    ///
    /// If `rhs` is zero.
    #[inline]
    fn div(self, rhs: Bls12_381) -> Bls12_381 {
        self * rhs
            .inverse()
            .expect("division by zero in the BLS12-381 scalar field")
    }
}

impl Neg for Bls12_381 {
    type Output = Bls12_381;

    #[inline]
    fn neg(self) -> Bls12_381 {
        Bls12_381(arith::neg(self.0))
    }
}

impl AddAssign for Bls12_381 {
    #[inline]
    fn add_assign(&mut self, rhs: Bls12_381) {
        *self = *self + rhs;
    }
}

impl SubAssign for Bls12_381 {
    #[inline]
    fn sub_assign(&mut self, rhs: Bls12_381) {
        *self = *self - rhs;
    }
}

impl MulAssign for Bls12_381 {
    #[inline]
    fn mul_assign(&mut self, rhs: Bls12_381) {
        *self = *self * rhs;
    }
}

// CONVERSIONS AND FORMATTING
// ================================================================================================

// Every `u128` is below the modulus, so the unsigned integers convert without a reduction.
impl From<u128> for Bls12_381 {
    #[inline]
    fn from(value: u128) -> Bls12_381 {
        Bls12_381(arith::to_montgomery([
            value as u64,
            (value >> 64) as u64,
            0,
            0,
        ]))
    }
}

impl From<bool> for Bls12_381 {
    #[inline]
    fn from(value: bool) -> Bls12_381 {
        Bls12_381::from(u64::from(value))
    }
}

macro_rules! from_unsigned {
    ($($ty:ty),*) => {
        $(
            impl From<$ty> for Bls12_381 {
                #[inline]
                fn from(value: $ty) -> Bls12_381 {
                    Bls12_381(arith::to_montgomery([u64::from(value), 0, 0, 0]))
                }
            }
        )*
    };
}

from_unsigned!(u8, u16, u32, u64);

// A negative integer denotes `p - |value|`.
macro_rules! from_signed {
    ($($ty:ty),*) => {
        $(
            impl From<$ty> for Bls12_381 {
                #[inline]
                fn from(value: $ty) -> Bls12_381 {
                    let magnitude = Bls12_381::from(value.unsigned_abs());
                    if value < 0 { -magnitude } else { magnitude }
                }
            }
        )*
    };
}

from_signed!(i8, i16, i32, i64, i128);

// Ordered by the integers the elements denote.
impl Ord for Bls12_381 {
    fn cmp(&self, other: &Bls12_381) -> Ordering {
        self.value().iter().rev().cmp(other.value().iter().rev())
    }
}

impl PartialOrd for Bls12_381 {
    fn partial_cmp(&self, other: &Bls12_381) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The decimal digits of the integer `limbs`, by repeated division by `10^19`, the largest power
/// of ten in a limb.
fn decimal(limbs: [u64; 4]) -> String {
    const CHUNK: u64 = 10_000_000_000_000_000_000;
    let mut rest = limbs;
    let mut chunks = Vec::new();
    loop {
        let dividend = rest;
        chunks.push(mavros_limb_arith::divide_by_limb(
            &mut rest, &dividend, CHUNK,
        ));
        if rest == [0; 4] {
            break;
        }
    }
    let mut digits = chunks.pop().map(|top| top.to_string()).unwrap_or_default();
    for chunk in chunks.iter().rev() {
        digits.push_str(&format!("{chunk:019}"));
    }
    digits
}

impl fmt::Display for Bls12_381 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&decimal(self.value()))
    }
}

impl fmt::Debug for Bls12_381 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// VM FIELD
// ================================================================================================

const _: () = assert!(size_of::<Bls12_381>() == 32 && align_of::<Bls12_381>() <= align_of::<u64>());

/// The BLS12-381 scalar field, stored as its four Montgomery-form cells.
///
/// # Safety
///
/// `repr(transparent)` over a `[u64; 4]` makes the value exactly the cells that `to_frame_cells`
/// writes. Every bit pattern of those cells is a valid `Bls12_381`, because they are plain integers
/// with no niche. `ZERO` is the all-zero cells.
unsafe impl MavrosField for Bls12_381 {
    const ID: FieldId = FieldId::Bls12381;
    const STORAGE_CELLS: usize = 4;
    const CANONICAL_LIMBS: usize = 4;
    type Limbs = [u64; 4];
    const ZERO: Self = Bls12_381::ZERO;
    const ONE: Self = Bls12_381::ONE;

    fn inverse(&self) -> Option<Self> {
        Bls12_381::inverse(*self)
    }

    #[track_caller]
    fn from_element(value: FieldElement) -> Self {
        match value {
            FieldElement::Bls12381(value) => value,
            _ => foreign_element(value, FieldId::Bls12381),
        }
    }

    fn to_element(self) -> FieldElement {
        FieldElement::Bls12381(self)
    }

    fn from_frame_cells(cells: &[u64]) -> Self {
        // The cells are kept as given, so a punned `u64` or cells past the modulus survive.
        Bls12_381([cells[0], cells[1], cells[2], cells[3]])
    }

    fn from_frame_cells_checked(cells: &[u64]) -> Option<Self> {
        let cells = [cells[0], cells[1], cells[2], cells[3]];
        arith::is_canonical(cells).then_some(Bls12_381(cells))
    }

    fn to_frame_cells(self, out: &mut [u64]) {
        out[..Self::STORAGE_CELLS].copy_from_slice(&self.0);
    }

    fn storage_cell0(self) -> u64 {
        self.0[0]
    }

    fn to_canonical_limbs(self) -> [u64; 4] {
        self.value()
    }

    fn from_canonical_limbs(limbs: &[u64]) -> Option<Self> {
        assert!(
            limbs.len() <= Self::CANONICAL_LIMBS,
            "{} limbs do not fit a BLS12-381 element's {} canonical limbs",
            limbs.len(),
            Self::CANONICAL_LIMBS
        );
        let mut padded = [0u64; 4];
        padded[..limbs.len()].copy_from_slice(limbs);
        Bls12_381::from_canonical(padded)
    }

    /// Arkworks' sampler, so a seeded `rng` reproduces the elements that `Fr::rand` would draw.
    ///
    /// This is rejection sampling over 255-bit draws, taken directly as the cells. A draw of `p` or
    /// more is redrawn, which keeps the accepted draws uniform, and about 9% are redrawn. Every
    /// cell below `p` is the Montgomery form of exactly one element, so the elements are uniform
    /// too.
    fn random<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        loop {
            let draw = [
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64() & (u64::MAX >> 1),
            ];
            if arith::is_canonical(draw) {
                return Bls12_381(draw);
            }
        }
    }

    fn canonical_cmp(self, other: Self) -> Ordering {
        self.cmp(&other)
    }
}

// TESTS
// ================================================================================================

#[cfg(test)]
mod tests {
    use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, UniformRand};
    use ark_std::rand::RngCore;

    use super::*;

    /// arkworks' BLS12-381 scalar field, the reference the hand-written arithmetic is checked
    /// against.
    type Oracle = ark_bls12_381::Fr;

    fn oracle(value: Bls12_381) -> Oracle {
        Oracle::from_bigint(BigInt(value.value())).expect("a canonical value")
    }

    /// Whether `value` is `expected`, both as the integer and as the storage cells.
    fn agrees(value: Bls12_381, expected: Oracle) -> bool {
        value.value() == expected.into_bigint().0 && value.0 == expected.0.0
    }

    /// The modulus minus `n`, as limbs.
    fn below_modulus(n: u64) -> [u64; 4] {
        let mut limbs = MODULUS;
        limbs[0] -= n;
        limbs
    }

    /// Values at the boundaries the reductions branch on, and random ones.
    fn samples() -> Vec<Bls12_381> {
        let half = (Oracle::from(-1i64) / Oracle::from(2u64)).into_bigint().0;
        let edges = [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [2, 0, 0, 0],
            [u64::MAX, 0, 0, 0],
            [0, 1, 0, 0],
            [u64::MAX, u64::MAX, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1 << 62],
            half,
            below_modulus(2),
            below_modulus(1),
            arith::ONE,
        ];
        let mut rng = ark_std::test_rng();
        edges
            .into_iter()
            .map(|limbs| Bls12_381::from_canonical(limbs).unwrap())
            .chain((0..200).map(|_| Bls12_381::random(&mut rng)))
            .collect()
    }

    #[test]
    fn the_constants_match_arkworks() {
        assert_eq!(MODULUS, <Oracle as PrimeField>::MODULUS.0);
        assert_eq!(Bls12_381::ONE.0, <Oracle as Field>::ONE.0.0);
        assert_eq!(<Oracle as PrimeField>::MODULUS_BIT_SIZE, 255);
        assert!(agrees(Bls12_381::ZERO, <Oracle as AdditiveGroup>::ZERO));
        assert!(agrees(Bls12_381::ONE, <Oracle as Field>::ONE));
    }

    #[test]
    fn arithmetic_matches_arkworks() {
        let values = samples();
        for &a in &values {
            for &b in &values {
                assert!(agrees(a + b, oracle(a) + oracle(b)), "{a} + {b}");
                assert!(agrees(a - b, oracle(a) - oracle(b)), "{a} - {b}");
                assert!(agrees(a * b, oracle(a) * oracle(b)), "{a} * {b}");
            }
            assert!(agrees(-a, -oracle(a)), "-{a}");
        }
        // Division and powers are costlier, so they take a subset.
        for &a in values.iter().take(40) {
            for &b in values.iter().take(40) {
                if !b.is_zero() {
                    assert!(agrees(a / b, oracle(a) / oracle(b)), "{a} / {b}");
                }
            }
            match (a.inverse(), oracle(a).inverse()) {
                (Some(inverse), Some(expected)) => assert!(agrees(inverse, expected)),
                (None, None) => assert!(a.is_zero()),
                other => panic!("inverse of {a}: {other:?}"),
            }
            for exponent in [0, 1, 2, 7, 63, 64, u64::MAX] {
                assert!(agrees(a.pow([exponent]), oracle(a).pow([exponent])));
            }
            assert!(agrees(a.pow([3, 1]), oracle(a).pow([3, 1])));
            assert!(agrees(
                a.pow(below_modulus(1)),
                oracle(a).pow(below_modulus(1))
            ));
        }
    }

    #[test]
    fn random_products_match_arkworks() {
        let mut rng = ark_std::test_rng();
        for _ in 0..20_000 {
            let (a, b) = (Oracle::rand(&mut rng), Oracle::rand(&mut rng));
            let (x, y) = (Bls12_381(a.0.0), Bls12_381(b.0.0));
            assert!(agrees(x * y, a * b));
            assert!(agrees(x + y, a + b));
            assert!(agrees(x - y, a - b));
        }
    }

    #[test]
    fn random_inverses_match_arkworks() {
        let mut rng = ark_std::test_rng();
        for _ in 0..2_000 {
            let a = Oracle::rand(&mut rng);
            let x = Bls12_381(a.0.0);
            assert!(agrees(x.inverse().unwrap(), a.inverse().unwrap()), "{x}");
        }
    }

    #[test]
    fn integers_embed_as_arkworks_does() {
        let mut rng = ark_std::test_rng();
        let wide: Vec<u128> = [0, 1, u128::from(u64::MAX), u128::MAX, u128::MAX << 64]
            .into_iter()
            .chain((0..400).map(|_| u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64())))
            .collect();
        for value in wide {
            assert!(
                agrees(Bls12_381::from(value), Oracle::from(value)),
                "{value}"
            );
            assert!(agrees(
                Bls12_381::from(value as u64),
                Oracle::from(value as u64)
            ));
            let signed = value as i128;
            assert!(
                agrees(Bls12_381::from(signed), Oracle::from(signed)),
                "{signed}"
            );
            assert!(agrees(
                Bls12_381::from(signed as i64),
                Oracle::from(signed as i64)
            ));
        }
        for value in [i8::MIN, -1, 0, 1, i8::MAX] {
            assert!(agrees(Bls12_381::from(value), Oracle::from(value)));
            assert!(agrees(
                Bls12_381::from(i32::from(value)),
                Oracle::from(i32::from(value))
            ));
        }
        assert!(agrees(Bls12_381::from(u8::MAX), Oracle::from(u8::MAX)));
        assert!(agrees(Bls12_381::from(u32::MAX), Oracle::from(u32::MAX)));
        assert_eq!(Bls12_381::from(true), Bls12_381::ONE);
        assert_eq!(Bls12_381::from(false), Bls12_381::ZERO);
    }

    #[test]
    fn any_four_limbs_reduce_as_arkworks_does() {
        let mut rng = ark_std::test_rng();
        let draws = [MODULUS, [u64::MAX; 4], [0; 4]]
            .into_iter()
            .chain((0..400).map(|_| core::array::from_fn(|_| rng.next_u64())));
        for limbs in draws {
            let expected = Oracle::from_le_bytes_mod_order(
                &limbs
                    .iter()
                    .flat_map(|limb| limb.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            assert_eq!(arith::reduce(limbs), expected.into_bigint().0, "{limbs:?}");
        }
    }

    #[test]
    fn storage_is_the_arkworks_montgomery_cells() {
        for value in samples() {
            let mut cells = [0u64; 4];
            value.to_frame_cells(&mut cells);
            assert_eq!(cells, oracle(value).0.0);
            // SAFETY: a `Bls12_381` is `repr(transparent)` over a `[u64; 4]`.
            assert_eq!(unsafe { *(cells.as_ptr() as *const Bls12_381) }, value);
            assert_eq!(<Bls12_381 as MavrosField>::from_frame_cells(&cells), value);
            assert_eq!(value.storage_cell0(), cells[0]);
            assert_eq!(
                <Bls12_381 as MavrosField>::from_canonical_limbs(&value.to_canonical_limbs()),
                Some(value)
            );
        }
        // `ONE` is stored in Montgomery form, which differs from the integer 1.
        assert_ne!(Bls12_381::ONE.storage_cell0(), 1);
        // A punned `u64`, and cells past the modulus, are kept as given.
        for cells in [[7, 0, 0, 0], [u64::MAX; 4]] {
            assert_eq!(
                <Bls12_381 as MavrosField>::from_frame_cells(&cells).0,
                cells
            );
        }
        let from = <Bls12_381 as MavrosField>::from_canonical_limbs;
        assert_eq!(from(&MODULUS), None);
        assert_eq!(from(&below_modulus(1)), Some(-Bls12_381::ONE));
        assert_eq!(from(&[]), Some(Bls12_381::ZERO));
        assert_eq!(from(&[5, 1]), Some(Bls12_381::from((1u128 << 64) | 5)));
        assert_eq!(<Bls12_381 as MavrosField>::ZERO.0, [0; 4]);
    }

    #[test]
    #[should_panic(expected = "do not fit")]
    fn from_canonical_limbs_rejects_too_many_limbs() {
        let _ = <Bls12_381 as MavrosField>::from_canonical_limbs(&[0; 5]);
    }

    #[test]
    fn try_from_canonical_limbs_refuses_without_panicking() {
        let from = <Bls12_381 as MavrosField>::try_from_canonical_limbs;
        assert_eq!(from(&[7, 0, 0, 0, 0, 0]), Some(Bls12_381::from(7u64)));
        assert_eq!(from(&[0, 0, 0, 0, 1]), None);
        assert_eq!(from(&MODULUS), None);
    }

    #[test]
    fn order_and_formatting_are_the_integers() {
        let values = samples();
        for &a in &values {
            for &b in values.iter().take(32) {
                assert_eq!(a.cmp(&b), oracle(a).cmp(&oracle(b)));
                assert_eq!(a.canonical_cmp(b), oracle(a).cmp(&oracle(b)));
            }
            assert_eq!(format!("{a}"), oracle(a).to_string());
            assert_eq!(format!("{a:?}"), oracle(a).to_string());
        }
        assert_eq!(format!("{}", Bls12_381::ZERO), "0");
        assert_eq!(
            format!("{}", -Bls12_381::ONE),
            "52435875175126190479447740508185965837690552500527637822603658699938581184512"
        );
        assert_eq!(format!("{:>4}", Bls12_381::from(7u64)), "   7");
    }

    #[test]
    fn elements_round_trip_through_field_element() {
        assert_eq!(<Bls12_381 as MavrosField>::ID, FieldId::Bls12381);
        for value in samples() {
            let element = value.to_element();
            assert_eq!(element, FieldElement::Bls12381(value));
            assert_eq!(<Bls12_381 as MavrosField>::from_element(element), value);
        }
    }

    #[test]
    #[should_panic(expected = "a Bn254 element where a Bls12381 one belongs")]
    fn from_element_refuses_a_bn254_element() {
        let _ = <Bls12_381 as MavrosField>::from_element(FieldElement::Bn254(ark_bn254::Fr::from(
            1u64,
        )));
    }

    #[test]
    #[should_panic(expected = "division by zero")]
    fn division_by_zero_panics() {
        let _ = Bls12_381::ONE / Bls12_381::ZERO;
    }

    /// The 256 draws include some that are redrawn, and the two samplers stay in step only if they
    /// redraw the same ones.
    #[test]
    fn random_is_the_arkworks_sampler() {
        use rand::SeedableRng;

        let mut ours = rand::rngs::StdRng::seed_from_u64(42);
        let mut theirs = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..256 {
            let expected = Oracle::rand(&mut theirs);
            assert!(agrees(
                <Bls12_381 as MavrosField>::random(&mut ours),
                expected
            ));
        }
    }

    #[test]
    fn random_redraws_a_non_canonical_draw() {
        // The first draw has the top limb `0x7800…`, which is past the top limb `0x73ed…` of the
        // modulus. The second draw has the top limb `0xb800…`, which masking the top bit turns
        // into `0x3800…`, below it.
        let mut rng = rand::rngs::mock::StepRng::new(0x4800_0000_0000_0000, 0x1000_0000_0000_0001);
        assert_eq!(
            <Bls12_381 as MavrosField>::random(&mut rng),
            Bls12_381([
                0x8800_0000_0000_0004,
                0x9800_0000_0000_0005,
                0xa800_0000_0000_0006,
                0x3800_0000_0000_0007,
            ])
        );
    }
}
