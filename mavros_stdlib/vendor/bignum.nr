// The `BigNum` trait, which the curve gadgets of `bigcurve` are written against. Adapted from
// zkpassport/noir-bignum v0.10.0-1, of which only this interface is kept: `bignum_wide` implements
// it on native wide integers. See the root THIRD_PARTY_LICENSES file.

use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

pub mod bignum {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    use crate::ops::{Add, Mul, Neg, Sub};

    // An element of a non-native prime field of `MOD_BITS` bits. The trait says nothing of how an
    // implementor represents the element, so the curve gadgets hold on any representation.
    pub trait BigNum: Neg + Add + Sub + Mul + crate::cmp::Eq {
        let MOD_BITS: u32;

        fn modulus_bits(_: Self) -> u32;
        fn modulus() -> Self;
        fn zero() -> Self;
        fn one() -> Self;
        fn from_be_bytes(x: [u8; (MOD_BITS + 7) / 8]) -> Self;
        fn to_le_bytes(self) -> [u8; (MOD_BITS + 7) / 8];

        unconstrained fn __eq(self: Self, other: Self) -> bool;
        unconstrained fn __is_zero(self: Self) -> bool;
        unconstrained fn __neg(self) -> Self;
        unconstrained fn __add(self, other: Self) -> Self;
        unconstrained fn __sub(self, other: Self) -> Self;
        unconstrained fn __mul(self, other: Self) -> Self;
        unconstrained fn __invmod(self) -> Self;
        unconstrained fn __batch_invert<let M: u32>(x: [Self; M]) -> [Self; M];
        // The quotient and remainder of the expression `evaluate_quadratic_expression` constrains.
        // ONLY THE REMAINDER IS SPECIFIED! Quotient currently has no consumers.
        unconstrained fn __compute_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [Self; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> (Self, Self);

        fn assert_is_not_equal(self: Self, other: Self);
        fn validate_in_range(self);
        fn validate_in_field(self);
        // Asserts that `self` is `sum((2 * slices[i] - 15) * 16^(NSlices - 1 - i)) - skew`: the
        // signed base-16 digits of a wNAF decomposition, most significant first. The caller bounds
        // every slice below 16, and `NSlices` is `MOD_BITS / 4 + 1`.
        fn assert_wnaf_slices<let NSlices: u32>(self: Self, slices: [u8; NSlices], skew: bool);
        // Asserts that the sum of the products of each `lhs_terms[i]` sum and `rhs_terms[i]` sum,
        // plus the `linear_terms`, is zero modulo the modulus. A set flag negates its term.
        fn evaluate_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [Self; ADD_N],
            linear_flags: [bool; ADD_N],
        );
    }

    // A conversion from a `T` as wide as `Self` that keeps `T`'s integer and does not reduce it, so
    // the result may be at or above `Self`'s modulus.
    pub trait UnreducedFrom<T> {
        fn unreduced_from(value: T) -> Self;
    }

    pub fn conditional_select<T: BigNum>(lhs: T, rhs: T, predicate: bool) -> T {
        if predicate {
            lhs
        } else {
            rhs
        }
    }

}

pub use bignum::{BigNum, UnreducedFrom};
