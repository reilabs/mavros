// Non-native prime fields on native wide integers: an element is one `u256`, and the compiler
// lowers its arithmetic for the configured field, so nothing here depends on that field. This is
// the second implementation of `bignum::BigNum`, beside the vendored 120-bit limbs of `bignum`.
//
// An element is any `u256` standing for its residue: arithmetic returns the residue below the
// modulus, while bytes and hints may bring in a value at or above it. Every modulus is above
// 2^255, so twice the modulus is above any element.

use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

// What does not depend on the modulus.
pub mod fns {
    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

    // Bytes and base-16 digits enter 64 bits at a time: a `u64` is a whole number of limbs on
    // every field, so placing one costs a shift by whole limbs.
    pub fn from_be_bytes(x: [u8; 32]) -> u256 {
        let mut result: u256 = 0;
        let mut chunk: u64 = 0;
        for i in 0..32 {
            chunk = chunk * 256 + (x[i] as u64);
            if i % 8 == 7 {
                result = (result << 64) + (chunk as u256);
                chunk = 0;
            }
        }
        result
    }

    pub fn to_le_bytes(val: u256) -> [u8; 32] {
        let mut result: [u8; 32] = [0; 32];
        for i in 0..32 {
            result[i] = (val >> ((8 * i) as u256)) as u8;
        }
        result
    }

    // The integer with the big-endian base-16 digits `digits`, each below 16. `u272` holds 68.
    fn from_be_nibbles<let M: u32>(digits: [u8; M]) -> u272 {
        let mut result: u272 = 0;
        let mut chunk: u64 = 0;
        for i in 0..M {
            chunk = chunk * 16 + (digits[i] as u64);
            // A chunk ends where 16 divides the digits left.
            if (M - 1 - i) % 16 == 0 {
                result = (result << 64) + (chunk as u272);
                chunk = 0;
            }
        }
        result
    }

    // Asserts that `val` is `sum((2 * slices[i] - 15) * 16^(M - 1 - i)) - skew`. Moving the
    // negative terms across, `val + skew + 16^M - 1` is twice the integer whose digits are the
    // slices.
    pub fn assert_wnaf_slices<let M: u32>(val: u256, slices: [u8; M], skew: bool) {
        crate::static_assert(M == 256 / 4 + 1, "The slices do not cover the element");
        let offset: u272 = ((1 as u272) << ((4 * M) as u272)) - 1;
        assert((val as u272) + (skew as u272) + offset == 2 * from_be_nibbles(slices));
    }
}

pub mod bignum {
    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

    // `if count == 1 { branch(1) } else if ... count == 4 { branch(4) } else { fallback }`.
    // Every bigcurve call site is within 4.
    comptime fn unrolled<Env>(count: Quoted, branch: fn[Env](u32) -> Quoted, fallback: Quoted) -> Quoted {
        let mut chain = fallback;
        for i in 0..4 {
            let (k, body) = (4 - i, branch(4 - i));
            chain = quote { if $count == $k { $body } else { $chain } };
        }
        chain
    }

    // `term(0) + ... + term(k - 1)`.
    comptime fn sum_of<Env>(k: u32, term: fn[Env](u32) -> Quoted) -> Quoted {
        let mut sum = term(0);
        for i in 1..k {
            let next = term(i);
            sum = quote { $sum + $next };
        }
        sum
    }
     
    comptime fn masked_sum(terms: Quoted, count: Quoted, mask: Quoted, first: Quoted, modulus: Quoted) -> Quoted {
        unrolled(
            count,
            |k| sum_of(k, |j| quote {
                (if ($mask >> ($first + $j)) & 1 == 1 {
                    2 * ($modulus as u272) - ($terms[$j].value as u272)
                } else {
                    $terms[$j].value as u272
                })
            }),
            quote { Self::signed_sum($terms, $crate::mavros::vendor::bignum::bignum::flags_of($mask, $first)) },
        )
    }

    // Implements `BigNum` and its operator traits for a struct holding `value: u256`.
    pub comptime fn derive_wide_bignum(strukt: TypeDefinition, modulus: Quoted) -> Quoted {
        let typ = strukt.as_type();
        let quadratic_expression_check = unrolled(
            quote { NUM_PRODUCTS },
            |k| {
                let products = sum_of(k, |i| {
                    let lhs = masked_sum(quote { lhs_terms[$i] }, quote { LHS_N }, quote { LHS_FLAGS }, quote { $i * LHS_N }, modulus);
                    let rhs = masked_sum(quote { rhs_terms[$i] }, quote { RHS_N }, quote { RHS_FLAGS }, quote { $i * RHS_N }, modulus);
                    quote { (($lhs) as u544) * (($rhs) as u544) }
                });
                let linear = masked_sum(quote { linear_terms }, quote { ADD_N }, quote { LINEAR_FLAGS }, quote { 0 }, modulus);
                quote { assert(((($linear) as u544) + $products) % ($modulus as u544) == 0); }
            },
            quote {
                let total = Self::quadratic_expression(
                    lhs_terms,
                    $crate::mavros::vendor::bignum::bignum::flags_of_sums(LHS_FLAGS),
                    rhs_terms,
                    $crate::mavros::vendor::bignum::bignum::flags_of_sums(RHS_FLAGS),
                    linear_terms,
                    $crate::mavros::vendor::bignum::bignum::flags_of(LINEAR_FLAGS, 0),
                );
                assert(total % ($modulus as u544) == 0);
            },
        );
        quote {
            // The representation stays here, outside `BigNum`. The arithmetic is written out for
            // each field so that it reads the modulus as a constant: a reduction by a modulus
            // passed as an argument loses the bounds the constant gives its quotient and
            // remainder.
            impl $typ {
                fn values_of<let M: u32>(terms: [Self; M]) -> [u256; M] {
                    let mut values: [u256; M] = [0; M];
                    for i in 0..M {
                        values[i] = terms[i].value;
                    }
                    values
                }

                fn add_values(lhs: u256, rhs: u256) -> u256 {
                    (((lhs as u272) + (rhs as u272)) % ($modulus as u272)) as u256
                }

                fn sub_values(lhs: u256, rhs: u256) -> u256 {
                    (((lhs as u272) + 2 * ($modulus as u272) - (rhs as u272)) % ($modulus as u272)) as u256
                }

                fn neg_value(val: u256) -> u256 {
                    ((2 * ($modulus as u272) - (val as u272)) % ($modulus as u272)) as u256
                }

                fn mul_values(lhs: u256, rhs: u256) -> u256 {
                    (((lhs as u512) * (rhs as u512)) % ($modulus as u512)) as u256
                }

                // Whether two elements stand for the same residue. Both are below 2p,
                // so it happens when they are equal or one modulus apart.
                // `u272` holds an element plus the modulus, which may pass 2^256.
                fn values_equal(lhs: u256, rhs: u256) -> bool {
                    let lhs = lhs as u272;
                    let rhs = rhs as u272;
                    let modulus = $modulus as u272;
                    (lhs == rhs) | (lhs == rhs + modulus) | (rhs == lhs + modulus)
                }

                // One term of a sum: an element, or a negated one, which enters as `2p - x`.
                fn signed_term(term: u256, negated: bool) -> u272 {
                    if negated {
                        2 * ($modulus as u272) - (term as u272)
                    } else {
                        term as u272
                    }
                }

                // A sum of elements and of negated elements. `u272` holds up to 2^15 terms.
                fn signed_sum<let M: u32>(terms: [Self; M], flags: [bool; M]) -> u272 {
                    let mut sum: u272 = 0;
                    for i in 0..M {
                        sum += Self::signed_term(terms[i].value, flags[i]);
                    }
                    sum
                }

                // The integer whose residue `evaluate_quadratic_expression` holds to zero. A term
                // is below 2^257, so `u544` holds it while `NUM_PRODUCTS * LHS_N * RHS_N` stays
                // below 2^30.
                fn quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                    linear_flags: [bool; ADD_N],
                ) -> u544 {
                    let mut total: u544 = Self::signed_sum(linear_terms, linear_flags) as u544;
                    for i in 0..NUM_PRODUCTS {
                        let lhs = Self::signed_sum(lhs_terms[i], lhs_flags[i]) as u544;
                        let rhs = Self::signed_sum(rhs_terms[i], rhs_flags[i]) as u544;
                        total += lhs * rhs;
                    }
                    total
                }

                // Fermat: the inverse is `val^(p - 2)`, and the inverse of zero is zero.
                unconstrained fn invert_value(val: u256) -> u256 {
                    let mut result: u256 = 1;
                    let mut base = val;
                    let mut exponent: u256 = $modulus - 2;
                    for _ in 0..256 {
                        if exponent & 1 == 1 {
                            result = Self::mul_values(result, base);
                        }
                        base = Self::mul_values(base, base);
                        exponent = exponent >> 1;
                    }
                    result
                }

                // Montgomery's trick: one inversion for all of `vals`. A zero stays zero.
                unconstrained fn batch_invert_values<let M: u32>(vals: [u256; M]) -> [u256; M] {
                    let mut accumulator: u256 = 1;
                    let mut temporaries: [u256; M] = [0; M];
                    for i in 0..M {
                        temporaries[i] = accumulator;
                        if vals[i] % $modulus != 0 {
                            accumulator = Self::mul_values(accumulator, vals[i]);
                        }
                    }

                    let mut result: [u256; M] = [0; M];
                    accumulator = Self::invert_value(accumulator);
                    for i in 0..M {
                        let idx: u32 = M - 1 - i;
                        if vals[idx] % $modulus != 0 {
                            result[idx] = Self::mul_values(accumulator, temporaries[idx]);
                            accumulator = Self::mul_values(accumulator, vals[idx]);
                        }
                    }
                    result
                }
            }

            impl $crate::mavros::vendor::bignum::BigNum for $typ {
                let MOD_BITS: u32 = 256;

                fn modulus_bits(_: Self) -> u32 { 256 }
                fn modulus() -> Self { Self { value: $modulus } }
                fn zero() -> Self { Self { value: 0 } }
                fn one() -> Self { Self { value: 1 } }

                fn from_be_bytes(x: [u8; (256 + 7) / 8]) -> Self {
                    Self { value: $crate::mavros::vendor::bignum_wide::fns::from_be_bytes(x) }
                }

                fn to_le_bytes(self) -> [u8; (256 + 7) / 8] {
                    $crate::mavros::vendor::bignum_wide::fns::to_le_bytes(self.value)
                }

                unconstrained fn __eq(self: Self, other: Self) -> bool {
                    Self::values_equal(self.value, other.value)
                }

                // An element is below 2p, so only zero and the modulus stand for
                // the zero residue.
                unconstrained fn __is_zero(self: Self) -> bool {
                    (self.value == 0) | (self.value == $modulus)
                }

                unconstrained fn __neg(self: Self) -> Self {
                    Self { value: Self::neg_value(self.value) }
                }

                unconstrained fn __add(self: Self, other: Self) -> Self {
                    Self { value: Self::add_values(self.value, other.value) }
                }

                unconstrained fn __sub(self: Self, other: Self) -> Self {
                    Self { value: Self::sub_values(self.value, other.value) }
                }

                unconstrained fn __mul(self: Self, other: Self) -> Self {
                    Self { value: Self::mul_values(self.value, other.value) }
                }

                unconstrained fn __invmod(self: Self) -> Self {
                    Self { value: Self::invert_value(self.value) }
                }

                unconstrained fn __batch_invert<let M: u32>(x: [Self; M]) -> [Self; M] {
                    let inverses = Self::batch_invert_values(Self::values_of(x));
                    let mut result: [Self; M] = [Self { value: 0 }; M];
                    for i in 0..M {
                        result[i] = Self { value: inverses[i] };
                    }
                    result
                }

                // The quotient is not an element here, and no caller reads it.
                unconstrained fn __compute_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                    linear_flags: [bool; ADD_N],
                ) -> (Self, Self) {
                    let total = Self::quadratic_expression(
                        lhs_terms,
                        lhs_flags,
                        rhs_terms,
                        rhs_flags,
                        linear_terms,
                        linear_flags,
                    );
                    (Self { value: 0 }, Self { value: (total % ($modulus as u544)) as u256 })
                }

                fn assert_is_not_equal(self: Self, other: Self) {
                    assert(!Self::values_equal(self.value, other.value), "assert_is_not_equal fail");
                }

                // A `u256` is bounded where it is made.
                fn validate_in_range(self: Self) {}

                fn validate_in_field(self: Self) {
                    assert(self.value < $modulus);
                }

                fn assert_wnaf_slices<let NSlices: u32>(self: Self, slices: [u8; NSlices], skew: bool) {
                    $crate::mavros::vendor::bignum_wide::fns::assert_wnaf_slices(self.value, slices, skew);
                }

                fn evaluate_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32, let LHS_FLAGS: u32, let RHS_FLAGS: u32, let LINEAR_FLAGS: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                ) {
                    $quadratic_expression_check
                }
            }

            impl crate::ops::Neg for $typ {
                fn neg(self) -> Self {
                    $typ { value: Self::neg_value(self.value) }
                }
            }

            impl crate::ops::Add for $typ {
                fn add(self, other: Self) -> Self {
                    $typ { value: Self::add_values(self.value, other.value) }
                }
            }

            impl crate::ops::Sub for $typ {
                fn sub(self, other: Self) -> Self {
                    $typ { value: Self::sub_values(self.value, other.value) }
                }
            }

            impl crate::ops::Mul for $typ {
                fn mul(self, other: Self) -> Self {
                    $typ { value: Self::mul_values(self.value, other.value) }
                }
            }

            // Equality is of residues, and the order is of the integers held.
            impl crate::cmp::Eq for $typ {
                fn eq(self, other: Self) -> bool {
                    Self::values_equal(self.value, other.value)
                }
            }

            impl crate::cmp::Ord for $typ {
                fn cmp(self, other: Self) -> crate::cmp::Ordering {
                    if self.value < other.value {
                        crate::cmp::Ordering::less()
                    } else if self.value == other.value {
                        crate::cmp::Ordering::equal()
                    } else {
                        crate::cmp::Ordering::greater()
                    }
                }
            }
        }
    }
}

pub mod fields {
    pub mod secp256k1Fq {
        use crate::mavros::vendor::bignum::BigNum;
        use crate::mavros::vendor::bignum_wide::bignum::derive_wide_bignum;

        pub global Secp256k1_Fq_MODULUS: u256 =
            0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f;

        #[derive_wide_bignum(quote { Secp256k1_Fq_MODULUS })]
        pub struct Secp256k1_Fq {
            pub(crate) value: u256,
        }
    }

    pub mod secp256k1Fr {
        use crate::mavros::vendor::bignum::BigNum;
        use crate::mavros::vendor::bignum_wide::bignum::derive_wide_bignum;
        use crate::mavros::vendor::bignum::UnreducedFrom;
        use crate::mavros::vendor::bignum_wide::fields::secp256k1Fq::Secp256k1_Fq;

        pub global Secp256k1_Fr_MODULUS: u256 =
            0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141;

        #[derive_wide_bignum(quote { Secp256k1_Fr_MODULUS })]
        pub struct Secp256k1_Fr {
            pub(crate) value: u256,
        }

        impl UnreducedFrom<Secp256k1_Fq> for Secp256k1_Fr {
            fn unreduced_from(value: Secp256k1_Fq) -> Self {
                Secp256k1_Fr { value: value.value }
            }
        }
    }

    pub mod secp256r1Fq {
        use crate::mavros::vendor::bignum::BigNum;
        use crate::mavros::vendor::bignum_wide::bignum::derive_wide_bignum;

        pub global Secp256r1_Fq_MODULUS: u256 =
            0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff;

        #[derive_wide_bignum(quote { Secp256r1_Fq_MODULUS })]
        pub struct Secp256r1_Fq {
            pub(crate) value: u256,
        }
    }

    pub mod secp256r1Fr {
        use crate::mavros::vendor::bignum::BigNum;
        use crate::mavros::vendor::bignum_wide::bignum::derive_wide_bignum;
        use crate::mavros::vendor::bignum::UnreducedFrom;
        use crate::mavros::vendor::bignum_wide::fields::secp256r1Fq::Secp256r1_Fq;

        pub global Secp256r1_Fr_MODULUS: u256 =
            0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551;

        #[derive_wide_bignum(quote { Secp256r1_Fr_MODULUS })]
        pub struct Secp256r1_Fr {
            pub(crate) value: u256,
        }

        impl UnreducedFrom<Secp256r1_Fq> for Secp256r1_Fr {
            fn unreduced_from(value: Secp256r1_Fq) -> Self {
                Secp256r1_Fr { value: value.value }
            }
        }
    }
}

// The curve parameters are those of `bigcurve::curves`, as the integers its limbs encode.
pub mod curves {
    pub mod secp256k1 {
        use crate::mavros::vendor::bigcurve::bigcurve::{BigCurve, BigCurveParams, derive_curve_impl};
        use crate::mavros::vendor::bigcurve::scalar_field::ScalarField;
        use crate::mavros::vendor::bignum::BigNum;
        pub use crate::mavros::vendor::bignum_wide::{Secp256k1_Fq, Secp256k1_Fr};

        pub global SECP256k1_PARAM: BigCurveParams<Secp256k1_Fq> = BigCurveParams {
            a: Secp256k1_Fq { value: 0x0000000000000000000000000000000000000000000000000000000000000000 },
            b: Secp256k1_Fq { value: 0x0000000000000000000000000000000000000000000000000000000000000007 },
            one: [
                Secp256k1_Fq { value: 0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798 },
                Secp256k1_Fq { value: 0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8 },
            ],
            offset_generator: [
                Secp256k1_Fq { value: 0x4130592524e36cf8f8b10532990e0c318bad9b0399372a80a40485fb4765c830 },
                Secp256k1_Fq { value: 0xfedfb2a472eb30ec190dc82c3f416b8c6d0f86d7ffdfd71295914f8c96c8e696 },
            ],
            offset_generator_final: [
                Secp256k1_Fq { value: 0x4f04a0afbd65c86c4bb7593dace897e155f69e3511e0f28578e8516402091e2d },
                Secp256k1_Fq { value: 0x765c5cccfc054797f3e2b9133b36f2d7a7414e4311b6eaed7bdf0a669162ba0b },
            ],
        };

        #[derive_curve_impl(quote { crate::mavros::vendor::bignum_wide::Secp256k1_Fq }, quote { SECP256k1_PARAM })]
        pub struct Secp256k1 {
            pub x: Secp256k1_Fq,
            pub y: Secp256k1_Fq,
            pub is_infinity: bool,
        }
    }

    pub mod secp256r1 {
        use crate::mavros::vendor::bigcurve::bigcurve::{BigCurve, BigCurveParams, derive_curve_impl};
        use crate::mavros::vendor::bigcurve::scalar_field::ScalarField;
        use crate::mavros::vendor::bignum::BigNum;
        pub use crate::mavros::vendor::bignum_wide::{Secp256r1_Fq, Secp256r1_Fr};

        pub global SECP256r1_PARAM: BigCurveParams<Secp256r1_Fq> = BigCurveParams {
            a: Secp256r1_Fq { value: 0xffffffff00000001000000000000000000000000fffffffffffffffffffffffc },
            b: Secp256r1_Fq { value: 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b },
            one: [
                Secp256r1_Fq { value: 0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296 },
                Secp256r1_Fq { value: 0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5 },
            ],
            offset_generator: [
                Secp256r1_Fq { value: 0x08651d4b43fc35f66f89260a3e92036a69221da828a9fac3f3182aab2336419f },
                Secp256r1_Fq { value: 0x56ef747dd91cdd0f0e456c02e570d40b9a0cb150c8de290839e3ba7ac9ca4e9a },
            ],
            offset_generator_final: [
                Secp256r1_Fq { value: 0xcebf26f0893dce2ba7914f469b057496059145ddf08596099a7d522ff60feeff },
                Secp256r1_Fq { value: 0x371d1fc60013458aa1f5666f15620c3dcfb9172e6de500d0d4b72cf2322515ac },
            ],
        };

        #[derive_curve_impl(quote { crate::mavros::vendor::bignum_wide::Secp256r1_Fq }, quote { SECP256r1_PARAM })]
        pub struct Secp256r1 {
            pub x: Secp256r1_Fq,
            pub y: Secp256r1_Fq,
            pub is_infinity: bool,
        }
    }
}

pub use fields::secp256k1Fq::Secp256k1_Fq;
pub use fields::secp256k1Fr::Secp256k1_Fr;
pub use fields::secp256r1Fq::Secp256r1_Fq;
pub use fields::secp256r1Fr::Secp256r1_Fr;
