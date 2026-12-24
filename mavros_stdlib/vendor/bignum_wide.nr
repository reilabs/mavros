// Non-native prime fields on native wide integers: an element is one `u256`, and the compiler
// lowers its arithmetic for the configured field. Only `layout` depends on that field. This is
// the implementation of `bignum::BigNum`.
//
// An element is any `u256` standing for its residue: arithmetic returns the residue below the
// modulus, while bytes and hints may bring in a value at or above it. Every modulus is above
// 2^255, so twice the modulus is above any element.

use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

// The limbs of a `u256` as the compiler holds them on this field, least significant first:
// `LIMBS` of `LIMB_BITS` bits, so reading one costs nothing. `fns::assert_quadratic_zero_wide`
// works on them, checking one carry in every `CARRY_STRIDE` to `CARRY_BITS`.
//
// TODO: Remove with `fns::assert_quadratic_zero`, keeping only what
// `fns::assert_different_residues` reads.
#[field(goldilocks)]
pub mod layout {
    use crate::prelude::From;

    pub global LIMBS: u32 = 16;
    pub global LIMB_BITS: u32 = 16;
    // 2^LIMB_BITS
    pub global BASE: Field = 65536;
    pub global CARRY_BITS: u32 = 30;
    pub global CARRY_STRIDE: u32 = 2;
    // Whether `fns::assert_different_residues` may be used. A difference of two elements wraps in
    // an element of this field, and is zero there about once in 2^64 pairs: too often.
    pub global NATIVE_INEQUALITY: bool = false;

    pub fn limbs_of(v: u256) -> [Field; LIMBS] {
        [
            Field::from(v as u16),
            Field::from((v >> 16) as u16),
            Field::from((v >> 32) as u16),
            Field::from((v >> 48) as u16),
            Field::from((v >> 64) as u16),
            Field::from((v >> 80) as u16),
            Field::from((v >> 96) as u16),
            Field::from((v >> 112) as u16),
            Field::from((v >> 128) as u16),
            Field::from((v >> 144) as u16),
            Field::from((v >> 160) as u16),
            Field::from((v >> 176) as u16),
            Field::from((v >> 192) as u16),
            Field::from((v >> 208) as u16),
            Field::from((v >> 224) as u16),
            Field::from((v >> 240) as u16),
        ]
    }
}

#[field(not(goldilocks))]
pub mod layout {
    use crate::prelude::From;

    pub global LIMBS: u32 = 4;
    pub global LIMB_BITS: u32 = 64;
    // 2^LIMB_BITS
    pub global BASE: Field = 18446744073709551616;
    pub global CARRY_BITS: u32 = 78;
    pub global CARRY_STRIDE: u32 = 2;
    // Whether `fns::assert_different_residues` may be used. A difference of two elements wraps in
    // an element of this field too, but is zero there with negligible probability.
    pub global NATIVE_INEQUALITY: bool = true;

    pub fn limbs_of(v: u256) -> [Field; LIMBS] {
        [
            Field::from(v as u64),
            Field::from((v >> 64) as u64),
            Field::from((v >> 128) as u64),
            Field::from((v >> 192) as u64),
        ]
    }
}

// What does not depend on the modulus.
pub mod fns {
    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    use crate::convert::UnsafeFrom;
    use crate::runtime::is_unconstrained;
    use crate::static_assert;
    use super::layout::{BASE, CARRY_BITS, CARRY_STRIDE, LIMB_BITS, LIMBS, limbs_of};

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
        static_assert(M == 256 / 4 + 1, "The slices do not cover the element");
        let offset: u272 = ((1 as u272) << ((4 * M) as u272)) - 1;
        assert((val as u272) + (skew as u272) + offset == 2 * from_be_nibbles(slices));
    }

    // The limbs of each integer.
    fn limbs_of_terms<let M: u32>(terms: [u256; M]) -> [[Field; LIMBS]; M] {
        let mut limbs: [[Field; LIMBS]; M] = [[0; LIMBS]; M];
        for i in 0..M {
            limbs[i] = limbs_of(terms[i]);
        }
        limbs
    }

    // The limbs of each integer of each sum.
    fn limbs_of_sums<let M: u32, let P: u32>(sums: [[u256; M]; P]) -> [[[Field; LIMBS]; M]; P] {
        let mut limbs: [[[Field; LIMBS]; M]; P] = [[[0; LIMBS]; M]; P];
        for i in 0..P {
            limbs[i] = limbs_of_terms(sums[i]);
        }
        limbs
    }

    // The limbs of a sum of integers and of negated integers, added limb by limb with no carry
    // between them.
    fn limb_sum<let L: u32, let M: u32>(terms: [[Field; L]; M], flags: [bool; M]) -> [Field; L] {
        let mut sum: [Field; L] = [0; L];
        for i in 0..M {
            for k in 0..L {
                sum[k] = if flags[i] { sum[k] - terms[i][k] } else { sum[k] + terms[i][k] };
            }
        }
        sum
    }

    // The polynomial with these coefficients, lowest first, at `x` and at `-x`, given `square`,
    // which is `x * x`. Its terms of even degree are the same at both points and those of odd
    // degree are opposite, so each half is evaluated once, in `square`.
    fn evaluate_pair<let D: u32>(coefficients: [Field; D], x: Field, square: Field) -> (Field, Field) {
        let mut even: Field = 0;
        for i in 0..(D + 1) / 2 {
            even = even * square + coefficients[2 * ((D + 1) / 2 - 1 - i)];
        }
        let mut odd: Field = 0;
        for i in 0..D / 2 {
            odd = odd * square + coefficients[2 * (D / 2 - 1 - i) + 1];
        }
        odd *= x;
        (even + odd, even - odd)
    }

    // 2^n, for `n` below 128 and below the bits of the proving field's modulus.
    fn power_of_two(n: u32) -> Field {
        Field::unsafe_from((1 as u128) << (n as u128))
    }

    // The quotient limbs of `assert_quadratic_zero` as the coefficients of a polynomial. The top
    // limb weighs 2^(L * W), so 256 less there takes the quotient's raise away.
    fn quotient_coefficients<let W: u32, let L: u32>(limbs: [u<W>; L], top: u16) -> [Field; L + 1] {
        let mut coefficients: [Field; L + 1] = [0; L + 1];
        for k in 0..L {
            coefficients[k] = Field::unsafe_from(limbs[k]);
        }
        coefficients[L] = Field::from(top) - 256;
        coefficients
    }

    // The integer with these limbs, each below 2^W, in the width the hints compute at:
    // 2*limbs' bits for a product, and 32 more for the sums and the quotient's raise.
    unconstrained fn integer_of<let W: u32, let L: u32>(limbs: [Field; L]) -> u<2 * W * L + 32> {
        let mut result: u<2 * W * L + 32> = 0;
        for i in 0..L {
            let limb = u128::unsafe_from(limbs[L - 1 - i]);
            result = (result << (W as u::<2 * W * L + 32>)) + (limb as u::<2 * W * L + 32>);
        }
        result
    }

    // The limbs of the low `L * W` bits of `value`. A hint returns them in their own width, which
    // range-checks them.
    unconstrained fn limbs_of_integer<let W: u32, let L: u32>(value: u<2 * W * L + 32>) -> [u<W>; L] {
        let limb_base: u128 = 1 << (W as u128);
        let mut limbs: [u<W>; L] = [0; L];
        for k in 0..L {
            let shifted = (value >> ((W * k) as u::<2 * W * L + 32>)) as u128;
            limbs[k] = (shifted % limb_base) as u::<W>;
        }
        limbs
    }

    // The sum of the integers and the sum of the negated ones.
    unconstrained fn split_sum<let W: u32, let L: u32, let M: u32>(
        terms: [[Field; L]; M],
        flags: [bool; M],
    ) -> (u<2 * W * L + 32>, u<2 * W * L + 32>) {
        let mut positive: u<2 * W * L + 32> = 0;
        let mut negative: u<2 * W * L + 32> = 0;
        for i in 0..M {
            if flags[i] {
                negative += integer_of::<W, L>(terms[i]);
            } else {
                positive += integer_of::<W, L>(terms[i]);
            }
        }
        (positive, negative)
    }

    // The carries of `assert_quadratic_zero` in order, from where the prover gives them: one in
    // every `S` is checked, and comes raised by 2^(C - 1) in `C` bits, and the others come as
    // they are.
    fn merge_carries<let C: u32, let S: u32, let L: u32>(
        bounded: [u<C>; (2 * L - 1) / S],
        others: [Field; 2 * L - 1 - (2 * L - 1) / S],
    ) -> [Field; 2 * L - 1] {
        let raise = power_of_two(C - 1);
        let mut carries: [Field; 2 * L - 1] = [0; 2 * L - 1];
        for c in 0..2 * L - 1 {
            carries[c] = if (c + 1) % S == 0 {
                Field::unsafe_from(bounded[c / S]) - raise
            } else {
                others[c - (c + 1) / S]
            };
        }
        carries
    }

    // What `assert_quadratic_zero` takes from the prover: the quotient of the expression by the
    // modulus, raised by 2^(L * W + 8), as limbs and a top limb, and the carries as
    // `merge_carries` takes them.
    unconstrained fn quadratic_hint<let W: u32, let C: u32, let S: u32, let L: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
        lhs: [[[Field; L]; LHS_N]; NUM_PRODUCTS],
        lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
        rhs: [[[Field; L]; RHS_N]; NUM_PRODUCTS],
        rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
        linear: [[Field; L]; ADD_N],
        linear_flags: [bool; ADD_N],
        modulus: [Field; L],
    ) -> ([u<W>; L], u16, [u<C>; (2 * L - 1) / S], [Field; 2 * L - 1 - (2 * L - 1) / S]) {
        let modulus_integer = integer_of::<W, L>(modulus);
        let mut positive = modulus_integer << ((W * L + 8) as u::<2 * W * L + 32>);
        let mut negative: u<2 * W * L + 32> = 0;
        // The coefficients of the expression less the quotient times the modulus. Each stays far
        // below the proving field's modulus, so they are the integers.
        let mut coefficients: [Field; 2 * L] = [0; 2 * L];
        for i in 0..NUM_PRODUCTS {
            let (lhs_positive, lhs_negative) = split_sum::<W, L, LHS_N>(lhs[i], lhs_flags[i]);
            let (rhs_positive, rhs_negative) = split_sum::<W, L, RHS_N>(rhs[i], rhs_flags[i]);
            positive += lhs_positive * rhs_positive + lhs_negative * rhs_negative;
            negative += lhs_positive * rhs_negative + lhs_negative * rhs_positive;
            let lhs_limbs = limb_sum(lhs[i], lhs_flags[i]);
            let rhs_limbs = limb_sum(rhs[i], rhs_flags[i]);
            for j in 0..L {
                for k in 0..L {
                    coefficients[j + k] += lhs_limbs[j] * rhs_limbs[k];
                }
            }
        }
        let (linear_positive, linear_negative) = split_sum::<W, L, ADD_N>(linear, linear_flags);
        positive += linear_positive;
        negative += linear_negative;
        let linear_limbs = limb_sum(linear, linear_flags);
        for k in 0..L {
            coefficients[k] += linear_limbs[k];
        }

        let quotient = (positive - negative) / modulus_integer;
        let quotient_limbs: [u<W>; L] = limbs_of_integer::<W, L>(quotient);
        let quotient_top = (quotient >> ((W * L) as u::<2 * W * L + 32>)) as u16;
        let quotient_polynomial = quotient_coefficients(quotient_limbs, quotient_top);
        for j in 0..L + 1 {
            for k in 0..L {
                coefficients[j + k] -= quotient_polynomial[j] * modulus[k];
            }
        }

        let base = power_of_two(W);
        let carry_raise = power_of_two(C - 1);
        let mut bounded: [u<C>; (2 * L - 1) / S] = [0; (2 * L - 1) / S];
        let mut others: [Field; 2 * L - 1 - (2 * L - 1) / S] = [0; 2 * L - 1 - (2 * L - 1) / S];
        let mut carry: Field = 0;
        for c in 0..2 * L - 1 {
            carry = (coefficients[c] + carry) / base;
            if (c + 1) % S == 0 {
                bounded[c / S] = UnsafeFrom::unsafe_from(carry + carry_raise);
            } else {
                others[c - (c + 1) / S] = carry;
            }
        }
        (quotient_limbs, quotient_top, bounded, others)
    }

    // Whether the expression of `assert_quadratic_zero` is zero modulo `modulus`, on the integers
    // the limbs stand for.
    unconstrained fn quadratic_is_zero<let W: u32, let L: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
        lhs: [[[Field; L]; LHS_N]; NUM_PRODUCTS],
        lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
        rhs: [[[Field; L]; RHS_N]; NUM_PRODUCTS],
        rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
        linear: [[Field; L]; ADD_N],
        linear_flags: [bool; ADD_N],
        modulus: [Field; L],
    ) -> bool {
        let mut positive: u<2 * W * L + 32> = 0;
        let mut negative: u<2 * W * L + 32> = 0;
        for i in 0..NUM_PRODUCTS {
            let (lhs_positive, lhs_negative) = split_sum::<W, L, LHS_N>(lhs[i], lhs_flags[i]);
            let (rhs_positive, rhs_negative) = split_sum::<W, L, RHS_N>(rhs[i], rhs_flags[i]);
            positive += lhs_positive * rhs_positive + lhs_negative * rhs_negative;
            negative += lhs_positive * rhs_negative + lhs_negative * rhs_positive;
        }
        let (linear_positive, linear_negative) = split_sum::<W, L, ADD_N>(linear, linear_flags);
        positive += linear_positive;
        negative += linear_negative;
        let modulus_integer = integer_of::<W, L>(modulus);
        positive % modulus_integer == negative % modulus_integer
    }

    // Asserts that the sum of the products of each `lhs[i]` sum and `rhs[i]` sum, plus the
    // `linear` sum, is zero modulo `modulus`. A set flag negates its term. Every integer, the
    // modulus too, is `L` limbs below 2^W, least significant first. The modulus may be
    // witnessed, which costs a second product at each point.
    //
    // The caller picks the limbs: `W` bits each, with carries checked to `C` bits and one carry
    // checked in every `S`. What follows holds for any choice the assertions below let through.
    //
    // Read the limbs of every sum as the coefficients of a polynomial in `X`, which the sum is
    // the value of at `X = 2^W`. The expression less a hinted quotient times the modulus is then
    // a polynomial `F` of `2 * L` coefficients, and it must be zero at `2^W`: with hinted carries
    // `H`, `F == (2^W - X) * H`. Both sides have `2 * L` coefficients, so asserting the equality
    // at as many points makes them the same polynomial over the proving field. The points are
    // `L` integers and their opposites, which lets one evaluation serve both points of a pair.
    //
    // It then has to hold in the integers. With `K` products of two terms and linear terms, a
    // coefficient of `F` is below `L * (K + 1) * 2^(2 * W)` in magnitude and an honest carry below
    // `L * (K + 1) * 2^(W + 1)`, which is within what `C` bits check. Coefficients `S * j` to
    // `S * j + S - 1` say together that their sum weighted by the powers of `2^W`, plus the carry
    // into the first, is `2^(S * W)` times the carry out of the last. With that carry checked,
    // both sides are below `2^(S * W + C - 1)` in magnitude, which is under half the proving
    // field's modulus, so they are equal as integers. The last coefficients have no carry out.
    // Summed with their weights, these equalities give `F(2^W) == 0`.
    //
    // The quotient is witnessed raised by 2^(L * W + 8), so it has no sign: `L` limbs and a
    // 16-bit top limb hold it. An honest one fits while the expression is below 2^(L * W + 8)
    // times the modulus in magnitude.
    //
    // TODO: Remove, with the hints and helpers above, once the compiler lowers the remainder of a
    // sum of products as one polynomial identity, as it lowers `(a * b) % m`. The check is then
    // `quadratic_expression(..) % modulus == 0`, which `assert_quadratic_zero_wide` asserts
    // already when unconstrained, and `modular_product` is a native `%`.
    pub fn assert_quadratic_zero<let W: u32, let C: u32, let S: u32, let L: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
        lhs: [[[Field; L]; LHS_N]; NUM_PRODUCTS],
        lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
        rhs: [[[Field; L]; RHS_N]; NUM_PRODUCTS],
        rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
        linear: [[Field; L]; ADD_N],
        linear_flags: [bool; ADD_N],
        modulus: [Field; L],
    ) {
        static_assert(NUM_PRODUCTS > 0, "The expression has no product");
        // The quotient's top limb has 16 bits, which a limb's bound has to cover. The hints read
        // a limb as a `u128` and take powers of two below 2^128.
        static_assert(
            (16 <= W) & (C <= 128),
            "A limb has 16 bits or more, and a carry 128 or fewer",
        );
        static_assert(
            (S >= 1) & (W + 2 <= C) & (C <= W + 33),
            "The carries are not checked as the limbs need",
        );
        static_assert(
            L * (NUM_PRODUCTS * LHS_N * RHS_N + ADD_N + 1) <= 1 << (C - W - 2),
            "The expression has too many terms for the carries' bounds",
        );
        static_assert(
            S * W + C + 1 <= crate::field::MODULUS_BITS,
            "The proving field is too narrow for these limbs",
        );

        if is_unconstrained() {
            // Integers are checked as they are
            // Safety: nothing is constrained in this branch.
            let is_zero = unsafe {
                quadratic_is_zero::<W, L, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                    lhs, lhs_flags, rhs, rhs_flags, linear, linear_flags, modulus,
                )
            };
            assert(is_zero);
        } else {
            // Optimize for the number of constraints
            // Safety: the identity below pins the quotient and the carries, and what must be
            // bounded comes in its own width.
            let (quotient_limbs, quotient_top, bounded_carries, other_carries) = unsafe {
                quadratic_hint::<W, C, S, L, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                    lhs, lhs_flags, rhs, rhs_flags, linear, linear_flags, modulus,
                )
            };
            let quotient = quotient_coefficients(quotient_limbs, quotient_top);
            // The carry out of each `S` coefficients is a bounded one.
            let carries = merge_carries::<C, S, L>(bounded_carries, other_carries);
            let base = power_of_two(W);

            let linear_limbs = limb_sum(linear, linear_flags);
            let mut lhs_limbs: [[Field; L]; NUM_PRODUCTS] = [[0; L]; NUM_PRODUCTS];
            let mut rhs_limbs: [[Field; L]; NUM_PRODUCTS] = [[0; L]; NUM_PRODUCTS];
            for i in 0..NUM_PRODUCTS {
                lhs_limbs[i] = limb_sum(lhs[i], lhs_flags[i]);
                rhs_limbs[i] = limb_sum(rhs[i], rhs_flags[i]);
            }
            // The points are 1, -1, 2, -2, up to `L` and `-L`, taken a pair at a time. Each value
            // below is a pair: at the point and at its opposite.
            for j in 1..L + 1 {
                let x = Field::from(j);
                let square = x * x;
                let quotient_at = evaluate_pair(quotient, x, square);
                let modulus_at = evaluate_pair(modulus, x, square);
                let carries_at = evaluate_pair(carries, x, square);
                let linear_at = evaluate_pair(linear_limbs, x, square);
                let mut rest =
                    (
                        quotient_at.0 * modulus_at.0 + (base - x) * carries_at.0 - linear_at.0,
                        quotient_at.1 * modulus_at.1 + (base + x) * carries_at.1 - linear_at.1,
                    );
                for i in 1..NUM_PRODUCTS {
                    let lhs_at = evaluate_pair(lhs_limbs[i], x, square);
                    let rhs_at = evaluate_pair(rhs_limbs[i], x, square);
                    rest = (rest.0 - lhs_at.0 * rhs_at.0, rest.1 - lhs_at.1 * rhs_at.1);
                }
                let lhs_at = evaluate_pair(lhs_limbs[0], x, square);
                let rhs_at = evaluate_pair(rhs_limbs[0], x, square);
                assert(lhs_at.0 * rhs_at.0 == rest.0);
                assert(lhs_at.1 * rhs_at.1 == rest.1);
            }
        }
    }

    // One term of a sum: an integer below twice `modulus`, or a negated one, which enters as
    // `2 * modulus` less it.
    fn signed_term(term: u256, negated: bool, modulus: u256) -> u272 {
        if negated {
            2 * (modulus as u272) - (term as u272)
        } else {
            term as u272
        }
    }

    // A sum of integers and of negated integers. `u272` holds up to 2^15 terms. The first term
    // starts the sum: the zero is carried by the loop, so the lowering does not see it, and
    // adding the term to it would cost a whole addition.
    fn signed_sum<let M: u32>(terms: [u256; M], flags: [bool; M], modulus: u256) -> u272 {
        let mut sum: u272 = 0;
        for i in 0..M {
            let term = signed_term(terms[i], flags[i], modulus);
            sum = if i == 0 { term } else { sum + term };
        }
        sum
    }

    // The integer whose residue `assert_quadratic_zero_wide` holds to zero. A term is below
    // 2^257, so `u544` holds it while `NUM_PRODUCTS * LHS_N * RHS_N` stays below 2^30.
    pub fn quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
        lhs: [[u256; LHS_N]; NUM_PRODUCTS],
        lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
        rhs: [[u256; RHS_N]; NUM_PRODUCTS],
        rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
        linear: [u256; ADD_N],
        linear_flags: [bool; ADD_N],
        modulus: u256,
    ) -> u544 {
        let mut total: u544 = signed_sum(linear, linear_flags, modulus) as u544;
        for i in 0..NUM_PRODUCTS {
            let lhs_sum = signed_sum(lhs[i], lhs_flags[i], modulus) as u544;
            let rhs_sum = signed_sum(rhs[i], rhs_flags[i], modulus) as u544;
            total += lhs_sum * rhs_sum;
        }
        total
    }

    // `assert_quadratic_zero` for integers held as `u256` and below twice `modulus`, on the limbs
    // the compiler holds them in.
    pub fn assert_quadratic_zero_wide<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
        lhs: [[u256; LHS_N]; NUM_PRODUCTS],
        lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
        rhs: [[u256; RHS_N]; NUM_PRODUCTS],
        rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
        linear: [u256; ADD_N],
        linear_flags: [bool; ADD_N],
        modulus: u256,
    ) {
        // The quotient is witnessed raised by 2^264. A product of two elements is below 2^512 and
        // below four times the modulus squared, so the raise covers 127 negated products for any
        // modulus.
        static_assert(
            NUM_PRODUCTS * LHS_N * RHS_N < 128,
            "The expression has too many products for the quotient's raise",
        );

        if is_unconstrained() {
            // Integers are checked as they are
            let total = quadratic_expression(
                lhs, lhs_flags, rhs, rhs_flags, linear, linear_flags, modulus,
            );
            assert(total % (modulus as u544) == 0);
        } else {
            // Optimize for the number of constraints
            assert_quadratic_zero::<LIMB_BITS, CARRY_BITS, CARRY_STRIDE, LIMBS, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                limbs_of_sums(lhs),
                lhs_flags,
                limbs_of_sums(rhs),
                rhs_flags,
                limbs_of_terms(linear),
                linear_flags,
                limbs_of(modulus),
            );
        }
    }

    // The product of `a` and `b` modulo `modulus`, all as `L` limbs below 2^W: some integer below
    // 2^(L * W) congruent to the product, which an honest prover makes the least one. `W`, `C`
    // and `S` are `assert_quadratic_zero`'s, whose quotient holds a product below 2^(L * W + 8)
    // times the modulus.
    pub fn modular_product<let W: u32, let C: u32, let S: u32, let L: u32>(
        a: [Field; L],
        b: [Field; L],
        modulus: [Field; L],
    ) -> [Field; L] {
        // Safety: the limbs come in their own width, and `assert_quadratic_zero` pins the
        // integer's residue.
        let hinted = unsafe { product_remainder::<W, L>(a, b, modulus) };
        let mut remainder: [Field; L] = [0; L];
        for k in 0..L {
            remainder[k] = Field::unsafe_from(hinted[k]);
        }
        assert_quadratic_zero::<W, C, S, L, 1, 1, 1, 1>(
            [[a]], [[false]], [[b]], [[false]], [remainder], [true], modulus,
        );
        remainder
    }

    unconstrained fn product_remainder<let W: u32, let L: u32>(
        a: [Field; L],
        b: [Field; L],
        modulus: [Field; L],
    ) -> [u<W>; L] {
        let product = integer_of::<W, L>(a) * integer_of::<W, L>(b);
        limbs_of_integer::<W, L>(product % integer_of::<W, L>(modulus))
    }

    // Asserts that `lhs` and `rhs`, both below twice `modulus`, stand for different residues:
    // that their difference is none of zero, `modulus` and `-modulus`. The difference is taken in
    // an element of the proving field, where it may wrap. Equal residues are refused all the
    // same, and different ones only where the wrapped difference is one of the three, so this is
    // for the layouts with `NATIVE_INEQUALITY`.
    pub fn assert_different_residues(lhs: u256, rhs: u256, modulus: u256) {
        let lhs_limbs = limbs_of(lhs);
        let rhs_limbs = limbs_of(rhs);
        let modulus_limbs = limbs_of(modulus);
        let mut difference: Field = 0;
        let mut modulus_image: Field = 0;
        for i in 0..LIMBS {
            let k = LIMBS - 1 - i;
            difference = difference * BASE + (lhs_limbs[k] - rhs_limbs[k]);
            modulus_image = modulus_image * BASE + modulus_limbs[k];
        }
        let target = difference * (difference + modulus_image) * (difference - modulus_image);
        assert(target != 0, "assert_is_not_equal fail");
    }
}

pub mod bignum {
    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};

    // Implements `BigNum` and its operator traits for a struct holding `value: u256`.
    pub comptime fn derive_wide_bignum(strukt: TypeDefinition, modulus: Quoted) -> Quoted {
        let typ = strukt.as_type();
        let assert_is_not_equal = if super::layout::NATIVE_INEQUALITY {
            quote {
                $crate::mavros::vendor::bignum_wide::fns::assert_different_residues(self.value, other.value, $modulus);
            }
        } else {
            quote {
                assert(!Self::values_equal(self.value, other.value), "assert_is_not_equal fail");
            }
        };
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

                fn values_of_sums<let M: u32, let P: u32>(sums: [[Self; M]; P]) -> [[u256; M]; P] {
                    let mut values: [[u256; M]; P] = [[0; M]; P];
                    for i in 0..P {
                        values[i] = Self::values_of(sums[i]);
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

                fn modulus() -> Self {
                    // 2*modulus must be above any `u256` element, reduced or not.
                    // Subtraction, negation and equality rely on it.
                    comptime {
                        assert($modulus >> 255 == 1, "derive_wide_bignum: the modulus is below 2^255");
                    }
                    Self { value: $modulus }
                }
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

                unconstrained fn __compute_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                    linear_flags: [bool; ADD_N],
                ) -> Self {
                    let total = $crate::mavros::vendor::bignum_wide::fns::quadratic_expression(
                        Self::values_of_sums(lhs_terms),
                        lhs_flags,
                        Self::values_of_sums(rhs_terms),
                        rhs_flags,
                        Self::values_of(linear_terms),
                        linear_flags,
                        $modulus,
                    );
                    Self { value: (total % ($modulus as u544)) as u256 }
                }

                fn assert_is_not_equal(self: Self, other: Self) {
                    $assert_is_not_equal
                }

                fn validate_in_field(self: Self) {
                    assert(self.value < $modulus);
                }

                fn assert_wnaf_slices<let NSlices: u32>(self: Self, slices: [u8; NSlices], skew: bool) {
                    $crate::mavros::vendor::bignum_wide::fns::assert_wnaf_slices(self.value, slices, skew);
                }

                fn evaluate_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                    linear_flags: [bool; ADD_N],
                ) {
                    $crate::mavros::vendor::bignum_wide::fns::assert_quadratic_zero_wide(
                        Self::values_of_sums(lhs_terms),
                        lhs_flags,
                        Self::values_of_sums(rhs_terms),
                        rhs_flags,
                        Self::values_of(linear_terms),
                        linear_flags,
                        $modulus,
                    );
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

// The curves of the ECDSA replacements. `offset_generator_final` is `offset_generator * 2^256`, as
// `ecdsa::SCALAR_SLICES` needs.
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
