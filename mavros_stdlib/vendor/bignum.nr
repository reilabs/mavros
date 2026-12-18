// Adapted compatibility subset of zkpassport/noir-bignum v0.10.0-1. Kept inside the injected std
// crate so low-level foreign replacements follow Mavros' existing pure-Noir path. See the root
// THIRD_PARTY_LICENSES file.
//
// FIELD-ASSUMPTION: the limbs are radix 2^120, and the multiplication, reduction and range-check
// gadgets accumulate them in a native `Field`, up to the 2^246 borrow shift and the 2^126 borrow
// carry below, which needs BN254's headroom. A smaller proving field needs new limb widths and a
// fresh audit of every product, sum, carry and range-check bound, together with the limb encodings
// and reduction parameters in `fields` and in `bigcurve::curves`. The non-native fields themselves
// (the ECDSA curves' moduli, coefficients and half-orders) do not depend on the proving field.

use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
#[field(bn254)]
pub mod constants {
    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub(crate) global TWO_POW_120: u128 = 0x1000000000000000000000000000000;
    pub(crate) global TWO_POW_120_FIELD: Field = Field::from(TWO_POW_120);
    pub(crate) global TWO_POW_126: Field = 0x40000000000000000000000000000000;
    pub(crate) global TWO_POW_246: Field =
        0x40000000000000000000000000000000000000000000000000000000000000;
}

#[field(bn254)]
pub mod params {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub struct BigNumParams<let N: u32, let MOD_BITS: u32> {
        pub has_multiplicative_inverse: bool,

        // `modulus`: all `BigNum` operations are evaluated modulo this value
        pub modulus: [u128; N],

        // `double_modulus`: used when performing negations and subtractions
        // Note: we borrow 1 from the last limb. This is for easing up the operations that might underflow
        pub double_modulus: [u128; N],

        // `redc_param` used for __barrett_reduction. See https://en.wikipedia.org/wiki/Barrett_reduction
        // and `__barrett_reduction` in `fns/unconstrained_helpers.nr`
        pub redc_param: [u128; N],
    }

}

#[field(bn254)]
pub mod utils {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub mod split_bits {
        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::convert::UnsafeFrom;
        use crate::mavros::vendor::bignum::constants::{TWO_POW_120, TWO_POW_120_FIELD};

        pub(crate) unconstrained fn __split_120_bits(mut x: Field) -> (u128, Field) {
            let low: u128 = u128::unsafe_from(x) % TWO_POW_120;
            let high: Field = ((x - Field::from(low)) / TWO_POW_120_FIELD);
            (low, high)
        }

        pub(crate) unconstrained fn __normalize_limbs<let N: u32>(input: [Field; N]) -> [u128; N] {
            let mut normalized: [u128; N] = [0; N];
            let mut next: Field = input[0];
            for i in 0..(N - 1) {
                let (lo, hi): (u128, Field) = __split_120_bits(next);
                normalized[i] = lo;
                next = input[i + 1] + hi;
            }
            let (lo, hi): (u128, Field) = __split_120_bits(next);
            normalized[N - 1] = lo;

            // non-zero final carry <=> normalized value overflows the array length
            assert(hi == 0);

            normalized
        }
    }

    pub mod map {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        pub(crate) fn invert_array<T, let M: u32>(array: [T; M]) -> [T; M] {
            let mut ret: [T; M] = crate::mem::zeroed();

            for i in 0..M {
                ret[i] = array[M - i - 1];
            }
            ret
        }
    }

}

#[field(bn254)]
pub mod fns {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub mod unconstrained_ops {
        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        // This file contains the unconstrained operations that are used directly by BigNum class

        use crate::mavros::vendor::bignum::fns::unconstrained_helpers::{
            __barrett_reduction, __half_mod_odd, __helper_mul, __helper_sub, __is_even, __one,
            __shr1,
        };

        use crate::mavros::vendor::bignum::constants::TWO_POW_120;

        use crate::mavros::vendor::bignum::params::BigNumParams;

        // ------------------------------ COMPARISON FUNCTIONS ------------------------------

        pub unconstrained fn __eq<let N: u32>(lhs: [u128; N], rhs: [u128; N]) -> bool {
            lhs == rhs
        }

        pub unconstrained fn __is_zero<let N: u32>(limbs: [u128; N]) -> bool {
            limbs == [0; N]
        }

        pub(crate) unconstrained fn __gte<let N: u32>(lhs: [u128; N], rhs: [u128; N]) -> bool {
            let mut result: bool = true;
            for i in 0..N {
                let idx: u32 = N - 1 - i;
                if (lhs[idx] != rhs[idx]) {
                    result = lhs[idx] > rhs[idx];
                    break;
                }
            }
            result
        }

        // ------------------------------ ARITHMETIC FUNCTIONS ------------------------------

        pub unconstrained fn __neg<let N: u32>(modulus: [u128; N], limbs: [u128; N]) -> [u128; N] {
            __helper_sub(modulus, limbs)
        }

        pub unconstrained fn __add<let N: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            let mut result: [u128; N] = [0; N];
            let mut carry: u128 = 0;
            let mask: u128 = TWO_POW_120 - 1;

            for i in 0..N {
                let add_term: u128 = (lhs[i] + rhs[i] + carry);
                carry = add_term >> 120;
                result[i] = add_term & mask;
            }

            // check if the result is greater than the modulus
            if __gte(result, modulus) {
                __helper_sub(result, modulus)
            } else {
                result
            }
        }

        pub unconstrained fn __sub<let N: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            __add(modulus, lhs, __neg(modulus, rhs))
        }

        pub(crate) unconstrained fn __mul_with_quotient<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> ([u128; N], [u128; N]) {
            let to_reduce: [u128; N * 2] = __helper_mul(lhs, rhs);
            let (q, r): ([u128; N], [u128; N]) =
                __barrett_reduction(to_reduce, params.redc_param, MOD_BITS, params.modulus);
            (q, r)
        }

        pub unconstrained fn __mul<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            __mul_with_quotient::<N, MOD_BITS>(params, lhs, rhs).1
        }

        pub unconstrained fn __invmod<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            val: [u128; N],
        ) -> [u128; N] {
            assert(params.has_multiplicative_inverse);
            if (__is_zero(val) | __eq(val, params.modulus)) {
                [0; N]
            } else {
                let mut u: [u128; N] = val;
                let mut v: [u128; N] = params.modulus;

                let one: [u128; N] = __one::<N>();

                let mut x1: [u128; N] = one;
                let mut x2: [u128; N] = [0; N];

                while (!__eq(u, one) & !__eq(v, one)) {
                    // Get rid of the even part of u
                    while __is_even(u) {
                        u = __shr1(u);
                        x1 = __half_mod_odd(params.modulus, x1);
                    }

                    // Get rid of the even part of v
                    while __is_even(v) {
                        v = __shr1(v);
                        x2 = __half_mod_odd(params.modulus, x2);
                    }

                    // Update the intermediate values after both (u, v) are odd
                    if __gte(u, v) {
                        u = __helper_sub(u, v);
                        x1 = __sub(params.modulus, x1, x2);
                    } else {
                        v = __helper_sub(v, u);
                        x2 = __sub(params.modulus, x2, x1);
                    }
                }

                if __eq(u, one) {
                    x1
                } else {
                    x2
                }
            }
        }

        pub(crate) unconstrained fn batch_invert<let N: u32, let MOD_BITS: u32, let M: u32>(
            params: BigNumParams<N, MOD_BITS>,
            vals: [[u128; N]; M],
        ) -> [[u128; N]; M] {
            let mut accumulator: [u128; N] = __one();
            let mut temporaries: [[u128; N]; M] = [[0; N]; M];

            for i in 0..M {
                temporaries[i] = accumulator;
                if (!__is_zero(vals[i])) {
                    accumulator = __mul::<N, MOD_BITS>(params, accumulator, vals[i]);
                }
            }

            let mut result: [[u128; N]; M] = [[0; N]; M];
            accumulator = __invmod::<N, MOD_BITS>(params, accumulator);
            for i in 0..M {
                let idx: u32 = M - 1 - i;
                if (!__is_zero(vals[idx])) {
                    let T0: [u128; N] = __mul::<N, MOD_BITS>(params, accumulator, temporaries[idx]);
                    accumulator = __mul::<N, MOD_BITS>(params, accumulator, vals[idx]);
                    result[idx] = T0;
                }
            }
            result
        }

    }

    pub mod constrained_ops {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::convert::UnsafeFrom;
        use crate::mavros::vendor::bignum::constants::TWO_POW_120_FIELD;

        use crate::mavros::vendor::bignum::fns::{
            expressions::evaluate_quadratic_expression,
            unconstrained_helpers::{compute_add_flags, compute_borrow_flags, compute_gte_flags, compute_sub_flags},
            unconstrained_ops::{__add, __mul, __neg, __sub},
        };

        use crate::mavros::vendor::bignum::params::BigNumParams;

        use crate::cmp::Ordering;

        // ------------------------------ COMPARISON FUNCTIONS ------------------------------

        pub fn assert_is_not_equal<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) {
            let mut l: Field = 0;
            let mut r: Field = 0;
            let mut modulus_mod_p: Field = 0;
            for i in 0..N {
                l *= TWO_POW_120_FIELD;
                r *= TWO_POW_120_FIELD;
                modulus_mod_p *= TWO_POW_120_FIELD;

                l += Field::from(lhs[N - i - 1]);
                r += Field::from(rhs[N - i - 1]);
                modulus_mod_p += Field::from(params.modulus[N - i - 1]);
            }

            let diff: Field = l - r;
            let target: Field = diff * (diff + modulus_mod_p) * (diff - modulus_mod_p);
            assert(target != 0, "assert_is_not_equal fail");
        }

        pub fn eq<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> bool {
            let diff: [u128; N] = sub::<N, MOD_BITS>(params, lhs, rhs);
            is_zero::<N, MOD_BITS>(params, diff)
        }

        pub fn is_zero_integer<T, let N: u32>(val: [T; N]) -> bool
        where
            T: Into<Field>,
        {
            let mut limb_sum: Field = 0;
            for i in 0..N {
                limb_sum += val[i].into();
            }
            limb_sum == 0
        }

        pub fn is_zero<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            val: [u128; N],
        ) -> bool {
            is_zero_integer(val) | (val == params.modulus)
        }

        pub fn validate_in_range<T, let N: u32, let MOD_BITS: u32>(limbs: [T; N])
        where
            T: Into<Field>,
        {
            for i in 0..(N - 1) {
                limbs[i].into().assert_max_bit_size::<120>();
            }

            limbs[N - 1].into().assert_max_bit_size::<MOD_BITS - ((N - 1) * 120)>();
        }

        pub(crate) fn validate_quotient_in_range<let N: u32, let MOD_BITS: u32>(limbs: [u128; N]) {
            for i in 0..(N - 1) {
                Field::from(limbs[i]).assert_max_bit_size::<120>();
            }
            Field::from(limbs[N - 1]).assert_max_bit_size::<MOD_BITS - (N - 1) * 120 + 6>();
        }

        fn assert_sub_no_overflow<let N: u32, let MOD_BITS: u32>(
            lhs: [u128; N],
            rhs: [u128; N],
            borrow_flags: [bool; N - 1],
        ) -> [u128; N] {
            let mut result: [u128; N] = [0; N];
            let limb_0: Field =
                Field::from(lhs[0]) - Field::from(rhs[0]) + (borrow_flags[0] as Field) * TWO_POW_120_FIELD;
            limb_0.assert_max_bit_size::<128>();
            result[0] = u128::unsafe_from(limb_0);

            for i in 1..N - 1 {
                let limb_i: Field = Field::from(lhs[i]) - Field::from(rhs[i])
                    + (borrow_flags[i] as Field) * TWO_POW_120_FIELD
                    - (borrow_flags[i - 1] as Field);
                limb_i.assert_max_bit_size::<128>();
                result[i] = u128::unsafe_from(limb_i);
            }

            let limb_last: Field =
                Field::from(lhs[N - 1]) - Field::from(rhs[N - 1]) - (borrow_flags[N - 2] as Field);
            limb_last.assert_max_bit_size::<128>();
            result[N - 1] = u128::unsafe_from(limb_last);
            validate_in_range::<u128, N, MOD_BITS>(result);
            result
        }

        fn compute_sub_result<let N: u32, let MOD_BITS: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
            carry_flags: [bool; N - 1],
            borrow_flags: [bool; N - 1],
            underflow: bool,
        ) -> [u128; N] {
            let addend: [u128; N] = if underflow { modulus } else { [0; N] };

            let mut result: [u128; N] = [0; N];

            // Compute first limb
            let limb_0: Field = Field::from(lhs[0]) - Field::from(rhs[0])
                + Field::from(addend[0])
                + (borrow_flags[0] as Field) * TWO_POW_120_FIELD
                - (carry_flags[0] as Field) * TWO_POW_120_FIELD;
            limb_0.assert_max_bit_size::<128>();
            result[0] = u128::unsafe_from(limb_0);

            // Compute middle limbs
            for i in 1..N - 1 {
                let limb_i: Field = Field::from(lhs[i]) - Field::from(rhs[i])
                    + Field::from(addend[i])
                    + (borrow_flags[i] as Field) * TWO_POW_120_FIELD
                    - (carry_flags[i] as Field) * TWO_POW_120_FIELD
                    - (borrow_flags[i - 1] as Field)
                    + (carry_flags[i - 1] as Field);
                limb_i.assert_max_bit_size::<128>();
                result[i] = u128::unsafe_from(limb_i);
            }

            // Compute last limb
            let limb_last: Field = Field::from(lhs[N - 1]) - Field::from(rhs[N - 1]) + Field::from(addend[N - 1])
                - (borrow_flags[N - 2] as Field)
                + (carry_flags[N - 2] as Field);
            limb_last.assert_max_bit_size::<128>();
            result[N - 1] = u128::unsafe_from(limb_last);

            // Validate that the result is a valid BigNum value (120-bit limbs, TOP_LIMB_BITS for last)
            validate_in_range::<u128, N, MOD_BITS>(result);

            result
        }

        fn compute_add_result<let N: u32, let MOD_BITS: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
            carry_flags: [bool; N - 1],
            borrow_flags: [bool; N - 1],
            overflow: bool,
        ) -> [u128; N] {
            let subtrahend: [u128; N] = if overflow { modulus } else { [0; N] };

            let mut result: [u128; N] = [0; N];

            // Compute first limb
            let limb_0: Field = Field::from(lhs[0]) + Field::from(rhs[0]) - Field::from(subtrahend[0])
                + (borrow_flags[0] as Field) * TWO_POW_120_FIELD
                - (carry_flags[0] as Field) * TWO_POW_120_FIELD;
            limb_0.assert_max_bit_size::<128>();
            result[0] = u128::unsafe_from(limb_0);

            // Compute middle limbs
            for i in 1..N - 1 {
                let limb_i: Field = Field::from(lhs[i]) + Field::from(rhs[i])
                    - Field::from(subtrahend[i])
                    - (borrow_flags[i - 1] as Field)
                    + (carry_flags[i - 1] as Field)
                    + (borrow_flags[i] as Field) * TWO_POW_120_FIELD
                    - (carry_flags[i] as Field) * TWO_POW_120_FIELD;
                limb_i.assert_max_bit_size::<128>();
                result[i] = u128::unsafe_from(limb_i);
            }

            // Compute last limb
            let limb_last: Field = Field::from(lhs[N - 1]) + Field::from(rhs[N - 1])
                - Field::from(subtrahend[N - 1])
                - (borrow_flags[N - 2] as Field)
                + (carry_flags[N - 2] as Field);
            limb_last.assert_max_bit_size::<128>();
            result[N - 1] = u128::unsafe_from(limb_last);

            // Validate that the result is a valid BigNum value (120-bit limbs, TOP_LIMB_BITS for last)
            validate_in_range::<u128, N, MOD_BITS>(result);

            result
        }

        pub fn validate_in_field<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            val: [u128; N],
        ) {
            let modulus: [u128; N] = params.modulus;

            // Safety: borrow_flags are constrained by the `validate_in_range` check on `p_minus_self`:
            // - incorrect flags cause `p_minus_self` limbs to overflow Field, failing range checks
            // - if val > modulus, the subtraction overflows and fails the range check
            let borrow_flags: [bool; (N - 1)] = unsafe { compute_borrow_flags(modulus, val) };

            let mut p_minus_self: [Field; N] = [0; N];
            p_minus_self[0] = Field::from(modulus[0]) - Field::from(val[0])
                + (borrow_flags[0] as Field) * TWO_POW_120_FIELD;
            for i in 1..N - 1 {
                p_minus_self[i] = Field::from(modulus[i]) - Field::from(val[i])
                    + (borrow_flags[i] as Field) * TWO_POW_120_FIELD
                    - (borrow_flags[i - 1] as Field);
            }
            p_minus_self[N - 1] =
                Field::from(modulus[N - 1]) - Field::from(val[N - 1]) - (borrow_flags[N - 2] as Field);
            validate_in_range::<Field, N, MOD_BITS>(p_minus_self);
        }

        pub fn cmp<let N: u32, let MOD_BITS: u32>(lhs: [u128; N], rhs: [u128; N]) -> Ordering {
            // Safety: underflow and borrow_flags are constrained by `assert_sub_no_overflow`:
            // - we swap (a, b) based on underflow, then compute a - b
            // - if underflow is wrong, a < b and the subtraction overflows, failing range checks
            // - if borrow_flags are wrong, the computed limbs fail 128-bit range checks
            let (underflow, borrow_flags): (bool, [bool; N - 1]) = unsafe { compute_gte_flags(lhs, rhs) };

            // if underflow is true, swap lhs and rhs so we compute larger - smaller
            let (a, b): ([u128; N], [u128; N]) = if underflow { (rhs, lhs) } else { (lhs, rhs) };

            // Enforce correctness of `underflow` by asserting that the subtraction does not overflow.
            let _: [u128; N] = assert_sub_no_overflow::<N, MOD_BITS>(a, b, borrow_flags);

            if lhs == rhs {
                Ordering::equal()
            } else if underflow {
                Ordering::less()
            } else {
                Ordering::greater()
            }
        }

        // ------------------------------ ARITHMETIC FUNCTIONS ------------------------------

        pub fn neg<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            val: [u128; N],
        ) -> [u128; N] {
            if crate::runtime::is_unconstrained() {
                // Safety: unconstrained runtime requires no constraints
                unsafe {
                    __neg(params.modulus, val)
                }
            } else {
                // Safety: borrow_flags are constrained by `assert_sub_no_overflow`:
                // - incorrect flags cause computed limbs to fail 128-bit range checks
                // - if val > modulus, the subtraction overflows and fails range checks
                // (but val > modulus violates function preconditions)
                let borrow_flags: [bool; N - 1] = unsafe { compute_borrow_flags(params.modulus, val) };

                // Subtract `val` from the modulus to negate.
                assert_sub_no_overflow::<N, MOD_BITS>(params.modulus, val, borrow_flags)
            }
        }

        pub fn add<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            if crate::runtime::is_unconstrained() {
                // Safety: unconstrained runtime requires no constraints
                unsafe {
                    __add(params.modulus, lhs, rhs)
                }
            } else {
                // Safety: flags are constrained by `compute_add_result`:
                // - incorrect flags cause computed limbs to fail 128-bit range checks
                // - wrong overflow causes result to be off by modulus, failing `validate_in_range`
                let (carry_flags, borrow_flags, overflow): ([bool; N - 1], [bool; N - 1], bool) =
                    unsafe { compute_add_flags(params.modulus, lhs, rhs) };

                // Compute and validate the result in constrained code
                compute_add_result::<N, MOD_BITS>(
                    params.modulus,
                    lhs,
                    rhs,
                    carry_flags,
                    borrow_flags,
                    overflow,
                )
            }
        }

        pub fn sub<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            if crate::runtime::is_unconstrained() {
                // Safety: unconstrained runtime requires no constraints
                unsafe {
                    __sub(params.modulus, lhs, rhs)
                }
            } else {
                // Safety: flags are constrained by `compute_sub_result`:
                // - incorrect flags cause computed limbs to fail 128-bit range checks
                // - wrong underflow causes result to be off by modulus, failing `validate_in_range`
                let (carry_flags, borrow_flags, underflow): ([bool; N - 1], [bool; N - 1], bool) =
                    unsafe { compute_sub_flags(params.modulus, lhs, rhs) };

                // Compute and validate the result in constrained code
                compute_sub_result::<N, MOD_BITS>(
                    params.modulus,
                    lhs,
                    rhs,
                    carry_flags,
                    borrow_flags,
                    underflow,
                )
            }
        }

        pub fn mul<let N: u32, let MOD_BITS: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; N] {
            // Safety: we constrain the multiplication result immediately after
            let result: [u128; N] = unsafe { __mul::<N, MOD_BITS>(params, lhs, rhs) };
            if !crate::runtime::is_unconstrained() {
                // lhs * rhs - result = 0
                evaluate_quadratic_expression(
                    params,
                    [[lhs]],
                    [[false]],
                    [[rhs]],
                    [[false]],
                    [result],
                    [true],
                );
            }
            result
        }

    }

    pub mod unconstrained_helpers {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        // This file contains the unconstrained helpers that are mostly used by unconstrained ops

        use crate::mavros::vendor::bignum::constants::TWO_POW_120;

        use crate::mavros::vendor::bignum::fns::unconstrained_ops::{__gte, __neg};
        use crate::mavros::vendor::bignum::utils::split_bits::{__normalize_limbs, __split_120_bits};

        use crate::mavros::vendor::bignum::params::BigNumParams;

        // ------------------------------ DERIVATION HELPER FUNCTIONS ------------------------------

        pub(crate) unconstrained fn __one<let N: u32>() -> [u128; N] {
            let mut limbs: [u128; N] = [0; N];
            limbs[0] = 1;
            limbs
        }

        pub(crate) unconstrained fn compute_add_flags<let N: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> ([bool; N - 1], [bool; N - 1], bool) {
            let mask: u128 = TWO_POW_120 - 1;

            let add_res: [u128; N] = __helper_add(lhs, rhs);
            let overflow: bool = __gte(add_res, modulus);

            let subtrahend: [u128; N] = if overflow { modulus } else { [0; N] };

            let mut borrow_flags: [bool; N - 1] = [false; N - 1];
            let mut carry_flags: [bool; N - 1] = [false; N - 1];

            let mut carry: u128 = 0;
            let mut borrow: u128 = 0;
            for i in 0..N {
                let mut add_term: u128 = lhs[i] + rhs[i] + carry;
                carry = add_term >> 120;
                add_term &= mask;

                let sub_term: u128 = subtrahend[i] + borrow;
                borrow = (sub_term > add_term) as u128;

                // Only set `borrow` and `carry` if they differ
                // And if it's not the last limb
                if (carry != borrow) & (i < N - 1) {
                    carry_flags[i] = carry != 0;
                    borrow_flags[i] = borrow != 0;
                }
            }
            (carry_flags, borrow_flags, overflow)
        }

        pub(crate) unconstrained fn compute_sub_flags<let N: u32>(
            modulus: [u128; N],
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> ([bool; N - 1], [bool; N - 1], bool) {
            let mask: u128 = TWO_POW_120 - 1;

            let underflow: bool = !__gte(lhs, rhs);

            let addend: [u128; N] = if underflow { modulus } else { [0; N] };

            let mut borrow_flags: [bool; N - 1] = [false; N - 1];
            let mut carry_flags: [bool; N - 1] = [false; N - 1];

            let mut carry: u128 = 0;
            let mut borrow: u128 = 0;
            for i in 0..N {
                let mut add_term: u128 = lhs[i] + addend[i] + carry;
                carry = add_term >> 120;
                add_term &= mask;

                let sub_term: u128 = rhs[i] + borrow;
                borrow = (sub_term > add_term) as u128;

                // Only set `borrow` and `carry` if they differ
                // And if it's not the last limb
                if (carry != borrow) & (i < N - 1) {
                    carry_flags[i] = carry != 0;
                    borrow_flags[i] = borrow != 0;
                }
            }
            (carry_flags, borrow_flags, underflow)
        }

        pub(crate) unconstrained fn compute_borrow_flags<let N: u32>(
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [bool; N - 1] {
            let mut borrow_flags: [bool; N - 1] = [false; N - 1];
            borrow_flags[0] = lhs[0] < rhs[0];
            for i in 1..N - 1 {
                borrow_flags[i] = lhs[i] < rhs[i] + (borrow_flags[i - 1] as u128);
            }
            borrow_flags
        }

        pub(crate) unconstrained fn compute_gte_flags<let N: u32>(
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> (bool, [bool; N - 1]) {
            let underflow: bool = !__gte(lhs, rhs);
            // swap if underflow so we're computing borrow flags for larger - smaller
            let (a, b): ([u128; N], [u128; N]) = if underflow { (rhs, lhs) } else { (lhs, rhs) };

            let borrow_flags = compute_borrow_flags(a, b);
            (underflow, borrow_flags)
        }

        // ------------------------------ BARRETT REDUCTION ------------------------------

        global BARRETT_REDUCTION_OVERFLOW_BITS: u32 = 6;

        //
        pub(crate) unconstrained fn __barrett_reduction<let N: u32>(
            x: [u128; 2 * N],
            redc_param: [u128; N],
            k: u32,
            modulus: [u128; N],
        ) -> ([u128; N], [u128; N]) {
            // TODO: switch to __helper_mul, once the compiler is smart enough to handle this
            let mut mulout_field: [Field; 3 * N] = [0; 3 * N];
            for i in 0..(2 * N) {
                for j in 0..N {
                    mulout_field[i + j] += Field::from(x[i]) * Field::from(redc_param[j]);
                }
            }
            let mulout: [u128; 3 * N] = __normalize_limbs(mulout_field);

            let quotient: [u128; 3 * N] = __shr(mulout, (k + k + BARRETT_REDUCTION_OVERFLOW_BITS));

            // Remove a bunch of zeros from the end
            let mut smaller_quotient: [u128; N] = [0; N];
            for i in 0..N {
                smaller_quotient[i] = quotient[i] as u128;
            }

            // long_quotient_mul_modulus can never exceed input value `x` so can fit into size-2 array
            let long_quotient_mul_modulus: [u128; 2 * N] = __helper_mul(smaller_quotient, modulus);
            let long_remainder: [u128; 2 * N] = __helper_sub(x, long_quotient_mul_modulus);

            // Remove a bunch of zeros from the end
            let mut remainder: [u128; N] = [0; N];
            for i in 0..N {
                remainder[i] = long_remainder[i];
            }

            if (__gte(remainder, modulus)) {
                remainder = __helper_sub(remainder, modulus);
                smaller_quotient = __increment(smaller_quotient);
            }

            (smaller_quotient, remainder)
        }

        // ------------------------------ ARITHMETIC HELPER FUNCTIONS ------------------------------
        // These are the functions that operate on limbs as if they were just big integers

        pub(crate) unconstrained fn __increment<let N: u32>(val: [u128; N]) -> [u128; N] {
            let mask: u128 = TWO_POW_120 - 1;

            let mut result: [u128; N] = [0; N];
            let mut carry: u128 = 1;
            for i in 0..N {
                let add_term: u128 = val[i] + carry;
                carry = add_term >> 120;
                result[i] = add_term & mask;
            }
            result
        }

        pub(crate) unconstrained fn __helper_add<let N: u32>(lhs: [u128; N], rhs: [u128; N]) -> [u128; N] {
            let mut result: [u128; N] = [0; N];

            let mut carry: u128 = 0;
            let mask: u128 = TWO_POW_120 - 1;

            for i in 0..N {
                let add_term: u128 = lhs[i] + rhs[i] + carry;
                carry = add_term >> 120;
                result[i] = add_term & mask;
            }
            result
        }

        pub(crate) unconstrained fn __helper_sub<let N: u32>(lhs: [u128; N], rhs: [u128; N]) -> [u128; N] {
            let mut result: [u128; N] = [0; N];

            let mut borrow: u128 = 0;
            for i in 0..N {
                let subtrahend: u128 = rhs[i] + borrow;
                borrow = (subtrahend > lhs[i]) as u128;
                result[i] = (borrow << 120) + lhs[i] - subtrahend;
            }
            result
        }

        pub(crate) unconstrained fn __helper_mul<let N: u32>(
            lhs: [u128; N],
            rhs: [u128; N],
        ) -> [u128; 2 * N] {
            let mut result: [Field; 2 * N] = [0; 2 * N];
            for i in 0..N {
                for j in 0..N {
                    result[i + j] += Field::from(lhs[i]) * Field::from(rhs[j]);
                }
            }
            __normalize_limbs(result)
        }

        pub(crate) unconstrained fn __half_mod_odd<let N: u32>(
            modulus: [u128; N],
            x: [u128; N],
        ) -> [u128; N] {
            let temp = if __is_even::<N>(x) {
                x
            } else {
                __helper_add(x, modulus)
            };
            __shr1(temp)
        }

        // ------------------------------ LOGIC HELPER FUNCTIONS ------------------------------
        // These are the functions that operate on limbs as if they were just big integers

        pub(crate) unconstrained fn __shr<let N: u32>(input: [u128; N], shift: u32) -> [u128; N] {
            let mut result: [u128; N] = [0; N];

            let num_shifted_limbs: u32 = shift / 120;
            let limb_shift: u128 = (shift % 120) as u128;

            let remainder_shift: u128 = 120 - limb_shift;
            let low_mask: u128 = (1 as u128 << limb_shift) - 1;

            result[0] = input[num_shifted_limbs] >> limb_shift;
            for i in 1..(N - num_shifted_limbs) {
                let value: u128 = input[i + num_shifted_limbs];

                let carry: u128 = (value & low_mask) << remainder_shift;
                result[i - 1] |= carry;

                result[i] = value >> limb_shift;
            }
            result
        }

        pub(crate) unconstrained fn __shr1<let N: u32>(mut input: [u128; N]) -> [u128; N] {
            let value: u128 = input[N - 1];
            let mut remainder: u128 = (value & 1) << 119;
            input[N - 1] >>= 1;

            for i in 1..N {
                let value: u128 = input[N - 1 - i];
                input[N - 1 - i] = (value >> 1) | remainder;
                remainder = (value & 1) << 119;
            }
            input
        }

        pub(crate) unconstrained fn __is_even<let N: u32>(x: [u128; N]) -> bool {
            (x[0] & 1) == 0
        }

    }

    pub mod expressions {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::mavros::vendor::bignum::utils::split_bits;

        use crate::mavros::vendor::bignum::constants::{TWO_POW_120_FIELD, TWO_POW_126, TWO_POW_246};

        use crate::mavros::vendor::bignum::fns::constrained_ops::{validate_in_range, validate_quotient_in_range};
        use crate::mavros::vendor::bignum::fns::unconstrained_helpers::__barrett_reduction;
        use crate::mavros::vendor::bignum::fns::unconstrained_ops::__is_zero;

        use crate::mavros::vendor::bignum::params::BigNumParams;

        // ------------------------------ UNCONSTRAINED EXPRESSIONS ------------------------------

        unconstrained fn __add_linear_expression<let N: u32, let MOD_BITS: u32, let M: u32>(
            params: BigNumParams<N, MOD_BITS>,
            vals: [[u128; N]; M],
            flags: [bool; M],
        ) -> ([Field; N]) {
            let mut sum: [Field; N] = [0; N];
            let modulus2: [u128; N] = params.double_modulus;
            for i in 0..M {
                if (flags[i]) {
                    for j in 0..N {
                        sum[j] = sum[j] + Field::from(modulus2[j]) - Field::from(vals[i][j]);
                    }
                } else {
                    for j in 0..N {
                        sum[j] = sum[j] + Field::from(vals[i][j]);
                    }
                }
            }
            sum
        }

        unconstrained fn __compute_quadratic_expression_product<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> [Field; 2 * N] {
            let mut lhs: [[Field; N]; NUM_PRODUCTS] = [[0; N]; NUM_PRODUCTS];
            let mut rhs: [[Field; N]; NUM_PRODUCTS] = [[0; N]; NUM_PRODUCTS];

            for i in 0..NUM_PRODUCTS {
                lhs[i] = __add_linear_expression(params, lhs_terms[i], lhs_flags[i]);
                rhs[i] = __add_linear_expression(params, rhs_terms[i], rhs_flags[i]);
            }
            let add: [Field; N] = __add_linear_expression(params, linear_terms, linear_flags);

            let mut mulout: [Field; 2 * N] = [0; 2 * N];
            for i in 0..N {
                for j in 0..N {
                    for k in 0..NUM_PRODUCTS {
                        mulout[i + j] += lhs[k][i] * rhs[k][j];
                    }
                }
                mulout[i] += add[i];
            }
            mulout
        }

        unconstrained fn __compute_borrow_flags<let N: u32>(
            mut lhs_limbs: [Field; N],
            rhs_limbs: [Field; N],
        ) -> [bool; N - 1] {
            // compute borrow flags from mulout_p and mulout_n
            let mut borrow_flags: [bool; N - 1] = [false; N - 1];
            let borrow_shift: Field = TWO_POW_246; // 2^{246}
            let borrow_carry: Field = TWO_POW_126; // 2^{126} = 2^{246 - 120}
            let downshift_120: Field = 1 / TWO_POW_120_FIELD;

            // determine whether we need to borrow from more significant limbs.
            // initial limb is "simple" comparison operation
            borrow_flags[0] = lhs_limbs[0].lt(rhs_limbs[0]);

            // we have N - 1 borrow flags. The number of limbs is N
            // and there is nothing to borrow against for the final limb.
            let mut hi_bits: Field =
                (lhs_limbs[0] - rhs_limbs[0] + ((borrow_flags[0] as Field) * borrow_shift)) * downshift_120;

            for i in 1..(N - 1) {
                // compute the contribution from limb `i-1` that gets added into limb `i`, and add into limb `i`
                lhs_limbs[i] += hi_bits;

                let subtrahend: Field = rhs_limbs[i] + (borrow_flags[i - 1] as Field) * borrow_carry;

                // determine whether negative limb values are greater than positive limb values
                borrow_flags[i] = lhs_limbs[i].lt(subtrahend);
                let minuend: Field = lhs_limbs[i] + (borrow_flags[i] as Field) * borrow_shift;

                hi_bits = (minuend - subtrahend) * downshift_120;
            }
            borrow_flags
        }

        unconstrained fn __compute_quadratic_expression_with_borrow_flags<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> ([u128; N], [bool; 2 * N - 2]) {
            let mulout_p: [Field; 2 * N] = __compute_quadratic_expression_product(
                params,
                lhs_terms,
                lhs_flags,
                rhs_terms,
                rhs_flags,
                linear_terms,
                linear_flags,
            );

            // `__normalize_limbs` will validate that we do not overflow 2N, normally we should not overflow 2N-1
            let relation_result: [u128; 2 * N] = split_bits::__normalize_limbs(mulout_p);
            let (quotient, remainder): ([u128; N], [u128; N]) =
                __barrett_reduction(relation_result, params.redc_param, MOD_BITS, params.modulus);

            // This is verified later by the range checks but left for debugging purposes
            // Upstream documents this as a debugging assertion. The range constraints below
            // enforce the same relation without trapping an inactive witness branch.

            // We do not normalize `mulout_n` so we won't fill the `2 * N - 1`
            let mut mulout_n: [Field; 2 * N] = [0; 2 * N];
            for i in 0..N {
                for j in 0..N {
                    mulout_n[i + j] += Field::from(quotient[i]) * Field::from(params.modulus[j]);
                }
            }

            let borrow_flags: [bool; 2 * N - 1] = __compute_borrow_flags(mulout_p, mulout_n);

            // We have to copy it because we know that borrow_flags[2 * N - 1] is always 0
            // But we also have to provide 2 * N limbs to `__barrett_reduction`.
            // And keep `__compute_borrow_flags` generic enough
            let mut borrow_flags_real: [bool; 2 * N - 2] = [false; 2 * N - 2];
            for i in 0..2 * N - 2 {
                borrow_flags_real[i] = borrow_flags[i];
            }

            (quotient, borrow_flags_real)
        }

        pub(crate) unconstrained fn __compute_quadratic_expression<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> ([u128; N], [u128; N]) {
            let mulout: [Field; 2 * N] = __compute_quadratic_expression_product(
                params,
                lhs_terms,
                lhs_flags,
                rhs_terms,
                rhs_flags,
                linear_terms,
                linear_flags,
            );
            // __normalize_limbs will validate that we do not overflow 2N, normally we should not overflow 2N-1
            let relation_result: [u128; 2 * N] = split_bits::__normalize_limbs(mulout);

            let (quotient, remainder): ([u128; N], [u128; N]) =
                __barrett_reduction(relation_result, params.redc_param, MOD_BITS, params.modulus);

            (quotient, remainder)
        }

        // ------------------------------ CONSTRAINED EXPRESSIONS ------------------------------

        fn compute_linear_expressions<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> ([[Field; N]; NUM_PRODUCTS], [[Field; N]; NUM_PRODUCTS], [Field; N]) {
            // lhs linear terms
            let mut lhs_linear: [[Field; N]; NUM_PRODUCTS] = [[0; N]; NUM_PRODUCTS];
            // rhs linear terms
            let mut rhs_linear: [[Field; N]; NUM_PRODUCTS] = [[0; N]; NUM_PRODUCTS];
            // linear terms
            let mut lin_expr: [Field; N] = [0; N];

            for k in 0..NUM_PRODUCTS {
                for i in 0..N {
                    for j in 0..LHS_N {
                        // Note: if lhs_flags[k][j] - `is_negative` is not known at comptime this is very expensive
                        if (lhs_flags[k][j]) {
                            lhs_linear[k][i] -= Field::from(lhs_terms[k][j][i]);
                            lhs_linear[k][i] += Field::from(params.double_modulus[i]);
                        } else {
                            lhs_linear[k][i] += Field::from(lhs_terms[k][j][i]);
                        }
                    }
                    for j in 0..RHS_N {
                        // Note: if rhs_flags[k][j] - `is_negative` is not known at comptime this is very expensive
                        if (rhs_flags[k][j]) {
                            rhs_linear[k][i] -= Field::from(rhs_terms[k][j][i]);
                            rhs_linear[k][i] += Field::from(params.double_modulus[i]);
                        } else {
                            rhs_linear[k][i] += Field::from(rhs_terms[k][j][i]);
                        }
                    }
                }
            }

            for i in 0..N {
                for j in 0..ADD_N {
                    // Note: if linear_flags[j] - `is_negative` is not known at comptime this is very expensive
                    if (linear_flags[j]) {
                        lin_expr[i] -= Field::from(linear_terms[j][i]);
                        lin_expr[i] += Field::from(params.double_modulus[i]);
                    } else {
                        lin_expr[i] += Field::from(linear_terms[j][i]);
                    }
                }
            }

            (lhs_linear, rhs_linear, lin_expr)
        }

        fn compute_quadratic_expression_with_modulus<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) -> [Field; 2 * N - 1] {
            // Safety: use an unconstrained function to compute the value of the quotient and borrow_flags out-of-circuit
            let (quotient, borrow_flags): ([u128; N], [bool; 2 * N - 2]) = unsafe {
                __compute_quadratic_expression_with_borrow_flags::<N, MOD_BITS, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                    params,
                    lhs_terms,
                    lhs_flags,
                    rhs_terms,
                    rhs_flags,
                    linear_terms,
                    linear_flags,
                )
            };

            // Constrain the `quotient < 2^{MOD_BITS + 6}`
            // By constraining limbs(0..N-2) to be < 2^120 and the the top limb < 2^{TOP_LIMB_BITS + 6}
            validate_quotient_in_range::<N, MOD_BITS>(quotient);

            // Compute the linear sums that represent L_i, R_i, A
            let (lhs_linear, rhs_linear, lin_expr): ([[Field; N]; NUM_PRODUCTS], [[Field; N]; NUM_PRODUCTS], [Field; N]) = compute_linear_expressions::<N, MOD_BITS, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                params,
                lhs_terms,
                lhs_flags,
                rhs_terms,
                rhs_flags,
                linear_terms,
                linear_flags,
            );

            // We want to evaluate that L * R + A - Quotient * MOD = 0, evaluated over the integers
            // For this we need to be able to borrow values from more-significant limbs into less-significant limbs,
            // so that we can ensure that no limbs will underflow
            let mut expression_limbs: [Field; 2 * N - 1] = [0; 2 * N - 1];

            // Compute the product t0 * t1 + t4 - Quotient * MOD
            // TODO: this is super nasty as it requires a multiplication
            for i in 0..N {
                for j in 0..N {
                    for k in 0..NUM_PRODUCTS {
                        if k == 0 {
                            let new_term: Field = lhs_linear[k][i] * rhs_linear[k][j]
                                - Field::from(quotient[i]) * Field::from(params.modulus[j]);
                            // width-4 optimization
                            crate::as_witness(new_term);
                            expression_limbs[i + j] += new_term;
                        } else {
                            expression_limbs[i + j] += lhs_linear[k][i] * rhs_linear[k][j];
                        }
                    }
                    // This is the fallback for pure linear expression
                    if (NUM_PRODUCTS == 0) {
                        expression_limbs[i + j] -= Field::from(quotient[i]) * Field::from(params.modulus[j]);
                    }
                }
                expression_limbs[i] += lin_expr[i];
            }

            apply_borrow_flags(expression_limbs, borrow_flags)
        }

        fn apply_borrow_flags<let N: u32>(
            mut expression_limbs: [Field; N],
            borrow_flags: [bool; N - 1],
        ) -> [Field; N] {
            let borrow_shift: Field = TWO_POW_246; // 2^{246}
            let borrow_carry: Field = TWO_POW_126; // 2^{246 - 120} = 2^{126}

            // Get the product_limbs into the form where each entry is a 246-bit value
            expression_limbs[0] += (borrow_flags[0] as Field) * borrow_shift;
            for i in 1..(N - 1) {
                expression_limbs[i] += (borrow_flags[i] as Field) * borrow_shift
                    - (borrow_flags[i - 1] as Field) * borrow_carry;
            }
            expression_limbs[N - 1] -= (borrow_flags[N - 2] as Field) * borrow_carry;
            expression_limbs
        }

        fn validate_expression_is_zero<let N: u32>(mut limbs: [Field; N]) {
            let hi_shift: Field = TWO_POW_120_FIELD;
            let hi_downshift: Field = 1 / hi_shift;
            for i in 0..N - 1 {
                limbs[i] *= hi_downshift;
                crate::as_witness(limbs[i]);
                limbs[i].assert_max_bit_size::<126>(); // N.B. is this sufficient? going beyond 126 costs us 1 gate per limb
                limbs[i + 1] += limbs[i];
            }
            assert(limbs[N - 1] == 0);
        }

        //
        pub(crate) fn evaluate_quadratic_expression<let N: u32, let MOD_BITS: u32, let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32>(
            params: BigNumParams<N, MOD_BITS>,
            lhs_terms: [[[u128; N]; LHS_N]; NUM_PRODUCTS],
            lhs_flags: [[bool; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[[u128; N]; RHS_N]; NUM_PRODUCTS],
            rhs_flags: [[bool; RHS_N]; NUM_PRODUCTS],
            linear_terms: [[u128; N]; ADD_N],
            linear_flags: [bool; ADD_N],
        ) {
            assert(NUM_PRODUCTS < 64, f"evaluate_quadratic_expression overflow in operands count");
            // NUM_PRODUCTS < 64 is a light bound that tries to ensure each limb sum < 2^{246} so that the 126-bit bound is valid.

            lhs_terms.for_each(|lhs_limbs: [[u128; N]; LHS_N]| {
                lhs_limbs.for_each(|term: [u128; N]| validate_in_range::<u128, N, MOD_BITS>(term))
            });
            rhs_terms.for_each(|rhs_limbs: [[u128; N]; RHS_N]| {
                rhs_limbs.for_each(|term: [u128; N]| validate_in_range::<u128, N, MOD_BITS>(term))
            });
            linear_terms.for_each(|term: [u128; N]| validate_in_range::<u128, N, MOD_BITS>(term));

            let expression_limbs: [Field; 2 * N - 1] = compute_quadratic_expression_with_modulus::<N, MOD_BITS, LHS_N, RHS_N, NUM_PRODUCTS, ADD_N>(
                params,
                lhs_terms,
                lhs_flags,
                rhs_terms,
                rhs_flags,
                linear_terms,
                linear_flags,
            );
            validate_expression_is_zero(expression_limbs);
        }

    }

    pub mod serialization {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::convert::UnsafeFrom;
        use crate::mavros::vendor::bignum::constants::TWO_POW_120;
        use crate::mavros::vendor::bignum::utils::map::invert_array;

        // Conversions between big endian and little endian byte arrays and BigNum instances
        // the byte serialization should have `(MOD_BITS + 7) / 8` bytes.
        // each 120-bit limb is represented by 15 bytes, and there are fewer bytes for covering the most significant limb

        pub fn from_be_bytes<let N: u32, let MOD_BITS: u32>(x: [u8; (MOD_BITS + 7) / 8]) -> [u128; N] {
            let num_bytes: u32 = (MOD_BITS + 7) / 8;

            let mut result: [u128; N] = [0; N];

            let excess_bytes: u32 = N * 15 - num_bytes;
            let last_limb_bytes: u32 = 15 - excess_bytes;

            let mut limb: Field = 0;
            for i in 0..last_limb_bytes {
                limb *= 256;
                limb += Field::from(x[i]);
            }

            limb.assert_max_bit_size::<120>();
            result[N - 1] = u128::unsafe_from(limb);

            let mut byte_ptr: u32 = last_limb_bytes;
            for i in 1..N {
                let mut limb: Field = 0;
                for _ in 0..15 {
                    limb *= 256;
                    limb += Field::from(x[byte_ptr]);
                    byte_ptr += 1;
                }
                limb.assert_max_bit_size::<120>();
                result[N - i - 1] = u128::unsafe_from(limb);
            }

            if (MOD_BITS % 8 != 0) {
                let most_significant_byte: Field = Field::from(x[0]);
                most_significant_byte.assert_max_bit_size::<MOD_BITS % 8>();
            }
            result
        }

        pub fn to_be_bytes<let N: u32, let MOD_BITS: u32>(val: [u128; N]) -> [u8; (MOD_BITS + 7) / 8] {
            let mut result: [u8; (MOD_BITS + 7) / 8] = [0; (MOD_BITS + 7) / 8];

            let last_limb_num_bytes: u32 = (MOD_BITS + 7) / 8 - (N - 1) * 15;
            let mut byte_ptr: u32 = last_limb_num_bytes;
            // First we deal with the full limbs
            for i in 0..N - 1 {
                let idx: u32 = (N - 1) - i - 1;
                let limb_bytes: [u8; 15] = Field::from(val[idx]).to_be_bytes();
                for j in 0..15 {
                    result[byte_ptr] = limb_bytes[j];
                    byte_ptr += 1;
                }
            }

            let last_limb_bytes: [u8; ((MOD_BITS + 7) / 8 - (N - 1) * 15)] =
                Field::from(val[N - 1]).to_be_bytes();
            for i in 0..last_limb_num_bytes {
                result[i] = last_limb_bytes[i];
            }

            result
        }

        pub fn to_le_bytes<let N: u32, let MOD_BITS: u32>(val: [u128; N]) -> [u8; (MOD_BITS + 7) / 8] {
            let result_be: [u8; (MOD_BITS + 7) / 8] = to_be_bytes(val);
            invert_array(result_be)
        }

        // The limbs of `sum((2 * slices[i] - 15) * 16^(NSlices - 1 - i)) - skew`: the signed
        // base-16 digits of a wNAF decomposition, most significant first. The high limb takes the
        // digits of its bits and one more, and every lower limb takes 30. The caller bounds every
        // slice below 16.
        //
        // FIELD-ASSUMPTION: each lower limb accumulates its signed digits in a native `Field`, and
        // a negative sum is told by its `u128` truncation reaching 2^120, which holds because
        // BN254's modulus is about 2^125 modulo 2^128.
        pub fn from_wnaf_slices<let N: u32, let MOD_BITS: u32, let NSlices: u32>(
            slices: [u8; NSlices],
            skew: bool,
        ) -> [u128; N] {
            let mut last_bits: u32 = MOD_BITS % 120;
            if (last_bits == 0) {
                last_bits = 120;
            }
            let last_nibbles: u32 = last_bits / 4 + 1;
            crate::static_assert(
                NSlices == last_nibbles + 30 * (N - 1),
                "The slices do not cover the limbs",
            );

            let mut result: [u128; N] = [0; N];
            let mut count: u32 = 0;
            {
                let mut acc: u128 = 0;
                for _ in 0..last_nibbles {
                    acc = acc * 16;
                    acc = acc + (slices[count] as u128) * 2 - 15;
                    count = count + 1;
                }
                result[N - 1] = acc;
            }
            for i in 1..N {
                // Using a Field type to allow for negative numbers.
                let mut acc: Field = 0;
                for _ in 0..30 {
                    acc = acc * 16;
                    acc = acc + Field::from(slices[count]) * 2 - 15;
                    count = count + 1;
                }
                // Handle overflow using helper function
                let acc_u128: u128 = handle_overflow(acc, &mut result, i);
                result[N - 1 - i] = acc_u128;
            }
            result[0] = result[0] - skew as u128;
            result
        }

        // Helper function to handle overflow in wNAF reconstruction
        fn handle_overflow<let N: u32>(acc: Field, result: &mut [u128; N], limb_index: u32) -> u128 {
            let mut acc_u128: u128 = u128::unsafe_from(acc);

            // Handle negative numbers. If the number is negative, it is greater than 2^120 in Field.
            // All positive numbers are less than 2^120 in Field.
            // For example, 42 is -6 + 3 * 2^4 with wnaf algorithm, but it should be 42 = 10 + 2 * 2^4
            // To get the actual number 10, we need to subtract the number 6 from 2^4.
            if acc_u128 >= TWO_POW_120 {
                // find the actual number needed to be subtracted.
                let reverse: u128 = u128::unsafe_from(acc * -1);
                acc_u128 = (1 as u128 << 120) - reverse;
                result[N - limb_index] = result[N - limb_index] - 1;
            }
            acc_u128
        }
    }

}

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
        // plus the `linear_terms`, is zero modulo the modulus. Bit `k` of a flags mask negates its `k`-th term.
        fn evaluate_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32, let LHS_FLAGS: u32, let RHS_FLAGS: u32, let LINEAR_FLAGS: u32>(
            lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
            rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
            linear_terms: [Self; ADD_N],
        );
    }

    // The flags of the `M` terms from bit `first` of `mask`.
    pub fn flags_of<let M: u32>(mask: u32, first: u32) -> [bool; M] {
        let mut flags: [bool; M] = [false; M];
        for j in 0..M {
            flags[j] = (mask >> (first + j)) & 1 == 1;
        }
        flags
    }

    // The flags of `P` sums of `M` terms each.
    pub fn flags_of_sums<let M: u32, let P: u32>(mask: u32) -> [[bool; M]; P] {
        let mut flags: [[bool; M]; P] = [[false; M]; P];
        for i in 0..P {
            flags[i] = flags_of(mask, i * M);
        }
        flags
    }

    // A conversion from a `T` as wide as `Self` that keeps `T`'s integer and does not reduce it, so
    // the result may be at or above `Self`'s modulus.
    pub trait UnreducedFrom<T> {
        fn unreduced_from(value: T) -> Self;
    }


    // We need macros that implement the BigNum, Default, From, Neg, Add, Sub, Mul, Div, Eq, Ord traits for each bignum type
    pub comptime fn derive_bignum(
        strukt: TypeDefinition,
        N: u32,
        MOD_BITS: u32,
        params: Quoted,
    ) -> Quoted {
        let typ = strukt.as_type();
        quote {
            // The limb representation stays here, outside `BigNum`.
            impl $typ {
                fn params() -> $crate::mavros::vendor::bignum::params::BigNumParams<$N, $MOD_BITS> {
                    $params
                }

                fn from_limbs(limbs: [u128; $N]) -> Self { Self { limbs } }

                fn limbs_of<let M: u32>(terms: [Self; M]) -> [[u128; $N]; M] {
                    let mut limbs: [[u128; $N]; M] = crate::mem::zeroed();
                    for i in 0..M {
                        limbs[i] = terms[i].limbs;
                    }
                    limbs
                }

                fn limbs_of_sums<let M: u32, let P: u32>(sums: [[Self; M]; P]) -> [[[u128; $N]; M]; P] {
                    let mut limbs: [[[u128; $N]; M]; P] = crate::mem::zeroed();
                    for i in 0..P {
                        limbs[i] = Self::limbs_of(sums[i]);
                    }
                    limbs
                }
            }

            impl $crate::mavros::vendor::bignum::BigNum for $typ {
                let MOD_BITS: u32 = $MOD_BITS;

                fn modulus_bits(_: Self) -> u32 { $MOD_BITS }
                fn modulus() -> Self { Self { limbs: Self::params().modulus } }
                fn zero() -> Self { Self { limbs: [0; $N] } }

                fn one() -> Self {
                    let mut limbs = [0; $N];
                    limbs[0] = 1;
                    Self { limbs }
                }

                fn from_be_bytes(x: [u8; ($MOD_BITS + 7) / 8]) -> Self {
                    Self {
                        limbs: $crate::mavros::vendor::bignum::internal::from_be_bytes::<$N, $MOD_BITS>(x)
                    }
                }

                fn to_le_bytes(self) -> [u8; ($MOD_BITS + 7) / 8] {
                    $crate::mavros::vendor::bignum::internal::to_le_bytes::<$N, $MOD_BITS>(self.limbs)
                }

                unconstrained fn __eq(self: Self, other: Self) -> bool {
                    $crate::mavros::vendor::bignum::internal::__eq(self.limbs, other.limbs)
                }

                unconstrained fn __is_zero(self: Self) -> bool {
                    $crate::mavros::vendor::bignum::internal::__is_zero(self.limbs)
                }

                unconstrained fn __neg(self: Self) -> Self {
                    Self { limbs: $crate::mavros::vendor::bignum::internal::__neg(Self::params().modulus, self.limbs) }
                }

                unconstrained fn __add(self: Self, other: Self) -> Self {
                    Self { limbs: $crate::mavros::vendor::bignum::internal::__add(Self::params().modulus, self.limbs, other.limbs) }
                }

                unconstrained fn __sub(self: Self, other: Self) -> Self {
                    Self { limbs: $crate::mavros::vendor::bignum::internal::__sub(Self::params().modulus, self.limbs, other.limbs) }
                }

                unconstrained fn __mul(self: Self, other: Self) -> Self {
                    Self { limbs: $crate::mavros::vendor::bignum::internal::__mul(Self::params(), self.limbs, other.limbs) }
                }

                unconstrained fn __invmod(self: Self) -> Self {
                    Self { limbs: $crate::mavros::vendor::bignum::internal::__invmod(Self::params(), self.limbs) }
                }

                unconstrained fn __batch_invert<let M: u32>(x: [Self; M]) -> [Self; M] {
                    let params = Self::params();
                    assert(params.has_multiplicative_inverse);
                    let inverses = $crate::mavros::vendor::bignum::fns::unconstrained_ops::batch_invert(params, Self::limbs_of(x));
                    let mut result: [Self; M] = crate::mem::zeroed();
                    for i in 0..M {
                        result[i] = Self::from_limbs(inverses[i]);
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
                ) -> (Self, Self) {
                    let (q_limbs, r_limbs) = $crate::mavros::vendor::bignum::fns::expressions::__compute_quadratic_expression(
                        Self::params(),
                        Self::limbs_of_sums(lhs_terms),
                        lhs_flags,
                        Self::limbs_of_sums(rhs_terms),
                        rhs_flags,
                        Self::limbs_of(linear_terms),
                        linear_flags,
                    );
                    (Self::from_limbs(q_limbs), Self::from_limbs(r_limbs))
                }

                fn assert_is_not_equal(self: Self, other: Self) {
                    $crate::mavros::vendor::bignum::internal::assert_is_not_equal(
                        Self::params(),
                        self.limbs,
                        other.limbs,
                    );
                }

                fn validate_in_field(self: Self) {
                    $crate::mavros::vendor::bignum::internal::validate_in_field::<$N, $MOD_BITS>(
                        Self::params(),
                        self.limbs,
                    );
                }

                fn validate_in_range(self: Self) {
                    $crate::mavros::vendor::bignum::internal::validate_in_range::<u128, $N, $MOD_BITS>(self.limbs);
                }

                fn assert_wnaf_slices<let NSlices: u32>(self: Self, slices: [u8; NSlices], skew: bool) {
                    let limbs = $crate::mavros::vendor::bignum::internal::from_wnaf_slices::<$N, $MOD_BITS, NSlices>(slices, skew);
                    assert(Self { limbs } == self);
                }

                fn evaluate_quadratic_expression<let LHS_N: u32, let RHS_N: u32, let NUM_PRODUCTS: u32, let ADD_N: u32, let LHS_FLAGS: u32, let RHS_FLAGS: u32, let LINEAR_FLAGS: u32>(
                    lhs_terms: [[Self; LHS_N]; NUM_PRODUCTS],
                    rhs_terms: [[Self; RHS_N]; NUM_PRODUCTS],
                    linear_terms: [Self; ADD_N],
                ) {
                    $crate::mavros::vendor::bignum::fns::expressions::evaluate_quadratic_expression(
                        Self::params(),
                        Self::limbs_of_sums(lhs_terms),
                        $crate::mavros::vendor::bignum::bignum::flags_of_sums(LHS_FLAGS),
                        Self::limbs_of_sums(rhs_terms),
                        $crate::mavros::vendor::bignum::bignum::flags_of_sums(RHS_FLAGS),
                        Self::limbs_of(linear_terms),
                        $crate::mavros::vendor::bignum::bignum::flags_of(LINEAR_FLAGS, 0),
                    )
                }
            }

            impl crate::ops::Neg for $typ {
                fn neg(self) -> Self {
                    $typ { limbs: $crate::mavros::vendor::bignum::internal::neg::<$N, $MOD_BITS>($params, self.limbs) }
                }
            }

            impl crate::ops::Add for $typ {
                fn add(self, other: Self) -> Self {
                    $typ { limbs: $crate::mavros::vendor::bignum::internal::add::<$N, $MOD_BITS>($params, self.limbs, other.limbs) }
                }
            }

            impl crate::ops::Sub for $typ {
                fn sub(self, other: Self) -> Self {
                    $typ { limbs: $crate::mavros::vendor::bignum::internal::sub::<$N, $MOD_BITS>($params, self.limbs, other.limbs) }
                }
            }

            impl crate::ops::Mul for $typ {
                fn mul(self, other: Self) -> Self {
                    $typ { limbs: $crate::mavros::vendor::bignum::internal::mul::<$N, $MOD_BITS>($params, self.limbs, other.limbs) }
                }
            }

            impl crate::cmp::Eq for $typ {
                fn eq(self, other: Self) -> bool {
                    $crate::mavros::vendor::bignum::internal::eq::<$N, $MOD_BITS>($params, self.limbs, other.limbs)
                }
            }

            impl crate::cmp::Ord for $typ {
                fn cmp(self, other: Self) -> crate::cmp::Ordering {
                    $crate::mavros::vendor::bignum::internal::cmp::<$N, $MOD_BITS>(self.limbs, other.limbs)
                }
            }
        }
    }


    pub fn conditional_select<T: BigNum>(lhs: T, rhs: T, predicate: bool) -> T {
        if predicate {
            lhs
        } else {
            rhs
        }
    }

}

#[field(bn254)]
pub mod fields {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub use secp256k1Fq::Secp256k1_Fq;
    pub use secp256k1Fr::Secp256k1_Fr;
    pub use secp256r1Fq::Secp256r1_Fq;
    pub use secp256r1Fr::Secp256r1_Fr;
    pub mod secp256k1Fq {
        use crate::mavros::vendor::bignum::bignum::{BigNum, derive_bignum};
        use crate::mavros::vendor::bignum::params::BigNumParams;

        pub global Secp256k1_Fq_PARAMS: BigNumParams<3, 256> = BigNumParams {
            has_multiplicative_inverse: true,
            modulus: [
                0xfffffffffffffffffffffefffffc2f,
                0xffffffffffffffffffffffffffffff,
                0xffff,
            ],
            double_modulus: [
                0x01fffffffffffffffffffffdfffff85e,
                0x01fffffffffffffffffffffffffffffe,
                0x01fffe,
            ],
            redc_param: [0x400000f440, 0x00, 0x400000],
        };

        #[derive_bignum(3, 256, quote { Secp256k1_Fq_PARAMS })]
        pub struct Secp256k1_Fq {
            pub(crate) limbs: [u128; 3],
        }

        pub fn secp256k1_fq_from_limbs(limbs: [u128; 3]) -> Secp256k1_Fq {
            Secp256k1_Fq { limbs }
        }
    }

    pub mod secp256k1Fr {
        use crate::mavros::vendor::bignum::bignum::{BigNum, derive_bignum, UnreducedFrom};
        use crate::mavros::vendor::bignum::fields::secp256k1Fq::Secp256k1_Fq;
        use crate::mavros::vendor::bignum::params::BigNumParams;

        pub global Secp256k1_Fr_PARAMS: BigNumParams<3, 256> = BigNumParams {
            has_multiplicative_inverse: true,
            modulus: [
                0xaedce6af48a03bbfd25e8cd0364141,
                0xfffffffffffffffffffffffffffeba,
                0xffff,
            ],
            double_modulus: [
                0x015db9cd5e9140777fa4bd19a06c8282,
                0x01fffffffffffffffffffffffffffd74,
                0x01fffe,
            ],
            redc_param: [0x48c6542dd7f1100b685ccbf26fb027, 0x5154, 0x400000],
        };

        #[derive_bignum(3, 256, quote { Secp256k1_Fr_PARAMS })]
        pub struct Secp256k1_Fr {
            limbs: [u128; 3],
        }

        impl UnreducedFrom<Secp256k1_Fq> for Secp256k1_Fr {
            fn unreduced_from(value: Secp256k1_Fq) -> Self {
                Secp256k1_Fr { limbs: value.limbs }
            }
        }
    }

    pub mod secp256r1Fq {
        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::mavros::vendor::bignum::bignum::BigNum;
        use crate::mavros::vendor::bignum::bignum::derive_bignum;
        use crate::mavros::vendor::bignum::params::BigNumParams;

        pub global Secp256r1_Fq_PARAMS: BigNumParams<3, 256> = BigNumParams {
            has_multiplicative_inverse: true,
            modulus: [0xffffffffffffffffffffffff, 0xffff00000001000000000000000000, 0xffff],
            double_modulus: [
                0x01000001fffffffffffffffffffffffe,
                0x01fffe00000001ffffffffffffffffff,
                0x01fffe,
            ],
            redc_param: [0xffffbfffffffc000000000000000c0, 0x3fffffffffffffffbfffffffbfff, 0x400000],
        };

        #[derive_bignum(3, 256, quote { Secp256r1_Fq_PARAMS })]
        pub struct Secp256r1_Fq {
            pub(crate) limbs: [u128; 3],
        }

        pub fn secp256r1_fq_from_limbs(limbs: [u128; 3]) -> Secp256r1_Fq {
            Secp256r1_Fq { limbs }
        }
    }

    pub mod secp256r1Fr {

        use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
        use crate::mavros::vendor::bignum::bignum::BigNum;
        use crate::mavros::vendor::bignum::bignum::derive_bignum;
        use crate::mavros::vendor::bignum::bignum::UnreducedFrom;
        use crate::mavros::vendor::bignum::fields::secp256r1Fq::Secp256r1_Fq;
        use crate::mavros::vendor::bignum::params::BigNumParams;

        pub global Secp256r1_Fr_PARAMS: BigNumParams<3, 256> = BigNumParams {
            has_multiplicative_inverse: true,
            modulus: [0xe6faada7179e84f3b9cac2fc632551, 0xffff00000000ffffffffffffffffbc, 0xffff],
            double_modulus: [
                0x01cdf55b4e2f3d09e7739585f8c64aa2,
                0x01fffe00000001ffffffffffffffff78,
                0x01fffe,
            ],
            redc_param: [0x4154b7c69b08404bff617bb7e6ff99, 0x3fffffffffffffffbfffffffd0c6, 0x400000],
        };

        #[derive_bignum(3, 256, quote { Secp256r1_Fr_PARAMS })]
        pub struct Secp256r1_Fr {
            limbs: [u128; 3],
        }

        impl UnreducedFrom<Secp256r1_Fq> for Secp256r1_Fr {
            fn unreduced_from(value: Secp256r1_Fq) -> Self {
                Secp256r1_Fr { limbs: value.limbs }
            }
        }

    }

}

#[field(bn254)]
pub mod internal {

    use crate::prelude::{Eq, Ord, From, Into, Default, Option, panic};
    pub use super::fns::constrained_ops::{
        add, assert_is_not_equal, cmp, eq, mul, neg, sub, validate_in_field, validate_in_range,
    };
    pub use super::fns::unconstrained_ops::{
        __add, __eq, __invmod, __is_zero, __mul, __neg, __sub,
    };
    pub use super::fns::serialization::{from_be_bytes, from_wnaf_slices, to_le_bytes};
}

pub use bignum::{BigNum, derive_bignum, UnreducedFrom};
