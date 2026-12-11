//! The BLS12-381 scalar field's runtime entry points, under the symbol names `FieldRuntimeSymbols`
//! (`compiler/src/compiler/codegen/llssa_to_llvm.rs`) gives that field.
//!
//! An element is four Montgomery-form cells, passed in the four-cell ABI that the crate root
//! describes. Each operand is four `i64`s by value, and a field result comes back through
//! `result_ptr`. The arithmetic is the hand-written [`mavros_limb_arith::bls12_381`], which
//! `mavros_artifacts::Bls12_381` shares. An arkworks field here would share its limb helpers with
//! the bn254 entry points.

use mavros_limb_arith::bls12_381 as arith;

#[inline]
fn cells(l0: i64, l1: i64, l2: i64, l3: i64) -> [u64; 4] {
    [l0 as u64, l1 as u64, l2 as u64, l3 as u64]
}

#[inline]
unsafe fn write(ptr: *mut u64, limbs: [u64; 4]) {
    unsafe { ptr.cast::<[u64; 4]>().write(limbs) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_mul(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
) {
    let product = arith::mul(cells(a0, a1, a2, a3), cells(b0, b1, b2, b3));
    unsafe { write(result_ptr, product) };
}

/// A four-limb integer to Montgomery storage, reduced modulo the modulus.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_from_limbs(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
) {
    let reduced = arith::reduce(cells(a0, a1, a2, a3));
    unsafe { write(result_ptr, arith::to_montgomery(reduced)) };
}

/// Montgomery storage to canonical limbs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_to_limbs(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
) {
    unsafe { write(result_ptr, arith::from_montgomery(cells(a0, a1, a2, a3))) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_sub(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
) {
    let difference = arith::sub(cells(a0, a1, a2, a3), cells(b0, b1, b2, b3));
    unsafe { write(result_ptr, difference) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_add(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
) {
    let sum = arith::add(cells(a0, a1, a2, a3), cells(b0, b1, b2, b3));
    unsafe { write(result_ptr, sum) };
}

/// `a / b`, and zero when `b` is zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_div(
    result_ptr: *mut u64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
) {
    let quotient = match arith::inverse(cells(b0, b1, b2, b3)) {
        Some(inverse) => arith::mul(cells(a0, a1, a2, a3), inverse),
        None => [0; 4],
    };
    unsafe { write(result_ptr, quotient) };
}

/// Whether `a < b` as canonical integers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __bls12_381_lt(
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    b0: i64,
    b1: i64,
    b2: i64,
    b3: i64,
) -> bool {
    arith::less_than(
        arith::from_montgomery(cells(a0, a1, a2, a3)),
        arith::from_montgomery(cells(b0, b1, b2, b3)),
    )
}

/// Tests the entry points against arkworks, through the storage-limb ABI that codegen calls them
/// with.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::four_cell_checks::EntryPoints;

    const BLS12_381: EntryPoints<ark_bls12_381::FrConfig> = EntryPoints {
        add: __bls12_381_add,
        sub: __bls12_381_sub,
        mul: __bls12_381_mul,
        div: __bls12_381_div,
        lt: __bls12_381_lt,
        from_limbs: __bls12_381_from_limbs,
        to_limbs: __bls12_381_to_limbs,
        field: std::marker::PhantomData,
    };

    #[test]
    fn arithmetic_matches_the_field() {
        BLS12_381.arithmetic_matches_the_field();
    }

    #[test]
    fn less_than_compares_canonical_integers() {
        BLS12_381.less_than_compares_canonical_integers();
    }

    #[test]
    fn limbs_are_the_canonical_integer() {
        BLS12_381.limbs_are_the_canonical_integer();
    }

    #[test]
    fn the_bls12_381_field_conversions_agree_with_the_model() {
        BLS12_381.the_field_conversions_agree_with_the_model();
    }
}
