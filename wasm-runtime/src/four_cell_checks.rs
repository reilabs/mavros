//! Checks of the four-cell field entry points (bn254 and BLS12-381) against arkworks, through the
//! storage-limb ABI that codegen calls them with. The tests of each of the two fields run every
//! check here on that field's entry points.

use ark_ff::{AdditiveGroup, BigInt, Field, Fp256, MontBackend, MontConfig, PrimeField};
use mavros_int_semantics::{IntBits, corners, int_bits::HOST_LIMB_BITS};
use num_bigint::BigUint;

type Binary = unsafe extern "C" fn(*mut u64, i64, i64, i64, i64, i64, i64, i64, i64);
type Unary = unsafe extern "C" fn(*mut u64, i64, i64, i64, i64);
type Compare = unsafe extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> bool;

/// The arkworks field that `C` configures.
type Fp<C> = Fp256<MontBackend<C, 4>>;

/// One four-cell field's entry points. They are checked against the arkworks field that `C`
/// configures.
pub(crate) struct EntryPoints<C: MontConfig<4>> {
    pub(crate) add: Binary,
    pub(crate) sub: Binary,
    pub(crate) mul: Binary,
    pub(crate) div: Binary,
    pub(crate) lt: Compare,
    pub(crate) from_limbs: Unary,
    pub(crate) to_limbs: Unary,
    pub(crate) field: std::marker::PhantomData<C>,
}

fn storage<C: MontConfig<4>>(x: Fp<C>) -> [i64; 4] {
    x.0.0.map(|limb| limb as i64)
}

fn binary<C: MontConfig<4>>(op: Binary, a: Fp<C>, b: Fp<C>) -> Fp<C> {
    let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (storage(a), storage(b));
    let mut out = [0u64; 4];
    unsafe { op(out.as_mut_ptr(), a0, a1, a2, a3, b0, b1, b2, b3) };
    Fp::new_unchecked(BigInt::new(out))
}

fn unary(op: Unary, limbs: [u64; 4]) -> [u64; 4] {
    let [l0, l1, l2, l3] = limbs.map(|limb| limb as i64);
    let mut out = [0u64; 4];
    unsafe { op(out.as_mut_ptr(), l0, l1, l2, l3) };
    out
}

fn samples<C: MontConfig<4>>() -> Vec<Fp<C>> {
    let big = Fp::<C>::from(3u64).pow([200u64]) + Fp::from(11u64);
    vec![Fp::ZERO, Fp::ONE, Fp::from(7u64), -Fp::ONE, big, -big]
}

impl<C: MontConfig<4>> EntryPoints<C> {
    pub(crate) fn arithmetic_matches_the_field(&self) {
        for a in samples::<C>() {
            for b in samples::<C>() {
                assert_eq!(binary(self.add, a, b), a + b);
                assert_eq!(binary(self.sub, a, b), a - b);
                assert_eq!(binary(self.mul, a, b), a * b);
                let quotient = if b == Fp::ZERO { Fp::ZERO } else { a / b };
                assert_eq!(binary(self.div, a, b), quotient);
            }
        }
    }

    /// `lt` orders the canonical integers. The samples include a pair whose Montgomery storage
    /// orders the other way, so comparing storage fails this.
    pub(crate) fn less_than_compares_canonical_integers(&self) {
        let mut storage_disagrees = false;
        for a in samples::<C>() {
            for b in samples::<C>() {
                let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (storage(a), storage(b));
                let lt = unsafe { (self.lt)(a0, a1, a2, a3, b0, b1, b2, b3) };
                let canonical = a.into_bigint() < b.into_bigint();
                assert_eq!(lt, canonical, "{a} < {b}");
                storage_disagrees |= canonical != (a.0 < b.0);
            }
        }
        assert!(storage_disagrees);
    }

    pub(crate) fn limbs_are_the_canonical_integer(&self) {
        for x in samples::<C>() {
            let canonical = x.into_bigint().0;
            assert_eq!(unary(self.to_limbs, x.0.0), canonical);
            assert_eq!(unary(self.from_limbs, canonical), x.0.0);
        }
        // A four-limb value at or past the modulus reduces.
        assert_eq!(unary(self.from_limbs, C::MODULUS.0), [0; 4]);
        assert_eq!(
            unary(self.from_limbs, [u64::MAX; 4]),
            Fp::<C>::from_le_bytes_mod_order(&[0xff; 32]).0.0
        );
    }

    /// The limb conversions, which both field casts lower through, answer the model at every corner
    /// that the four-limb packing holds. `from_limbs` reduces, and `to_limbs` gives the canonical
    /// value, which the lowering then truncates or zero-extends.
    pub(crate) fn the_field_conversions_agree_with_the_model(&self) {
        let modulus = BigUint::from(C::MODULUS);
        let packing = 4 * HOST_LIMB_BITS;
        let field_bits = usize::try_from(modulus.bits()).expect("a modulus width fits a usize");
        let storage = |canonical: &BigUint| Fp::<C>::from(canonical.clone()).0.0;

        let mut checked = 0usize;
        for bits in corners::field_cast_widths(field_bits) {
            if bits > packing {
                continue;
            }
            for pattern in corners::field_cast_patterns(bits, &modulus) {
                let mut limbs = [0u64; 4];
                limbs[..pattern.limb_count()].copy_from_slice(pattern.limbs());
                assert_eq!(
                    unary(self.from_limbs, limbs),
                    storage(&mavros_int_semantics::int_to_field(&pattern, &modulus)),
                    "from_limbs of {pattern:?}"
                );
                checked += 1;
            }
        }
        for canonical in corners::field_cast_elements(&modulus) {
            let out = unary(self.to_limbs, storage(&canonical));
            assert_eq!(
                IntBits::from_limbs(packing, &out),
                mavros_int_semantics::field_to_int(&canonical, &modulus, packing),
                "to_limbs of {canonical}"
            );
            checked += 1;
        }
        assert!(checked > 100, "only {checked} conversions were checked");
    }
}
