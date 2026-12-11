// The limbed implementation keeps 120-bit limbs in a `Field` and sums limb products of up to 246
// bits there, which only bn254 has room for, so it is gated. Every other field gets `small_limbs`,
// which provides `RuntimeBigNum` and `BigNumParams` on limbs of 24 bits.
#[field(bn254)]
pub mod bignum;
#[field(bn254)]
mod runtime_bignum;
#[field(bn254)]
mod constants;
#[field(bn254)]
pub mod fields;
#[field(bn254)]
pub mod params;
#[field(bn254)]
pub(crate) mod fns;
#[field(bn254)]
pub(crate) mod utils;

#[field(not(bn254))]
mod small_limbs;
#[field(not(bn254))]
mod runtime_bignum {
    pub use crate::small_limbs::RuntimeBigNum;
}
#[field(not(bn254))]
pub mod params {
    pub use crate::small_limbs::BigNumParams;
}

// A `use` cannot be gated, so only what both implementations have is re-exported here. `BigNum`
// and `derive_bignum` stay in `bignum`, and `U2048` and `U4096` in `fields`, on bn254.
pub use runtime_bignum::RuntimeBigNum;
