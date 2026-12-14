// The limbed implementation keeps 120-bit limbs in a `Field` and sums limb products of up to 246
// bits there, which only bn254 has room for, so it is gated. Every other field gets `small_limbs`,
// which provides `RuntimeBigNum` and `BigNumParams` on limbs of 24 bits.
#[field(bn254)]
pub mod bignum;
#[field(bn254)]
mod runtime_bignum;

#[field(bn254)]
mod constants;

// Pre-defined fields and `BigNum`s for people to use:
#[field(bn254)]
pub mod fields;

// Structs enabling people to define their own bignum params
#[field(bn254)]
pub mod params;

// Free functions and other utils, called by the BigNum and RuntimeBigNum structs
#[field(bn254)]
pub(crate) mod fns;
#[field(bn254)]
pub(crate) mod utils;

#[field(bn254)]
mod benchmarks;
#[field(bn254)]
mod tests;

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

// Internal functions required by derive macros for external crates
// Exported through the `internal` submodule to make it clear they are not
// intended for direct use by end users
#[field(bn254)]
pub mod internal {
    // Constrained operations
    pub use crate::fns::constrained_ops::add;
    pub use crate::fns::constrained_ops::assert_is_not_equal;
    pub use crate::fns::constrained_ops::assert_is_not_zero;
    pub use crate::fns::constrained_ops::assert_is_not_zero_integer;
    pub use crate::fns::constrained_ops::cmp;
    pub use crate::fns::constrained_ops::derive_from_seed;
    pub use crate::fns::constrained_ops::div;
    pub use crate::fns::constrained_ops::eq;
    pub use crate::fns::constrained_ops::from_field;
    pub use crate::fns::constrained_ops::is_zero;
    pub use crate::fns::constrained_ops::is_zero_integer;
    pub use crate::fns::constrained_ops::mul;
    pub use crate::fns::constrained_ops::neg;
    pub use crate::fns::constrained_ops::sqr;
    pub use crate::fns::constrained_ops::sub;
    pub use crate::fns::constrained_ops::udiv;
    pub use crate::fns::constrained_ops::udiv_mod;
    pub use crate::fns::constrained_ops::umod;
    pub use crate::fns::constrained_ops::validate_in_field;
    pub use crate::fns::constrained_ops::validate_in_range;

    // Unconstrained operations
    pub use crate::fns::unconstrained_ops::__add;
    pub use crate::fns::unconstrained_ops::__derive_from_seed;
    pub use crate::fns::unconstrained_ops::__div;
    pub use crate::fns::unconstrained_ops::__eq;
    pub use crate::fns::unconstrained_ops::__invmod;
    pub use crate::fns::unconstrained_ops::__is_zero;
    pub use crate::fns::unconstrained_ops::__mul;
    pub use crate::fns::unconstrained_ops::__neg;
    pub use crate::fns::unconstrained_ops::__pow;
    pub use crate::fns::unconstrained_ops::__sqr;
    pub use crate::fns::unconstrained_ops::__sqrt;
    pub use crate::fns::unconstrained_ops::__sub;
    pub use crate::fns::unconstrained_ops::__udiv_mod;

    // Serialization functions
    pub use crate::fns::serialization::from_be_bytes;
    pub use crate::fns::serialization::from_le_bytes;
    pub use crate::fns::serialization::to_be_bytes;
    pub use crate::fns::serialization::to_le_bytes;
}

// A `use` cannot be gated, so only what both implementations have is re-exported here. `BigNum`
// and `derive_bignum` stay in `bignum`, and the pre-defined types in `fields`, on bn254.
pub use runtime_bignum::RuntimeBigNum;
