//! Field elements and associated configuration for Mavros, allowing the field over which the
//! compiler and VM are running to be selected at runtime.

pub mod bls12_381;
mod config;
mod element;
pub mod goldilocks;
pub mod limbs;
mod mavros_field;

/// The BN254 scalar field, implemented by arkworks' `Fr`.
pub type Bn254 = ark_bn254::Fr;

pub use bls12_381::Bls12_381;
pub use config::{FieldConfig, IntoFieldElement};
pub use element::FieldElement;
pub use goldilocks::Goldilocks;
pub use mavros_field::{FieldId, MavrosField, UnknownField};
