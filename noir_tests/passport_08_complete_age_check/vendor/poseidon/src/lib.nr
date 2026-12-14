// The constants here are bn254's, and `std::hash::poseidon2_permutation` exists on bn254 only, so
// the library is empty on every other field. A `use` cannot be gated, so `poseidon2` names the
// permutation itself.
#[field(bn254)]
pub mod poseidon;
#[field(bn254)]
pub mod poseidon2;

#[field(bn254)]
mod bench;
#[field(bn254)]
mod tests;
#[field(bn254)]
mod oracle_tests;
