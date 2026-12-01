// The constants here are bn254's, and `std::hash::poseidon2_permutation` exists on bn254 only, so
// the library is empty on every other field. A `use` cannot be gated, so `poseidon2` names the
// permutation itself.
#[field(bn254)]
pub mod poseidon;
#[field(bn254)]
pub mod poseidon2;
