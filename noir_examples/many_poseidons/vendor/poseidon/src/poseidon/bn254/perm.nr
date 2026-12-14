// Instantiations of Poseidon permutation for the prime field of the same order as BN254
use crate::poseidon::bn254::consts;
use crate::poseidon::permute;
use fr::Fr;

pub fn x5_2(mut state: [Fr; 2]) -> [Fr; 2] {
    state = permute(consts::x5_2_config(), state);

    state
}
