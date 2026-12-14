// Instantiations of Poseidon constants, permutations and sponge for prime field of the same order as BN254
pub mod perm;
pub mod consts;

use fr::{Fr, fr};

// Various instances of the Poseidon hash function
// Consistent with Circom's implementation
#[no_predicates]
pub fn hash_1(input: [Fr; 1]) -> Fr {
    let mut state = [fr(0); 2];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_2(state)[0]
}
