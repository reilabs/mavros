// Instantiations of Poseidon constants, permutations and sponge for prime field of the same order as BN254
pub mod perm;
pub mod consts;

use crate::poseidon::absorb;
use fr::{Fr, fr};

// Variable-length Poseidon-128 sponge as suggested in second bullet point of section 3 of https://eprint.iacr.org/2019/458.pdf
pub fn sponge<let N: u32>(msg: [Fr; N]) -> Fr {
    absorb(consts::x5_5_config(), [fr(0); 5], 4, 1, msg)[1]
}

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

#[no_predicates]
pub fn hash_2(input: [Fr; 2]) -> Fr {
    let mut state = [fr(0); 3];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_3(state)[0]
}

#[no_predicates]
pub fn hash_3(input: [Fr; 3]) -> Fr {
    let mut state = [fr(0); 4];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_4(state)[0]
}

#[no_predicates]
pub fn hash_4(input: [Fr; 4]) -> Fr {
    let mut state = [fr(0); 5];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_5(state)[0]
}

#[no_predicates]
pub fn hash_5(input: [Fr; 5]) -> Fr {
    let mut state = [fr(0); 6];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_6(state)[0]
}

#[no_predicates]
pub fn hash_6(input: [Fr; 6]) -> Fr {
    let mut state = [fr(0); 7];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_7(state)[0]
}

#[no_predicates]
pub fn hash_7(input: [Fr; 7]) -> Fr {
    let mut state = [fr(0); 8];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_8(state)[0]
}

#[no_predicates]
pub fn hash_8(input: [Fr; 8]) -> Fr {
    let mut state = [fr(0); 9];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_9(state)[0]
}

#[no_predicates]
pub fn hash_9(input: [Fr; 9]) -> Fr {
    let mut state = [fr(0); 10];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_10(state)[0]
}

#[no_predicates]
pub fn hash_10(input: [Fr; 10]) -> Fr {
    let mut state = [fr(0); 11];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_11(state)[0]
}

#[no_predicates]
pub fn hash_11(input: [Fr; 11]) -> Fr {
    let mut state = [fr(0); 12];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_12(state)[0]
}

#[no_predicates]
pub fn hash_12(input: [Fr; 12]) -> Fr {
    let mut state = [fr(0); 13];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_13(state)[0]
}

#[no_predicates]
pub fn hash_13(input: [Fr; 13]) -> Fr {
    let mut state = [fr(0); 14];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_14(state)[0]
}

#[no_predicates]
pub fn hash_14(input: [Fr; 14]) -> Fr {
    let mut state = [fr(0); 15];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_15(state)[0]
}

#[no_predicates]
pub fn hash_15(input: [Fr; 15]) -> Fr {
    let mut state = [fr(0); 16];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_16(state)[0]
}

#[no_predicates]
pub fn hash_16(input: [Fr; 16]) -> Fr {
    let mut state = [fr(0); 17];
    for i in 0..input.len() {
        state[i + 1] = input[i];
    }

    perm::x5_17(state)[0]
}
