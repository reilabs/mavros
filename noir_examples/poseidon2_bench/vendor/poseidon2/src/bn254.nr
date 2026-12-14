mod consts;
pub mod perm;
use hash_utils;
use hash_utils::poseidon;
use fr::{Fr, fr, fr_array, FrLiteral};

pub struct Poseidon2Bn254Config<let T: u32, let R: u32> {
    first_full_rc: [[FrLiteral; T]; 4],
    partial_rc: [FrLiteral; R],
    second_full_rc: [[FrLiteral; T]; 4],
}

fn permute_bn254<let T: u32, let R: u32>(
    mut state: [Fr; T],
    mm_external: fn([Fr; T]) -> [Fr; T],
    mm_internal: fn([Fr; T]) -> [Fr; T],
    config: Poseidon2Bn254Config<T, R>,
) -> [Fr; T] {
    state = mm_external(state);
    for r in 0..4 {
        state = hash_utils::vec_add(state, fr_array(config.first_full_rc[r]));
        state = poseidon::sbox(state);
        state = mm_external(state);
    }

    for r in 0..R {
        state[0] += fr(config.partial_rc[r]);
        state[0] = poseidon::sbox_e(state[0]);
        state = mm_internal(state);
    }
    for r in 0..4 {
        state = hash_utils::vec_add(state, fr_array(config.second_full_rc[r]));
        state = poseidon::sbox(state);
        state = mm_external(state);
    }
    state
}

pub fn hash_1(input: [Fr; 1]) -> Fr {
    perm::x5_2([input[0], fr(1)])[0]
}

pub fn hash_2(input: [Fr; 2]) -> Fr {
    perm::x5_2(input)[0]
}

pub fn hash_3(input: [Fr; 3]) -> Fr {
    perm::x5_3(input)[0]
}

pub fn hash_4(input: [Fr; 4]) -> Fr {
    perm::x5_4(input)[0]
}

pub fn hash_8(input: [Fr; 8]) -> Fr {
    perm::x5_8(input)[0]
}

pub fn hash_12(input: [Fr; 12]) -> Fr {
    perm::x5_12(input)[0]
}

pub fn hash_16(input: [Fr; 16]) -> Fr {
    perm::x5_16(input)[0]
}
