// Instantiations of Poseidon permutation for the prime field of the same order as BN254
use crate::poseidon::bn254::consts;
use crate::poseidon::permute;
use fr::Fr;

pub fn x5_2(mut state: [Fr; 2]) -> [Fr; 2] {
    state = permute(consts::x5_2_config(), state);

    state
}

pub fn x5_3(mut state: [Fr; 3]) -> [Fr; 3] {
    state = permute(consts::x5_3_config(), state);

    state
}

pub fn x5_4(mut state: [Fr; 4]) -> [Fr; 4] {
    state = permute(consts::x5_4_config(), state);

    state
}

pub fn x5_5(mut state: [Fr; 5]) -> [Fr; 5] {
    state = permute(consts::x5_5_config(), state);

    state
}

pub fn x5_6(mut state: [Fr; 6]) -> [Fr; 6] {
    state = permute(consts::x5_6_config(), state);

    state
}

pub fn x5_7(mut state: [Fr; 7]) -> [Fr; 7] {
    state = permute(consts::x5_7_config(), state);

    state
}

pub fn x5_8(mut state: [Fr; 8]) -> [Fr; 8] {
    state = permute(consts::x5_8_config(), state);

    state
}

pub fn x5_9(mut state: [Fr; 9]) -> [Fr; 9] {
    state = permute(consts::x5_9_config(), state);

    state
}

pub fn x5_10(mut state: [Fr; 10]) -> [Fr; 10] {
    state = permute(consts::x5_10_config(), state);

    state
}

pub fn x5_11(mut state: [Fr; 11]) -> [Fr; 11] {
    state = permute(consts::x5_11_config(), state);

    state
}

pub fn x5_12(mut state: [Fr; 12]) -> [Fr; 12] {
    state = permute(consts::x5_12_config(), state);

    state
}

pub fn x5_13(mut state: [Fr; 13]) -> [Fr; 13] {
    state = permute(consts::x5_13_config(), state);

    state
}

pub fn x5_14(mut state: [Fr; 14]) -> [Fr; 14] {
    state = permute(consts::x5_14_config(), state);

    state
}

pub fn x5_15(mut state: [Fr; 15]) -> [Fr; 15] {
    state = permute(consts::x5_15_config(), state);

    state
}

pub fn x5_16(mut state: [Fr; 16]) -> [Fr; 16] {
    state = permute(consts::x5_16_config(), state);

    state
}

pub fn x5_17(mut state: [Fr; 17]) -> [Fr; 17] {
    state = permute(consts::x5_17_config(), state);

    state
}
