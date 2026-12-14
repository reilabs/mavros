use fr::{Fr, fr};

// Constants
pub global MAX_DEPTH: u32 = 30;
pub global NUM_KEYS: u32 = 7;

pub global DS_N: Fr = fr(1773399373884719043551596035141478); // b"World ID Proof"
pub global DS_C: Fr = fr(5199521648757207593); // b"H(id, r)"
pub global DS_C_CS: Fr = fr(87492525752134038588518953); // b"H_CS(id, r)"
pub global DS_Q: Fr = fr(1773399373884719043551600379785849); // b"World ID Query"
pub global DS_DLOG: Fr = fr(1523098184080632582082867317389990410064981862); // b"DLOG Equality Proof"

// Domain separators
pub global MERKLE_LEAF_DS: Fr = fr(105702839725298824521994315);
pub global CREDENTIAL_DS: Fr = fr(1790969822004668215611014194230797064349043274); // b"POSEIDON2+EDDSA-BJJ"
