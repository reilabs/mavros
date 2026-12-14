use super::{constants::{DS_C, DS_N, DS_Q}, types::{OprfNullifierOutputs, OprfQueryInputs}};
use babyjubjub::BabyJubJubPoint;
use fr::Fr;
use poseidon2::bn254::permutation;

pub fn generate_commitment(
    query: Fr,
    oprf_response: BabyJubJubPoint,
    mt_index: Fr,
    commitment_r: Fr,
) -> OprfNullifierOutputs {
    let nullifier = generate_nullifier(query, oprf_response);
    let id_commitment = generate_id_commitment(mt_index, commitment_r);
    OprfNullifierOutputs { nullifier, id_commitment }
}

fn generate_nullifier(query: Fr, oprf_response: BabyJubJubPoint) -> Fr {
    let state = permutation::t4([DS_N, query, oprf_response.x, oprf_response.y]);
    state[1]
}

fn generate_id_commitment(mt_index: Fr, commitment_r: Fr) -> Fr {
    let state = permutation::t3([DS_C, mt_index, commitment_r]);
    state[1]
}

pub fn generate_query<let MAX_DEPTH: u32, let NUM_KEYS: u32>(
    query: OprfQueryInputs<MAX_DEPTH, NUM_KEYS>,
    rp_id: Fr,
    action: Fr,
) -> Fr {
    let state = permutation::t4([DS_Q, query.merkle_proof.mt_index, rp_id, action]);
    state[1]
}
