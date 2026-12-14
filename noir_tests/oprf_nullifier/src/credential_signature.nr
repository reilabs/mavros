use super::constants::{CREDENTIAL_DS, DS_C_CS};
use eddsa_poseidon2::verify_eddsa_poseidon2;
use fr::{check, Fr, from_u64};
use poseidon2::bn254::permutation;

pub fn check_credential_signature(
    s: Fr,
    r: [Fr; 2],
    pk: [Fr; 2],
    issuer_schema_id: Fr,
    user_id: Fr,
    user_id_r: Fr,
    genesis_issued_at: u64,
    expires_at: u64,
    hashes: [Fr; 2],
    current_timestamp: u64,
    genesis_issued_at_min: u64,
    credential_id: Fr,
) {
    // Check expiration first
    assert(current_timestamp < expires_at, "Credential expired");
    // Check genesis issued at is valid
    assert(genesis_issued_at >= genesis_issued_at_min, "Credential issued_at too old");

    let blinded_user_id = permutation::t3([DS_C_CS, user_id, user_id_r])[1];

    // Calculate message hash
    let hash_inputs = [
        CREDENTIAL_DS,
        issuer_schema_id,
        blinded_user_id,
        from_u64(genesis_issued_at),
        from_u64(expires_at),
        hashes[0],
        hashes[1],
        credential_id,
    ];
    let hash_state = permutation::t8(hash_inputs);
    let message = hash_state[1];

    // Verify EdDSA signature and assert directly
    check(verify_eddsa_poseidon2(pk[0], pk[1], s, r, message), "Credential signature invalid");
}
