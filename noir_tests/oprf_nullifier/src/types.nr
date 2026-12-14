use babyjubjub::BabyJubJubPoint;
use fr::Fr;

pub struct PublicKey {
    pub x: Fr,
    pub y: Fr,
}

pub struct CredentialHashes {
    pub claims_hash: Fr,
    pub associated_data_hash: Fr,
}

pub struct MerkleProof<let MAX_DEPTH: u32> {
    pub mt_index: Fr,
    pub siblings: [Fr; MAX_DEPTH],
}

pub struct OprfQueryInputs<let MAX_DEPTH: u32, let NUM_KEYS: u32> {
    pub user_pk: [PublicKey; NUM_KEYS],
    pub pk_index: Fr,
    pub query_s: Fr,
    pub query_r: [Fr; 2],

    pub merkle_proof: MerkleProof<MAX_DEPTH>,

    pub beta: Fr,
}

pub struct OprfNullifierInputs<let MAX_DEPTH: u32, let NUM_KEYS: u32> {
    // All OPRF query inputs
    pub query_inputs: OprfQueryInputs<MAX_DEPTH, NUM_KEYS>,

    // Credential Signature
    pub issuer_schema_id: Fr,
    pub cred_hashes: CredentialHashes,
    pub cred_genesis_issued_at: u64,
    pub cred_expires_at: u64,
    pub cred_s: Fr,
    pub cred_r: [Fr; 2],
    pub cred_id: Fr,
    pub cred_user_id_r: Fr,

    // Discrete logarithm equality proof
    pub dlog_e: Fr,
    pub dlog_s: Fr,
    // pub oprf_pk: PublicKey, // Public
    pub oprf_response_blinded: BabyJubJubPoint,

    // Unblinded response
    pub oprf_response: BabyJubJubPoint,

    pub id_commitment_r: Fr,
}

pub struct OprfNullifierOutputs {
    pub id_commitment: Fr,
    pub nullifier: Fr,
}
