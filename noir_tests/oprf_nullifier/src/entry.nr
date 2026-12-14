//! The entry point's types. A field element crosses the entry point as a `u256`, so each type
//! here mirrors one of `types`, or `BabyJubJubPoint`, with every element held as its integer.

use super::types::{
    CredentialHashes, MerkleProof, OprfNullifierInputs, OprfNullifierOutputs, OprfQueryInputs,
    PublicKey,
};
use babyjubjub::BabyJubJubPoint;
use fr::{Fr, from_u256, to_u256};

/// The element an entry-point integer names.
pub fn element(x: u256) -> Fr {
    from_u256(x)
}

fn elements<let N: u32>(x: [u256; N]) -> [Fr; N] {
    x.map(|x| element(x))
}

/// A curve point or a public key.
pub struct PointEntry {
    pub x: u256,
    pub y: u256,
}

impl PointEntry {
    pub fn public_key(self) -> PublicKey {
        PublicKey { x: element(self.x), y: element(self.y) }
    }

    pub fn point(self) -> BabyJubJubPoint {
        BabyJubJubPoint::new(element(self.x), element(self.y))
    }
}

pub struct CredentialHashesEntry {
    pub claims_hash: u256,
    pub associated_data_hash: u256,
}

pub struct MerkleProofEntry<let MAX_DEPTH: u32> {
    pub mt_index: u256,
    pub siblings: [u256; MAX_DEPTH],
}

pub struct OprfQueryInputsEntry<let MAX_DEPTH: u32, let NUM_KEYS: u32> {
    pub user_pk: [PointEntry; NUM_KEYS],
    pub pk_index: u256,
    pub query_s: u256,
    pub query_r: [u256; 2],

    pub merkle_proof: MerkleProofEntry<MAX_DEPTH>,

    pub beta: u256,
}

pub struct OprfNullifierInputsEntry<let MAX_DEPTH: u32, let NUM_KEYS: u32> {
    pub query_inputs: OprfQueryInputsEntry<MAX_DEPTH, NUM_KEYS>,

    pub issuer_schema_id: u256,
    pub cred_hashes: CredentialHashesEntry,
    pub cred_genesis_issued_at: u64,
    pub cred_expires_at: u64,
    pub cred_s: u256,
    pub cred_r: [u256; 2],
    pub cred_id: u256,
    pub cred_user_id_r: u256,

    pub dlog_e: u256,
    pub dlog_s: u256,
    pub oprf_response_blinded: PointEntry,

    pub oprf_response: PointEntry,

    pub id_commitment_r: u256,
}

impl<let MAX_DEPTH: u32, let NUM_KEYS: u32> OprfNullifierInputsEntry<MAX_DEPTH, NUM_KEYS> {
    pub fn inputs(self) -> OprfNullifierInputs<MAX_DEPTH, NUM_KEYS> {
        let query = self.query_inputs;
        OprfNullifierInputs {
            query_inputs: OprfQueryInputs {
                user_pk: query.user_pk.map(|pk: PointEntry| pk.public_key()),
                pk_index: element(query.pk_index),
                query_s: element(query.query_s),
                query_r: elements(query.query_r),
                merkle_proof: MerkleProof {
                    mt_index: element(query.merkle_proof.mt_index),
                    siblings: elements(query.merkle_proof.siblings),
                },
                beta: element(query.beta),
            },
            issuer_schema_id: element(self.issuer_schema_id),
            cred_hashes: CredentialHashes {
                claims_hash: element(self.cred_hashes.claims_hash),
                associated_data_hash: element(self.cred_hashes.associated_data_hash),
            },
            cred_genesis_issued_at: self.cred_genesis_issued_at,
            cred_expires_at: self.cred_expires_at,
            cred_s: element(self.cred_s),
            cred_r: elements(self.cred_r),
            cred_id: element(self.cred_id),
            cred_user_id_r: element(self.cred_user_id_r),
            dlog_e: element(self.dlog_e),
            dlog_s: element(self.dlog_s),
            oprf_response_blinded: self.oprf_response_blinded.point(),
            oprf_response: self.oprf_response.point(),
            id_commitment_r: element(self.id_commitment_r),
        }
    }
}

pub struct OprfNullifierOutputsEntry {
    pub id_commitment: u256,
    pub nullifier: u256,
}

impl OprfNullifierOutputsEntry {
    pub fn of(outputs: OprfNullifierOutputs) -> Self {
        OprfNullifierOutputsEntry {
            id_commitment: to_u256(outputs.id_commitment),
            nullifier: to_u256(outputs.nullifier),
        }
    }
}
