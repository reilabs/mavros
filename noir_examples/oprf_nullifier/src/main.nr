pub(crate) mod constants;
pub(crate) mod types;
pub(crate) mod entry;
pub(crate) mod dlog;
pub(crate) mod commitment;
pub(crate) mod query;
pub(crate) mod nullifier;
pub(crate) mod merkle_proof;
pub(crate) mod credential_signature;

use constants::{MAX_DEPTH, NUM_KEYS};
use entry::{element, OprfNullifierInputsEntry, OprfNullifierOutputsEntry, PointEntry};
use nullifier::oprf_nullifier;

pub fn main(
    cred_pk: pub PointEntry,
    current_timestamp: pub u64,
    cred_genesis_issued_at_min: pub u64,
    root: pub u256,
    depth: pub u256,
    rp_id: pub u256,
    action: pub u256,
    oprf_pk: pub PointEntry,
    signal_hash: pub u256,
    nonce: pub u256,
    inputs: OprfNullifierInputsEntry<MAX_DEPTH, NUM_KEYS>,
) -> pub OprfNullifierOutputsEntry {
    OprfNullifierOutputsEntry::of(oprf_nullifier(
        cred_pk.public_key(),
        current_timestamp,
        cred_genesis_issued_at_min,
        element(root),
        element(depth),
        element(rp_id),
        element(action),
        oprf_pk.public_key(),
        element(signal_hash),
        element(nonce),
        inputs.inputs(),
    ))
}
