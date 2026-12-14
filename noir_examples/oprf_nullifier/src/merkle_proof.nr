use super::{constants::MERKLE_LEAF_DS, types::PublicKey};
use fr::{Fr, fr, from_u64, to_u32};
use poseidon2::bn254::permutation;

pub fn merkle_leaf<let NUM_KEYS: u32>(pk: [PublicKey; NUM_KEYS]) -> Fr {
    let mut inputs: [Fr; 16] = [fr(0); 16];
    inputs[0] = MERKLE_LEAF_DS;

    for i in 0..NUM_KEYS {
        inputs[i * 2 + 1] = pk[i].x;
        inputs[i * 2 + 2] = pk[i].y;
    }

    let hash_state = permutation::t16(inputs);
    hash_state[1]
}

pub fn compute_merkle_root_poseidon2<let N: u32>(
    leaf: Fr,
    depth: Fr,
    index: Fr,
    hashpath: [Fr; N],
) -> Fr {
    let mut current = leaf;
    let mut idx = to_u32(index);
    let depth_u32 = to_u32(depth);
    assert(idx < (1 << depth_u32), "Index out of range for given depth");

    for i in 0..N {
        if i < depth_u32 {
            let sibling = hashpath[i];
            let is_right = idx & 1;

            // Use branchless selection
            let is_right_field = from_u64(is_right as u64);
            let diff = current - sibling;
            let left = sibling + (diff * (fr(1) - is_right_field));
            let right = sibling + (diff * is_right_field);

            let hash_state = permutation::t2([left, right]);
            current = hash_state[0] + left;

            idx >>= 1;
        }
    }

    current
}
