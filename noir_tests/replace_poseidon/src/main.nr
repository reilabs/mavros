use fr::Fr;
use poseidon2::bn254::permutation;

#[field(bn254)]
fn stdlib_permutation(input: [Fr; 4]) -> [Fr; 4] {
    std::hash::poseidon2_permutation(input)
}

// The standard library has a Poseidon2 permutation for BN254 alone. Under any other field the
// library's permutation takes its place, which has the same rounds, S-box and matrix layers.
#[field(not(bn254))]
fn stdlib_permutation(input: [Fr; 4]) -> [Fr; 4] {
    permutation::t4(input)
}

fn main(x: u8) {
    let x = fr::from_u64(x as u64);

    let swapped = stdlib_permutation([x, x, x, x]);
    let library = permutation::t4([x, x, x, x]);
    for i in 0..4 {
        assert_eq(swapped[i], library[i]);
    }
}
