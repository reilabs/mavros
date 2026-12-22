//! ECDSA verification against Project Wycheproof's edge-case vectors, constrained and
//! unconstrained, on every field.
//!
//! The vectors come from the `wycheproof` crate, which carries `testvectors_v1/` of
//! `C2SP/wycheproof`. They are the IEEE P1363 variants, whose signatures are `r || s` as the
//! standard library takes them.

mod common;

use mavros_artifacts::{Bls12_381, Bn254, Goldilocks, MavrosField};
use num_bigint::BigUint;
use sha2::{Digest, Sha256};
use wycheproof::{
    TestResult,
    ecdsa::{TestName, TestSet},
};

/// A curve the vectors cover: its module in the standard library, its vector set, its order `n`
/// and the `tcId`s of the valid vectors whose verification point has an x-coordinate in `[n, p)`.
#[derive(Debug, Clone)]
struct Curve {
    module: &'static str,
    vectors: TestName,
    order: &'static str,
    large_x: &'static [usize],
}

const CURVES: [Curve; 2] = [
    Curve {
        module: "ecdsa_secp256k1",
        vectors: TestName::EcdsaSecp256k1Sha256P1363,
        order: "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141",
        // "k*G has a large x-coordinate" and "r = 2, x = n + 2 is the smallest possible x with a
        // reduction".
        large_x: &[115, 247],
    },
    Curve {
        module: "ecdsa_secp256r1",
        vectors: TestName::EcdsaSecp256r1Sha256P1363,
        order: "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
        // "k*G has a large x-coordinate" and "r = 3, x = n + 3 is the smallest possible x with a
        // reduction".
        large_x: &[115, 257],
    },
];

/// One call of `verify_signature` and the answer it must give.
#[derive(Debug, Clone)]
struct Vector {
    name: String,
    x: [u8; 32],
    y: [u8; 32],
    signature: [u8; 64],
    digest: [u8; 32],
    expected: bool,
}

impl Vector {
    fn prover_toml(&self) -> String {
        format!(
            "x = {:?}\ny = {:?}\nsig = {:?}\nhash = {:?}\nreturn = {}\n",
            self.x, self.y, self.signature, self.digest, self.expected
        )
    }
}

/// `value` as 32 big-endian bytes.
fn be_bytes(value: &BigUint) -> [u8; 32] {
    let bytes = value.to_bytes_be();
    let mut padded = [0; 32];
    padded[32 - bytes.len()..].copy_from_slice(&bytes);
    padded
}

/// The vectors of `curve` the standard library's interface can express, and how many it cannot.
///
/// A signature that is not 64 bytes long has no encoding as `[u8; 64]`, so those are left out.
///
/// The standard library follows ACVM in refusing a signature whose `s` is above half the order,
/// which Wycheproof accepts. So a valid vector with such an `s` must be refused, and its twin
/// `(r, n - s)`, which is valid whenever the vector is, is added and must be accepted.
///
/// The standard library also refuses a signature whose verification point has an x-coordinate in
/// `[n, p)`, which SEC 1 reduces modulo `n` first, as ACVM does since Noir #14109. No signer
/// holding the key can produce one: about `2^-128` of the nonce points have such an x-coordinate.
/// So the vectors of `curve.large_x` must be refused, and their twins too, whose point is the
/// same one negated.
fn vectors(curve: &Curve) -> (Vec<Vector>, usize) {
    let set = TestSet::load(curve.vectors).unwrap();
    let order = BigUint::parse_bytes(curve.order.as_bytes(), 16).unwrap();
    let half_order = &order >> 1;
    let mut vectors = Vec::new();
    let mut inexpressible = 0;
    for group in &set.test_groups {
        // The coordinates are integers of no fixed length.
        let x = be_bytes(&BigUint::from_bytes_be(&group.key.affine_x));
        let y = be_bytes(&BigUint::from_bytes_be(&group.key.affine_y));
        for test in &group.tests {
            let Ok(signature) = <[u8; 64]>::try_from(&test.sig[..]) else {
                assert_eq!(test.result, TestResult::Invalid, "tcId {}", test.tc_id);
                inexpressible += 1;
                continue;
            };
            let valid = match test.result {
                TestResult::Valid => true,
                TestResult::Invalid => false,
                TestResult::Acceptable => panic!("tcId {}: no rule for acceptable", test.tc_id),
            };
            let s = BigUint::from_bytes_be(&signature[32..]);
            let high_s = s > half_order;
            let large_x = curve.large_x.contains(&test.tc_id);
            assert!(valid || !large_x, "tcId {}", test.tc_id);
            let vector = Vector {
                name: format!("tcId {} ({}; {:?})", test.tc_id, test.comment, test.flags),
                x,
                y,
                signature,
                digest: Sha256::digest(&test.msg).into(),
                expected: valid && !high_s && !large_x,
            };
            if valid && high_s {
                let mut twin = vector.clone();
                twin.name += ", s negated";
                twin.signature[32..].copy_from_slice(&be_bytes(&(&order - &s)));
                twin.expected = !large_x;
                vectors.push(twin);
            }
            vectors.push(vector);
        }
    }
    (vectors, inexpressible)
}

/// Runs every vector of both curves through `verify_signature` over `F`, and reports all the
/// vectors that trap, break a constraint or give the wrong answer.
fn check_vectors<F: MavrosField>(unconstrained: bool) {
    let mode = if unconstrained { "unconstrained " } else { "" };
    let mut failures = Vec::new();
    for curve in &CURVES {
        let source = format!(
            "{mode}fn main(x: [u8; 32], y: [u8; 32], sig: [u8; 64], hash: [u8; 32]) -> pub bool {{
                std::{}::verify_signature(x, y, sig, hash)
            }}",
            curve.module
        );
        let mut compiled = common::compile::<F>(&source);
        let (vectors, _) = vectors(curve);
        for vector in &vectors {
            let (params, declared_return) = compiled.inputs(&vector.prover_toml());
            if let Err(error) = compiled.run(&params, declared_return.as_ref()) {
                failures.push(format!(
                    "{} {}, expected {}: {error}",
                    curve.module, vector.name, vector.expected
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} vectors disagree on {:?}:\n{}",
        failures.len(),
        F::ID,
        failures.join("\n")
    );
}

/// The crate holds the vectors this test was written against, so an upgrade that changes them
/// does not pass unnoticed.
#[test]
fn the_vectors_are_the_expected_ones() {
    for (curve, expressible, inexpressible, accepted) in
        [(&CURVES[0], 234, 18, 165), (&CURVES[1], 241, 21, 171)]
    {
        let (vectors, left_out) = vectors(curve);
        let twins = vectors
            .iter()
            .filter(|vector| vector.name.ends_with("s negated"))
            .count();
        assert_eq!(vectors.len() - twins, expressible, "{}", curve.module);
        assert_eq!(left_out, inexpressible, "{}", curve.module);
        // Each valid vector is accepted itself or through its twin, but for the two of `large_x`.
        let must_accept = vectors.iter().filter(|vector| vector.expected).count();
        assert_eq!(must_accept, accepted, "{}", curve.module);
    }
}

#[test]
fn ecdsa_bn254_witnesses_match_wycheproof() {
    check_vectors::<Bn254>(false);
}

#[test]
fn ecdsa_bn254_unconstrained_matches_wycheproof() {
    check_vectors::<Bn254>(true);
}

#[test]
fn ecdsa_bls12_381_witnesses_match_wycheproof() {
    check_vectors::<Bls12_381>(false);
}

#[test]
fn ecdsa_bls12_381_unconstrained_matches_wycheproof() {
    check_vectors::<Bls12_381>(true);
}

#[test]
fn ecdsa_goldilocks_witnesses_match_wycheproof() {
    check_vectors::<Goldilocks>(false);
}

#[test]
fn ecdsa_goldilocks_unconstrained_matches_wycheproof() {
    check_vectors::<Goldilocks>(true);
}
