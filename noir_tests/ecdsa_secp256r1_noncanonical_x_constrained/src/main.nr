fn main(hashed_message: [u8; 32], pub_key_x: [u8; 32], pub_key_y: [u8; 32], signature: [u8; 64]) {
    // The verification point has x = n + 3. The verifier refuses it rather than reduce it into Fr,
    // where it would alias to r = 3: no signer holding the key can produce such a signature.
    assert(
        !std::ecdsa_secp256r1::verify_signature(pub_key_x, pub_key_y, signature, hashed_message),
    );
}
