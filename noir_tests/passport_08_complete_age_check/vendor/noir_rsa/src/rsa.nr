use bignum::RuntimeBigNum;
use sha256;

// The `sha1` and `sha512` libraries exist on bn254 only, and a `use` cannot be gated, so what
// calls them is gated and names them by path.

global SHA1_HASH_LEN: u32 = 20;
global SHA256_HASH_LEN: u32 = 32;
global SHA384_HASH_LEN: u32 = 48;
global SHA512_HASH_LEN: u32 = 64;

global MAX_SALT_LEN: u32 = 64;

fn reverse_array<let N: u32>(array: [u8; N]) -> [u8; N] {
    let mut reversed = [0 as u8; N];
    for i in 0..N {
        reversed[i] = array[N - i - 1];
    }
    reversed
}

fn get_array_slice<let N: u32, let M: u32>(array: [u8; N], start: u32, end: u32) -> [u8; M] {
    assert(end - start <= M);
    let mut slice = [0 as u8; M];
    for i in 0..M {
        if i < end - start {
            slice[i] = array[start + i];
        }
    }
    slice
}

fn pow(base: u32, exp: u32) -> u32 {
    let mut result = 1;
    for _ in 0..exp {
        result *= base;
    }
    result
}

// `std::field::bn254` exists on bn254 only, and every other field compares with `Field::lt`.
#[field(bn254)]
fn assert_field_lt(a: Field, b: Field) {
    std::field::bn254::assert_lt(a, b);
}

#[field(not(bn254))]
fn assert_field_lt(a: Field, b: Field) {
    assert(a.lt(b));
}

/**
 * @brief Generate a mask from a seed using the MGF1 algorithm with SHA1 as the hash function
 **/
#[field(bn254)]
fn mgf1_sha1<let SEED_LEN: u32, let MASK_LEN: u32>(seed: [u8; SEED_LEN]) -> [u8; MASK_LEN] {
    // MASK_LEN must be less than 2^32 * SHA1_HASH_LEN
    std::field::bn254::assert_lt(Field::from(MASK_LEN), 0xffffffff * Field::from(SHA1_HASH_LEN) + 1);

    // SHA1_HASH_LEN bytes are added at each iteration
    let iterations = (MASK_LEN / SHA1_HASH_LEN) + 1;

    let mut mask: [u8; MASK_LEN] = [0; MASK_LEN];
    let mut hashed: [u8; SHA1_HASH_LEN] = [0; SHA1_HASH_LEN];

    for i in 0..iterations {
        let mut block: [u8; SEED_LEN + 4] = [0; SEED_LEN + 4];

        // Copy seed to block
        for j in 0..SEED_LEN {
            block[j] = seed[j];
        }

        // Add counter to block
        let counter_bytes: [u8; 4] = (Field::from(i)).to_be_bytes();
        for j in 0..4 {
            block[SEED_LEN + j] = counter_bytes[j];
        }

        // Hash the block using SHA-1
        let block_vec = BoundedVec::from_parts(block, SEED_LEN + 4);
        hashed = sha1::sha1::sha1_var(block_vec);

        // Copy hashed output to mask
        for j in 0..SHA1_HASH_LEN {
            if i * SHA1_HASH_LEN + j < MASK_LEN {
                mask[i * SHA1_HASH_LEN + j] = hashed[j];
            }
        }
    }

    mask
}

/**
 * @brief Generate a mask from a seed using the MGF1 algorithm with SHA256 as the hash function
 **/
fn mgf1_sha256<let SEED_LEN: u32, let MASK_LEN: u32>(seed: [u8; SEED_LEN]) -> [u8; MASK_LEN] {
    // MASK_LEN must be less than 2^32 * SHA256_HASH_LEN
    assert_field_lt(Field::from(MASK_LEN), 0xffffffff * Field::from(SHA256_HASH_LEN) + 1);

    // SHA256_HASH_LEN bytes are added at each iteration and there is at least 1 iteration
    // so if SHA256_HASH_LEN is not enough to fill MASK_LEN bytes in one iteration,
    // another one is required and so on.
    let iterations = (MASK_LEN / SHA256_HASH_LEN) + 1;

    let mut mask: [u8; MASK_LEN] = [0; MASK_LEN];
    let mut hashed: [u8; SHA256_HASH_LEN] = [0; SHA256_HASH_LEN];

    for i in 0..iterations {
        let mut block: [u8; SEED_LEN + 4] = [0; SEED_LEN + 4];

        // Copy seed to block
        for j in 0..SEED_LEN {
            block[j] = seed[j];
        }

        // Add counter to block
        let counter_bytes: [u8; 4] = (Field::from(i)).to_be_bytes();
        for j in 0..4 {
            block[SEED_LEN + j] = counter_bytes[j];
        }

        // Hash the block
        // First SEED_LEN bytes are the seed, next 4 bytes are the counter
        hashed = sha256::sha256_var(block, SEED_LEN + 4);

        // Copy hashed output to mask
        for j in 0..SHA256_HASH_LEN {
            if i * SHA256_HASH_LEN + j < MASK_LEN {
                mask[i * SHA256_HASH_LEN + j] = hashed[j];
            }
        }
    }

    mask
}

/**
 * @brief Generate a mask from a seed using the MGF1 algorithm with SHA384 as the hash function
 **/
#[field(bn254)]
fn mgf1_sha384<let SEED_LEN: u32, let MASK_LEN: u32>(seed: [u8; SEED_LEN]) -> [u8; MASK_LEN] {
    // MASK_LEN must be less than 2^32 * SHA384_HASH_LEN
    std::field::bn254::assert_lt(Field::from(MASK_LEN), 0xffffffff * Field::from(SHA384_HASH_LEN) + 1);

    // SHA384_HASH_LEN bytes are added at each iteration
    let iterations = (MASK_LEN / SHA384_HASH_LEN) + 1;

    let mut mask: [u8; MASK_LEN] = [0; MASK_LEN];
    let mut hashed: [u8; SHA384_HASH_LEN] = [0; SHA384_HASH_LEN];

    for i in 0..iterations {
        let mut block: [u8; SEED_LEN + 4] = [0; SEED_LEN + 4];

        // Copy seed to block
        for j in 0..SEED_LEN {
            block[j] = seed[j];
        }

        // Add counter to block
        let counter_bytes: [u8; 4] = (Field::from(i)).to_be_bytes();
        for j in 0..4 {
            block[SEED_LEN + j] = counter_bytes[j];
        }

        let block_vec = BoundedVec::from_parts(block, SEED_LEN + 4);
        hashed = sha512::sha384::sha384_var(block_vec);

        // Copy hashed output to mask
        for j in 0..SHA384_HASH_LEN {
            if i * SHA384_HASH_LEN + j < MASK_LEN {
                mask[i * SHA384_HASH_LEN + j] = hashed[j];
            }
        }
    }

    mask
}

/**
 * @brief Generate a mask from a seed using the MGF1 algorithm with SHA512 as the hash function
 **/
#[field(bn254)]
fn mgf1_sha512<let SEED_LEN: u32, let MASK_LEN: u32>(seed: [u8; SEED_LEN]) -> [u8; MASK_LEN] {
    // MASK_LEN must be less than 2^32 * SHA512_HASH_LEN
    std::field::bn254::assert_lt(Field::from(MASK_LEN), 0xffffffff * Field::from(SHA512_HASH_LEN) + 1);

    // SHA512_HASH_LEN bytes are added at each iteration
    let iterations = (MASK_LEN / SHA512_HASH_LEN) + 1;

    let mut mask: [u8; MASK_LEN] = [0; MASK_LEN];
    let mut hashed: [u8; SHA512_HASH_LEN] = [0; SHA512_HASH_LEN];

    for i in 0..iterations {
        let mut block: [u8; SEED_LEN + 4] = [0; SEED_LEN + 4];

        // Copy seed to block
        for j in 0..SEED_LEN {
            block[j] = seed[j];
        }

        // Add counter to block
        let counter_bytes: [u8; 4] = (Field::from(i)).to_be_bytes();
        for j in 0..4 {
            block[SEED_LEN + j] = counter_bytes[j];
        }

        let block_vec = BoundedVec::from_parts(block, SEED_LEN + 4);
        hashed = sha512::sha512::sha512_var(block_vec);

        // Copy hashed output to mask
        for j in 0..SHA512_HASH_LEN {
            if i * SHA512_HASH_LEN + j < MASK_LEN {
                mask[i * SHA512_HASH_LEN + j] = hashed[j];
            }
        }
    }

    mask
}

/**
 * @brief Compare a recovered byte hash from an RSA signature using SHA-1 to the original message hash
 **/
fn compare_signature_sha1<let N: u32>(padded_sha1_hash: [u8; N], msg_hash: [u8; 20]) -> bool {
    // Get length of sig (e.g. 1048 = 128 bytes, 2048 = 256 bytes)
    for i in 0..20 {
        // Padded hash is reversed
        assert(padded_sha1_hash[19 - i] == msg_hash[i]);
    }

    // SHA-1 ASN.1 DER identifier
    let hash_prefix: [u8; 15] = [20, 4, 0, 5, 26, 2, 3, 14, 43, 5, 6, 9, 48, 33, 48];

    for i in 20..35 {
        assert(hash_prefix[i - 20] == padded_sha1_hash[i]);
    }

    assert(padded_sha1_hash[35] == 0);

    // Sub 20 bytes for hash, 15 bytes for prefix, 1 byte for 0, 1 byte for 1, 1 byte for 0
    let ps_len = N - 38;
    for i in 36..N {
        if i < 36 + ps_len {
            // PS padding
            assert(padded_sha1_hash[i] == 255);
        } else if i == 36 + ps_len {
            // Pad 0x01
            assert(padded_sha1_hash[i] == 1);
        } else if i == 37 + ps_len {
            // 0x00
            assert(padded_sha1_hash[i] == 0);
        } else {
            // Padded with 0 until MAX_BYTES
            assert(padded_sha1_hash[i] == 0);
        }
    }

    true
}

/**
 * @brief Compare a recovered byte hash from an RSA signature to the original message hash
 * @details Taken from https://github.com/richardliang/noir-rsa
 **/
fn compare_signature_sha256<let N: u32>(padded_sha256_hash: [u8; N], msg_hash: [u8; 32]) -> bool {
    // Get length of sig (e.g. 1048 = 128 bytes, 2048 = 256 bytes)
    // NOTE: Assume MAX_BYTES < 2^32 bit number. MAX_BYTES of 259 > 2^8 bits so need to cast it to u32
    for i in 0..32 {
        // Padded hash is reversed
        assert(padded_sha256_hash[31 - i] == msg_hash[i]);
    }

    let hash_prefix: [u8; 19] =
        [32, 4, 0, 5, 1, 2, 4, 3, 101, 1, 72, 134, 96, 9, 6, 13, 48, 49, 48];

    for i in 32..51 {
        assert(hash_prefix[i - 32] == padded_sha256_hash[i]);
    }

    assert(padded_sha256_hash[51] == 0);

    // Sub 32 bytes for hash, 19 bytes for prefix, 1 byte for 0, 1 byte for 1, 1 byte for 0
    let ps_len = N - 54;
    for i in 52..N {
        if i < 52 + ps_len {
            // PS padding which depends on RSA modulus / sig length. 1024 bits = 128 bytes = 128 - 54 = 74 bytes of 0xFF padding
            assert(padded_sha256_hash[i] == 255);
        } else if i == 52 + ps_len {
            // Pad 0x01
            assert(padded_sha256_hash[i] == 1);
        } else if i == 53 + ps_len {
            // 0x00
            assert(padded_sha256_hash[i] == 0);
        } else {
            // Padded with 0 until MAX_BYTES
            assert(padded_sha256_hash[i] == 0);
        }
    }

    true
}

/**
 * @brief Compare a recovered byte hash from an RSA signature using SHA-384 to the original message hash
 **/
fn compare_signature_sha384<let N: u32>(padded_sha384_hash: [u8; N], msg_hash: [u8; 48]) -> bool {
    // Get length of sig (e.g. 1048 = 128 bytes, 2048 = 256 bytes)
    for i in 0..48 {
        // Padded hash is reversed
        assert(padded_sha384_hash[47 - i] == msg_hash[i]);
    }

    // SHA-384 ASN.1 DER identifier
    let hash_prefix: [u8; 19] =
        [48, 4, 0, 5, 2, 2, 4, 3, 101, 1, 72, 134, 96, 9, 6, 13, 48, 65, 48];

    for i in 48..67 {
        assert(hash_prefix[i - 48] == padded_sha384_hash[i]);
    }

    assert(padded_sha384_hash[67] == 0);

    // Sub 48 bytes for hash, 19 bytes for prefix, 1 byte for 0, 1 byte for 1, 1 byte for 0
    let ps_len = N - 70;
    for i in 68..N {
        if i as u32 < 68 + ps_len as u32 {
            // PS padding
            assert(padded_sha384_hash[i] == 255);
        } else if i as u32 == 68 + ps_len as u32 {
            // Pad 0x01
            assert(padded_sha384_hash[i] == 1);
        } else if i as u32 == 69 + ps_len as u32 {
            // 0x00
            assert(padded_sha384_hash[i] == 0);
        } else {
            // Padded with 0 until MAX_BYTES
            assert(padded_sha384_hash[i] == 0);
        }
    }

    true
}

/**
 * @brief Compare a recovered byte hash from an RSA signature using SHA-512 to the original message hash
 **/
fn compare_signature_sha512<let N: u32>(padded_sha512_hash: [u8; N], msg_hash: [u8; 64]) -> bool {
    // Get length of sig (e.g. 1048 = 128 bytes, 2048 = 256 bytes)
    for i in 0..64 {
        // Padded hash is reversed
        assert(padded_sha512_hash[63 - i] == msg_hash[i]);
    }

    // SHA-512 ASN.1 DER identifier
    let hash_prefix: [u8; 19] =
        [64, 4, 0, 5, 3, 2, 4, 3, 101, 1, 72, 134, 96, 9, 6, 13, 48, 81, 48];

    for i in 64..83 {
        assert(hash_prefix[i - 64] == padded_sha512_hash[i]);
    }

    assert(padded_sha512_hash[83] == 0);

    // Sub 64 bytes for hash, 19 bytes for prefix, 1 byte for 0, 1 byte for 1, 1 byte for 0
    let ps_len = N - 86;
    for i in 84..N {
        if i as u32 < 84 + ps_len as u32 {
            // PS padding
            assert(padded_sha512_hash[i] == 255);
        } else if i as u32 == 84 + ps_len as u32 {
            // Pad 0x01
            assert(padded_sha512_hash[i] == 1);
        } else if i as u32 == 85 + ps_len as u32 {
            // 0x00
            assert(padded_sha512_hash[i] == 0);
        } else {
            // Padded with 0 until MAX_BYTES
            assert(padded_sha512_hash[i] == 0);
        }
    }

    true
}

/**
 * @brief Exponentiate a signature by a given exponent using binary exponentiation
 * @details This function handles the exponentiation of a signature by any given exponent.
 * Uses the square-and-multiply algorithm for efficient modular exponentiation.
 * @param sig The signature to exponentiate
 * @param exponent The exponent to use (any positive integer)
 * @return The exponentiated signature
 */
fn exponentiate_signature<let NumLimbs: u32, let ModBits: u32>(
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
) -> RuntimeBigNum<NumLimbs, ModBits> {
    assert((exponent > 0) & (exponent < 131072), "Exponent must be positive and less than 2^17");

    // Binary exponentiation (square-and-multiply algorithm)
    let mut result = RuntimeBigNum::one(sig.params);
    let mut base = sig;
    let mut exp = exponent;

    // We assume the exponent won't be more than to 2^17 so we can
    // have less iterations
    for _ in 0..17 {
        if exp > 0 {
            // If the exponent is odd, multiply result by current base
            if exp % 2 == 1 {
                result = result * base;
            }

            // Square the base for the next bit
            base = base * base;

            // Divide exponent by 2 (move to the next bit)
            exp = exp / 2;
        }
    }

    result
}

/**
 * @brief Verify an RSA signature using the PKCS#1 v1.5 padding scheme with SHA-1
 *
 * @param msg_hash The SHA-1 hash of the message being verified
 * @param sig The RSA signature
 * @param exponent The public exponent (any positive integer)
 * @return True if the signature is valid, false otherwise
 */
pub fn verify_sha1_pkcs1v15<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 20],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);
    let mut padded_sha1_hash_bytes: [u8; (ModBits + 7) / 8] = exponentiated.to_le_bytes();
    compare_signature_sha1(padded_sha1_hash_bytes, msg_hash)
}

/**
 * @brief Verify an RSA signature generated via the pkcs1v15 signature scheme with SHA-256
 * @note The `exponent` can be any positive integer (commonly 3 or 65537 are used for RSA)
 * Rough cost: 2,048 bit RSA: 26,888 gates per verification
 *             1,024 bit RSA: 11,983 gates per verification
 * A circuit that verifies 1 signature (and does nothing else) will cost ~32k due to initialization costs of lookup tables
 **/
pub fn verify_sha256_pkcs1v15<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 32],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);
    let mut padded_sha256_hash_bytes: [u8; (ModBits + 7) / 8] = exponentiated.to_le_bytes();
    compare_signature_sha256(padded_sha256_hash_bytes, msg_hash)
}

/**
 * @brief Verify an RSA signature using the PKCS#1 v1.5 padding scheme with SHA-384
 *
 * @param msg_hash The SHA-384 hash of the message being verified
 * @param sig The RSA signature
 * @param exponent The public exponent (any positive integer)
 * @return True if the signature is valid, false otherwise
 */
pub fn verify_sha384_pkcs1v15<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 48],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);
    let mut padded_sha384_hash_bytes: [u8; (ModBits + 7) / 8] = exponentiated.to_le_bytes();
    compare_signature_sha384(padded_sha384_hash_bytes, msg_hash)
}

/**
 * @brief Verify an RSA signature using the PKCS#1 v1.5 padding scheme with SHA-512
 *
 * @param msg_hash The SHA-512 hash of the message being verified
 * @param sig The RSA signature
 * @param exponent The public exponent (any positive integer)
 * @return True if the signature is valid, false otherwise
 */
pub fn verify_sha512_pkcs1v15<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 64],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);
    let mut padded_sha512_hash_bytes: [u8; (ModBits + 7) / 8] = exponentiated.to_le_bytes();
    compare_signature_sha512(padded_sha512_hash_bytes, msg_hash)
}

/**
    * @brief Verify an RSA signature generated via the PSS signature scheme using SHA-1.
    *
    * @note The exponent `e` can be any positive integer (commonly 3 or 65537 are used for RSA)
    **/
#[field(bn254)]
pub fn verify_sha1_pss<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 20],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
    salt_len: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);

    // Convert the exponentiated signature to a byte array and reverse it to
    // get it in big endian order, which is much easier to work with for
    // the rest of the verification process
    let em: [u8; (ModBits + 7) / 8] = reverse_array(exponentiated.to_le_bytes());

    // The modulus size in bits minus 1
    let em_bits = ModBits - 1;
    // The actual length of the encoded message without any of the leftmost 0s
    let em_len = (em_bits + 7) / 8;
    // The length of the modulus in bytes
    let key_len = (ModBits + 7) / 8;
    let h_len = 20; // SHA-1 produces 20-byte hashes

    // Check if emLen < hLen + salt_len + 2
    assert(em_len >= h_len + salt_len + 2);

    // Check if eM ends with 0xBC
    assert_eq(em[em.len() - 1], 0xBC);

    let db_mask_len = em_len - h_len - 1;
    // In some rare cases, em_len is not equal to key_len (e.g. 1025 bit RSA)
    // In this case, we'll have a leading zero byte in em that we need to ignore
    // c.f. https://github.com/RustCrypto/RSA/blob/aeedb5adf5297892fcb9e11f7c0f6c0157005c58/src/algorithms/pss.rs#L242
    let offset = key_len - em_len;
    // As the hash is 20 bytes and we also remove the 0xBC at the end, we have up to NumBytes - 21 bytes left for DB
    // For example, for 2048 bit RSA (i.e. 256 bytes), we have 256 - 21 = 235 bytes left for DB
    // and for 1024 bit RSA (i.e. 128 bytes), we have 128 - 21 = 107 bytes left for DB
    let masked_db: [u8; (ModBits + 7) / 8 - 21] = get_array_slice(em, offset, db_mask_len + offset);
    let h = get_array_slice(em, db_mask_len + offset, em.len() - 1);

    // Make sure the 8 * em_len - em_bits leftmost bits are 0
    // c.f. https://github.com/RustCrypto/RSA/blob/aeedb5adf5297892fcb9e11f7c0f6c0157005c58/src/algorithms/pss.rs#L205
    let bits_to_mask = 8 - (8 * em_len - em_bits);
    let mask_value = pow(2, bits_to_mask as u32);
    assert_eq(masked_db[0] as u32 / mask_value, 0);

    // Generate dbMask using MGF1 with SHA-1
    let db_mask: [u8; (ModBits + 7) / 8 - 21] = mgf1_sha1(h);

    // Compute DB = maskedDB xor dbMask
    let mut db = [0 as u8; (ModBits + 7) / 8 - 21];
    for i in 0..db_mask_len {
        db[i] = masked_db[i] ^ db_mask[i];
    }

    // Set leftmost byte of DB to 0
    db[0] = 0;

    // Check if the leftmost octets of DB are zero
    for i in 0..(em_len - h_len - 2) {
        if i < em_len - h_len - salt_len - 2 {
            assert_eq(db[i], 0);
        }
    }

    // Check if the octet at position emLen - hLen - salt_len - 2 is 1
    assert_eq(db[em_len - h_len - salt_len - 2], 1);

    // Extract salt
    let salt: [u8; MAX_SALT_LEN] = get_array_slice(db, db_mask_len - salt_len, db_mask_len);

    // Construct M'
    // M' = (0x)00 00 00 00 00 00 00 00 || msg_hash || salt
    let mut m_prime = [0 as u8; 28 + MAX_SALT_LEN]; // 8 + h_len + salt_len = 8 + 20 + salt_len = 38 + salt_len
    for i in 8..28 {
        m_prime[i] = msg_hash[i - 8];
    }
    for i in 28..28 + MAX_SALT_LEN {
        if i < (28 + salt_len) {
            m_prime[i] = salt[i - 28];
        }
    }

    // Compute H' using SHA-1
    let m_prime_vec = BoundedVec::from_parts(m_prime, 28 + salt_len);
    let h_prime = sha1::sha1::sha1_var(m_prime_vec);

    // Compare H and H'
    h == h_prime
}

/**
    * @brief Verify an RSA signature generated via the PSS signature scheme.
    *
    * @note The exponent `e` can be any positive integer (commonly 3 or 65537 are used for RSA)
    **/
pub fn verify_sha256_pss<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 32],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
    salt_len: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);

    // Convert the exponentiated signature to a byte array and reverse it to
    // get it in big endian order, which is much easier to work with for
    // the rest of the verification process
    let em: [u8; (ModBits + 7) / 8] = reverse_array(exponentiated.to_le_bytes());

    // The modulus size in bits minus 1
    let em_bits = ModBits - 1;
    // The actual length of the encoded message without any of the leftmost 0s
    let em_len = (em_bits + 7) / 8;
    // The length of the modulus in bytes
    let key_len = (ModBits + 7) / 8;
    let h_len = 32;

    // Check if emLen < hLen + salt_len + 2
    assert(em_len >= h_len + salt_len + 2);

    // Check if eM ends with 0xBC
    assert_eq(em[em.len() - 1], 0xBC);

    let db_mask_len = em_len - h_len - 1;
    // In some rare cases, em_len is not equal to key_len (e.g. 1025 bit RSA)
    // In this case, we'll have a leading zero byte in em that we need to ignore
    // c.f. https://github.com/RustCrypto/RSA/blob/aeedb5adf5297892fcb9e11f7c0f6c0157005c58/src/algorithms/pss.rs#L242
    let offset = key_len - em_len;
    // As the hash is 32 bytes and we also remove the 0xBC at the end, we have up to NumBytes - 33 bytes left for DB
    // For example, for 2048 bit RSA (i.e. 256 bytes), we have 256 - 33 = 223 bytes left for DB
    // and for 1024 bit RSA (i.e. 128 bytes), we have 128 - 33 = 95 bytes left for DB
    let masked_db: [u8; (ModBits + 7) / 8 - 33] = get_array_slice(em, offset, db_mask_len + offset);
    let h = get_array_slice(em, db_mask_len + offset, em.len() - 1);

    // Make sure the 8 * em_len - em_bits leftmost bits are 0
    // c.f. https://github.com/RustCrypto/RSA/blob/aeedb5adf5297892fcb9e11f7c0f6c0157005c58/src/algorithms/pss.rs#L205
    let bits_to_mask = 8 - (8 * em_len - em_bits);
    let mask_value = pow(2, bits_to_mask as u32);
    assert_eq(masked_db[0] as u32 / mask_value, 0);

    // Generate dbMask using MGF1
    let db_mask: [u8; (ModBits + 7) / 8 - 33] = mgf1_sha256(h);

    // Compute DB = maskedDB xor dbMask
    let mut db = [0 as u8; (ModBits + 7) / 8 - 33];
    for i in 0..db_mask_len {
        db[i] = masked_db[i] ^ db_mask[i];
    }

    // Set leftmost byte of DB to 0
    db[0] = 0;

    // Check if the leftmost octets of DB are zero
    for i in 0..(em_len - h_len - 2) {
        if i < em_len - h_len - salt_len - 2 {
            assert_eq(db[i], 0);
        }
    }

    // Check if the octet at position emLen - hLen - sLen - 2 is 1
    assert_eq(db[em_len - h_len - salt_len - 2], 1);

    // Extract salt
    let salt: [u8; MAX_SALT_LEN] = get_array_slice(db, db_mask_len - salt_len, db_mask_len);

    // Construct M'
    // M' = (0x)00 00 00 00 00 00 00 00 || msg_hash || salt
    let mut m_prime = [0 as u8; 40 + MAX_SALT_LEN]; // 8 + h_len + salt_len = 8 + 32 + salt_len = 40 + salt_len
    for i in 8..40 {
        m_prime[i] = msg_hash[i - 8];
    }
    for i in 40..40 + MAX_SALT_LEN {
        if i < (40 + salt_len) {
            m_prime[i] = salt[i - 40];
        }
    }

    // Compute H'
    let h_prime = sha256::sha256_var(m_prime, 40 + salt_len);

    // Compare H and H'
    h == h_prime
}

/**
    * @brief Verify an RSA signature generated via the PSS signature scheme using SHA-384.
    *
    * @note The exponent `e` can be any positive integer (commonly 3 or 65537 are used for RSA)
    **/
#[field(bn254)]
pub fn verify_sha384_pss<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 48],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
    salt_len: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);

    // Convert the exponentiated signature to a byte array and reverse it to
    // get it in big endian order, which is much easier to work with for
    // the rest of the verification process
    let em: [u8; (ModBits + 7) / 8] = reverse_array(exponentiated.to_le_bytes());

    // The modulus size in bits minus 1
    let em_bits = ModBits - 1;
    // The actual length of the encoded message without any of the leftmost 0s
    let em_len = (em_bits + 7) / 8;
    // The length of the modulus in bytes
    let key_len = (ModBits + 7) / 8;
    let h_len = 48; // SHA-384 produces 48-byte hashes

    // Check if emLen < hLen + salt_len + 2
    assert(em_len >= h_len + salt_len + 2);

    // Check if eM ends with 0xBC
    assert_eq(em[em.len() - 1], 0xBC);

    let db_mask_len = em_len - h_len - 1;
    // In some rare cases, em_len is not equal to key_len (e.g. 1025 bit RSA)
    // In this case, we'll have a leading zero byte in em that we need to ignore
    let offset = key_len - em_len;

    // The array slice sizes will be different for SHA-384 compared to SHA-256
    let masked_db: [u8; (ModBits + 7) / 8 - 49] = get_array_slice(em, offset, db_mask_len + offset);
    let h = get_array_slice(em, db_mask_len + offset, em.len() - 1);

    // Make sure the 8 * em_len - em_bits leftmost bits are 0
    let bits_to_mask = 8 - (8 * em_len - em_bits);
    let mask_value = pow(2, bits_to_mask as u32);
    assert_eq(masked_db[0] as u32 / mask_value, 0);

    // Generate dbMask using MGF1 with SHA-384
    let db_mask: [u8; (ModBits + 7) / 8 - 49] = mgf1_sha384(h);

    // Compute DB = maskedDB xor dbMask
    let mut db = [0 as u8; (ModBits + 7) / 8 - 49];
    for i in 0..db_mask_len {
        db[i] = masked_db[i] ^ db_mask[i];
    }

    // Set leftmost byte of DB to 0
    db[0] = 0;

    // Check if the leftmost octets of DB are zero
    for i in 0..(em_len - h_len - 2) {
        if i < em_len - h_len - salt_len - 2 {
            assert_eq(db[i], 0);
        }
    }

    // Check if the octet at position emLen - hLen - sLen - 2 is 1
    assert_eq(db[em_len - h_len - salt_len - 2], 1);

    // Extract salt
    let salt: [u8; MAX_SALT_LEN] = get_array_slice(db, db_mask_len - salt_len, db_mask_len);

    // Construct M'
    // M' = (0x)00 00 00 00 00 00 00 00 || msg_hash || salt
    let mut m_prime = [0 as u8; 104]; // 8 + h_len + salt_len = 8 + 48 + salt_len = 56 + salt_len
    for i in 8..56 {
        m_prime[i] = msg_hash[i - 8];
    }
    for i in 56..56 + MAX_SALT_LEN {
        if i < (56 + salt_len) {
            m_prime[i] = salt[i - 56];
        }
    }

    // Compute H' using SHA-384
    let m_prime_vec = BoundedVec::from_parts(m_prime, 56 + salt_len);
    let h_prime = sha512::sha384::sha384_var(m_prime_vec);

    // Compare H and H'
    h == h_prime
}

/**
    * @brief Verify an RSA signature generated via the PSS signature scheme using SHA-512.
    *
    * @note The exponent `e` can be any positive integer (commonly 3 or 65537 are used for RSA)
    **/
#[field(bn254)]
pub fn verify_sha512_pss<let NumLimbs: u32, let ModBits: u32>(
    msg_hash: [u8; 64],
    sig: RuntimeBigNum<NumLimbs, ModBits>,
    exponent: u32,
    salt_len: u32,
) -> bool {
    let exponentiated = exponentiate_signature(sig, exponent);

    // Convert the exponentiated signature to a byte array and reverse it to
    // get it in big endian order, which is much easier to work with for
    // the rest of the verification process
    let em: [u8; (ModBits + 7) / 8] = reverse_array(exponentiated.to_le_bytes());

    // The modulus size in bits minus 1
    let em_bits = ModBits - 1;
    // The actual length of the encoded message without any of the leftmost 0s
    let em_len = (em_bits + 7) / 8;
    // The length of the modulus in bytes
    let key_len = (ModBits + 7) / 8;
    let h_len = 64; // SHA-512 produces 64-byte hashes

    // Check if emLen < hLen + salt_len + 2
    assert(em_len >= h_len + salt_len + 2);

    // Check if eM ends with 0xBC
    assert_eq(em[em.len() - 1], 0xBC);

    let db_mask_len = em_len - h_len - 1;
    // In some rare cases, em_len is not equal to key_len (e.g. 1025 bit RSA)
    // In this case, we'll have a leading zero byte in em that we need to ignore
    let offset = key_len - em_len;

    // The array slice sizes will be different for SHA-512 compared to SHA-256
    let masked_db: [u8; (ModBits + 7) / 8 - 65] = get_array_slice(em, offset, db_mask_len + offset);
    let h = get_array_slice(em, db_mask_len + offset, em.len() - 1);

    // Make sure the 8 * em_len - em_bits leftmost bits are 0
    let bits_to_mask = 8 - (8 * em_len - em_bits);
    let mask_value = pow(2, bits_to_mask as u32);
    assert_eq(masked_db[0] as u32 / mask_value, 0);

    // Generate dbMask using MGF1 with SHA-512
    let db_mask: [u8; (ModBits + 7) / 8 - 65] = mgf1_sha512(h);

    // Compute DB = maskedDB xor dbMask
    let mut db = [0 as u8; (ModBits + 7) / 8 - 65];
    for i in 0..db_mask_len {
        db[i] = masked_db[i] ^ db_mask[i];
    }

    // Set leftmost byte of DB to 0
    db[0] = 0;

    // Check if the leftmost octets of DB are zero
    for i in 0..(em_len - h_len - 2) {
        if i < em_len - h_len - salt_len - 2 {
            assert_eq(db[i], 0);
        }
    }

    // Check if the octet at position emLen - hLen - sLen - 2 is 1
    assert_eq(db[em_len - h_len - salt_len - 2], 1);

    // Extract salt
    let salt: [u8; MAX_SALT_LEN] = get_array_slice(db, db_mask_len - salt_len, db_mask_len);

    // Construct M'
    // M' = (0x)00 00 00 00 00 00 00 00 || msg_hash || salt
    let mut m_prime = [0 as u8; 72 + MAX_SALT_LEN]; // 8 + h_len + salt_len = 8 + 64 + salt_len = 72 + salt_len
    for i in 8..72 {
        m_prime[i] = msg_hash[i - 8];
    }
    for i in 72..72 + MAX_SALT_LEN {
        if i < (72 + salt_len) {
            m_prime[i] = salt[i - 72];
        }
    }

    // Compute H' using SHA-512
    let m_prime_vec = BoundedVec::from_parts(m_prime, 72 + salt_len);
    let h_prime = sha512::sha512::sha512_var(m_prime_vec);

    // Compare H and H'
    h == h_prime
}
