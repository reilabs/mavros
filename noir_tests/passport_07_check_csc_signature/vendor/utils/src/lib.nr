use std::convert::UnsafeFrom;

// Packs each limb of up to 16 bytes in a `Field`, which a field narrower than 128 bits cannot hold.
// Enabled on bn254 only: every other field takes the integer version below.
#[field(bn254)]
pub fn pack_be_bytes_into_u128s<let NBytes: u32, let N: u32, let MAX_FIELD_SIZE: u32>(
    x: [u8; NBytes],
) -> [u128; N] {
    let mut result = [0 as u128; N];

    let mut limb: Field = 0;
    let mut k = 0;
    for _j in 0..(MAX_FIELD_SIZE - (N * MAX_FIELD_SIZE - NBytes)) {
        limb *= 256;
        limb += Field::from(x[k]);
        k += 1;
    }
    std::as_witness(limb);

    result[N - 1] = u128::unsafe_from(limb);

    for i in 1..N {
        let mut limb: Field = 0;
        for _j in 0..MAX_FIELD_SIZE {
            limb *= 256;
            limb += Field::from(x[k]);
            k += 1;
        }
        std::as_witness(limb);
        result[N - i - 1] = u128::unsafe_from(limb);
    }

    result
}

// The same limbs, packed in integers on every other field.
#[field(not(bn254))]
pub fn pack_be_bytes_into_u128s<let NBytes: u32, let N: u32, let MAX_FIELD_SIZE: u32>(
    x: [u8; NBytes],
) -> [u128; N] {
    std::static_assert(MAX_FIELD_SIZE <= 16, "A limb does not fit a u128");
    let mut result = [0 as u128; N];

    let mut limb: u128 = 0;
    let mut k = 0;
    for _j in 0..(MAX_FIELD_SIZE - (N * MAX_FIELD_SIZE - NBytes)) {
        limb = limb * 256 + (x[k] as u128);
        k += 1;
    }
    result[N - 1] = limb;

    for i in 1..N {
        let mut limb: u128 = 0;
        for _j in 0..MAX_FIELD_SIZE {
            limb = limb * 256 + (x[k] as u128);
            k += 1;
        }
        result[N - i - 1] = limb;
    }

    result
}

pub fn check_zero_padding<let N: u32, T>(padded_array: [T; N], len: u32)
where
    T: Eq,
    T: Default,
{
    assert(len <= N, "check_zero_padding: len exceeds array size");
    for i in 0..N {
        if i >= len {
            assert_eq(padded_array[i], T::default());
        }
    }
}
