// A byte decomposition into more bytes than a field element holds is the element's own bytes,
// zero padded, witnessed or unconstrained, on every field.
unconstrained fn decompose(x: Field) -> [u8; 40] {
    x.to_le_bytes()
}

// Little-endian bytes of `x` are checked against the unconstrained decomposition and against the
// big-endian one.
fn checked_bytes(x: Field) -> [u8; 40] {
    let bytes: [u8; 40] = x.to_le_bytes();
    // Safety: the unconstrained decomposition is compared with the constrained one.
    let hint = unsafe { decompose(x) };
    assert_eq(bytes, hint);
    let be: [u8; 40] = x.to_be_bytes();
    for i in 0..40 {
        assert_eq(bytes[i], be[39 - i]);
    }
    bytes
}

fn main(x: u8) -> pub [u8; 40] {
    let x = Field::from(x);
    // With `x = 1` this is the largest element. Its own bytes equal the modulus's down to the
    // lowest, so the comparison with the modulus runs over every one of them.
    let largest = checked_bytes(0 - x);
    assert_eq(largest[39], 0);
    checked_bytes(x)
}
