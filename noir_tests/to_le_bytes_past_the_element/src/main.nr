// A byte decomposition into more bytes than a field element holds is the element's own bytes,
// zero padded, witnessed or unconstrained, on every field.
unconstrained fn decompose(x: Field) -> [u8; 40] {
    x.to_le_bytes()
}

fn main(x: u8) -> pub [u8; 40] {
    let x = Field::from(x);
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
