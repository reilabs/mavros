// A constrained byte decomposition into more bytes than a field element holds is zero padded, on
// every field. Only the top byte is checked: `to_le_bytes_past_the_element` covers the rest.
fn main(x: u8) {
    let bits: [bool; 256] = Field::from(x).to_le_bits();
    assert(!bits[255]);
}
