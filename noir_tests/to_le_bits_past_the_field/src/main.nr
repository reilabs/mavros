// A constrained bit decomposition into more bits than a field element holds is zero padded, on
// every field. Only the top bit is checked: `decompositions_past_the_element_are_zero_padded` in
// `compiler/tests/frontend_stdlib.rs` covers the rest.
fn main(x: u8) {
    let bits: [bool; 256] = Field::from(x).to_le_bits();
    assert(!bits[255]);
}
