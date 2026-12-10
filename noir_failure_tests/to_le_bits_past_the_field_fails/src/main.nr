fn main(x: u8) {
    let bits: [bool; 255] = Field::from(x).to_le_bits();
    assert(!bits[254]);
}
