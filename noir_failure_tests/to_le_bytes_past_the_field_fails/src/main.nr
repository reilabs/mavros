fn main(x: u8) {
    let bytes: [u8; 33] = Field::from(x).to_le_bytes();
    assert(bytes[32] == 0);
}
