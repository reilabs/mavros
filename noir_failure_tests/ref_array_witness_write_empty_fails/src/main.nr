fn main(i: u32, expected: pub u8) {
    let d: [&mut Field; 0] = [];
    *d[i] = 9;
    assert_eq(i, expected as u32);
}
