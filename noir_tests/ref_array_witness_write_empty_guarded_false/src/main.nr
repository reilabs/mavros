fn main(w: u8, i: u32, expected: pub u8) {
    let w = Field::from(w);
    let expected = Field::from(expected);

    let d: [&mut Field; 0] = [];
    let mut v = 7;
    if w == 1 {
        *d[i] = 9;
        v = 1;
    }
    assert_eq(v, expected);
}
