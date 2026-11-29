fn main(w: u8, i: u32, expected: pub u8) {
    let w = Field::from(w);
    let expected = Field::from(expected);

    let mut x = 3;
    let d = [&mut x];
    let mut v = 7;
    if w == 1 {
        v = *d[i];
    }
    assert_eq(v, expected);
}
