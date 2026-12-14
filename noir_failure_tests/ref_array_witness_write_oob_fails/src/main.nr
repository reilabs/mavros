fn main(i: u32, expected: pub u8) {
    let expected = Field::from(expected);

    let mut x = 3;
    let d = [&mut x];
    *d[i] = 9;
    assert_eq(x, expected);
}
