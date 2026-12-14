fn main(i: u32, expected: pub u8) {
    let expected = Field::from(expected);

    let mut x = 3;
    let d = [&mut x];
    assert_eq(*d[i], expected);
}
