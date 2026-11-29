fn main(i: u32, expected: pub u8) {
    let expected = Field::from(expected);

    let d: [&mut Field; 0] = [];
    *d[i] = 9;
    assert_eq(Field::from(i), expected);
}
