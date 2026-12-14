fn main(i: u32, expected: pub u8) {
    let expected = Field::from(expected);

    let d: [&mut Field; 0] = [];
    assert_eq(*d[i], expected);
}
