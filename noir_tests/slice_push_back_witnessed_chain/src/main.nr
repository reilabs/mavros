// Two chained witness-guarded back pushes. The second push targets an already-witness-length
// tuple, so its purify rewrite appends capacity at the physical end and then writes the value
// at the *witness* cursor `start + log_len`, which sits strictly inside the physical slice
// whenever the first guard was off (the appended copy becomes garbage). Expected values are
// public inputs so the same circuit checks different guard worlds.
fn main(w1: u8, w2: u8, expected1: pub u8, expected_len: pub u8) {
    let w1 = Field::from(w1);
    let w2 = Field::from(w2);
    let expected1 = Field::from(expected1);
    let expected_len = Field::from(expected_len);

    let mut s: [Field] = [10];
    if w1 == 1 {
        s = s.push_back(20);
    }
    if w2 == 1 {
        s = s.push_back(30);
    }
    assert_eq(Field::from(s.len()), expected_len);
    assert_eq(s[0], 10);
    assert_eq(s[1], expected1);
}
