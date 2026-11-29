// pop_front on a *pure-length* slice: no witness control flow touches the length, so purify
// leaves the SlicePop untouched and `LowerSlicePop` rewrites the front pop late with a pure
// bound. The popped element is a witness value.
fn main(x: u8, expected: pub u8) {
    let x = Field::from(x);
    let expected = Field::from(expected);

    let mut s: [Field] = [10, 20];
    s = s.push_front(x);
    let (e, s2) = s.pop_front();
    assert_eq(e, expected);
    assert_eq(Field::from(s2.len()), 2);
    assert_eq(s2[0], 10);
    assert_eq(s2[1], 20);
    let (e2, s3) = s2.pop_front();
    assert_eq(e2, 10);
    assert_eq(Field::from(s3.len()), 1);
}
