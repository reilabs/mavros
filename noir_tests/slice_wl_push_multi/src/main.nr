// Three chained pushes (back, front, back) under one witness guard: each push targets the
// tuple produced by the previous one, so cursors compound (front push renumbers indices, the
// second back push writes at start + log_len after two bumps). The final element is read back
// through a witness index.
fn main(w: u8, e0: pub u8, e_last: pub u8, elen: pub u8) {
    let w = Field::from(w);
    let e0 = Field::from(e0);
    let e_last = Field::from(e_last);
    let elen = Field::from(elen);

    let mut s: [Field] = [10];
    if w == 1 {
        s = s.push_back(20);
        s = s.push_front(5);
        s = s.push_back(30);
    }
    assert_eq(Field::from(s.len()), elen);
    assert_eq(s[0], e0);
    let last = s[s.len() - 1];
    assert_eq(last, e_last);
}
