// A witness-length slice crossing call and return boundaries: the first call pushes under
// the caller's witness guard (pure slice in, wl decision inside the branch), the second call
// receives an already-witness-length slice as an argument and returns the grown tuple.
fn extend(s: [Field], v: Field) -> [Field] {
    s.push_back(v)
}

fn main(w: u8, e_last: pub u8, elen: pub u8) {
    let w = Field::from(w);
    let e_last = Field::from(e_last);
    let elen = Field::from(elen);

    let mut s: [Field] = [1];
    if w == 1 {
        s = extend(s, 2);
    }
    s = extend(s, 7);
    assert_eq(Field::from(s.len()), elen);
    assert_eq(s[0], 1);
    let last = s[s.len() - 1];
    assert_eq(last, e_last);
}
