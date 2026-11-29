// Pushes routed through a &mut reference into a helper: the first call grows a pure-length
// slice, the second runs under a witness guard so the store through the reference writes a
// witness-length tuple back into the caller's slot.
fn grow(r: &mut [Field], v: Field) {
    *r = (*r).push_back(v);
}

fn main(w: u8, e_last: pub u8, elen: pub u8) {
    let w = Field::from(w);
    let e_last = Field::from(e_last);
    let elen = Field::from(elen);

    let mut s: [Field] = [10];
    grow(&mut s, 15);
    if w == 1 {
        grow(&mut s, 20);
    }
    assert_eq(Field::from(s.len()), elen);
    assert_eq(s[0], 10);
    assert_eq(s[1], 15);
    let last = s[s.len() - 1];
    assert_eq(last, e_last);
}
