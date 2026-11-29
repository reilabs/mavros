// pop/insert/remove on a *witness-length* slice of multi-leaf struct elements: the two-result
// and shift rewrites must fan out per leaf under the (physical, log_len, start) window: the
// wl x multi-leaf combination the pure-length struct test cannot reach.
struct P {
    a: Field,
    b: Field,
}
fn main(w: u8, e_a: pub u8, e_len: pub u8) {
    let w = Field::from(w);
    let e_a = Field::from(e_a);
    let e_len = Field::from(e_len);

    let mut s: [P] = [P { a: 1, b: 2 }];
    if w == 1 {
        s = s.push_back(P { a: 3, b: 4 });
    }
    let (s2, last) = s.pop_back();
    assert_eq(last.a, e_a);
    assert_eq(Field::from(s2.len()), e_len);
    let s3 = s2.insert(0, P { a: 5, b: 6 });
    assert_eq(s3[0].b, 6);
    let (s4, first) = s3.remove(0);
    assert_eq(first.a, 5);
    assert_eq(Field::from(s4.len()), e_len);
}
