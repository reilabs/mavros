// remove *guarded* by a witness condition on a witness-length slice that may be empty. With
// both guards off the speculative remove runs against an empty window; the circuit stays
// satisfiable because the bounds assert is guarded and the shift is voted out by the merges.
fn main(w1: u8, w2: u8, expected_len: pub u8) {
    let w1 = Field::from(w1);
    let w2 = Field::from(w2);
    let expected_len = Field::from(expected_len);

    let mut s: [Field] = [];
    if w1 == 1 {
        s = s.push_back(10);
    }
    if w2 == 1 {
        let (s2, e) = s.remove(0);
        s = s2;
        assert_eq(e, 10);
    }
    assert_eq(Field::from(s.len()), expected_len);
}
