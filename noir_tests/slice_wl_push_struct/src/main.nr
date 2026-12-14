// Guarded pushes of a multi-leaf struct element onto a witness-length slice: purify batches
// one pushed value per leaf, so each push writes both leaves at the witness cursor (back) or
// the physical front. Expected values are public inputs so the circuit is world-parametric.
struct Pt {
    x: Field,
    y: Field,
}

fn main(w: u8, x0: pub u8, y0: pub u8, x1: pub u8, y1: pub u8, elen: pub u8) {
    let w = Field::from(w);
    let x0 = Field::from(x0);
    let y0 = Field::from(y0);
    let x1 = Field::from(x1);
    let y1 = Field::from(y1);
    let elen = Field::from(elen);

    let mut s: [Pt] = [Pt { x: 10, y: 11 }];
    if w == 1 {
        s = s.push_back(Pt { x: 20, y: 21 });
        s = s.push_front(Pt { x: 1, y: 2 });
    }
    assert_eq(Field::from(s.len()), elen);
    assert_eq(s[0].x, x0);
    assert_eq(s[0].y, y0);
    assert_eq(s[1].x, x1);
    assert_eq(s[1].y, y1);
}
