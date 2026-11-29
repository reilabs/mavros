fn store_through_nested(pp: &mut &mut Field, x: Field) {
    **pp = x;
}

fn main(x: u8) {
    let x = Field::from(x);

    let mut inner = 0;
    let mut p = &mut inner;
    store_through_nested(&mut p, x);
    assert_eq(inner, x);
}
