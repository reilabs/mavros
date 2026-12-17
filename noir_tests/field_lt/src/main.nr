unconstrained fn main(a: u8, b: pub u8) {
    let a = Field::from(a);
    let b = Field::from(b);

    // a = 3, b = 5
    assert(a.lt(b));
    assert(b.gt(a));
    assert(!b.lt(a));
    assert(!a.gt(b));
}
