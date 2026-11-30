// argument promotion guard (C1): a `&mut [Field; N]` parameter has an aggregate
// pointee, so promotion is deferred (passing the array by value would trade one
// ref for an N-element copy + return). The ref is preserved; result stays correct.
fn bump_first(arr: &mut [Field; 3]) {
    arr[0] = arr[0] + 1;
}

fn main(a: u8, b: u8, c: u8, e0: pub u8) {
    let a = Field::from(a);
    let b = Field::from(b);
    let c = Field::from(c);
    let e0 = Field::from(e0);

    let mut xs = [a, b, c];
    bump_first(&mut xs);
    assert_eq(xs[0], e0);
}
