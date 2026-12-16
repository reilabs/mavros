use std::mavros::unsafe_add;

// `unsafe_add` is generic over `T`, so the type checker accepts a `Field`. The frontend has to
// refuse it: a field sum has no overflow to promise away.
fn main(x: u32, y: u32, expected: pub u32) {
    let sum = unsafe_add(Field::from(x), Field::from(y));
    assert_eq(sum, Field::from(expected));
}
