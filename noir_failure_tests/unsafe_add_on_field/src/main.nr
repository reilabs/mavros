use std::mavros::unsafe_add;

// `unsafe_add` is generic over `T`, so the type checker accepts a `Field`. The frontend has to
// refuse it: a field sum has no overflow to promise away.
fn main(x: Field, y: Field) -> pub Field {
    unsafe_add(x, y)
}
