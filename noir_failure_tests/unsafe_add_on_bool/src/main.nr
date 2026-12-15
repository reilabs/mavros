use std::mavros::unsafe_add;

// `unsafe_add` is generic over `T`, so the type checker accepts a `bool`. The frontend has to
// refuse it, as `bool` has no arithmetic.
fn main(x: bool, y: bool) -> pub bool {
    unsafe_add(x, y)
}
