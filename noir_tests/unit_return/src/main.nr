// Unit-returning main: no return columns, the blob is exactly [x].
fn main(x: u8) -> pub () {
    let x = Field::from(x);

    assert(x != 0);
}
