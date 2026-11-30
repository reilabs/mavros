use std::assert_constant;

fn main(x: u8) {
    let x = Field::from(x);

    assert_constant((1, x));
}
