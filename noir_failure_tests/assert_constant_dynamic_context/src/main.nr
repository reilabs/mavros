use std::assert_constant;

fn requires_constant(value: Field) {
    assert_constant(value);
}

fn main(x: u8) {
    let x = Field::from(x);

    requires_constant(x);
}
