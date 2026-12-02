fn main(x: u8, y: pub [u8; 32]) {
  let x = Field::from(x);
  // `y` is the expected product, folded byte by byte so the program does not depend on how many
  // bytes `Field::from_le_bytes_checked` takes on the configured field.
  let mut expected = 0;
  for i in 0..32 {
    expected = expected * 256 + Field::from(y[31 - i]);
  }

  // Half the multiplications are by `x` and half by its inverse, so the product is 1 on every
  // field, while the values on the way to it depend on the field.
  let inverse = 1 / x;
  let mut r = 1;
  for i in 0..500000 {
    r *= x;
  }
  // A multiplication that does nothing would also end at 1.
  assert(r != 1);
  for i in 0..500000 {
    r *= inverse;
  }
  assert(r == expected);
}
