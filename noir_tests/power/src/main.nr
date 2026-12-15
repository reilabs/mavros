fn main(x: u8, y: pub [u8; 32]) {
  let x = Field::from(x);
  // `y` is the bn254 power, folded byte by byte so the program compiles and runs its AD on every
  // field: `Field::from_le_bytes_checked` refuses 32 bytes on a field with a narrower modulus.
  let mut expected = 0;
  for i in 0..32 {
    expected = expected * 256 + Field::from(y[31 - i]);
  }

  let mut r = 1;
  for i in 0..1000000 {
    r *= x;
  }
  assert(r == expected);
}
