fn main(x: u8, y: pub u8, z: pub u8) {
  let x = Field::from(x);
  let y = Field::from(y);
  let z = Field::from(z);

  let r = x + y;
  assert_eq(r, z);
}

