fn main(x: [u8; 2], y: pub u8) {
  let x = x.map(|v| Field::from(v));
  let y = Field::from(y);

  assert_eq(x[0] * x[1], y);
}
