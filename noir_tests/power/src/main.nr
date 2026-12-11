// `2^1000000` on the configured field, for the `x = 2` of `Prover.toml`.
#[field(bn254)]
global EXPECTED: Field = 0x199857f8caadbc0dbd3c4c8d27be5494d973e67fcd5521c16112f52724679960;
#[field(not(bn254))]
global EXPECTED: Field = 0xffffffff;

fn main(x: u8) {
  let x = Field::from(x);

  let mut r = 1;
  for i in 0..1000000 {
    r *= x;
  }
  assert(r == EXPECTED);
}
