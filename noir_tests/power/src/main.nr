// `2^1000000` on the configured field, for the `x = 2` of `Prover.toml`.
// A field without a value here does not compile.
#[field(bn254)]
global EXPECTED: Field = 0x199857f8caadbc0dbd3c4c8d27be5494d973e67fcd5521c16112f52724679960;
#[field(goldilocks)]
global EXPECTED: Field = 0xffffffff;
#[field(bls12_381)]
global EXPECTED: Field = 0x6ccfc958f765a1376e2e46a2b82190a5d7ec05942fc7efcc065058ad953853a5;

fn main(x: u8) {
  let x = Field::from(x);

  let mut r = 1;
  for i in 0..1000000 {
    r *= x;
  }
  assert(r == EXPECTED);
}
