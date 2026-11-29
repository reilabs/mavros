use skyscraper_noir::compress;

fn main(x: u32, z: pub u32) {
  let x = Field::from(x);
  let z = Field::from(z);

  let mut r = x;
  for i in 0..1 {
    r = compress(r, r);
  }
}
