use poseidon2::bn254::permutation;

fn main(x: u32, y: u32, z: u32, w: u32) {
  let x = fr::from_u64(x as u64);
  let y = fr::from_u64(y as u64);
  let z = fr::from_u64(z as u64);
  let w = fr::from_u64(w as u64);

  //let r = permutation::t2([x,x]);
  //let r = permutation::t3([x,x,x]);
  let r = permutation::t4([x,y,z,w]);
  //let r = permutation::t8([x,x,x,x,x,x,x,x]);
  //let r = permutation::t16([x,x,x,x,x,x,x,x,x,x,x,x,x,x,x,x]);
}
