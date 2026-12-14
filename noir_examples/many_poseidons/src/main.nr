use poseidon::poseidon::bn254;

fn main(input: u8, out: pub [u8; 32]) {
    let mut input = fr::from_u64(input as u64);
    let out = fr::from_le_bytes_checked(out);

    for i in 0..10000 {
      input = bn254::hash_1([input]);
    }
    fr::check_eq(input, out, "the hash chain does not end at `out`");
}
