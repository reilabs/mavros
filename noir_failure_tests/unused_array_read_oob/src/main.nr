fn main(i: u32, x: u8) {
    let x = Field::from(x);
    let a = [x, x, x];
    let _ = a[i];
    assert(x == 7);
}
