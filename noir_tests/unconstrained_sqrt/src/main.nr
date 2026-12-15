use std::convert::UnsafeFrom;

unconstrained fn sqrt(x: Field) -> Field {
    let mut i: u64 = 0;
    let mut sq: Field = 0;
    while (sq != x) {
        i = i + 1;
        sq = Field::unsafe_from(i) * Field::unsafe_from(i);
    }
    Field::unsafe_from(i)
}

fn main(x: u8) {
    let x = Field::from(x);

    let root = unsafe { sqrt(x) };
    assert(root * root == x);
}
