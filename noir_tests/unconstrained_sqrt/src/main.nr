unconstrained fn sqrt(x: Field) -> Field {
    let mut i: u32 = 0;
    let mut sq: Field = 0;
    while (sq != x) {
        i = i + 1;
        sq = Field::from(i) * Field::from(i);
    }
    Field::from(i)
}

fn main(x: u8) {
    let x = Field::from(x);

    let root = unsafe { sqrt(x) };
    assert(root * root == x);
}
