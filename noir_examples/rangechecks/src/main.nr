fn main(x: u8) {
    let x = Field::from(x);

    for i in 0..1000000 {
        let r = x + Field::from(i);
        r.assert_max_bit_size::<32>();
    }
}

