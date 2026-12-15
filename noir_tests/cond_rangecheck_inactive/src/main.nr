use std::convert::UnsafeFrom;

fn main(x: [u8; 8], flag: u8) {
    let x = Field::from_le_bytes_checked(x);
    let flag = Field::from(flag);

    if flag == 1 {
        let val: u8 = u8::unsafe_from(x);
        assert(Field::from(val) == x);
    }
}
