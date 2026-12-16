use std::mavros::{unsafe_add, unsafe_mul, unsafe_sub};

// Circuit to test the unsafe_* arithmetic operations. 
fn main(
    a8: u8,
    b8: u8,
    a32: u32,
    b32: u32,
    m32: u32,
    n32: u32,
    a64: u64,
    b64: u64,
    m64: u64,
    n64: u64,
    a128: u128,
    b128: u128,
    m128: u128,
    n128: u128,
    s8: i8,
    t8: i8,
    p8: i8,
    q8: i8,
    s64: i64,
    t64: i64,
    p64: i64,
    q64: i64,
    s128: i128,
    t128: i128,
    p128: i128,
    q128: i128,
    flag: bool,
) -> pub ([u8; 3], [u32; 3], [u64; 4], [u128; 3], [i8; 3], [i64; 3], [i128; 3]) {
    
    let mut guarded: u64 = 0;
    if flag {
        guarded = unsafe_add(a64, b64);
    }

    (
        [unsafe_add(a8, b8), unsafe_sub(a8, b8), unsafe_mul(a8, b8)],
        [unsafe_add(a32, b32), unsafe_sub(a32, b32), unsafe_mul(m32, n32)],
        [unsafe_add(a64, b64), unsafe_sub(a64, b64), unsafe_mul(m64, n64), guarded],
        [unsafe_add(a128, b128), unsafe_sub(a128, b128), unsafe_mul(m128, n128)],
        [unsafe_add(s8, t8), unsafe_sub(s8, t8), unsafe_mul(p8, q8)],
        [unsafe_add(s64, t64), unsafe_sub(s64, t64), unsafe_mul(p64, q64)],
        [unsafe_add(s128, t128), unsafe_sub(s128, t128), unsafe_mul(p128, q128)],
    )
}
