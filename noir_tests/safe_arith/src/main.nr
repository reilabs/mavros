// The same circuit as `unsafe_arith` but with the checked operators.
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
        guarded = a64 + b64;
    }

    (
        [a8 + b8, a8 - b8, a8 * b8],
        [a32 + b32, a32 - b32, m32 * n32],
        [a64 + b64, a64 - b64, m64 * n64, guarded],
        [a128 + b128, a128 - b128, m128 * n128],
        [s8 + t8, s8 - t8, p8 * q8],
        [s64 + t64, s64 - t64, p64 * q64],
        [s128 + t128, s128 - t128, p128 * q128],
    )
}
