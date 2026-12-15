// `base ^ exponent mod modulus` on native wide integers: a benchmark of the wide modular
// product. 2048-bit base and modulus, 256-bit exponent, square-and-multiply from the top
// bit, so 512 modular products, half of them guarded by the exponent's bits. The
// exponent comes in as bits and the rest as little-endian u64 limbs, assembled limb-aligned, so
// nearly every constraint is in `mulmod`.
global LIMBS: u32 = 32;
global EXPONENT_BITS: u32 = 256;

fn to_wide(x: [u64; LIMBS]) -> u2048 {
    (x[0] as u2048)
        + ((x[1] as u2048) << 64)
        + ((x[2] as u2048) << 128)
        + ((x[3] as u2048) << 192)
        + ((x[4] as u2048) << 256)
        + ((x[5] as u2048) << 320)
        + ((x[6] as u2048) << 384)
        + ((x[7] as u2048) << 448)
        + ((x[8] as u2048) << 512)
        + ((x[9] as u2048) << 576)
        + ((x[10] as u2048) << 640)
        + ((x[11] as u2048) << 704)
        + ((x[12] as u2048) << 768)
        + ((x[13] as u2048) << 832)
        + ((x[14] as u2048) << 896)
        + ((x[15] as u2048) << 960)
        + ((x[16] as u2048) << 1024)
        + ((x[17] as u2048) << 1088)
        + ((x[18] as u2048) << 1152)
        + ((x[19] as u2048) << 1216)
        + ((x[20] as u2048) << 1280)
        + ((x[21] as u2048) << 1344)
        + ((x[22] as u2048) << 1408)
        + ((x[23] as u2048) << 1472)
        + ((x[24] as u2048) << 1536)
        + ((x[25] as u2048) << 1600)
        + ((x[26] as u2048) << 1664)
        + ((x[27] as u2048) << 1728)
        + ((x[28] as u2048) << 1792)
        + ((x[29] as u2048) << 1856)
        + ((x[30] as u2048) << 1920)
        + ((x[31] as u2048) << 1984)
}

fn mulmod(a: u2048, b: u2048, m: u2048) -> u2048 {
    (((a as u4096) * (b as u4096)) % (m as u4096)) as u2048
}

fn main(
    base: [u64; LIMBS],
    exponent: [bool; EXPONENT_BITS],
    modulus: [u64; LIMBS],
    expected: [u64; LIMBS],
) {
    let base = to_wide(base);
    let modulus = to_wide(modulus);
    let mut result: u2048 = 1;
    for i in 0..EXPONENT_BITS {
        result = mulmod(result, result, modulus);
        if exponent[i] {
            result = mulmod(result, base, modulus);
        }
    }
    assert(result == to_wide(expected));
}
