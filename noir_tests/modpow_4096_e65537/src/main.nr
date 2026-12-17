// `base ^ 65537 mod modulus` on native wide integers: a benchmark of the wide modular product at
// RSA-4096 verification's shape. 4096-bit base and modulus, the exponent fixed to 65537 = 2^16 + 1,
// so 16 squarings and one multiply: 17 modular products and no guards. The base, modulus and
// expected result come in as little-endian u64 limbs, assembled limb-aligned.
global LIMBS: u32 = 64;

fn to_wide(x: [u64; LIMBS]) -> u4096 {
    (x[0] as u4096)
        + ((x[1] as u4096) << 64)
        + ((x[2] as u4096) << 128)
        + ((x[3] as u4096) << 192)
        + ((x[4] as u4096) << 256)
        + ((x[5] as u4096) << 320)
        + ((x[6] as u4096) << 384)
        + ((x[7] as u4096) << 448)
        + ((x[8] as u4096) << 512)
        + ((x[9] as u4096) << 576)
        + ((x[10] as u4096) << 640)
        + ((x[11] as u4096) << 704)
        + ((x[12] as u4096) << 768)
        + ((x[13] as u4096) << 832)
        + ((x[14] as u4096) << 896)
        + ((x[15] as u4096) << 960)
        + ((x[16] as u4096) << 1024)
        + ((x[17] as u4096) << 1088)
        + ((x[18] as u4096) << 1152)
        + ((x[19] as u4096) << 1216)
        + ((x[20] as u4096) << 1280)
        + ((x[21] as u4096) << 1344)
        + ((x[22] as u4096) << 1408)
        + ((x[23] as u4096) << 1472)
        + ((x[24] as u4096) << 1536)
        + ((x[25] as u4096) << 1600)
        + ((x[26] as u4096) << 1664)
        + ((x[27] as u4096) << 1728)
        + ((x[28] as u4096) << 1792)
        + ((x[29] as u4096) << 1856)
        + ((x[30] as u4096) << 1920)
        + ((x[31] as u4096) << 1984)
        + ((x[32] as u4096) << 2048)
        + ((x[33] as u4096) << 2112)
        + ((x[34] as u4096) << 2176)
        + ((x[35] as u4096) << 2240)
        + ((x[36] as u4096) << 2304)
        + ((x[37] as u4096) << 2368)
        + ((x[38] as u4096) << 2432)
        + ((x[39] as u4096) << 2496)
        + ((x[40] as u4096) << 2560)
        + ((x[41] as u4096) << 2624)
        + ((x[42] as u4096) << 2688)
        + ((x[43] as u4096) << 2752)
        + ((x[44] as u4096) << 2816)
        + ((x[45] as u4096) << 2880)
        + ((x[46] as u4096) << 2944)
        + ((x[47] as u4096) << 3008)
        + ((x[48] as u4096) << 3072)
        + ((x[49] as u4096) << 3136)
        + ((x[50] as u4096) << 3200)
        + ((x[51] as u4096) << 3264)
        + ((x[52] as u4096) << 3328)
        + ((x[53] as u4096) << 3392)
        + ((x[54] as u4096) << 3456)
        + ((x[55] as u4096) << 3520)
        + ((x[56] as u4096) << 3584)
        + ((x[57] as u4096) << 3648)
        + ((x[58] as u4096) << 3712)
        + ((x[59] as u4096) << 3776)
        + ((x[60] as u4096) << 3840)
        + ((x[61] as u4096) << 3904)
        + ((x[62] as u4096) << 3968)
        + ((x[63] as u4096) << 4032)
}

fn mulmod(a: u4096, b: u4096, m: u4096) -> u4096 {
    (((a as u8192) * (b as u8192)) % (m as u8192)) as u4096
}

fn main(base: [u64; LIMBS], modulus: [u64; LIMBS], expected: [u64; LIMBS]) {
    let base = to_wide(base);
    let modulus = to_wide(modulus);
    let mut result = base;
    for _ in 0..16 {
        result = mulmod(result, result, modulus);
    }
    result = mulmod(result, base, modulus);
    assert(result == to_wide(expected));
}
