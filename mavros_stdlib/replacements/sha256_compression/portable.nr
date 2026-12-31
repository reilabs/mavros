// SHA-256 compression in integers only, the same under every field. Each word is held as its
// bits: the spread of a rotation is a sum of chunks of those bits, and a sum of three spreads is
// unspread one limb of 11 two-bit slots at a time. No value reaches 2^35 and no product leaves a
// `u32`. Each sum is written out inside one function, where the compiler bounds it and so drops
// its range check.

use crate::mavros::{to_le_bits, unspread_any};

use super::K;

struct Word {
    packed: u32,
    // The bits of `packed`, least significant first, then three bits the circuit never reads.
    bits: [bool; 35],
}

impl Word {
    fn new(x: u32) -> Self {
        let b: [bool; 32] = to_le_bits(x);
        let bits = [
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24], b[25],
            b[26], b[27], b[28], b[29], b[30], b[31], false, false, false,
        ];
        Word { packed: x, bits }
    }

    // The low 32 bits of `sum`, which must be below 2^35: `to_le_bits` rejects anything wider.
    fn reduce(sum: u40) -> Self {
        let bits: [bool; 35] = to_le_bits(sum);
        let p = bits[31] as u32;
        let p = p * 2 + (bits[30] as u32);
        let p = p * 2 + (bits[29] as u32);
        let p = p * 2 + (bits[28] as u32);
        let p = p * 2 + (bits[27] as u32);
        let p = p * 2 + (bits[26] as u32);
        let p = p * 2 + (bits[25] as u32);
        let p = p * 2 + (bits[24] as u32);
        let p = p * 2 + (bits[23] as u32);
        let p = p * 2 + (bits[22] as u32);
        let p = p * 2 + (bits[21] as u32);
        let p = p * 2 + (bits[20] as u32);
        let p = p * 2 + (bits[19] as u32);
        let p = p * 2 + (bits[18] as u32);
        let p = p * 2 + (bits[17] as u32);
        let p = p * 2 + (bits[16] as u32);
        let p = p * 2 + (bits[15] as u32);
        let p = p * 2 + (bits[14] as u32);
        let p = p * 2 + (bits[13] as u32);
        let p = p * 2 + (bits[12] as u32);
        let p = p * 2 + (bits[11] as u32);
        let p = p * 2 + (bits[10] as u32);
        let p = p * 2 + (bits[9] as u32);
        let p = p * 2 + (bits[8] as u32);
        let p = p * 2 + (bits[7] as u32);
        let p = p * 2 + (bits[6] as u32);
        let p = p * 2 + (bits[5] as u32);
        let p = p * 2 + (bits[4] as u32);
        let p = p * 2 + (bits[3] as u32);
        let p = p * 2 + (bits[2] as u32);
        let p = p * 2 + (bits[1] as u32);
        let packed = p * 2 + (bits[0] as u32);
        Word { packed, bits }
    }
}

// The even bits of limbs of 11, 11 and 10 two-bit slots, joined into one value.
fn even_bits(s0: u22, s1: u22, s2: u22) -> u34 {
    let (_, e0) = unspread_any::<u22, u11, 11>(s0);
    let (_, e1) = unspread_any::<u22, u11, 11>(s1);
    let (_, e2) = unspread_any::<u22, u11, 10>(s2);
    let low: u32 = (e0 as u32) + (e1 as u32) * 2048;
    // The weight 2^22 of `e2` is applied as 2^21 twice to keep the product in a `u32`.
    let top: u32 = (e2 as u32) * 2097152;
    (low as u34) + (top as u34) + (top as u34)
}

// x >>> 2 ^ x >>> 13 ^ x >>> 22, and the spread of `x` itself as limbs, for `maj`. The XOR is the
// even bits of the sum of the three spreads, each a sum of the same chunks of the word.
fn big_sigma0(x: Word) -> (u34, [u22; 3]) {
    let c0: u22 = (x.bits[0] as u22);
    let c1: u22 = (x.bits[1] as u22);
    let c2: u22 = (x.bits[2] as u22);
    let c3: u22 = (x.bits[3] as u22)
        + (x.bits[4] as u22) * 4
        + (x.bits[5] as u22) * 16
        + (x.bits[6] as u22) * 64
        + (x.bits[7] as u22) * 256
        + (x.bits[8] as u22) * 1024
        + (x.bits[9] as u22) * 4096
        + (x.bits[10] as u22) * 16384;
    let c4: u22 = (x.bits[11] as u22);
    let c5: u22 = (x.bits[12] as u22);
    let c6: u22 = (x.bits[13] as u22)
        + (x.bits[14] as u22) * 4
        + (x.bits[15] as u22) * 16
        + (x.bits[16] as u22) * 64
        + (x.bits[17] as u22) * 256
        + (x.bits[18] as u22) * 1024
        + (x.bits[19] as u22) * 4096
        + (x.bits[20] as u22) * 16384
        + (x.bits[21] as u22) * 65536;
    let c7: u22 = (x.bits[22] as u22) + (x.bits[23] as u22) * 4;
    let c8: u22 = (x.bits[24] as u22)
        + (x.bits[25] as u22) * 4
        + (x.bits[26] as u22) * 16
        + (x.bits[27] as u22) * 64
        + (x.bits[28] as u22) * 256
        + (x.bits[29] as u22) * 1024
        + (x.bits[30] as u22) * 4096
        + (x.bits[31] as u22) * 16384;
    let s0: u22 =
        c2 + c3 * 4 + c4 * 262144 + c5 * 1048576 + c6 + c7 * 262144 + c0 * 1048576 + c7 + c8 * 16;
    let s1: u22 = c6
        + c7 * 262144
        + c0 * 65536
        + c1 * 262144
        + c2 * 1048576
        + c8
        + c1
        + c2 * 4
        + c3 * 16
        + c4 * 1048576;
    let s2: u22 = c0 * 65536 + c1 * 262144 + c8 + c3 + c4 * 65536 + c5 * 262144 + c5 + c6 * 4;
    (even_bits(s0, s1, s2), [c0 + c1 * 4 + c2 * 16 + c3 * 64, c4 + c5 * 4 + c6 * 16, c7 + c8 * 16])
}

// x >>> 6 ^ x >>> 11 ^ x >>> 25, as in `big_sigma0`.
fn big_sigma1(x: Word) -> u34 {
    let c0: u22 = (x.bits[0] as u22);
    let c1: u22 = (x.bits[1] as u22) + (x.bits[2] as u22) * 4 + (x.bits[3] as u22) * 16;
    let c2: u22 = (x.bits[4] as u22) + (x.bits[5] as u22) * 4;
    let c3: u22 = (x.bits[6] as u22)
        + (x.bits[7] as u22) * 4
        + (x.bits[8] as u22) * 16
        + (x.bits[9] as u22) * 64
        + (x.bits[10] as u22) * 256;
    let c4: u22 = (x.bits[11] as u22)
        + (x.bits[12] as u22) * 4
        + (x.bits[13] as u22) * 16
        + (x.bits[14] as u22) * 64;
    let c5: u22 = (x.bits[15] as u22) + (x.bits[16] as u22) * 4;
    let c6: u22 = (x.bits[17] as u22)
        + (x.bits[18] as u22) * 4
        + (x.bits[19] as u22) * 16
        + (x.bits[20] as u22) * 64
        + (x.bits[21] as u22) * 256;
    let c7: u22 = (x.bits[22] as u22) + (x.bits[23] as u22) * 4 + (x.bits[24] as u22) * 16;
    let c8: u22 = (x.bits[25] as u22) + (x.bits[26] as u22) * 4 + (x.bits[27] as u22) * 16;
    let c9: u22 = (x.bits[28] as u22)
        + (x.bits[29] as u22) * 4
        + (x.bits[30] as u22) * 16
        + (x.bits[31] as u22) * 64;
    let s0: u22 = c3
        + c4 * 1024
        + c5 * 262144
        + c4
        + c5 * 256
        + c6 * 4096
        + c0 * 16384
        + c1 * 65536
        + c8
        + c9 * 64;
    let s1: u22 = c6
        + c7 * 1024
        + c8 * 65536
        + c0 * 1048576
        + c7
        + c8 * 64
        + c9 * 4096
        + c2
        + c3 * 16
        + c4 * 16384;
    let s2: u22 = c0 * 256
        + c1 * 1024
        + c2 * 65536
        + c9
        + c1
        + c2 * 64
        + c3 * 1024
        + c5
        + c6 * 16
        + c7 * 16384;
    even_bits(s0, s1, s2)
}

// x >>> 7 ^ x >>> 18 ^ x >> 3, as in `big_sigma0`.
fn small_sigma0(x: Word) -> u34 {
    let c0: u22 = (x.bits[0] as u22) + (x.bits[1] as u22) * 4 + (x.bits[2] as u22) * 16;
    let c1: u22 = (x.bits[3] as u22)
        + (x.bits[4] as u22) * 4
        + (x.bits[5] as u22) * 16
        + (x.bits[6] as u22) * 64;
    let c2: u22 = (x.bits[7] as u22);
    let c3: u22 = (x.bits[8] as u22)
        + (x.bits[9] as u22) * 4
        + (x.bits[10] as u22) * 16
        + (x.bits[11] as u22) * 64
        + (x.bits[12] as u22) * 256
        + (x.bits[13] as u22) * 1024;
    let c4: u22 = (x.bits[14] as u22)
        + (x.bits[15] as u22) * 4
        + (x.bits[16] as u22) * 16
        + (x.bits[17] as u22) * 64;
    let c5: u22 = (x.bits[18] as u22)
        + (x.bits[19] as u22) * 4
        + (x.bits[20] as u22) * 16
        + (x.bits[21] as u22) * 64
        + (x.bits[22] as u22) * 256
        + (x.bits[23] as u22) * 1024
        + (x.bits[24] as u22) * 4096;
    let c6: u22 = (x.bits[25] as u22)
        + (x.bits[26] as u22) * 4
        + (x.bits[27] as u22) * 16
        + (x.bits[28] as u22) * 64;
    let c7: u22 = (x.bits[29] as u22) + (x.bits[30] as u22) * 4 + (x.bits[31] as u22) * 16;
    let s0: u22 = c2 + c3 * 4 + c4 * 16384 + c5 + c6 * 16384 + c1 + c2 * 256 + c3 * 1024;
    let s1: u22 = c5 + c6 * 16384 + c0 * 64 + c1 * 4096 + c2 * 1048576 + c7 + c4 + c5 * 256;
    let s2: u22 = c0 * 64 + c1 * 4096 + c7 + c3 + c4 * 4096 + c6 + c7 * 256;
    even_bits(s0, s1, s2)
}

// x >>> 17 ^ x >>> 19 ^ x >> 10, as in `big_sigma0`.
fn small_sigma1(x: Word) -> u34 {
    let c0: u22 = (x.bits[0] as u22)
        + (x.bits[1] as u22) * 4
        + (x.bits[2] as u22) * 16
        + (x.bits[3] as u22) * 64
        + (x.bits[4] as u22) * 256
        + (x.bits[5] as u22) * 1024
        + (x.bits[6] as u22) * 4096;
    let c1: u22 = (x.bits[7] as u22) + (x.bits[8] as u22) * 4;
    let c2: u22 = (x.bits[9] as u22);
    let c3: u22 = (x.bits[10] as u22)
        + (x.bits[11] as u22) * 4
        + (x.bits[12] as u22) * 16
        + (x.bits[13] as u22) * 64
        + (x.bits[14] as u22) * 256
        + (x.bits[15] as u22) * 1024
        + (x.bits[16] as u22) * 4096;
    let c4: u22 = (x.bits[17] as u22) + (x.bits[18] as u22) * 4;
    let c5: u22 = (x.bits[19] as u22) + (x.bits[20] as u22) * 4;
    let c6: u22 = (x.bits[21] as u22)
        + (x.bits[22] as u22) * 4
        + (x.bits[23] as u22) * 16
        + (x.bits[24] as u22) * 64
        + (x.bits[25] as u22) * 256
        + (x.bits[26] as u22) * 1024
        + (x.bits[27] as u22) * 4096;
    let c7: u22 = (x.bits[28] as u22) + (x.bits[29] as u22) * 4;
    let c8: u22 = (x.bits[30] as u22) + (x.bits[31] as u22) * 4;
    let s0: u22 =
        c4 + c5 * 16 + c6 * 256 + c5 + c6 * 16 + c7 * 262144 + c3 + c4 * 16384 + c5 * 262144;
    let s1: u22 =
        c0 * 256 + c7 + c8 * 16 + c0 * 16 + c1 * 262144 + c8 + c6 + c7 * 16384 + c8 * 262144;
    let s2: u22 = c1 + c2 * 16 + c3 * 64 + c2 + c3 * 4 + c4 * 65536;
    even_bits(s0, s1, s2)
}

// The spread of the word as limbs of 11, 11 and 10 two-bit slots.
fn limbs(x: Word) -> [u22; 3] {
    [
        (x.bits[0] as u22)
            + (x.bits[1] as u22) * 4
            + (x.bits[2] as u22) * 16
            + (x.bits[3] as u22) * 64
            + (x.bits[4] as u22) * 256
            + (x.bits[5] as u22) * 1024
            + (x.bits[6] as u22) * 4096
            + (x.bits[7] as u22) * 16384
            + (x.bits[8] as u22) * 65536
            + (x.bits[9] as u22) * 262144
            + (x.bits[10] as u22) * 1048576,
        (x.bits[11] as u22)
            + (x.bits[12] as u22) * 4
            + (x.bits[13] as u22) * 16
            + (x.bits[14] as u22) * 64
            + (x.bits[15] as u22) * 256
            + (x.bits[16] as u22) * 1024
            + (x.bits[17] as u22) * 4096
            + (x.bits[18] as u22) * 16384
            + (x.bits[19] as u22) * 65536
            + (x.bits[20] as u22) * 262144
            + (x.bits[21] as u22) * 1048576,
        (x.bits[22] as u22)
            + (x.bits[23] as u22) * 4
            + (x.bits[24] as u22) * 16
            + (x.bits[25] as u22) * 64
            + (x.bits[26] as u22) * 256
            + (x.bits[27] as u22) * 1024
            + (x.bits[28] as u22) * 4096
            + (x.bits[29] as u22) * 16384
            + (x.bits[30] as u22) * 65536
            + (x.bits[31] as u22) * 262144,
    ]
}

// The majority of three words given as the limbs of their spreads: the odd bits of the sum.
fn maj(a: [u22; 3], b: [u22; 3], c: [u22; 3]) -> u35 {
    let (o0, _) = unspread_any::<u24, u12, 11>((a[0] as u24) + (b[0] as u24) + (c[0] as u24));
    let (o1, _) = unspread_any::<u24, u12, 11>((a[1] as u24) + (b[1] as u24) + (c[1] as u24));
    let (o2, _) = unspread_any::<u24, u12, 10>((a[2] as u24) + (b[2] as u24) + (c[2] as u24));
    let low: u32 = (o0 as u32) + (o1 as u32) * 2048;
    // The weight 2^22 of `o2` is applied as 2^20 four times to keep the product in a `u32`.
    let top: u32 = (o2 as u32) * 1048576;
    (low as u35) + (top as u35) + (top as u35) + (top as u35) + (top as u35)
}

// (e & f) ^ (!e & g), one select per bit.
fn ch(e: Word, f: Word, g: Word) -> u32 {
    let r = (if e.bits[31] { f.bits[31] } else { g.bits[31] }) as u32;
    let r = r * 2 + ((if e.bits[30] { f.bits[30] } else { g.bits[30] }) as u32);
    let r = r * 2 + ((if e.bits[29] { f.bits[29] } else { g.bits[29] }) as u32);
    let r = r * 2 + ((if e.bits[28] { f.bits[28] } else { g.bits[28] }) as u32);
    let r = r * 2 + ((if e.bits[27] { f.bits[27] } else { g.bits[27] }) as u32);
    let r = r * 2 + ((if e.bits[26] { f.bits[26] } else { g.bits[26] }) as u32);
    let r = r * 2 + ((if e.bits[25] { f.bits[25] } else { g.bits[25] }) as u32);
    let r = r * 2 + ((if e.bits[24] { f.bits[24] } else { g.bits[24] }) as u32);
    let r = r * 2 + ((if e.bits[23] { f.bits[23] } else { g.bits[23] }) as u32);
    let r = r * 2 + ((if e.bits[22] { f.bits[22] } else { g.bits[22] }) as u32);
    let r = r * 2 + ((if e.bits[21] { f.bits[21] } else { g.bits[21] }) as u32);
    let r = r * 2 + ((if e.bits[20] { f.bits[20] } else { g.bits[20] }) as u32);
    let r = r * 2 + ((if e.bits[19] { f.bits[19] } else { g.bits[19] }) as u32);
    let r = r * 2 + ((if e.bits[18] { f.bits[18] } else { g.bits[18] }) as u32);
    let r = r * 2 + ((if e.bits[17] { f.bits[17] } else { g.bits[17] }) as u32);
    let r = r * 2 + ((if e.bits[16] { f.bits[16] } else { g.bits[16] }) as u32);
    let r = r * 2 + ((if e.bits[15] { f.bits[15] } else { g.bits[15] }) as u32);
    let r = r * 2 + ((if e.bits[14] { f.bits[14] } else { g.bits[14] }) as u32);
    let r = r * 2 + ((if e.bits[13] { f.bits[13] } else { g.bits[13] }) as u32);
    let r = r * 2 + ((if e.bits[12] { f.bits[12] } else { g.bits[12] }) as u32);
    let r = r * 2 + ((if e.bits[11] { f.bits[11] } else { g.bits[11] }) as u32);
    let r = r * 2 + ((if e.bits[10] { f.bits[10] } else { g.bits[10] }) as u32);
    let r = r * 2 + ((if e.bits[9] { f.bits[9] } else { g.bits[9] }) as u32);
    let r = r * 2 + ((if e.bits[8] { f.bits[8] } else { g.bits[8] }) as u32);
    let r = r * 2 + ((if e.bits[7] { f.bits[7] } else { g.bits[7] }) as u32);
    let r = r * 2 + ((if e.bits[6] { f.bits[6] } else { g.bits[6] }) as u32);
    let r = r * 2 + ((if e.bits[5] { f.bits[5] } else { g.bits[5] }) as u32);
    let r = r * 2 + ((if e.bits[4] { f.bits[4] } else { g.bits[4] }) as u32);
    let r = r * 2 + ((if e.bits[3] { f.bits[3] } else { g.bits[3] }) as u32);
    let r = r * 2 + ((if e.bits[2] { f.bits[2] } else { g.bits[2] }) as u32);
    let r = r * 2 + ((if e.bits[1] { f.bits[1] } else { g.bits[1] }) as u32);
    r * 2 + ((if e.bits[0] { f.bits[0] } else { g.bits[0] }) as u32)
}

pub fn sha256_compression(msg_block: [u32; 16], state: [u32; 8]) -> [u32; 8] {
    let first = Word::new(msg_block[0]);
    let mut w = [first; 64];
    for i in 1..16 {
        w[i] = Word::new(msg_block[i]);
    }
    for i in 16..64 {
        w[i] = Word::reduce(
            (w[i - 16].packed as u40)
                + (small_sigma0(w[i - 15]) as u40)
                + (w[i - 7].packed as u40)
                + (small_sigma1(w[i - 2]) as u40),
        );
    }

    let mut a = Word::new(state[0]);
    let mut b = limbs(Word::new(state[1]));
    let mut c = limbs(Word::new(state[2]));
    let mut b_packed = state[1];
    let mut c_packed = state[2];
    let mut d = state[3];
    let mut e = Word::new(state[4]);
    let mut f = Word::new(state[5]);
    let mut g = Word::new(state[6]);
    let mut h = state[7];

    for i in 0..64 {
        let (sigma0, a_limbs) = big_sigma0(a);
        let t1: u40 = (h as u40)
            + (big_sigma1(e) as u40)
            + (ch(e, f, g) as u40)
            + (K[i] as u40)
            + (w[i].packed as u40);
        let t2: u40 = (sigma0 as u40) + (maj(a_limbs, b, c) as u40);
        h = g.packed;
        g = f;
        f = e;
        e = Word::reduce((d as u40) + t1);
        d = c_packed;
        c = b;
        c_packed = b_packed;
        b = a_limbs;
        b_packed = a.packed;
        a = Word::reduce(t1 + t2);
    }

    [
        add(state[0], a.packed),
        add(state[1], b_packed),
        add(state[2], c_packed),
        add(state[3], d),
        add(state[4], e.packed),
        add(state[5], f.packed),
        add(state[6], g.packed),
        add(state[7], h),
    ]
}

fn add(x: u32, y: u32) -> u32 {
    ((x as u33) + (y as u33)) as u32
}
