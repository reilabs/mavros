// SHA-256 compression for fields too small to hold the 64-bit spread of a word.
//
// Every working word is held as its 32 bits, so the spread of any run of its bits is a linear
// combination, and a spread sum is formed one limb at a time: no value that is looked up or
// compared here exceeds 35 bits.

use crate::convert::{From, UnsafeFrom};
use crate::mavros::{unsafe_cast, unspread_narrow};

use super::K;

global TWO_POW_11: Field = 0x800;
global TWO_POW_22: Field = 0x400000;
global TWO_POW_32: Field = 0x100000000;

struct Word {
    // Below 2^32.
    packed: Field,
    // The bits of `packed`, least significant first.
    bits: [bool; 32],
    // `suffix[i]` is the spread of the bits from `i` up: bit `j` weighs `4^(j - i)`.
    suffix: [Field; 32],
}

// The low 32 bits of `sum` and then its next `C` bits.
unconstrained fn split_hint<let C: u32>(sum: Field) -> (Field, [Field; C]) {
    let value: u64 = UnsafeFrom::unsafe_from(sum);
    let mut carry = [0; C];
    for i in 0..C {
        carry[i] = Field::from(((value >> ((32 + i) as u64)) & 1) as u8);
    }
    (Field::from(value as u32), carry)
}

impl Word {
    // The word `packed`, which this constrains to be below 2^32.
    fn new(packed: Field) -> Self {
        let bits: [bool; 32] = packed.to_le_bits();
        let mut spread = bits[31] as Field;
        let mut suffix = [spread; 32];
        for k in 1..32 {
            let i = 31 - k;
            spread = spread * 4 + (bits[i] as Field);
            suffix[i] = spread;
        }
        Word { packed, bits, suffix }
    }

    // The low 32 bits of `sum`, which the caller keeps below `2^(32 + C)`.
    fn reduce<let C: u32>(sum: Field) -> Self {
        // Safety: `new` bounds `packed` by 2^32 and each carry bit is constrained to be 0 or 1,
        // so both sides of the equality are below the modulus and it holds over the integers.
        let (packed, carry) = unsafe { split_hint::<C>(sum) };
        let mut high = 0;
        for k in 0..C {
            let bit = carry[C - 1 - k];
            assert(bit * bit == bit);
            high = high * 2 + bit;
        }
        assert(high * TWO_POW_32 + packed == sum);
        Word::new(packed)
    }

    // The spread of the `LEN` bits from `LO` up, wrapping past bit 31 to bit 0. `LEN` is at most
    // 11 and `LO` is read modulo 32.
    fn chunk<let LO: u32, let LEN: u32>(self) -> Field {
        let lo = LO % 32;
        let below = 0 - Field::from(1 << (2 * LEN));
        if lo + LEN < 32 {
            self.suffix[lo] + self.suffix[lo + LEN] * below
        } else if lo + LEN == 32 {
            self.suffix[lo]
        } else {
            let head = Field::from(1 << (2 * (32 - lo)));
            self.suffix[lo] + self.suffix[0] * head + self.suffix[lo + LEN - 32] * below
        }
    }

    // As `chunk`, with zeros in place of the bits past bit 31, for a shift.
    fn chunk_shifted<let LO: u32, let LEN: u32>(self) -> Field {
        if LO >= 32 {
            0
        } else if LO + LEN < 32 {
            self.suffix[LO] + self.suffix[LO + LEN] * (0 - Field::from(1 << (2 * LEN)))
        } else {
            self.suffix[LO]
        }
    }

    // The spread of the word, a limb at a time.
    fn limbs(self) -> [Field; 3] {
        [self.chunk::<0, 11>(), self.chunk::<11, 11>(), self.chunk::<22, 10>()]
    }
}

// The even bits of a spread sum given as limbs of 11, 11 and 10 two-bit slots, as one value.
fn even_bits(low: Field, mid: Field, high: Field) -> Field {
    // Safety: each limb is a sum of at most three spreads of 11 bits, so it is below 2^22, and
    // the lookups inside `unspread_narrow` reject anything else.
    let (_, even0) = unspread_narrow::<11>(unsafe_cast(low));
    let (_, even1) = unspread_narrow::<11>(unsafe_cast(mid));
    let (_, even2) = unspread_narrow::<11>(unsafe_cast(high));
    Field::from(even0) + Field::from(even1) * TWO_POW_11 + Field::from(even2) * TWO_POW_22
}

// As `even_bits`, for the odd bits.
fn odd_bits(low: Field, mid: Field, high: Field) -> Field {
    // Safety: as in `even_bits`.
    let (odd0, _) = unspread_narrow::<11>(unsafe_cast(low));
    let (odd1, _) = unspread_narrow::<11>(unsafe_cast(mid));
    let (odd2, _) = unspread_narrow::<11>(unsafe_cast(high));
    Field::from(odd0) + Field::from(odd1) * TWO_POW_11 + Field::from(odd2) * TWO_POW_22
}

// Each function below sums the spreads of three rotations of a word and keeps the even bits,
// which are their XOR. Limb `l` of a rotation by `r` is the chunk from bit `r + 11 * l`.

// x >>> 2 ^ x >>> 13 ^ x >>> 22
fn big_sigma0(x: Word) -> Field {
    even_bits(
        x.chunk::<2, 11>() + x.chunk::<13, 11>() + x.chunk::<22, 11>(),
        x.chunk::<13, 11>() + x.chunk::<24, 11>() + x.chunk::<33, 11>(),
        x.chunk::<24, 10>() + x.chunk::<35, 10>() + x.chunk::<44, 10>(),
    )
}

// x >>> 6 ^ x >>> 11 ^ x >>> 25
fn big_sigma1(x: Word) -> Field {
    even_bits(
        x.chunk::<6, 11>() + x.chunk::<11, 11>() + x.chunk::<25, 11>(),
        x.chunk::<17, 11>() + x.chunk::<22, 11>() + x.chunk::<36, 11>(),
        x.chunk::<28, 10>() + x.chunk::<33, 10>() + x.chunk::<47, 10>(),
    )
}

// x >>> 7 ^ x >>> 18 ^ x >> 3
fn small_sigma0(x: Word) -> Field {
    even_bits(
        x.chunk::<7, 11>() + x.chunk::<18, 11>() + x.chunk_shifted::<3, 11>(),
        x.chunk::<18, 11>() + x.chunk::<29, 11>() + x.chunk_shifted::<14, 11>(),
        x.chunk::<29, 10>() + x.chunk::<40, 10>() + x.chunk_shifted::<25, 10>(),
    )
}

// x >>> 17 ^ x >>> 19 ^ x >> 10
fn small_sigma1(x: Word) -> Field {
    even_bits(
        x.chunk::<17, 11>() + x.chunk::<19, 11>() + x.chunk_shifted::<10, 11>(),
        x.chunk::<28, 11>() + x.chunk::<30, 11>() + x.chunk_shifted::<21, 11>(),
        x.chunk::<39, 10>() + x.chunk::<41, 10>() + x.chunk_shifted::<32, 10>(),
    )
}

// The majority of three words given as the limbs of their spreads: the odd bits of the sum.
fn maj(a: [Field; 3], b: [Field; 3], c: [Field; 3]) -> Field {
    odd_bits(a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2])
}

// (e & f) ^ (!e & g), one product per bit.
fn ch(e: Word, f: Word, g: Word) -> Field {
    let mut result = 0;
    for k in 0..32 {
        let j = 31 - k;
        result = result * 2 + (e.bits[j] as Field) * ((f.bits[j] as Field) - (g.bits[j] as Field));
    }
    result + g.packed
}

pub fn sha256_compression(msg_block: [u32; 16], state: [u32; 8]) -> [u32; 8] {
    let first = Word::new(Field::from(msg_block[0]));
    let mut w = [first; 64];
    for i in 1..16 {
        w[i] = Word::new(Field::from(msg_block[i]));
    }
    for i in 16..64 {
        w[i] = Word::reduce::<2>(
            w[i - 16].packed + small_sigma0(w[i - 15]) + w[i - 7].packed + small_sigma1(w[i - 2]),
        );
    }

    let mut a = Word::new(Field::from(state[0]));
    let mut b = Word::new(Field::from(state[1])).limbs();
    let mut c = Word::new(Field::from(state[2])).limbs();
    let mut d = Field::from(state[3]);
    let mut e = Word::new(Field::from(state[4]));
    let mut f = Word::new(Field::from(state[5]));
    let mut g = Word::new(Field::from(state[6]));
    let mut h = Field::from(state[7]);
    let mut b_packed = Field::from(state[1]);
    let mut c_packed = Field::from(state[2]);

    for i in 0..64 {
        let a_limbs = a.limbs();
        let t1 = h + big_sigma1(e) + ch(e, f, g) + Field::from(K[i]) + w[i].packed;
        let t2 = big_sigma0(a) + maj(a_limbs, b, c);
        h = g.packed;
        g = f;
        f = e;
        e = Word::reduce::<3>(d + t1);
        d = c_packed;
        c = b;
        c_packed = b_packed;
        b = a_limbs;
        b_packed = a.packed;
        a = Word::reduce::<3>(t1 + t2);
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

fn add(x: u32, y: Field) -> u32 {
    // Safety: `reduce` returns a word below 2^32.
    unsafe_cast(Word::reduce::<1>(Field::from(x) + y).packed)
}
