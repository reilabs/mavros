// One function specialized under two different constant signatures.
//
// The specializer tries both candidates on the original `shl_pow`, then gives it one dispatcher
// that tests each signature in turn and calls the matching specialized body. Both are accepted
// only if each set of twelve calls is profitable on its own. The asserts in `main` then check
// that each call reaches a body that computes the right shift.
//
// `shl_pow` is copied from `specialized_shl_wrap`, whose header explains why twelve calls to it
// are profitable enough to specialize. The calls differ in their witness argument so that CSE does
// not merge them.

fn shl_pow(w: Field, v: u8, n: u8) -> u8 {
    let s = v << n;

    let b: [bool; 32] = Field::from(s).to_le_bits();
    let mut r: Field = 1;
    for i in 1..33 {
        r *= r;
        r = (b[32 - i] as Field) * (r * w) + (1 - b[32 - i] as Field) * r;
    }
    assert(r != 0);

    s
}

fn main(w: u8) {
    let w = Field::from(w);

    let mut acc = w;
    for _ in 0..12 {
        acc = acc + w;
        assert(shl_pow(acc, 200, 1) == 144);
    }
    for _ in 0..12 {
        acc = acc + w;
        assert(shl_pow(acc, 100, 1) == 200);
    }
}
