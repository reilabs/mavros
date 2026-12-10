// `guarded_dead_division_by_witness_zero_fails` on field elements.
//
// A guarded field division has no zero check in its lowering, so it is given one beside it as an
// assertion under the same guard, which no cleanup deletes however dead the division is.
fn main(a: u8, b: u8, c: u8, w: bool) {
    let a = Field::from(a);
    let b = Field::from(b);
    let c = Field::from(c);

    if w {
        let _ = a / b / c / c / c / c / c / c;
    }
}
