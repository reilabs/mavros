// array SROA: a fixed-size array touched only at constant indices (ArraySet at
// index 0, ArrayGet at index 2, reads at 0 and 1) is a "Split" flow-group and
// should be peeled into one SSA value per cell, eliminating all array ops.
fn main(a: u8, b: u8, c: u8, expected: pub u8) {
    let a = Field::from(a);
    let b = Field::from(b);
    let c = Field::from(c);
    let expected = Field::from(expected);

    let mut arr = [a, b, c];
    arr[0] = arr[2] + 1;
    assert_eq(arr[0] + arr[1], expected);
}
