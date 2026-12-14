// A constrained bit decomposition into more bits than a field element holds is unsatisfiable, on
// every field.
fn main(x: u8) {
    let bits: [bool; 256] = (x as Field).to_le_bits();
    assert(!bits[255]);
}
