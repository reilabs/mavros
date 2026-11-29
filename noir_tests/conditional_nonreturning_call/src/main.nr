// Known gap: return reachability accepts this because one path returns.
// Keep the non-returning path inactive during execution.
unconstrained fn spin() { spin(); }
fn main(x: u8) {
    let x = Field::from(x);
    if x == 0 {
        unsafe {
            spin();
        }
    }
    assert(x != 5);
}
