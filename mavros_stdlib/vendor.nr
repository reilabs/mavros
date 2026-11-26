// The `BigNum` trait and the curve gadgets hold on every field. The vendored fields of `bignum`
// and their curves in `bigcurve::curves` use 120-bit limbs and products up to 246 bits in one
// Field, so those are gated inside the two modules.
pub mod bignum;
pub mod bigcurve;
// The same fields and curves on native wide integers, for every field.
pub mod bignum_wide;
