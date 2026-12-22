use crate::mavros::vendor::bigcurve::{BigCurve, ScalarField};
use crate::mavros::vendor::bignum::{BigNum, UnreducedFrom};
use crate::mavros::vendor::bignum::bignum::conditional_select;

/// The slices of a 256-bit scalar: `MOD_BITS / 4 + 1`, as `ScalarField::from_bignum` takes them.
/// The curve parameters must satisfy
/// offset_generator_final = offset_generator * 2^(4 * (SCALAR_SLICES - 1)).
global SCALAR_SLICES: u32 = 256 / 4 + 1;

fn verify<Fq, Fr, Curve>(
    public_key_x: Fq,
    public_key_y: Fq,
    message_digest: Fr,
    r: Fr,
    s: Fr,
) -> bool
where
    Fq: BigNum<MOD_BITS = 256>,
    Fr: BigNum<MOD_BITS = 256>,
    Fr: crate::cmp::Ord,
    Fr: UnreducedFrom<Fq>,
    Curve: BigCurve<Fq>,
{
    let w = unsafe { s.__invmod() };
    assert(s * w == Fr::one());
    let u_1: ScalarField<SCALAR_SLICES> = ScalarField::from_bignum(message_digest * w);
    let u_2: ScalarField<SCALAR_SLICES> = ScalarField::from_bignum(r * w);

    // The caller validates and sanitizes the coordinates before entering the verifier.
    let public_key = Curve::from_coordinates_unsafe(public_key_x, public_key_y, false);
    let result = Curve::evaluate_linear_expression(
        [Curve::one(), public_key],
        [u_1, u_2],
        [],
    );

    // The x-coordinate is a hint held only modulo the base field's modulus `p`. Without this check a
    // prover could supply `x + p`, which fails the comparison below for a valid signature.
    result.x().validate_in_field();

    // An x-coordinate in `[n, p)` is refused, though SEC 1 reduces it modulo the curve order `n`
    // first, as ACVM does since Noir #14109: no signer holding the key can produce such a
    // signature. Merely comparing `x` with `r` as an Fr would reduce it and accept those.
    let result_x = Fr::unreduced_from(result.x());
    (result_x < Fr::modulus()) & (result_x == r)
}

/// Shared ECDSA verification flow for the secp256k1 and secp256r1 replacements.
pub fn verify_ecdsa<Fq, Fr, Curve>(
    public_key_x: Fq,
    public_key_y: Fq,
    message_digest: Fr,
    r: Fr,
    s: Fr,
    predicate: bool,
    curve_b: Fq,
    half_order: Fr,
    safe_public_key_x: Fq,
    safe_public_key_y: Fq,
    safe_message_digest: Fr,
    safe_r: Fr,
    safe_s: Fr,
) -> bool
where
    Fq: BigNum<MOD_BITS = 256>,
    Fq: crate::cmp::Ord,
    Fr: BigNum<MOD_BITS = 256>,
    Fr: crate::cmp::Ord,
    // The scalar field takes a base-field element's integer: both are 256 bits wide.
    Fr: UnreducedFrom<Fq>,
    Curve: BigCurve<Fq>,
{
    // BigNum arithmetic may assume canonical operands. Check the untrusted coordinates first and
    // use a known curve point for the curve equation when either coordinate is out of range. The
    // range bit is retained in `point_valid`, so sanitizing cannot make an invalid key valid.
    let point_in_range =
        (public_key_x < Fq::modulus()) & (public_key_y < Fq::modulus());
    let checked_public_key_x =
        conditional_select(public_key_x, safe_public_key_x, point_in_range);
    let checked_public_key_y =
        conditional_select(public_key_y, safe_public_key_y, point_in_range);
    let point_on_curve = checked_public_key_y * checked_public_key_y
        == (checked_public_key_x * checked_public_key_x + Curve::a())
                * checked_public_key_x
            + curve_b;
    let point_valid = point_in_range & point_on_curve;

    let signature_valid = (r != Fr::zero())
        & (r < Fr::modulus())
        & (s != Fr::zero())
        & (s <= half_order);
    let inputs_valid = predicate & point_valid & signature_valid;

    // The bignum and curve gadgets assert on malformed inputs. Substitute one known-good vector
    // before entering them, and mask that vector's result afterwards.
    let public_key_x = conditional_select(public_key_x, safe_public_key_x, inputs_valid);
    let public_key_y = conditional_select(public_key_y, safe_public_key_y, inputs_valid);
    let message_digest = conditional_select(message_digest, safe_message_digest, inputs_valid);
    let r = conditional_select(r, safe_r, inputs_valid);
    let s = conditional_select(s, safe_s, inputs_valid);
    let verified = verify::<Fq, Fr, Curve>(public_key_x, public_key_y, message_digest, r, s);

    // ACVM treats a disabled black-box call as successful, irrespective of its input values.
    !predicate | (inputs_valid & verified)
}
