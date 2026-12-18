# Mavros Standard Library for Noir

Contains additional black-box functionality, implemented in Noir, to support Mavros-specific
operations.

The injected library compiles under every supported field. AES is shared. SHA-256 uses packed spread
arithmetic on BN254 and ordinary wrapping integer arithmetic on every other field. The portable
BLAKE implementation also keeps its carries in integers, avoiding native-field bit decomposition.

The curve gadgets of `vendor/bigcurve.nr` work over any implementation of the `BigNum` trait, of
which there are two. The vendored fields of `vendor/bignum.nr` hold 120-bit limbs in a `Field` and
accumulate up to 246 bits there. Their bounds are derived for BN254 alone, so they and their curves
are gated to it, although BLS12-381 is wide enough too. The fields of `vendor/bignum_wide.nr` hold
one native wide integer, and compile on every field. They check a curve step's congruences in one
identity over the limbs the compiler holds that integer in, which `bignum_wide::layout` names for
each field: 64-bit ones on BN254 and BLS12-381, 16-bit ones on Goldilocks. The ECDSA replacements
use the vendored fields on BN254 and the wide ones on every other field.

The embedded-curve and Poseidon2 implementations are field-gated too, and calls to them on any other
field produce unresolved-item compile-time errors. Porting those requires suitable parameters,
because their BN254 constants reduced modulo another field would lose their meaning.

[Issue #435](https://github.com/reilabs/mavros/issues/435) tracks replacing the vendored bignum and
curve gadgets with native wide integers and portable implementations.
