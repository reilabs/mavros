# Mavros Standard Library for Noir

Contains additional black-box functionality, implemented in Noir, to support Mavros-specific
operations.

The injected library compiles under every supported field. AES is shared. SHA-256 uses packed spread
arithmetic on BN254 and ordinary wrapping integer arithmetic on every other field. The portable
BLAKE implementation also keeps its carries in integers, avoiding native-field bit decomposition.

The curve gadgets of `vendor/bigcurve.nr` work over any implementation of the `BigNum` trait of
`vendor/bignum.nr`. The ECDSA replacements use the fields of `vendor/bignum_wide.nr` on every field.
Those hold one native wide integer, and check a curve step's congruences in one identity over the
limbs the compiler holds that integer in, which `bignum_wide::layout` names for each field: 64-bit
ones on BN254 and BLS12-381, 16-bit ones on Goldilocks. The identity, `fns::assert_quadratic_zero`,
is not tied to them: it takes integers of any number of limbs, at a limb width its caller picks, and
a modulus that may be witnessed. `fns::modular_product` is a product reduced through it, which the
RSA of the passport tests uses off BN254.

The embedded-curve and Poseidon2 implementations are field-gated too, and calls to them on any other
field produce unresolved-item compile-time errors. Porting those requires suitable parameters,
because their BN254 constants reduced modulo another field would lose their meaning.

[Issue #435](https://github.com/reilabs/mavros/issues/435) tracks replacing the vendored curve
gadgets with portable implementations.
