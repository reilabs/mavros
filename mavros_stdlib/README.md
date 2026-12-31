# Mavros Standard Library for Noir

Contains additional black-box functionality, implemented in Noir, to support Mavros-specific
operations.

The injected library compiles under every supported field. AES is shared. SHA-256 uses packed spread
arithmetic on BN254 and integer arithmetic on the bits of each word on every other field. The
portable BLAKE implementation also keeps its carries in integers, avoiding native-field bit
decomposition.

The vendored bignum and curve gadgets require BN254's field headroom and are field-gated, along with
the embedded-curve and Poseidon2 implementations. Calls to ECDSA or Poseidon2 on any other field
produce unresolved-item compile-time errors. Porting those algorithms requires suitable limb layouts
or parameters, because their BN254 constants reduced modulo another field would lose their meaning.

[Issue #435](https://github.com/reilabs/mavros/issues/435) tracks replacing the vendored bignum and
curve gadgets with native wide integers and portable implementations.
