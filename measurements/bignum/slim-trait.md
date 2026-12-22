# Bignum and ECDSA measurements: slim-trait

- Commit: `91121874` on `fs/replace-vendored-gadgets`
- Tracked files with uncommitted changes: 8
  - `avros_stdlib/README.md`
  - `mavros_stdlib/vendor/bigcurve.nr`
  - `mavros_stdlib/vendor/bignum.nr`
  - `mavros_stdlib/vendor/bignum_wide.nr`
  - `noir_tests/passport_05_check_dsc_signature/vendor/noir-bignum/src/lib.nr`
  - `noir_tests/passport_05_check_dsc_signature/vendor/noir-bignum/src/small_limbs.nr`
  - `noir_tests/passport_07_check_csc_signature/vendor/noir-bignum/src/lib.nr`
  - `noir_tests/passport_07_check_csc_signature/vendor/noir-bignum/src/small_limbs.nr`
- Runner: test profile, native stages only
- Written by `scripts/measure-bignum.py`

## One ECDSA verification

- `std`: `std::ecdsa_*::verify_signature`
- `wide`: the same wrapper as a program of its own, calling `verify_ecdsa` on the `u256` elements of
  `vendor/bignum_wide.nr`

| Curve     | Backend | Field      | Native stages |   Rows | Columns | Bytecode |
| --------- | ------- | ---------- | ------------- | -----: | ------: | -------: |
| secp256k1 | std     | bn254      | ok            | 113229 |  204034 |  1022832 |
| secp256k1 | std     | bls12_381  | ok            | 113229 |  204034 |  1022832 |
| secp256k1 | std     | goldilocks | ok            | 539305 |  636681 |  2969776 |
| secp256k1 | wide    | bn254      | ok            | 113229 |  204034 |  1022160 |
| secp256k1 | wide    | bls12_381  | ok            | 113229 |  204034 |  1022160 |
| secp256k1 | wide    | goldilocks | ok            | 539305 |  636681 |  2969104 |
| secp256r1 | std     | bn254      | ok            | 113229 |  204034 |  1023040 |
| secp256r1 | std     | bls12_381  | ok            | 113229 |  204034 |  1023040 |
| secp256r1 | std     | goldilocks | ok            | 539305 |  636681 |  2960440 |
| secp256r1 | wide    | bn254      | ok            | 113229 |  204034 |  1022368 |
| secp256r1 | wide    | bls12_381  | ok            | 113229 |  204034 |  1022368 |
| secp256r1 | wide    | goldilocks | ok            | 539305 |  636681 |  2959768 |

## One field operation

A chain of operations on secp256k1's base field, at 1000 and 1200 of them. One operation costs the
difference divided by 200.

- `mul`: `x = x * b`
- `chk`: a hinted product pinned by `evaluate_quadratic_expression`, as the curve gadgets do
- `add`: `x = x + b`
- `sub`: `x = x - b`

| Operation | Backend | Field      | Native stages | Rows at 1000 | Rows at 1200 | Rows each | Columns each |
| --------- | ------- | ---------- | ------------- | -----------: | -----------: | --------: | -----------: |
| mul       | wide    | bn254      | ok            |       118186 |       139186 |     105.0 |        185.0 |
| mul       | wide    | bls12_381  | ok            |       118186 |       139186 |     105.0 |        185.0 |
| mul       | wide    | goldilocks | ok            |       500445 |       598245 |     489.0 |        591.0 |
| chk       | wide    | bn254      | ok            |        81186 |        94786 |      68.0 |        124.0 |
| chk       | wide    | bls12_381  | ok            |        81186 |        94786 |      68.0 |        124.0 |
| chk       | wide    | goldilocks | ok            |       373469 |       446469 |     365.0 |        460.0 |
| add       | wide    | bn254      | ok            |       101194 |       118794 |      88.0 |        150.0 |
| add       | wide    | bls12_381  | ok            |       101194 |       118794 |      88.0 |        150.0 |
| add       | wide    | goldilocks | ok            |       411520 |       490920 |     397.0 |        471.0 |
| sub       | wide    | bn254      | ok            |       127194 |       149994 |     114.0 |        193.0 |
| sub       | wide    | bls12_381  | ok            |       127194 |       149994 |     114.0 |        193.0 |
| sub       | wide    | goldilocks | ok            |       514145 |       576945 |     314.0 |        338.0 |

## One curve addition step

A chain of incomplete additions on secp256k1, at 330 and 405 of them. One step costs the difference
divided by 75.

- `gadget`: `incomplete_add_with_hint` of `vendor/bigcurve.nr`: three hinted values, three checks
- `operators`: only the slope hinted, `x3` and `y3` from the type's `*` and `-`
- `fused`: the same on raw `u256` with products as `((a as u512) * (b as u512)) % p`

| Step      | Backend | Field      | Native stages | Rows at 330 | Rows at 405 | Rows each | Columns each |
| --------- | ------- | ---------- | ------------- | ----------: | ----------: | --------: | -----------: |
| gadget    | wide    | bn254      | ok            |       83043 |       98718 |     209.0 |        376.0 |
| gadget    | wide    | bls12_381  | ok            |       83043 |       98718 |     209.0 |        376.0 |
| gadget    | wide    | goldilocks | ok            |      501822 |      543632 |     557.5 |        320.1 |
| operators | wide    | bn254      | ok            |      374941 |      444916 |     933.0 |       1520.0 |
| operators | wide    | bls12_381  | ok            |      374941 |      444916 |     933.0 |       1520.0 |
| operators | wide    | goldilocks | ok            |     1370310 |     1635435 |    3535.0 |       3855.0 |
| fused     | u256    | bn254      | ok            |      326729 |      385754 |     787.0 |       1299.0 |
| fused     | u256    | bls12_381  | ok            |      326729 |      385754 |     787.0 |       1299.0 |
| fused     | u256    | goldilocks | ok            |     1122388 |     1331188 |    2784.0 |       3065.0 |

## Timings of the ECDSA programs

Seconds, the least of 3 runs, and the peak resident memory. These vary between runs of one state by
a quarter or so, unlike everything above.

| Curve     | Backend | Field      | Compile | Witgen |   AD | Peak MiB |
| --------- | ------- | ---------- | ------: | -----: | ---: | -------: |
| secp256k1 | std     | bn254      |    2.38 |   0.15 | 0.16 |      259 |
| secp256k1 | std     | bls12_381  |    2.34 |   0.15 | 0.16 |      258 |
| secp256k1 | std     | goldilocks |    8.54 |   0.74 | 1.37 |      686 |
| secp256k1 | wide    | bn254      |    2.24 |   0.14 | 0.16 |      261 |
| secp256k1 | wide    | bls12_381  |    2.26 |   0.15 | 0.16 |      261 |
| secp256k1 | wide    | goldilocks |    8.61 |   0.68 | 1.36 |      685 |
| secp256r1 | std     | bn254      |    2.29 |   0.15 | 0.16 |      259 |
| secp256r1 | std     | bls12_381  |    2.37 |   0.15 | 0.16 |      261 |
| secp256r1 | std     | goldilocks |    8.77 |   0.78 | 1.26 |      686 |
| secp256r1 | wide    | bn254      |    2.39 |   0.15 | 0.16 |      259 |
| secp256r1 | wide    | bls12_381  |    2.29 |   0.15 | 0.16 |      257 |
| secp256r1 | wide    | goldilocks |    8.56 |   0.65 | 1.21 |      689 |
