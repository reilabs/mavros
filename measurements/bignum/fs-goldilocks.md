# Bignum and ECDSA measurements: fs-goldilocks

- Commit: `b0c9ff73` on `fs/replace-vendored-gadgets`
- Runner: test profile, native stages only
- Written by `scripts/measure-bignum.py`

## One ECDSA verification

- `std`: `std::ecdsa_*::verify_signature`, with the backend the stdlib selects
- `limbed`: `verify_ecdsa` on the 120-bit limbs of `vendor/bignum.nr`
- `wide`: `verify_ecdsa` on the `u256` elements of `vendor/bignum_wide.nr`

| Curve     | Backend | Field      | Native stages |    Rows | Columns | Bytecode |
| --------- | ------- | ---------- | ------------- | ------: | ------: | -------: |
| secp256k1 | std     | bn254      | ok            |  342264 |  619670 |   709552 |
| secp256k1 | std     | goldilocks | ok            | 1657631 | 1862667 |  7023352 |
| secp256k1 | limbed  | bn254      | ok            |  342264 |  619670 |   705368 |
| secp256k1 | wide    | bn254      | ok            |  488052 |  831538 |  1244704 |
| secp256k1 | wide    | goldilocks | ok            | 1657631 | 1862667 |  7022680 |
| secp256r1 | std     | bn254      | ok            |  342264 |  619670 |   709552 |
| secp256r1 | std     | goldilocks | ok            | 1657631 | 1862667 |  6981768 |
| secp256r1 | limbed  | bn254      | ok            |  342264 |  619670 |   705368 |
| secp256r1 | wide    | bn254      | ok            |  488052 |  831538 |  1245168 |
| secp256r1 | wide    | goldilocks | ok            | 1657631 | 1862667 |  6981096 |

## One field operation

A chain of operations on secp256k1's base field, at 1000 and 1200 of them. One operation costs the
difference divided by 200.

- `mul`: `x = x * b`
- `chk`: a hinted product pinned by `evaluate_quadratic_expression`, as the curve gadgets do
- `add`: `x = x + b`
- `sub`: `x = x - b`

| Operation | Backend | Field      | Native stages | Rows at 1000 | Rows at 1200 | Rows each | Columns each |
| --------- | ------- | ---------- | ------------- | -----------: | -----------: | --------: | -----------: |
| mul       | limbed  | bn254      | ok            |       207308 |       245057 |     188.7 |        328.5 |
| mul       | wide    | bn254      | ok            |       169367 |       199506 |     150.7 |        269.4 |
| mul       | wide    | goldilocks | ok            |       700649 |       800649 |     500.0 |        592.0 |
| chk       | limbed  | bn254      | ok            |       227857 |       266657 |     194.0 |        350.0 |
| chk       | wide    | bn254      | ok            |       287527 |       341244 |     268.6 |        462.2 |
| chk       | wide    | goldilocks | ok            |       994745 |      1153545 |     794.0 |        892.0 |
| add       | wide    | bn254      | ok            |       101378 |       118978 |      88.0 |        150.0 |
| add       | wide    | goldilocks | ok            |       412408 |       491808 |     397.0 |        471.0 |
| sub       | wide    | bn254      | ok            |       127378 |       150178 |     114.0 |        193.0 |
| sub       | wide    | goldilocks | ok            |       514649 |       577449 |     314.0 |        338.0 |

## One curve addition step

A chain of incomplete additions on secp256k1, at 330 and 405 of them. One step costs the difference
divided by 75.

- `gadget`: `incomplete_add_with_hint` of `vendor/bigcurve.nr`: three hinted values, three checks
- `operators`: only the slope hinted, `x3` and `y3` from the type's `*` and `-`
- `fused`: the same on raw `u256` with products as `((a as u512) * (b as u512)) % p`

| Step      | Backend | Field      | Native stages | Rows at 330 | Rows at 405 | Rows each | Columns each |
| --------- | ------- | ---------- | ------------- | ----------: | ----------: | --------: | -----------: |
| gadget    | limbed  | bn254      | ok            |      263844 |      315969 |     695.0 |       1246.0 |
| gadget    | wide    | bn254      | ok            |      384142 |      456142 |     960.0 |       1568.0 |
| gadget    | wide    | goldilocks | ok            |     1283439 |     1528614 |    3269.0 |       3562.0 |
| operators | wide    | bn254      | ok            |      442887 |      528237 |    1138.0 |       1854.0 |
| operators | wide    | goldilocks | ok            |     1524573 |     1824573 |    4000.0 |       4434.0 |
| fused     | u256    | bn254      | ok            |      368605 |      437080 |     913.0 |       1530.0 |
| fused     | u256    | goldilocks | ok            |     1276651 |     1520326 |    3249.0 |       3644.0 |

## Timings of the ECDSA programs

Seconds, the least of 3 runs, and the peak resident memory. These vary between runs of one state by
a quarter or so, unlike everything above.

| Curve     | Backend | Field      | Compile | Witgen |   AD | Peak MiB |
| --------- | ------- | ---------- | ------: | -----: | ---: | -------: |
| secp256k1 | std     | bn254      |    3.75 |   0.29 | 0.22 |      510 |
| secp256k1 | std     | goldilocks |   13.86 |   0.41 | 1.63 |     1377 |
| secp256k1 | limbed  | bn254      |    3.65 |   0.37 | 0.25 |      512 |
| secp256k1 | wide    | bn254      |    2.86 |   0.19 | 0.39 |      684 |
| secp256k1 | wide    | goldilocks |   13.30 |   0.41 | 1.30 |     1361 |
| secp256r1 | std     | bn254      |    3.42 |   0.32 | 0.20 |      510 |
| secp256r1 | std     | goldilocks |   13.84 |   0.40 | 1.44 |     1370 |
| secp256r1 | limbed  | bn254      |    3.43 |   0.31 | 0.22 |      510 |
| secp256r1 | wide    | bn254      |    3.09 |   0.20 | 0.51 |      681 |
| secp256r1 | wide    | goldilocks |   14.00 |   0.35 | 1.43 |     1359 |
