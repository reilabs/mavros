# Bignum and ECDSA measurements: fs-goldilocks+pr469

- Commit: `b0c9ff73` on `fs/replace-vendored-gadgets`
- Merged in, uncommitted: `1a99d8d3` (`origin/mod-mul-lowering`)
- Runner: test profile, native stages only
- Written by `scripts/measure-bignum.py`

## One ECDSA verification

- `std`: `std::ecdsa_*::verify_signature`, with the backend the stdlib selects
- `limbed`: `verify_ecdsa` on the 120-bit limbs of `vendor/bignum.nr`
- `wide`: `verify_ecdsa` on the `u256` elements of `vendor/bignum_wide.nr`

| Curve     | Backend | Field      | Native stages |    Rows | Columns | Bytecode |
| --------- | ------- | ---------- | ------------- | ------: | ------: | -------: |
| secp256k1 | std     | bn254      | ok            |  342264 |  619670 |   707200 |
| secp256k1 | std     | goldilocks | ok            | 1654771 | 1859579 |  3699640 |
| secp256k1 | limbed  | bn254      | ok            |  342264 |  619670 |   703016 |
| secp256k1 | wide    | bn254      | ok            |  487210 |  830126 |  1109832 |
| secp256k1 | wide    | goldilocks | ok            | 1654771 | 1859579 |  3698968 |
| secp256r1 | std     | bn254      | ok            |  342264 |  619670 |   707200 |
| secp256r1 | std     | goldilocks | ok            | 1654771 | 1859579 |  3686952 |
| secp256r1 | limbed  | bn254      | ok            |  342264 |  619670 |   703016 |
| secp256r1 | wide    | bn254      | ok            |  487210 |  830126 |  1110000 |
| secp256r1 | wide    | goldilocks | ok            | 1654771 | 1859579 |  3686280 |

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
| mul       | wide    | bn254      | ok            |       118186 |       139186 |     105.0 |        185.0 |
| mul       | wide    | goldilocks | ok            |       500445 |       598245 |     489.0 |        591.0 |
| chk       | limbed  | bn254      | ok            |       227857 |       266657 |     194.0 |        350.0 |
| chk       | wide    | bn254      | ok            |       287343 |       341092 |     268.7 |        462.5 |
| chk       | wide    | goldilocks | ok            |       994241 |      1153041 |     794.0 |        892.0 |
| add       | wide    | bn254      | ok            |       101194 |       118794 |      88.0 |        150.0 |
| add       | wide    | goldilocks | ok            |       411520 |       490920 |     397.0 |        471.0 |
| sub       | wide    | bn254      | ok            |       127194 |       149994 |     114.0 |        193.0 |
| sub       | wide    | goldilocks | ok            |       514145 |       576945 |     314.0 |        338.0 |

## One curve addition step

A chain of incomplete additions on secp256k1, at 330 and 405 of them. One step costs the difference
divided by 75.

- `gadget`: `incomplete_add_with_hint` of `vendor/bigcurve.nr`: three hinted values, three checks
- `operators`: only the slope hinted, `x3` and `y3` from the type's `*` and `-`
- `fused`: the same on raw `u256` with products as `((a as u512) * (b as u512)) % p`

| Step      | Backend | Field      | Native stages | Rows at 330 | Rows at 405 | Rows each | Columns each |
| --------- | ------- | ---------- | ------------- | ----------: | ----------: | --------: | -----------: |
| gadget    | limbed  | bn254      | ok            |      263844 |      315969 |     695.0 |       1246.0 |
| gadget    | wide    | bn254      | ok            |      383838 |      455838 |     960.0 |       1568.0 |
| gadget    | wide    | goldilocks | ok            |     1282431 |     1527606 |    3269.0 |       3562.0 |
| operators | wide    | bn254      | ok            |      401011 |      476911 |    1012.0 |       1623.0 |
| operators | wide    | goldilocks | ok            |     1370310 |     1635435 |    3535.0 |       3855.0 |
| fused     | u256    | bn254      | ok            |      326729 |      385754 |     787.0 |       1299.0 |
| fused     | u256    | goldilocks | ok            |     1122388 |     1331188 |    2784.0 |       3065.0 |

## Timings of the ECDSA programs

Seconds, the least of 3 runs, and the peak resident memory. These vary between runs of one state by
a quarter or so, unlike everything above.

| Curve     | Backend | Field      | Compile | Witgen |   AD | Peak MiB |
| --------- | ------- | ---------- | ------: | -----: | ---: | -------: |
| secp256k1 | std     | bn254      |    3.15 |   0.29 | 0.20 |      512 |
| secp256k1 | std     | goldilocks |    8.37 |   0.38 | 1.15 |     1318 |
| secp256k1 | limbed  | bn254      |    3.14 |   0.32 | 0.22 |      512 |
| secp256k1 | wide    | bn254      |    2.57 |   0.20 | 0.39 |      682 |
| secp256k1 | wide    | goldilocks |    8.69 |   0.41 | 1.42 |     1321 |
| secp256r1 | std     | bn254      |    3.18 |   0.32 | 0.20 |      511 |
| secp256r1 | std     | goldilocks |    9.32 |   0.48 | 1.52 |     1319 |
| secp256r1 | limbed  | bn254      |    3.18 |   0.31 | 0.21 |      512 |
| secp256r1 | wide    | bn254      |    2.67 |   0.18 | 0.42 |      682 |
| secp256r1 | wide    | goldilocks |    8.35 |   0.39 | 1.17 |     1314 |
