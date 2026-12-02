| Test | Compiled | R1CS | Rows | Cols | Bytecode Size | VM Debug Sidecar Size | WASM Size | WASM Debug Sidecar Size | Compile | Witgen Run VM | Witgen Correct | Witgen No Leak | AD Run VM | AD Correct | AD No Leak | WASM Compile | Witgen WASM Run | Witgen WASM Correct | Witgen WASM No Leak | AD WASM Run | AD WASM Correct | AD WASM No Leak | Field |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noir_tests/bigint_arithmetic | ✅ | ✅ | 9066 | 11159 | 1876672 | 78309 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/derive_pedersen_generators | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/derive_pedersen_generators_uncached | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_constrained | ✅ | ✅ | 1931320 | 2140028 | 7350248 | 505409 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_noncanonical_x_constrained | ✅ | ✅ | 1931320 | 2140028 | 7350472 | 505672 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_unconstrained | ✅ | ✅ | 1011 | 1348 | 15768 | 6381 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_constrained | ✅ | ✅ | 1931320 | 2140028 | 7308352 | 507259 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_noncanonical_x_constrained | ✅ | ✅ | 1931320 | 2140028 | 7308576 | 507525 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_unconstrained | ✅ | ✅ | 1011 | 1348 | 15768 | 6381 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/embedded_curve_add | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/embedded_curve_add_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/field_lt | ✅ | ✅ | 16 | 17 | 4360 | 2695 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/multi_scalar_mul_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_03_check_dg1_hash_within_sod | ✅ | ✅ | 584698 | 749897 | 364344 | 204520 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_04_check_sod_integrity | ✅ | ✅ | 894746 | 1144361 | 359040 | 204490 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_05_check_dsc_signature | ✅ | ✅ | 1093261 | 1365364 | 923320 | 314636 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_07_check_csc_signature | ✅ | ✅ | 3538284 | 4415026 | 1246400 | 313944 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_08_complete_age_check | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/power | ✅ | ✅ | 1000257 | 1000337 | 11048 | 9336 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/replace_poseidon | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/sha256_var | ✅ | ✅ | 4759688 | 6001495 | 207328 | 132360 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/to_bits_roundtrip | ✅ | ✅ | 1595 | 846 | 105360 | 34194 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/unconstrained_sqrt | ✅ | ✅ | 9 | 10 | 5784 | 5002 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_failure_tests/derive_pedersen_generators_dynamic | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/bench_2_to_17 | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/brillig_cow_regression | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/brillig_pedersen | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_composite_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata_simple | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1 | ✅ | ✅ | 1931320 | 2140028 | 7350248 | 505414 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_inputs | ✅ | ✅ | 20029402 | 21380018 | 7358304 | 507702 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_pub_key_in_inactive_branch | ✅ | ✅ | 2418235 | 2626813 | 7776712 | 568005 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_msg_equals_order | ✅ | ✅ | 1931320 | 2140028 | 7350472 | 505682 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1 | ✅ | ✅ | 1931320 | 2140028 | 7308352 | 507264 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_3x | ✅ | ✅ | 6852238 | 7346372 | 7318320 | 517280 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_high_s | ✅ | ✅ | 1934872 | 2143708 | 7431808 | 525451 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_inputs | ✅ | ✅ | 9048432 | 9685313 | 7316408 | 508336 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_pub_key_in_inactive_branch | ✅ | ✅ | 2418235 | 2626813 | 7736336 | 569227 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/embedded_curve_ops | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/field_attribute | ✅ | ✅ | 91 | 119 | 5544 | 2924 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/import | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/inline_decompose_hint_brillig_call | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/merkle_insert | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/modulus | ✅ | ✅ | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/no_predicates_numeric_generic_poseidon | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_check | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_commitment | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_hash | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/poseidon_bn254_hash_width_3 | Poseidon library is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/poseidonsponge_x5_254 | Poseidon library is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_10180 | ✅ | ✅ | 278 | 325 | 31128 | 11888 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_11659 | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_12034 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5045 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5252 | Poseidon library is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5615 | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7128 | ✅ | ✅ | 472 | 518 | 35456 | 31305 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7143 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7612 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7744 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_8519 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_8755 | ✅ | ✅ | 275 | 356 | 7296 | 8303 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9208 | ✅ | ✅ | 277 | 298 | 24464 | 18075 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9303 | ✅ | ✅ | 277 | 358 | 9816 | 12076 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9888 | ✅ | ✅ | 163 | 210 | 14720 | 7790 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_brillig_const_fold_self_dedup | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_claude_1124 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_field_div_truncate | ✅ | ✅ | 409 | 484 | 31960 | 23302 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_struct_array_conditional | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_unused_nested_array_get | ✅ | ✅ | 0 | 1 | 2584 | 3592 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/simple_shield | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/strings | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_be_bytes | ✅ | ✅ | 277 | 299 | 28024 | 21672 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_bytes_consistent | ✅ | ✅ | 267 | 260 | 21744 | 20213 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_bytes_integration | ✅ | ✅ | 1072 | 900 | 81296 | 47716 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_le_bytes | ✅ | ✅ | 281 | 300 | 27664 | 23480 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/uhashmap | Poseidon2 is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/unrolling_regression_8333 | ✅ | ✅ | 64 | 65 | 6480 | 7592 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/unsafe_range_constraint | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/vectors | ✅ | ✅ | 3716 | 4322 | 362376 | 206256 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/msm_infinity_scalar_out_of_range | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_7128 | ✅ | ✅ | 667 | 711 | 49672 | 42018 | - | - | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_8233 | ✅ | ✅ | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_9266 | ✅ | ✅ | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_databus_out_of_bounds | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |

Success rates count passed or not-applicable stages; ignored tests are excluded.

- **goldilocks success rate: 100.0%** (1424/1424 stages)
