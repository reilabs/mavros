| Test | Compiled | R1CS | Rows | Cols | Bytecode Size | VM Debug Sidecar Size | WASM Size | WASM Debug Sidecar Size | Compile | Witgen Run VM | Witgen Correct | Witgen No Leak | AD Run VM | AD Correct | AD No Leak | WASM Compile | Witgen WASM Run | Witgen WASM Correct | Witgen WASM No Leak | AD WASM Run | AD WASM Correct | AD WASM No Leak | Field |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noir_tests/bigint_arithmetic | ✅ | ✅ | 9396 | 11545 | 2216096 | 80311 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/derive_pedersen_generators | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/derive_pedersen_generators_uncached | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_constrained | ✅ | ✅ | 2238690 | 2434599 | 8231160 | 507278 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_noncanonical_x_constrained | ✅ | ✅ | 2238690 | 2434599 | 8231384 | 506927 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_unconstrained | ✅ | ✅ | 1011 | 1348 | 15768 | 6381 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_constrained | ✅ | ✅ | 2234798 | 2429527 | 8134984 | 508402 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_noncanonical_x_constrained | ✅ | ✅ | 2234798 | 2429527 | 8135208 | 509407 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256r1_unconstrained | ✅ | ✅ | 1011 | 1348 | 15768 | 6381 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/embedded_curve_add | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/embedded_curve_add_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/field_lt | ✅ | ✅ | 16 | 17 | 4360 | 2695 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/multi_scalar_mul_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_03_check_dg1_hash_within_sod | ✅ | ✅ | 584654 | 749845 | 355200 | 203524 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_04_check_sod_integrity | ✅ | ✅ | 894702 | 1144309 | 349896 | 202880 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_05_check_dsc_signature | ✅ | ✅ | 1090652 | 1361208 | 854400 | 312577 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_07_check_csc_signature | ✅ | ✅ | 3533115 | 4406774 | 1177480 | 313059 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_08_complete_age_check | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/power | ✅ | ✅ | 1000250 | 1000332 | 7536 | 7169 | - | - | ✅ | ❌ | ➖ | ➖ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/replace_poseidon | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/sha256_var | ✅ | ✅ | 4759023 | 6000795 | 202432 | 131352 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/to_bits_roundtrip | ✅ | ✅ | 1595 | 846 | 105360 | 34194 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/unconstrained_sqrt | ✅ | ✅ | 9 | 10 | 5784 | 5002 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_failure_tests/derive_pedersen_generators_dynamic | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/bench_2_to_17 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/brillig_cow_regression | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/brillig_pedersen | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_composite_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata_simple | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1 | ✅ | ✅ | 2238690 | 2434599 | 8231160 | 507283 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_inputs | ✅ | ✅ | 23552777 | 24788650 | 8239216 | 509030 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_pub_key_in_inactive_branch | ✅ | ✅ | 2733081 | 2932328 | 8729240 | 571089 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_msg_equals_order | ✅ | ✅ | 2238690 | 2434599 | 8231384 | 506937 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1 | ✅ | ✅ | 2234798 | 2429527 | 8134984 | 508407 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_3x | ✅ | ✅ | 8011319 | 8463628 | 8144952 | 518909 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_high_s | ✅ | ✅ | 2238350 | 2433207 | 8258440 | 527786 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_inputs | ✅ | ✅ | 10593948 | 11175081 | 8143040 | 510982 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_pub_key_in_inactive_branch | ✅ | ✅ | 2729204 | 2927272 | 8635200 | 570453 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/embedded_curve_ops | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/field_attribute | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/import | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/inline_decompose_hint_brillig_call | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/merkle_insert | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/modulus | ✅ | ❌ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/no_predicates_numeric_generic_poseidon | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_check | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_commitment | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_hash | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/poseidon_bn254_hash_width_3 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/poseidonsponge_x5_254 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_10180 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_11659 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_12034 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5045 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5252 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5615 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7128 | ✅ | ✅ | 472 | 518 | 35456 | 31305 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7143 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7612 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7744 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_8519 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_8755 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9208 | ❌ | ✅ | 277 | 298 | 24344 | 17951 | - | - | ✅ | ❌ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9303 | ✅ | ✅ | 277 | 358 | 9760 | 12076 | - | - | ✅ | ❌ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_9888 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_brillig_const_fold_self_dedup | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_claude_1124 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_field_div_truncate | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_struct_array_conditional | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_unused_nested_array_get | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/simple_shield | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/strings | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_be_bytes | ✅ | ✅ | 277 | 299 | 28024 | 21672 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_bytes_consistent | ✅ | ✅ | 267 | 260 | 21744 | 20213 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_bytes_integration | ✅ | ❌ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_le_bytes | ✅ | ✅ | 281 | 300 | 27664 | 23480 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/uhashmap | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/unrolling_regression_8333 | ✅ | ✅ | 64 | 65 | 6480 | 7592 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/unsafe_range_constraint | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/vectors | ✅ | ✅ | 3716 | 4322 | 362376 | 206256 | - | - | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/msm_infinity_scalar_out_of_range | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_7128 | ✅ | ✅ | 667 | 711 | 49672 | 42018 | - | - | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_8233 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_9266 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_databus_out_of_bounds | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |

Success rates count passed or not-applicable stages; ignored tests are excluded.

- **goldilocks success rate: 84.9%** (1209/1424 stages)
