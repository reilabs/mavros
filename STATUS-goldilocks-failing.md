| Test | Compiled | R1CS | Rows | Cols | Bytecode Size | VM Debug Sidecar Size | WASM Size | WASM Debug Sidecar Size | Compile | Witgen Run VM | Witgen Correct | Witgen No Leak | AD Run VM | AD Correct | AD No Leak | WASM Compile | Witgen WASM Run | Witgen WASM Correct | Witgen WASM No Leak | AD WASM Run | AD WASM Correct | AD WASM No Leak | Field |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noir_tests/bigint_arithmetic | ✅ | ✅ | 9396 | 11545 | 2216096 | 80311 | 3366479 | 3711003 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ➖ | ➖ | ❌ | ➖ | ➖ | goldilocks |
| noir_tests/derive_pedersen_generators | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/derive_pedersen_generators_uncached | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/ecdsa_secp256k1_constrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/ecdsa_secp256k1_noncanonical_x_constrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/ecdsa_secp256k1_unconstrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/ecdsa_secp256r1_constrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/ecdsa_secp256r1_noncanonical_x_constrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/ecdsa_secp256r1_unconstrained | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/embedded_curve_add | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/embedded_curve_add_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/field_lt | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/multi_scalar_mul_unconstrained | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir_tests/passport_03_check_dg1_hash_within_sod | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/passport_04_check_sod_integrity | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/passport_05_check_dsc_signature | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/passport_07_check_csc_signature | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/passport_08_complete_age_check | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/power | ✅ | ✅ | 1000250 | 1000332 | 7536 | 7169 | 27607 | 269658 | ✅ | ❌ | ➖ | ➖ | ✅ | ✅ | ✅ | ✅ | ❌ | ➖ | ➖ | ✅ | ✅ | ✅ | goldilocks |
| noir_tests/replace_poseidon | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/sha256_var | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_tests/to_bits_roundtrip | ✅ | ✅ | 1595 | 846 | 105360 | 34194 | 129676 | 378614 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir_tests/unconstrained_sqrt | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir_failure_tests/derive_pedersen_generators_dynamic | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/bench_2_to_17 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/brillig_cow_regression | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/brillig_pedersen | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_composite_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/databus_two_calldata_simple | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_inputs | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_invalid_pub_key_in_inactive_branch | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256k1_msg_equals_order | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_3x | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_high_s | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_inputs | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/ecdsa_secp256r1_invalid_pub_key_in_inactive_branch | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/embedded_curve_ops | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/field_attribute | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/import | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/inline_decompose_hint_brillig_call | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/merkle_insert | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/modulus | ✅ | ❌ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/multi_scalar_mul | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/no_predicates_numeric_generic_poseidon | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/pedersen_check | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_commitment | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/pedersen_hash | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/poseidon_bn254_hash_width_3 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/poseidonsponge_x5_254 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_10180 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_11659 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_12034 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5045 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_5252 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_5615 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_7128 | ✅ | ✅ | 472 | 518 | 35456 | 31305 | 47533 | 293840 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/regression_7143 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7612 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_7744 | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_8519 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_8755 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_9208 | ❌ | ✅ | 277 | 298 | 24344 | 17951 | 40444 | 284939 | ✅ | ❌ | ➖ | ➖ | ➖ | ➖ | ➖ | ✅ | ❌ | ➖ | ➖ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/regression_9303 | ✅ | ✅ | 277 | 358 | 9760 | 12076 | 27283 | 270824 | ✅ | ❌ | N/A | N/A | N/A | N/A | N/A | ✅ | ❌ | N/A | N/A | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/regression_9888 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_brillig_const_fold_self_dedup | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_claude_1124 | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/regression_field_div_truncate | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_struct_array_conditional | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/regression_unused_nested_array_get | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/simple_shield | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/strings | Pedersen uses the embedded Grumpkin curve, BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_success/to_be_bytes | ✅ | ✅ | 277 | 299 | 28024 | 21672 | 43997 | 288965 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/to_bytes_consistent | ✅ | ✅ | 267 | 260 | 21744 | 20213 | 38031 | 282851 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/to_bytes_integration | ✅ | ❌ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/to_le_bytes | ✅ | ✅ | 281 | 300 | 27664 | 23480 | 40468 | 286016 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/uhashmap | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/unrolling_regression_8333 | ✅ | ✅ | 64 | 65 | 6480 | 7592 | 24156 | 265887 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_success/unsafe_range_constraint | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_success/vectors | ✅ | ✅ | 3716 | 4322 | 362376 | 206256 | 441413 | 744833 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_failure/msm_infinity_scalar_out_of_range | embedded Grumpkin curve is BN254-only | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |
| noir/test_programs/execution_failure/regression_7128 | ✅ | ✅ | 667 | 711 | 49672 | 42018 | 58744 | 306853 | ✅ | ✅ | N/A | N/A | N/A | N/A | N/A | ✅ | ✅ | N/A | N/A | ✅ | ✅ | ✅ | goldilocks |
| noir/test_programs/execution_failure/regression_8233 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | ➖ | ➖ | N/A | N/A | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_failure/regression_9266 | ❌ | ➖ | - | - | - | - | - | - | ➖ | ➖ | N/A | N/A | N/A | N/A | N/A | ➖ | ➖ | N/A | N/A | ➖ | ➖ | ➖ | goldilocks |
| noir/test_programs/execution_failure/regression_databus_out_of_bounds | ✅ | N/A | - | - | - | - | - | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | goldilocks |

Success rates count passed or not-applicable stages; ignored tests are excluded.

- **goldilocks success rate: 47.8%** (680/1424 stages)
