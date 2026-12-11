//! The register of evaluators bound to this crate, and the relation each one must hold.

/// A test that holds an evaluator to its relation, as the file it lives in and its name.
#[derive(Clone, Copy, Debug)]
pub struct Conformance {
    /// Workspace-relative path of the file holding the test.
    pub path: &'static str,

    /// The test function's name.
    pub test: &'static str,
}

/// One evaluator, and everything that ties it to the model.
#[derive(Clone, Copy, Debug)]
pub struct Evaluator {
    /// Its short name, which is also its row's tag in `docs/int-semantics.md`'s register table.
    pub tag: &'static str,

    /// What it is, in a few words.
    pub what: &'static str,

    /// The relation it owes the model. Not equality in every case: a speculative folder may decline
    /// where a final one may not, and an abstract interpreter owes soundness rather than a value at
    /// all.
    pub relation: &'static str,

    /// Workspace-relative paths this evaluator lives in.
    ///
    /// These are the files the sweep in `tests/register.rs` exempts, so the list is not merely
    /// documentation: a file named here is one this crate has licensed to define an integer
    /// operation's answer, and every other file in the workspace is not.
    pub files: &'static [&'static str],

    /// The tests that hold it to [`Self::relation`]. Never empty: a relation nothing checks is a
    /// belief, and the register is meant to hold facts.
    pub conformance: &'static [Conformance],
}

/// Every evaluator that must conform, in pipeline order.
pub const EVALUATORS: &[Evaluator] = &[
    Evaluator {
        tag: "const-fold",
        what: "the SCCP lattice's constant folder",
        relation: "refinement: never a value the model does not give, and never a fold of an \
                   input the model rejects",
        files: &[
            "compiler/src/compiler/analysis/click_cooper/lattice.rs",
            "compiler/src/compiler/util.rs",
        ],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/analysis/click_cooper/lattice.rs",
                test: "folding_refines_the_reference_model",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/click_cooper/lattice.rs",
                test: "folding_refines_the_reference_model_at_wide_widths",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/click_cooper/lattice.rs",
                test: "the_field_casts_fold_to_the_reference_model_on_every_field",
            },
        ],
    },
    Evaluator {
        tag: "specializer",
        what: "the specializer's fold of a callee body against a call site",
        relation: "delegation: it evaluates no integer of its own, and routes every fold through \
                   `const-fold`",
        files: &["compiler/src/compiler/passes/specializer.rs"],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/analysis/click_cooper/lattice.rs",
                test: "folding_refines_the_reference_model",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/click_cooper/lattice.rs",
                test: "the_field_casts_fold_to_the_reference_model_on_every_field",
            },
        ],
    },
    Evaluator {
        tag: "r1cs-fold",
        what: "the R1CS symbolic executor",
        relation: "exact, and it may not decline: it runs after the guard IR, so `residue` is the \
                   obligation and an input the model leaves unspecified is an ICE",
        files: &[
            "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
            "compiler/src/compiler/util.rs",
        ],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "the_r1cs_fold_agrees_with_the_model",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "the_unspecified_inputs_are_exactly_the_divmod_ones",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "an_out_of_range_shift_amount_reduces_to_the_width",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "the_r1cs_fold_agrees_with_the_model_at_wide_widths",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "the_widest_type_folds_when_its_value_fits",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "an_answer_above_the_modulus_is_carried_as_its_pattern",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "an_integer_cast_reads_a_constant_at_its_target_width",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "a_spread_constant_agrees_with_the_model_past_one_host_limb",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/hlssa_to_r1cs.rs",
                test: "the_field_casts_agree_with_the_model_on_every_field",
            },
        ],
    },
    Evaluator {
        tag: "cost-model",
        what: "the cost interpreter that drives specialization decisions",
        relation: "delegation to `residue`, answering zero where the model declines to specify \
                   an input at all",
        files: &[
            "compiler/src/compiler/analysis/instrumenter.rs",
            "compiler/src/compiler/util.rs",
        ],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/analysis/instrumenter.rs",
                test: "the_integer_arm_delegates_with_the_operands_and_reading_it_was_given",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/instrumenter.rs",
                test: "an_out_of_range_shift_amount_reduces_rather_than_saturating",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/instrumenter.rs",
                test: "the_integer_arm_delegates_at_wide_widths_too",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/instrumenter.rs",
                test: "the_field_casts_delegate_to_the_model_on_every_field",
            },
        ],
    },
    Evaluator {
        tag: "vm",
        what: "the bytecode interpreter's integer opcodes",
        relation: "total, and equal to `residue` wherever the model specifies a pattern: no \
                   panic, no process abort, and every answer inside the operand width",
        files: &[
            "vm/src/bytecode.rs",
            "vm/src/int_limbs.rs",
            "limb-arith/src/lib.rs",
        ],
        conformance: &[
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_int_lane_agrees_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_int128_lane_agrees_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_comparison_opcodes_agree_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_complement_opcode_agrees_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_cell_spreads_agree_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_intn_spreads_agree_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_spread_opcodes_survive_the_round_trip_through_dispatch",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "every_wide_opcode_agrees_with_the_model_through_dispatch",
            },
            Conformance {
                path: "vm/src/int_limbs.rs",
                test: "the_intn_lane_agrees_with_the_model",
            },
            Conformance {
                path: "vm/src/int_limbs.rs",
                test: "the_intn_comparisons_agree_with_the_model",
            },
            Conformance {
                path: "vm/src/int_limbs.rs",
                test: "the_intn_complement_agrees_with_the_model",
            },
            Conformance {
                path: "vm/src/int_limbs.rs",
                test: "the_intn_width_casts_agree_with_the_model",
            },
            Conformance {
                path: "vm/src/bytecode.rs",
                test: "the_field_cast_opcodes_agree_with_the_model_on_every_field",
            },
            Conformance {
                path: "compiler/tests/bigints/goldilocks.rs",
                test: "pure_field_casts_agree_with_the_model_on_goldilocks",
            },
            Conformance {
                path: "compiler/tests/bigints/bls12_381.rs",
                test: "pure_field_casts_agree_with_the_model_on_bls12_381",
            },
        ],
    },
    Evaluator {
        tag: "llvm",
        what: "the LLVM backend, used for WASM",
        relation: "the VM's, read three ways because no one reading reaches the whole backend: \
                   LLVM's own constant folder for the instructions it emits, the runtime helpers' \
                   bodies directly for the wide sum, difference, multiply, divisions, shifts, \
                   comparisons, spreads and field conversions \
                   the folder cannot see through a call, and a wasm engine for the lowering built \
                   around those calls, which is the one shape the folder is deliberately never \
                   handed",
        files: &[
            "compiler/src/compiler/codegen/llssa_to_llvm.rs",
            "compiler/src/compiler/ssa/hlssa_to_llssa.rs",
            "wasm-runtime/src/lib.rs",
            "wasm-runtime/src/goldilocks.rs",
            "wasm-runtime/src/bls12_381.rs",
            "limb-arith/src/lib.rs",
        ],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/codegen/llssa_to_llvm.rs",
                test: "the_emitted_instructions_agree_with_the_model",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/llssa_to_llvm.rs",
                test: "the_emitted_instructions_agree_with_the_model_at_wide_widths",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/llssa_to_llvm.rs",
                test: "the_spread_ladders_agree_with_the_model",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/llssa_to_llvm.rs",
                test: "the_routed_lowering_agrees_with_the_model_through_wasm",
            },
            Conformance {
                path: "compiler/src/compiler/codegen/llssa_to_llvm.rs",
                test: "the_routed_shifts_and_comparisons_agree_with_the_model_through_wasm",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_multiply_agrees_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_divisions_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_sums_and_differences_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_spreads_and_unspreads_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_shifts_and_orderings_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "a_pure_spread_and_unspread_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/lib.rs",
                test: "the_helper_field_conversions_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/goldilocks.rs",
                test: "the_goldilocks_field_conversions_agree_with_the_model",
            },
            Conformance {
                path: "wasm-runtime/src/bls12_381.rs",
                test: "the_bls12_381_field_conversions_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "pure_field_casts_agree_with_the_model",
            },
        ],
    },
    Evaluator {
        tag: "value-range",
        what: "the interval domain's arithmetic transfer",
        relation: "soundness: every value a model-accepted execution can produce lies in the \
                   range answered. A rejected execution produces no value, so the analysis owes \
                   it nothing",
        files: &["compiler/src/compiler/analysis/value_range_analysis.rs"],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/analysis/value_range_analysis.rs",
                test: "the_transfer_is_sound_for_every_accepted_execution",
            },
            Conformance {
                path: "compiler/src/compiler/analysis/value_range_analysis.rs",
                test: "the_field_cast_transfer_is_sound_on_every_field",
            },
        ],
    },
    Evaluator {
        tag: "totality",
        what: "the PRE totality oracle, which licenses speculation",
        relation: "an unconditional `true` for a group exactly where the model rejects none of \
                   its inputs",
        files: &["compiler/src/compiler/passes/partial_redundancy_elimination/totality.rs"],
        conformance: &[
            Conformance {
                path: "compiler/src/compiler/passes/partial_redundancy_elimination/totality.rs",
                test: "an_unconditional_verdict_is_given_exactly_where_nothing_can_reject",
            },
            Conformance {
                path: "compiler/src/compiler/passes/partial_redundancy_elimination/totality.rs",
                test: "the_bitwise_operations_are_the_only_total_ones",
            },
        ],
    },
    Evaluator {
        tag: "guard-ir",
        what: "the guard IR, which is what makes a rejection happen at all",
        relation: "it must reject exactly the executions [`crate::eval`] rejects — the other \
                   eight entries are about what an accepted execution answers, and this one is \
                   about which executions are accepted",
        files: &[
            "compiler/src/compiler/passes/shared/overflow_guard.rs",
            "compiler/src/compiler/passes/shared/divmod_guard.rs",
            "compiler/src/compiler/passes/shared/shift_guard.rs",
            "compiler/src/compiler/passes/instruction_lowering/witness_bitwise.rs",
            "compiler/src/compiler/passes/instruction_lowering/witness_integer_arith.rs",
            "compiler/src/compiler/passes/wide_witness_ints/mod.rs",
        ],
        conformance: &[
            // The one predicate here that _deletes_ a check rather than building one, and so the
            // one whose wrong answer the corpus below cannot see: a discharged check leaves no
            // program to reject.
            Conformance {
                path: "compiler/src/compiler/passes/shared/overflow_guard.rs",
                test: "a_discharged_check_is_one_no_input_could_have_failed",
            },
            Conformance {
                path: "int-semantics/src/corpus.rs",
                test: "every_rejecting_program_is_one_the_model_rejects",
            },
            Conformance {
                path: "int-semantics/src/corpus.rs",
                test: "every_rejection_reason_reaches_the_corpus",
            },
            Conformance {
                path: "int-semantics/tests/generated_corpus.rs",
                test: "the_generated_corpus_matches_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "limbed_sums_differences_and_orderings_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "limbed_products_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "limbed_quotients_and_remainders_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "limbed_shifts_agree_with_the_model",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "a_signed_sum_difference_or_ordering_agrees_with_the_model_either_side_of_the_chain",
            },
            Conformance {
                path: "compiler/tests/bigints/main.rs",
                test: "a_signed_product_quotient_or_right_shift_agrees_with_the_model_past_the_host_word",
            },
        ],
    },
];
