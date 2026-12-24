//! Backstop for the widths the configured field cannot carry.
//!
//! Witness lowerings pack values into field elements, so each has a precondition on the field's
//! width. A lowering whose precondition the configured field fails, with no limb-wise lowering to
//! fall back on, stops through [`unreachable_on_this_field`], so its callers are the complete list
//! of such preconditions. An internal invariant that no field choice can violate is not checked
//! here. Nor is a decomposition into more digits than a field element has: `LowerWitnessFieldOps`
//! pads it with zeroes.
//!
//! No caller can fire on any supported field: an earlier lowering routes every operation past the
//! single-cell ones, `wide_witness_ints` narrows its limb until every product's and division's
//! identity fits, which every field allows at some limb, and an element of every field has the
//! `MIN_LOOPED_RUN` bytes below which `LowerWitnessFieldOps` does not pad a decomposition. Every
//! call site has a comment naming the earlier lowering or check that keeps its precondition true,
//! so reaching one is a compiler bug.

use std::fmt;

use mavros_artifacts::FieldConfig;

use crate::compiler::passes::shared::limbs::witness_limb_bits;

/// What the configured field provides.
#[must_use]
pub fn field_offers(field: FieldConfig) -> String {
    format!(
        "The configured field has a {}-bit modulus and a {}-bit witness limb.",
        field.field_bit_size(),
        witness_limb_bits(field),
    )
}

/// Report a lowering that the configured field is too narrow to carry as a compiler bug, naming
/// the field.
///
/// `attempted` says what did not fit; the message adds what the field offers.
pub fn unreachable_on_this_field(attempted: fmt::Arguments<'_>, field: FieldConfig) -> ! {
    ice_unreachable!("{attempted}. {}", field_offers(field))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The half of the message the callers do not write: the tail names what the field offers, in
    /// the units the caller's half of the message uses.
    #[test]
    #[should_panic(expected = "254-bit modulus and a 64-bit witness limb")]
    fn the_backstop_names_what_bn254_offers() {
        unreachable_on_this_field(
            format_args!("a lowering that does not exist"),
            FieldConfig::bn254(),
        );
    }

    #[test]
    #[should_panic(expected = "64-bit modulus and a 16-bit witness limb")]
    fn the_backstop_names_what_goldilocks_offers() {
        unreachable_on_this_field(
            format_args!("a lowering that does not exist"),
            FieldConfig::goldilocks(),
        );
    }

    /// Reaching the backstop reports a compiler bug, not an error in the user's program.
    #[test]
    #[should_panic(expected = "ICE::Unreachable: a lowering that does not exist.")]
    fn reaching_the_backstop_is_a_compiler_bug() {
        unreachable_on_this_field(
            format_args!("a lowering that does not exist"),
            FieldConfig::goldilocks(),
        );
    }
}
