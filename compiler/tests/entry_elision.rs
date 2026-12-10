//! Entry-point parameters nothing reads, on hand-built SSA: a Noir `main` takes no `Field`.

mod common;

use mavros_artifacts::{Bn254, Goldilocks, InputValueOrdered, MavrosField};
use mavros_compiler::{
    api,
    compiler::ssa::hlssa::{Type, builder::HLEmitter as _},
    vm::interpreter,
};
use mavros_int_semantics::IntBits;

/// An unread private parameter gets no column, and the private parameters after it follow the
/// public one. An unread integer keeps its column, so its range check still rejects an
/// out-of-range input. An unread `Field`'s cells are still checked to hold an element.
#[test]
fn an_unread_private_parameter_gets_no_column() {
    fn check<F: MavrosField>() {
        // `main(unused: Field, unused_u8: u8, y: pub Field, z: Field) -> pub Field { y + z }`
        let ssa = common::hand_built_main(
            F::CONFIG,
            &[Type::field(), Type::int(8), Type::field(), Type::field()],
            Type::field(),
            |e, params| e.uadd(params[2], params[3]),
        );
        let mut built = common::compile_hand_built::<F>(ssa, vec![false, false, true, false]);
        let columns = built.driver.entry_columns().unwrap().clone();
        assert_eq!(
            columns.params,
            [None, Some(2), Some(1), Some(3)],
            "{:?}",
            F::ID
        );

        let params: Vec<InputValueOrdered<F>> = vec![
            InputValueOrdered::Field(F::from(5u64)),
            InputValueOrdered::Int(IntBits::from_u128(8, 9)),
            InputValueOrdered::Field(F::from(6u64)),
            InputValueOrdered::Field(F::from(7u64)),
        ];
        let result = api::run_witgen_from_binary(&mut built.binary, &built.r1cs, &params, None)
            .unwrap_or_else(|error| panic!("{:?}: {error:?}", F::ID));
        assert!(api::check_witgen(&built.r1cs, &result), "{:?}", F::ID);
        let witness = &result.out_wit_pre_comm;
        assert_eq!(
            [witness[1], witness[2], witness[3]],
            [6u64, 9, 7].map(F::from),
            "{:?}",
            F::ID
        );
        assert_eq!(
            witness[columns.returns.unwrap()],
            F::from(13u64),
            "{:?}",
            F::ID
        );

        // All-ones cells are past the modulus on both fields.
        let mut cells = vec![u64::MAX; F::STORAGE_CELLS];
        cells.extend(InputValueOrdered::as_cells(&params[1..]));
        let Err(error) = interpreter::run::<F>(
            &built.binary,
            built.r1cs.witness_layout,
            built.r1cs.constraints_layout,
            &cells,
            None,
        ) else {
            panic!("{:?}: a non-canonical unread field is refused", F::ID);
        };
        assert!(
            error.to_string().contains("hold no field element"),
            "{:?}: {error}",
            F::ID
        );
    }
    check::<Bn254>();
    check::<Goldilocks>();
}
