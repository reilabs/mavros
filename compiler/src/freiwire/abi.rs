//! The Noir ABI of a freiwire entry point, so that a freiwire program takes its inputs from a
//! `Prover.toml` and leaves a witness manifest and an artifact like any Noir program.

use freigen_ast::Tp;
use freiwire::{BaseTp, Freiwire};
use noirc_abi::{Abi, AbiParameter, AbiReturnType, AbiType, AbiVisibility, Sign};

/// The name `main`'s single input takes in the ABI, and so in `Prover.toml`.
pub const INPUT_PARAMETER: &str = "input";

/// `main`'s ABI under the fixed convention: one private parameter, `input`, and a public return.
pub(super) fn entry_abi(program: &freiwire::Program) -> Result<Abi, String> {
    let main = &program.main;
    let input = program.vars.tp(main.param);
    let parameters = vec![AbiParameter {
        name: INPUT_PARAMETER.to_string(),
        typ: input_type(input)?,
        visibility: AbiVisibility::Private,
    }];
    let return_type = match &main.out {
        Tp::Unit => None,
        out => Some(AbiReturnType {
            abi_type: return_type(out)?,
            visibility: AbiVisibility::Public,
        }),
    };
    Ok(Abi {
        abi_version: noirc_abi::ABI_VERSION,
        parameters,
        return_type,
        error_types: Default::default(),
    })
}

/// The input is read from witness columns, so each of its leaves must be a witness: a pure leaf
/// would claim a value known when compiling. Nor can a leaf be a `wire`: a field element crosses
/// no entry point (`noirc_abi::bytes::check_abi` refuses `Field`), so `(wint n)` is the only
/// leaf left.
fn input_type(tp: &Tp<Freiwire>) -> Result<AbiType, String> {
    Ok(match tp {
        Tp::Base(BaseTp::Wire) => return Err(field_in_abi(tp)),
        Tp::Base(BaseTp::WInt(bits)) => AbiType::Integer {
            sign: Sign::Unsigned,
            width: *bits,
        },
        Tp::Unit => AbiType::Tuple { fields: vec![] },
        Tp::Vec(length, element) => AbiType::Array {
            length: *length,
            typ: Box::new(input_type(element)?),
        },
        Tp::Prod(first, second) => AbiType::Tuple {
            fields: vec![input_type(first)?, input_type(second)?],
        },
        Tp::Base(BaseTp::Field) | Tp::Int(_) | Tp::Bool => {
            return Err(format!(
                "main's input is read from the witness, so it takes `wint` only, not {}",
                describe(tp)
            ));
        }
        Tp::Array(_) | Tp::Fn(..) => return Err(unsupported_in_abi(tp)),
    })
}

/// As for the input, a field element crosses no entry point, so neither `wire` nor `field` does.
fn return_type(tp: &Tp<Freiwire>) -> Result<AbiType, String> {
    Ok(match tp {
        Tp::Base(BaseTp::Wire | BaseTp::Field) => return Err(field_in_abi(tp)),
        Tp::Base(BaseTp::WInt(bits)) | Tp::Int(bits) => AbiType::Integer {
            sign: Sign::Unsigned,
            width: *bits,
        },
        Tp::Bool => AbiType::Boolean,
        Tp::Unit => AbiType::Tuple { fields: vec![] },
        Tp::Vec(length, element) => AbiType::Array {
            length: *length,
            typ: Box::new(return_type(element)?),
        },
        Tp::Prod(first, second) => AbiType::Tuple {
            fields: vec![return_type(first)?, return_type(second)?],
        },
        Tp::Array(_) | Tp::Fn(..) => return Err(unsupported_in_abi(tp)),
    })
}

fn unsupported_in_abi(tp: &Tp<Freiwire>) -> String {
    format!(
        "main cannot take or return {}: the ABI has no form for it",
        describe(tp)
    )
}

fn field_in_abi(tp: &Tp<Freiwire>) -> String {
    format!(
        "main cannot take or return {}: a field element crosses no entry point",
        describe(tp)
    )
}

fn describe(tp: &Tp<Freiwire>) -> &'static str {
    match tp {
        Tp::Base(BaseTp::Field) => "a pure `field`",
        Tp::Base(BaseTp::Wire) => "a `wire`",
        Tp::Base(BaseTp::WInt(_)) => "a `wint`",
        Tp::Int(_) => "a pure `int`",
        Tp::Bool => "a `bool`",
        Tp::Unit => "`unit`",
        Tp::Array(_) => "a variable-length `array`",
        Tp::Vec(..) => "a `vec`",
        Tp::Prod(..) => "a `prod`",
        Tp::Fn(..) => "a function",
    }
}
