use noir_bigint::{BigInt, BigUint};
use noirc_abi::{
    AbiType, MAIN_RETURN_NAME, Sign,
    bytes::{self, Value},
};
use tracing::warn;

use mavros_artifacts::{InputValueOrdered, MavrosField};
use mavros_int_semantics::IntBits;

/// How many entry-blob cells a value of `typ` takes.
///
/// # Panics
///
/// If `typ` holds a `Field`, which crosses no entry point: [`bytes::check_abi`] refuses it, and the
/// driver checks every ABI it generates.
pub(crate) fn abi_type_cells(typ: &AbiType) -> usize {
    match typ {
        AbiType::Field => panic!("a `Field` crosses no entry point"),
        AbiType::Integer { width, .. } => IntBits::limbs_for_bits(*width as usize),
        AbiType::Boolean => 1,
        AbiType::Array { length, typ } => *length as usize * abi_type_cells(typ),
        AbiType::Struct { fields, .. } => fields.iter().map(|(_, typ)| abi_type_cells(typ)).sum(),
        AbiType::Tuple { fields } => fields.iter().map(abi_type_cells).sum(),
        AbiType::String { length } => *length as usize,
    }
}

/// How many `u64` entry-blob cells the parameters of `abi` take.
pub fn abi_param_cells(abi: &noirc_abi::Abi) -> usize {
    abi.parameters
        .iter()
        .map(|param| abi_type_cells(&param.typ))
        .sum()
}

/// The parameters `params`, one byte-codec value per parameter of `abi` in declaration order, as
/// elements of `F`.
pub fn ordered_params<F: MavrosField>(
    abi: &noirc_abi::Abi,
    params: &[Value],
) -> Result<Vec<InputValueOrdered<F>>, String> {
    bytes::encode_params(abi, params).map_err(|error| format!("parameters: {error}"))?;
    let ordered_params: Vec<_> = abi
        .parameters
        .iter()
        .zip(params)
        .map(|(param, value)| ordered_value(&param.typ, value))
        .collect();
    debug_assert_eq!(
        InputValueOrdered::as_cells(&ordered_params).len(),
        abi_param_cells(abi),
        "ordered params flatten to the ABI's cell count"
    );
    Ok(ordered_params)
}

/// The expected return, as elements of `F`, from the byte-codec value the inputs give, if any.
pub fn declared_return<F: MavrosField>(
    abi: &noirc_abi::Abi,
    declared: Option<&Value>,
) -> Result<Option<InputValueOrdered<F>>, String> {
    match (&abi.return_type, declared) {
        (Some(return_type), Some(value)) => {
            bytes::encode_return(abi, value).map_err(|error| error.to_string())?;
            Ok(Some(ordered_value(&return_type.abi_type, value)))
        }
        (Some(_), None) => {
            warn!(message = %format!(
                "the ABI declares a return value but the inputs do not supply \
                 `{MAIN_RETURN_NAME}`; the computed return is not checked"
            ));
            Ok(None)
        }
        // The byte codec drops `return` for an ABI without one; only a hand-built value gets here.
        (None, Some(_)) => {
            warn!(message = %format!(
                "the inputs supply `{MAIN_RETURN_NAME}` but the program has no return; it is \
                 ignored"
            ));
            Ok(None)
        }
        (None, None) => Ok(None),
    }
}

/// The leaves of a `value` of `abi_type` that the byte codec accepts.
fn ordered_value<F: MavrosField>(abi_type: &AbiType, value: &Value) -> InputValueOrdered<F> {
    let int =
        |bits: usize, value: u64| InputValueOrdered::Int(IntBits::from_u128(bits, value as u128));
    match (abi_type, value) {
        (AbiType::Integer { sign, width }, Value::Int(value)) => {
            let pattern = match (sign, value.sign()) {
                (Sign::Signed, noir_bigint::Sign::Minus) => (BigInt::from(1u8) << *width) + value,
                _ => value.clone(),
            };
            let pattern: BigUint = pattern
                .to_biguint()
                .expect("the byte codec holds an integer to its width");
            InputValueOrdered::Int(IntBits::from_limbs(
                *width as usize,
                &pattern.to_u64_digits(),
            ))
        }
        (AbiType::Boolean, Value::Bool(value)) => int(1, *value as u64),
        (AbiType::String { .. }, Value::Str(string)) => {
            InputValueOrdered::Vec(string.iter().map(|byte| int(8, *byte as u64)).collect())
        }
        (AbiType::Array { typ, .. }, Value::Seq(elements)) => InputValueOrdered::Vec(
            elements
                .iter()
                .map(|element| ordered_value(typ, element))
                .collect(),
        ),
        (AbiType::Struct { fields, .. }, Value::Seq(values)) => InputValueOrdered::Struct(
            fields
                .iter()
                .zip(values)
                .map(|((name, typ), value)| (name.clone(), ordered_value(typ, value)))
                .collect(),
        ),
        (AbiType::Tuple { fields }, Value::Seq(values)) => InputValueOrdered::Struct(
            fields
                .iter()
                .zip(values)
                .enumerate()
                .map(|(index, (typ, value))| (index.to_string(), ordered_value(typ, value)))
                .collect(),
        ),
        _ => ice!("the byte codec accepted a value that does not match its ABI type"),
    }
}

#[cfg(test)]
mod tests;
