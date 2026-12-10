//! Implements a specialization cost-estimation analysis for the compiler.
//!
//! It functions by performing speculative specialization to estimate how many constraints, lookups,
//! and range-checks could be saved by certain specializations. This is done using symbolic
//! execution combined with an instrumenter for the circuit cost, and gives the compiler an idea of
//! how much a function could be shrunk through specialization on concrete inputs.

use std::{cell::RefCell, cmp::Ordering, rc::Rc};

use itertools::Itertools;
use mavros_artifacts::FieldConfig;
use mavros_int_semantics::{self as semantics, CmpOp, IntBits, int_bits::FIELD_LIMB_BITS};
use num_bigint::BigUint;
use tracing::{debug, instrument};

use crate::{
    collections::HashMap,
    compiler::{
        Field,
        analysis::{
            symbolic_executor::{self, AssertionFailure, SymbolicExecutor},
            types::TypeInfo,
        },
        pass_manager::{Analysis, AnalysisId, AnalysisStore},
        ssa::{
            FunctionId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, CastTarget, CmpKind, Endianness, HLSSA,
                LookupTarget, Radix, RefCountOp, SequenceTargetType, SliceOpDir, Type, TypeExpr,
            },
        },
        util::{
            field_constant, field_residue, host_word, ice_non_elided_tuple, limb_bit,
            limb_bit_window,
        },
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScalarKind {
    Field,
    /// An `n`-bit integer, with no reading attached — as `TypeExpr::Int`, which it is built from.
    Int(usize),
}

impl ScalarKind {
    pub fn from_type(tp: &Type) -> Self {
        match &tp.strip_witness().expr {
            TypeExpr::Field => ScalarKind::Field,
            TypeExpr::Int(s) => ScalarKind::Int(*s),
            TypeExpr::WitnessOf(_) => ice!("WitnessOf is not a scalar type: {:?}", tp),
            _ => ice!("Not a scalar type: {:?}", tp),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ValueSignature {
    Int(IntBits),
    Field(Field),
    Array(Vec<ValueSignature>),
    Blob(Vec<ValueSignature>),
    PointerTo(Box<ValueSignature>),
    Unknown(ScalarKind),
    UnknownSlice,
    WitnessOf(Box<ValueSignature>),
}

/// Orders signatures by variant, then by contents, with integers by width and then value. The
/// specializer tries candidates in this order, so the order does not depend on hashing.
impl Ord for ValueSignature {
    fn cmp(&self, other: &Self) -> Ordering {
        fn rank(signature: &ValueSignature) -> u8 {
            match signature {
                ValueSignature::Int(_) => 0,
                ValueSignature::Field(_) => 1,
                ValueSignature::Array(_) => 2,
                ValueSignature::Blob(_) => 3,
                ValueSignature::PointerTo(_) => 4,
                ValueSignature::Unknown(_) => 5,
                ValueSignature::UnknownSlice => 6,
                ValueSignature::WitnessOf(_) => 7,
            }
        }
        match (self, other) {
            (ValueSignature::Int(a), ValueSignature::Int(b)) => a
                .bits()
                .cmp(&b.bits())
                .then_with(|| BigUint::from(a).cmp(&BigUint::from(b))),
            (ValueSignature::Field(a), ValueSignature::Field(b)) => a.cmp(b),
            (ValueSignature::Array(a), ValueSignature::Array(b))
            | (ValueSignature::Blob(a), ValueSignature::Blob(b)) => a.cmp(b),
            (ValueSignature::PointerTo(a), ValueSignature::PointerTo(b))
            | (ValueSignature::WitnessOf(a), ValueSignature::WitnessOf(b)) => a.cmp(b),
            (ValueSignature::Unknown(a), ValueSignature::Unknown(b)) => a.cmp(b),
            _ => rank(self).cmp(&rank(other)),
        }
    }
}

impl PartialOrd for ValueSignature {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ValueSignature {
    pub fn to_value(&self) -> Value {
        match self {
            ValueSignature::Int(pattern) => Value::Int(pattern.clone()),
            ValueSignature::Field(field) => Value::Field(*field),
            ValueSignature::Array(vals) => {
                Value::array(vals.iter().map(|v| v.to_value()).collect())
            }
            ValueSignature::Blob(vals) => Value::Blob(vals.iter().map(|v| v.to_value()).collect()),
            ValueSignature::PointerTo(val) => Value::Pointer(Rc::new(RefCell::new(val.to_value()))),
            ValueSignature::Unknown(kind) => Value::Unknown(*kind),
            ValueSignature::UnknownSlice => Value::UnknownSlice,
            ValueSignature::WitnessOf(inner) => Value::WitnessOf(Box::new(inner.to_value())),
        }
    }

    pub fn pretty_print(&self, full: bool) -> String {
        match self {
            // The value in decimal, at any width: it becomes part of a specialized function's
            // user-visible name.
            ValueSignature::Int(pattern) => format!("{}", BigUint::from(pattern)),
            ValueSignature::Field(f) => format!("{}", f),
            ValueSignature::Array(items) => {
                if full {
                    let items = items.iter().map(|v| v.pretty_print(full)).join(", ");
                    format!("[{items}]")
                } else {
                    format!("[...]")
                }
            }
            ValueSignature::Blob(items) => {
                if full {
                    let items = items.iter().map(|v| v.pretty_print(full)).join(", ");
                    format!("blob[{items}]")
                } else {
                    "blob[...]".to_string()
                }
            }
            ValueSignature::PointerTo(p) => format!("&({})", p.as_ref().pretty_print(full)),
            ValueSignature::Unknown(_) => "?".to_string(),
            ValueSignature::UnknownSlice => "?slice".to_string(),
            ValueSignature::WitnessOf(inner) => format!("W({})", inner.pretty_print(full)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    /// A raw two's-complement pattern. The opcode, not the value, decides which reading applies.
    Int(IntBits),

    /// A field element.
    Field(Field),

    /// An aggregate whose elements are each known — an `Array`, and also a `Slice` whose length
    /// is.
    Array(Rc<Vec<Value>>),

    /// A `Blob`: HLSSA's compile-time-only sequence for long constant data.
    Blob(Vec<Value>),

    /// What a `Ref` points at, shared with every other value that aliases it.
    Pointer(Rc<RefCell<Value>>),

    /// A scalar whose value is not known, carrying the _kind_ it would have had.
    Unknown(ScalarKind),

    /// A slice whose **length** is not known, which is why it is not a [`Value::Unknown`].
    UnknownSlice,

    /// A value the circuit carries as a witness, wrapping whatever it is a witness _of_.
    WitnessOf(Box<Value>),
}

/// The slot a constant index names in a sequence of `length`, or [`None`] past its end.
fn const_slot(pattern: &IntBits, length: usize) -> Option<usize> {
    usize::try_from(pattern).ok().filter(|slot| *slot < length)
}

impl Value {
    /// A `bits`-wide value carrying `value`, discarding any bits at or above `bits`.
    ///
    /// Shorthand for the many sites here holding a host word and a width, as `Constant::int` is for
    /// IR constants.
    fn int(bits: usize, value: u128) -> Self {
        Value::Int(IntBits::from_u128(bits, value))
    }

    fn array(values: Vec<Value>) -> Self {
        Value::Array(Rc::new(values))
    }

    fn as_field_const(&self, field: FieldConfig) -> Option<Field> {
        match self {
            Value::Int(v) => field_constant(field, v),
            Value::Field(f) => Some(*f),
            Value::WitnessOf(inner) => inner.as_field_const(field),
            _ => None,
        }
    }

    fn unwrap_witness(&self) -> &Value {
        match self {
            Value::WitnessOf(inner) => inner.as_ref(),
            other => other,
        }
    }

    fn unknown_from_type(tp: &Type) -> Value {
        match &tp.expr {
            TypeExpr::Field => Value::Unknown(ScalarKind::Field),
            TypeExpr::Int(s) => Value::Unknown(ScalarKind::Int(*s)),
            TypeExpr::WitnessOf(inner) => {
                Value::WitnessOf(Box::new(Value::unknown_from_type(inner)))
            }
            TypeExpr::Array(elem, n) => {
                let elem_unknown = Value::unknown_from_type(elem);
                Value::array(vec![elem_unknown; *n])
            }
            TypeExpr::Slice(_) => Value::UnknownSlice,
            TypeExpr::Tuple(_) => ice_non_elided_tuple(),
            TypeExpr::Ref(inner) => {
                Value::Pointer(Rc::new(RefCell::new(Value::unknown_from_type(inner))))
            }
            TypeExpr::Function(_) => ice!("Cannot create unknown value for Function type"),
            TypeExpr::Blob(elem, n) => {
                let elem_unknown = Value::unknown_from_type(elem);
                Value::Blob(vec![elem_unknown; *n])
            }
        }
    }

    /// Interpret one comparison.
    ///
    /// A `Value::Int` is a raw bit pattern with no reading attached, so the arms below take their
    /// reading from the _opcode_, exactly as [`Value::binary_arith_op`] does. `SLt` decodes both
    /// operands as two's complement at the caller's `bits` while `ULt` compares the patterns as
    /// magnitudes and `Eq` needs no reading at all.
    fn cmp_op(&self, b: &Value, kind: CmpKind, bits: Option<usize>) -> Value {
        match (self, b) {
            (Value::Int(a), Value::Int(b)) => {
                let result = match kind {
                    CmpKind::Eq | CmpKind::ULt if a.bits() == b.bits() => {
                        a.compare(CmpOp::from(kind), b)
                    }
                    CmpKind::Eq => BigUint::from(a) == BigUint::from(b),
                    CmpKind::ULt => BigUint::from(a) < BigUint::from(b),
                    CmpKind::SLt => {
                        let bits = bits.expect("ICE: signed comparison without an operand width");
                        // Both read at the width the operation names.
                        a.cast(bits).to_signed() < b.cast(bits).to_signed()
                    }
                };
                Value::int(1, result as u128)
            }
            // A field element has no two's complement reading, so an `SLt` over one never reaches
            // here as the executor rejects it before the call. `ULt` and `Eq` compare the elements
            // themselves.
            (Value::Field(a), Value::Field(b)) => {
                let result = match kind {
                    CmpKind::Eq => a == b,
                    CmpKind::ULt | CmpKind::SLt => a < b,
                };
                Value::int(1, result as u128)
            }
            (Value::WitnessOf(_), _) | (_, Value::WitnessOf(_)) => Value::WitnessOf(Box::new(
                self.unwrap_witness().cmp_op(b.unwrap_witness(), kind, bits),
            )),
            (Value::Unknown(_), _) | (_, Value::Unknown(_)) => Value::Unknown(ScalarKind::Int(1)),
            _ => ice!("Cannot compare {:?} and {:?}", self, b),
        }
    }

    /// Interpret one binary arithmetic operation.
    ///
    /// The integer arm is the reference model's [`residue`](semantics::residue): the bit pattern a
    /// _total_ evaluator must produce. It runs over dummy signature values for cost estimation, so
    /// it meets operands a real execution would have been rejected for and must still answer
    /// something. On every input Noir accepts, `residue` _is_ the accepted value, so the estimate
    /// is exact here for all intents and purposes.
    ///
    /// The `unwrap_or(0)` covers the two inputs the model deliberately declines to specify: a zero
    /// divisor and a signed `INT_MIN / -1`. LLVM calls both undefined while the VM answers zero, so
    /// there is no agreed answer to hold anyone to, and zero is this interpreter's own local choice
    /// rather than a disagreement with anything. It needs one because a zero denominator is routine
    /// here as a gadget's real divisor is constrained nonzero only on honest runs, and these are
    /// dummy values.
    ///
    /// The non-integer arms stay per-group because they genuinely differ: a zero operand
    /// short-circuits a `Mul` whatever the other side is, a field `Div` is multiplication by a
    /// modular inverse, and most groups have no field meaning at all.
    fn binary_arith_op(
        &self,
        b: &Value,
        binary_arith_op_kind: &crate::compiler::ssa::hlssa::BinaryArithOpKind,
        instrumenter: &mut dyn OpInstrumenter,
    ) -> Value {
        let group = binary_arith_op_kind.group();

        // A zero operand makes a product zero whatever the other side is, so this runs ahead of the
        // dispatch below rather than inside its integer and field arms.
        if group == ArithGroup::Mul {
            match (self, b) {
                (Value::Int(z), _) | (_, Value::Int(z)) if z.is_zero() => {
                    return Value::Int(z.clone());
                }
                (Value::Field(f), _) if *f == instrumenter.field().zero() => {
                    return Value::Field(instrumenter.field().zero());
                }
                (_, Value::Field(f)) if *f == instrumenter.field().zero() => {
                    return Value::Field(instrumenter.field().zero());
                }
                _ => {}
            }
        }

        match (self, b) {
            // The model refuses two operands of different widths.
            (Value::Int(lhs), Value::Int(rhs)) => Value::Int(
                semantics::residue((*binary_arith_op_kind).into(), lhs, rhs)
                    // Unspecified by the model; this estimator answers zero like the VM.
                    .unwrap_or_else(|| IntBits::zero(lhs.bits())),
            ),

            (Value::Field(x), Value::Field(y)) => match group {
                ArithGroup::Add => Value::Field(x + y),
                ArithGroup::Sub => Value::Field(x - y),
                ArithGroup::Mul => Value::Field(x * y),
                ArithGroup::Div => Value::Field(if *y == instrumenter.field().zero() {
                    instrumenter.field().zero()
                } else {
                    x / y
                }),
                ArithGroup::And => todo!(),
                ArithGroup::Rem
                | ArithGroup::Or
                | ArithGroup::Xor
                | ArithGroup::Shl
                | ArithGroup::Shr => {
                    ice!("Cannot perform binary arithmetic on {:?} and {:?}", self, b)
                }
            },

            // The one witness pair that is not purely structural: two _unknown_ witnesses
            // multiplied is the shape that costs a degree, and counting those is core to this
            // analysis.
            (Value::WitnessOf(x), Value::WitnessOf(y)) if group == ArithGroup::Mul => {
                if matches!(
                    (x.as_ref(), y.as_ref()),
                    (Value::Unknown(_), Value::Unknown(_))
                ) {
                    instrumenter.record_high_degree_mul();
                }
                Value::WitnessOf(Box::new(x.binary_arith_op(
                    y,
                    binary_arith_op_kind,
                    instrumenter,
                )))
            }
            (Value::WitnessOf(_), _) | (_, Value::WitnessOf(_)) => {
                Value::WitnessOf(Box::new(self.unwrap_witness().binary_arith_op(
                    b.unwrap_witness(),
                    binary_arith_op_kind,
                    instrumenter,
                )))
            }
            (Value::Unknown(k), _) | (_, Value::Unknown(k)) => Value::Unknown(*k),
            _ => ice!("Cannot perform binary arithmetic on {:?} and {:?}", self, b),
        }
    }

    fn blind(&mut self) {
        match self {
            Value::WitnessOf(inner) => {
                inner.forget_concrete();
            }
            Value::Unknown(_) | Value::UnknownSlice => {}
            Value::Int(_) | Value::Field(_) => {}
            Value::Array(vals) => {
                for val in Rc::make_mut(vals).iter_mut() {
                    val.blind();
                }
            }
            Value::Blob(vals) => {
                for val in vals {
                    val.blind();
                }
            }
            Value::Pointer(val) => {
                val.borrow_mut().blind();
            }
        }
    }

    fn forget_concrete(&mut self) {
        match self {
            Value::Int(v) => *self = Value::Unknown(ScalarKind::Int(v.bits())),
            Value::Field(_) => *self = Value::Unknown(ScalarKind::Field),
            Value::Unknown(_) | Value::UnknownSlice => {}
            Value::WitnessOf(inner) => {
                inner.forget_concrete();
            }
            Value::Array(vals) => {
                for val in Rc::make_mut(vals).iter_mut() {
                    val.forget_concrete();
                }
            }
            Value::Blob(vals) => {
                for val in vals {
                    val.forget_concrete();
                }
            }
            Value::Pointer(val) => {
                val.borrow_mut().forget_concrete();
            }
        }
    }

    fn make_unspecialized_sig(&self) -> ValueSignature {
        match self {
            Value::Unknown(kind) => ValueSignature::Unknown(*kind),
            Value::UnknownSlice => ValueSignature::UnknownSlice,
            Value::WitnessOf(inner) => {
                ValueSignature::WitnessOf(Box::new(inner.make_unspecialized_sig()))
            }
            Value::Int(v) => ValueSignature::Int(v.clone()),
            Value::Field(f) => ValueSignature::Field(*f),
            Value::Array(vals) => {
                ValueSignature::Array(vals.iter().map(|v| v.make_unspecialized_sig()).collect())
            }
            Value::Blob(vals) => {
                ValueSignature::Blob(vals.iter().map(|v| v.make_unspecialized_sig()).collect())
            }
            Value::Pointer(val) => {
                ValueSignature::PointerTo(Box::new(val.borrow().make_unspecialized_sig()))
            }
        }
    }

    fn array_get(&self, index: &Value, tp: &Type, _instrumenter: &mut dyn OpInstrumenter) -> Value {
        if matches!(self, Value::Unknown(_) | Value::UnknownSlice) {
            return Value::unknown_from_type(tp);
        }

        let values: &[Value] = match self.unwrap_witness() {
            Value::Array(values) => values,
            Value::Blob(values) => values,
            Value::Unknown(_) | Value::UnknownSlice => return Value::unknown_from_type(tp),
            _ => ice!(
                "Cannot get array element from {:?} with index {:?}",
                self,
                index
            ),
        };

        // An out-of-range constant index is not an ICE here. The IR legitimately contains reads
        // that can never execute successfully — a `SlicePop` of a statically empty slice lowers
        // to its (constant-false) bounds assert plus an `ArrayGet` at index 0 — and rejecting
        // such a program is witgen's job, not the cost estimator's. Answering `Unknown` just
        // declines to specialize through the read.
        let at = |i: &IntBits| match usize::try_from(i).ok().and_then(|i| values.get(i)) {
            Some(value) => value.clone(),
            None => Value::unknown_from_type(tp),
        };
        match index {
            Value::Int(i) => at(i),
            Value::WitnessOf(inner) => match inner.as_ref() {
                Value::Int(i) => at(i),
                _ => Value::unknown_from_type(tp),
            },
            Value::Unknown(_) => Value::unknown_from_type(tp),
            _ => ice!(
                "Cannot get array element from {:?} with index {:?}",
                self,
                index
            ),
        }
    }

    /// Writes `value` to the slot described by a constant index, or leaves the array unchanged if
    /// that slot is past its end.
    ///
    /// A non-constant index could name _any_ slot, so every slot takes `value`. Either write
    /// happens in place if the elements are unshared.
    fn array_set(
        self,
        index: &Value,
        value: &Value,
        _instrumenter: &mut dyn OpInstrumenter,
    ) -> Value {
        let constant_index = match index.unwrap_witness() {
            Value::Int(index) => Some(index),
            _ => None,
        };
        match (self, constant_index) {
            (Value::Array(mut vals), Some(index)) => {
                if let Some(slot) = const_slot(index, vals.len()) {
                    Rc::make_mut(&mut vals)[slot] = value.clone();
                }
                Value::Array(vals)
            }
            (Value::Array(mut vals), None) => match Rc::get_mut(&mut vals) {
                Some(elements) => {
                    elements.fill(value.clone());
                    Value::Array(vals)
                }
                // Copying shared elements only to overwrite them all would be wasted work.
                None => Value::array(vec![value.clone(); vals.len()]),
            },
            (Value::UnknownSlice, _) => Value::UnknownSlice,
            (array, _) => ice!(
                "Cannot set array element of {:?} with index {:?} to {:?}",
                array,
                index,
                value
            ),
        }
    }

    fn bit_range_op(
        &self,
        offset: usize,
        width: usize,
        instrumenter: &mut dyn OpInstrumenter,
    ) -> Value {
        match self {
            Value::Unknown(kind) => Value::Unknown(*kind),
            Value::WitnessOf(inner) => {
                Value::WitnessOf(Box::new(inner.bit_range_op(offset, width, instrumenter)))
            }
            Value::Int(v) if width == 0 => Value::Int(IntBits::zero(v.bits())),
            Value::Int(v) => Value::Int(v.bit_range(offset, width).cast(v.bits())),
            Value::Field(f) => {
                let window = limb_bit_window(&f.canonical_limbs(), offset, width);
                Value::Field(instrumenter.field().from_canonical_limbs(&window).unwrap())
            }
            _ => ice!("Cannot extract bit range from {:?}", self),
        }
    }

    /// `from_bits` is the value's width, which `analysis::types` checks.
    fn sext_op(&self, to: usize, _instrumenter: &mut dyn OpInstrumenter) -> Value {
        match self {
            // An unknown is widened too. Its kind is the only width it carries, and that width is
            // read: `ValueSignature::Unknown` keys a specialization on it, and `spread_op` and
            // `unspread_op` derive their result widths from it.
            Value::Unknown(ScalarKind::Int(_)) => Value::Unknown(ScalarKind::Int(to)),
            Value::WitnessOf(inner) => Value::WitnessOf(Box::new(inner.sext_op(to, _instrumenter))),
            Value::Int(v) => Value::Int(v.sign_extend(to)),
            // A field has no sign bit; `analysis::types` rejects an `SExt` on one.
            _ => ice!("Cannot sext {:?}", self),
        }
    }

    fn spread_op(&self, value_bits: usize) -> Value {
        match self {
            Value::Int(v) => Value::Int(v.spread(value_bits)),
            Value::Field(_) => ice!("Spread of field values is unsupported"),
            Value::WitnessOf(inner) => Value::WitnessOf(Box::new(inner.spread_op(value_bits))),
            Value::Unknown(ScalarKind::Int(bits)) => Value::Unknown(ScalarKind::Int(bits * 2)),
            Value::Unknown(ScalarKind::Field) => ice!("Spread of field values is unsupported"),
            _ => ice!("Cannot spread {:?}", self),
        }
    }

    fn unspread_op(&self, value_bits: usize) -> (Value, Value) {
        match self {
            Value::Int(v) => {
                let (odd, even) = v.unspread(value_bits);
                (Value::Int(odd), Value::Int(even))
            }
            Value::Field(_) => ice!("Unspread of field values is unsupported"),
            Value::WitnessOf(inner) => {
                let (odd, even) = inner.unspread_op(value_bits);
                (
                    Value::WitnessOf(Box::new(odd)),
                    Value::WitnessOf(Box::new(even)),
                )
            }
            // The widths `analysis::types` gives the two streams.
            Value::Unknown(ScalarKind::Int(bits)) => (
                Value::Unknown(ScalarKind::Int(bits / 2)),
                Value::Unknown(ScalarKind::Int(bits.div_ceil(2))),
            ),
            Value::Unknown(ScalarKind::Field) => {
                ice!("Unspread of field values is unsupported")
            }
            _ => ice!("Cannot unspread {:?}", self),
        }
    }

    fn cast_op(
        &self,
        cast_target: &crate::compiler::ssa::hlssa::CastTarget,
        instrumenter: &mut dyn OpInstrumenter,
    ) -> Value {
        match (self, cast_target) {
            (_, CastTarget::WitnessOf) => Value::WitnessOf(Box::new(self.clone())),
            (_, CastTarget::ValueOf) => self.unwrap_witness().clone(),
            (Value::Array(values), CastTarget::Map(inner)) => Value::array(
                values
                    .iter()
                    .map(|v| v.cast_op(inner, instrumenter))
                    .collect(),
            ),
            (Value::UnknownSlice, CastTarget::Map(_)) => Value::UnknownSlice,
            (Value::Unknown(_), CastTarget::Int(s) | CastTarget::IntUnchecked(s)) => {
                Value::Unknown(ScalarKind::Int(*s))
            }
            (Value::Unknown(_), CastTarget::Field) => Value::Unknown(ScalarKind::Field),
            (Value::Unknown(kind), CastTarget::Nop | CastTarget::ArrayToSlice) => {
                Value::Unknown(*kind)
            }
            (Value::WitnessOf(inner), target) => {
                Value::WitnessOf(Box::new(inner.cast_op(target, instrumenter)))
            }
            (Value::Int(_), CastTarget::Int(0) | CastTarget::IntUnchecked(0)) => {
                ice!("a cast to int0 describes a value with no bits")
            }
            (Value::Int(v), CastTarget::Int(s2) | CastTarget::IntUnchecked(s2)) => {
                Value::Int(v.cast(*s2))
            }
            (Value::Int(v), CastTarget::Field) => {
                Value::Field(field_residue(instrumenter.field(), v))
            }
            (Value::Field(f), CastTarget::Field) => Value::Field(*f),
            (Value::Field(f), CastTarget::Int(s) | CastTarget::IntUnchecked(s)) => {
                Value::Int(IntBits::from_field_limbs(&f.canonical_limbs(), *s))
            }
            (_, CastTarget::Nop | CastTarget::ArrayToSlice) => self.clone(),
            _ => ice!("Cannot cast {:?} to {:?}", self, cast_target),
        }
    }

    fn constrain(
        a: &Value,
        b: &Value,
        c: &Value,
        instrumenter: &mut dyn OpInstrumenter,
    ) -> Result<(), AssertionFailure> {
        match (
            a.as_field_const(instrumenter.field()),
            b.as_field_const(instrumenter.field()),
            c.as_field_const(instrumenter.field()),
        ) {
            (Some(a), Some(b), Some(c)) => {
                if a * b != c {
                    // A constraint over compile-time constants that does not hold: the program is
                    // unsatisfiable on every input (e.g. an `execution_failure` test). Surface it
                    // via the assertion-failure channel instead of panicking as R1CS generation is
                    // the canonical reporter and rejects the program.
                    return Err(AssertionFailure::new(format!(
                        "constraint {a:?} * {b:?} = {c:?} is statically false"
                    )));
                }
                // A trivially-true constant constraint is elided by codegen, so it costs nothing.
            }
            _ => instrumenter.record_constrain(),
        }
        Ok(())
    }

    fn to_bits(&self, endianness: &Endianness, size: usize) -> Value {
        match self {
            Value::Unknown(_) => Value::array(vec![Value::Unknown(ScalarKind::Int(1)); size]),
            Value::WitnessOf(inner) => {
                let result = inner.to_bits(endianness, size);
                match result {
                    Value::Array(bits) => Value::array(
                        bits.iter()
                            .cloned()
                            .map(|b| Value::WitnessOf(Box::new(b)))
                            .collect(),
                    ),
                    _ => ice_unreachable!("to_bits of a WitnessOf expected an Array result"),
                }
            }
            // Decomposition is a property of the bit pattern, so a signed value decomposes
            // exactly as its unsigned twin does. The bits themselves are always `u1`.
            Value::Int(v) => {
                // A bit at or above the width is absent rather than zero, and reads as `false`
                // either way, so a decomposition wider than the value zero-fills.
                let mut r = (0..size)
                    .map(|i| Value::int(1, u128::from(v.bit(i).unwrap_or(false))))
                    .collect::<Vec<_>>();
                if *endianness == Endianness::Big {
                    r.reverse();
                }
                Value::array(r)
            }
            Value::Field(f) => {
                let limbs = f.canonical_limbs();
                let mut bits = (0..size)
                    .map(|i| Value::int(1, limb_bit(&limbs, i) as u128))
                    .collect::<Vec<_>>();
                if *endianness == Endianness::Big {
                    bits.reverse();
                }
                Value::array(bits)
            }
            _ => ice!("Cannot convert {:?} to bits", self),
        }
    }

    fn to_radix(&self, radix: &Radix<Value>, endianness: &Endianness, size: usize) -> Value {
        match self {
            Value::WitnessOf(inner) => {
                let result = inner.to_radix(radix, endianness, size);
                match result {
                    Value::Array(digits) => Value::array(
                        digits
                            .iter()
                            .cloned()
                            .map(|d| Value::WitnessOf(Box::new(d)))
                            .collect(),
                    ),
                    _ => ice_unreachable!("to_radix of a WitnessOf expected an Array result"),
                }
            }
            Value::Unknown(_) => Value::array(vec![Value::Unknown(ScalarKind::Int(8)); size]),
            Value::Field(f) => {
                let radix_val = match radix {
                    // The radix is a `u128` divisor below, so its value (not its width) must
                    // fit a host word.
                    Radix::Dyn(Value::Int(r)) if u128::try_from(r).is_ok() => host_word(r),
                    Radix::Bytes => 256,
                    _ => ice!("Cannot convert {:?} to radix {:?}", self, radix),
                };
                let mut val = f.canonical_limbs();
                let mut digits = vec![];
                for _ in 0..size {
                    let digit = {
                        let limb = val[0] as u128;
                        limb % radix_val
                    };
                    digits.push(Value::int(8, digit));

                    // Divide val by radix_val
                    let mut carry: u128 = 0;
                    for i in (0..val.len()).rev() {
                        let cur = (carry << FIELD_LIMB_BITS) | (val[i] as u128);
                        val[i] = (cur / radix_val) as u64;
                        carry = cur % radix_val;
                    }
                }
                if *endianness == Endianness::Big {
                    digits.reverse();
                }
                Value::array(digits)
            }
            _ => ice!("Cannot convert {:?} to radix {:?}", self, radix),
        }
    }

    fn not_op(&self, _instrumenter: &mut dyn OpInstrumenter) -> Value {
        match self {
            Value::Unknown(kind) => Value::Unknown(*kind),
            Value::WitnessOf(inner) => Value::WitnessOf(Box::new(inner.not_op(_instrumenter))),
            Value::Int(v) => Value::Int(v.complement()),
            _ => ice!("Cannot perform not operation on {:?}", self),
        }
    }

    fn ptr_read(&self, _tp: &Type, _instrumenter: &mut dyn OpInstrumenter) -> Value {
        match self {
            Value::Pointer(val) => val.borrow().clone(),
            _ => ice!("Cannot read from {:?}", self),
        }
    }

    fn ptr_write(&self, val: &Value, _instrumenter: &mut dyn OpInstrumenter) {
        match self {
            Value::Pointer(ptr) => {
                *(ptr.borrow_mut()) = val.clone();
            }
            _ => ice!("Cannot write to {:?}", self),
        }
    }

    fn assert_r1c(_a: &Value, _b: &Value, _c: &Value, _instrumenter: &mut dyn OpInstrumenter) {}

    fn select(
        &self,
        if_true: &Value,
        if_false: &Value,
        _tp: &Type,
        _instrumenter: &mut dyn OpInstrumenter,
    ) -> Value {
        match self {
            Value::Int(v) if v.is_zero() => if_false.clone(),
            Value::Int(_) => if_true.clone(),
            Value::WitnessOf(inner) => match inner.as_ref() {
                Value::Int(v) if v.is_zero() => if_false.clone(),
                Value::Int(_) => if_true.clone(),
                _ => {
                    let mut result = if_true.clone();
                    result.forget_concrete();
                    result
                }
            },
            Value::Unknown(_) => {
                let mut result = if_true.clone();
                result.forget_concrete();
                result
            }
            _ => ice!("Cannot select on {:?}", self),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpecSplitValue {
    unspecialized: Value,
    specialized: Value,
}

impl SpecSplitValue {
    fn blind_unspecialized(&mut self) {
        self.unspecialized.blind();
    }

    fn blind(&mut self) {
        self.unspecialized.blind();
        self.specialized.blind();
    }
}

impl symbolic_executor::Value<CostAnalysis> for SpecSplitValue {
    fn cmp(
        &self,
        b: &SpecSplitValue,
        kind: CmpKind,
        bits: Option<usize>,
        _instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self.unspecialized.cmp_op(&b.unspecialized, kind, bits),
            specialized: self.specialized.cmp_op(&b.specialized, kind, bits),
        }
    }

    fn arith(
        &self,
        b: &SpecSplitValue,
        binary_arith_op_kind: BinaryArithOpKind,
        _tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        let unspecialized = self.unspecialized.binary_arith_op(
            &b.unspecialized,
            &binary_arith_op_kind,
            instrumenter.get_unspecialized(),
        );
        let specialized = self.specialized.binary_arith_op(
            &b.specialized,
            &binary_arith_op_kind,
            instrumenter.get_specialized(),
        );
        SpecSplitValue {
            unspecialized,
            specialized,
        }
    }

    fn cast(
        &self,
        cast_target: &crate::compiler::ssa::hlssa::CastTarget,
        _tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self
                .unspecialized
                .cast_op(cast_target, instrumenter.get_unspecialized()),
            specialized: self
                .specialized
                .cast_op(cast_target, instrumenter.get_specialized()),
        }
    }

    fn bit_range(
        &self,
        offset: usize,
        width: usize,
        _tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self.unspecialized.bit_range_op(
                offset,
                width,
                instrumenter.get_unspecialized(),
            ),
            specialized: self.specialized.bit_range_op(
                offset,
                width,
                instrumenter.get_specialized(),
            ),
        }
    }

    /// `from` is unread: this evaluator's [`IntBits`] already carry the width they extend from. It
    /// stays on the trait for the domains that need it: the R1CS evaluator's field elements carry
    /// no width, and CSE's interner keys the node on it.
    fn sext(
        &self,
        _from: usize,
        to: usize,
        _tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self
                .unspecialized
                .sext_op(to, instrumenter.get_unspecialized()),
            specialized: self.specialized.sext_op(to, instrumenter.get_specialized()),
        }
    }

    fn not(&self, _tp: &Type, instrumenter: &mut CostAnalysis) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self.unspecialized.not_op(instrumenter.get_unspecialized()),
            specialized: self.specialized.not_op(instrumenter.get_specialized()),
        }
    }

    fn ptr_write(&self, val: &SpecSplitValue, _instrumenter: &mut CostAnalysis) {
        self.unspecialized
            .ptr_write(&val.unspecialized, _instrumenter.get_unspecialized());
        self.specialized
            .ptr_write(&val.specialized, _instrumenter.get_specialized());
    }

    fn ptr_read(&self, tp: &Type, ctx: &mut CostAnalysis) -> SpecSplitValue {
        let mut res = SpecSplitValue {
            unspecialized: self.unspecialized.ptr_read(tp, ctx.get_unspecialized()),
            specialized: self.specialized.ptr_read(tp, ctx.get_specialized()),
        };
        res.blind_unspecialized();
        res
    }

    fn mk_array(
        values: Vec<SpecSplitValue>,
        _ctx: &mut CostAnalysis,
        _seq_type: SequenceTargetType,
        _elem_type: &Type,
    ) -> SpecSplitValue {
        let (uns, spec) = values
            .into_iter()
            .map(|v| (v.unspecialized, v.specialized))
            .unzip();
        SpecSplitValue {
            unspecialized: Value::array(uns),
            specialized: Value::array(spec),
        }
    }

    fn assert_r1c(
        a: &SpecSplitValue,
        b: &SpecSplitValue,
        c: &SpecSplitValue,
        ctx: &mut CostAnalysis,
    ) -> Result<(), AssertionFailure> {
        Value::assert_r1c(
            &a.unspecialized,
            &b.unspecialized,
            &c.unspecialized,
            ctx.get_unspecialized(),
        );
        Value::assert_r1c(
            &a.specialized,
            &b.specialized,
            &c.specialized,
            ctx.get_specialized(),
        );
        Ok(())
    }

    fn array_get(
        &self,
        i: &SpecSplitValue,
        tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> Result<SpecSplitValue, AssertionFailure> {
        Ok(SpecSplitValue {
            unspecialized: self.unspecialized.array_get(
                &i.unspecialized,
                tp,
                instrumenter.get_unspecialized(),
            ),
            specialized: self.specialized.array_get(
                &i.specialized,
                tp,
                instrumenter.get_specialized(),
            ),
        })
    }

    /// A blob holds the prover's inputs, which no specialization can know.
    fn blob_read(
        &self,
        _offset: &SpecSplitValue,
        tp: &Type,
        _instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: Value::unknown_from_type(tp),
            specialized: Value::unknown_from_type(tp),
        }
    }

    fn array_set(
        self,
        i: &SpecSplitValue,
        v: &SpecSplitValue,
        _tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> Result<SpecSplitValue, AssertionFailure> {
        Ok(SpecSplitValue {
            unspecialized: self.unspecialized.array_set(
                &i.unspecialized,
                &v.unspecialized,
                instrumenter.get_unspecialized(),
            ),
            specialized: self.specialized.array_set(
                &i.specialized,
                &v.specialized,
                instrumenter.get_specialized(),
            ),
        })
    }

    fn select(
        &self,
        if_t: &SpecSplitValue,
        if_f: &SpecSplitValue,
        tp: &Type,
        instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self.unspecialized.select(
                &if_t.unspecialized,
                &if_f.unspecialized,
                tp,
                instrumenter.get_unspecialized(),
            ),
            specialized: self.specialized.select(
                &if_t.specialized,
                &if_f.specialized,
                tp,
                instrumenter.get_specialized(),
            ),
        }
    }

    fn constrain(
        a: &SpecSplitValue,
        b: &SpecSplitValue,
        c: &SpecSplitValue,
        instrumenter: &mut CostAnalysis,
    ) -> Result<(), AssertionFailure> {
        Value::constrain(
            &a.unspecialized,
            &b.unspecialized,
            &c.unspecialized,
            instrumenter.get_unspecialized(),
        )?;
        Value::constrain(
            &a.specialized,
            &b.specialized,
            &c.specialized,
            instrumenter.get_specialized(),
        )?;
        Ok(())
    }

    // Witness asserts and rangechecks are lowered to explicit Constrain/Lookup ops before the
    // cost analysis runs (and those are costed via `record_constrain`/`record_lookup`), so any
    // op still in these high-level forms carries no cost of its own. The cost estimator also
    // runs over fully-symbolic inputs, so these never fold to a constant that could fail.
    fn assert_bool(&self, _instrumenter: &mut CostAnalysis) -> Result<(), AssertionFailure> {
        Ok(())
    }

    fn assert_cmp(
        _kind: CmpKind,
        _a: &Self,
        _b: &Self,
        _bits: Option<usize>,
        _instrumenter: &mut CostAnalysis,
    ) -> Result<(), AssertionFailure> {
        Ok(())
    }

    fn rangecheck(
        &self,
        _max_bits: usize,
        _instrumenter: &mut CostAnalysis,
    ) -> Result<(), AssertionFailure> {
        Ok(())
    }

    fn to_bits(
        &self,
        endianness: Endianness,
        size: usize,
        _tp: &Type,
        _instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        SpecSplitValue {
            unspecialized: self.unspecialized.to_bits(&endianness, size),
            specialized: self.specialized.to_bits(&endianness, size),
        }
    }

    fn to_radix(
        &self,
        radix: &Radix<SpecSplitValue>,
        endianness: Endianness,
        size: usize,
        _tp: &Type,
        _instrumenter: &mut CostAnalysis,
    ) -> SpecSplitValue {
        let spec_radix = match radix {
            Radix::Dyn(v) => Radix::Dyn(v.specialized.clone()),
            Radix::Bytes => Radix::Bytes,
        };
        let unspec_radix = match radix {
            Radix::Dyn(v) => Radix::Dyn(v.unspecialized.clone()),
            Radix::Bytes => Radix::Bytes,
        };
        SpecSplitValue {
            unspecialized: self
                .unspecialized
                .to_radix(&unspec_radix, &endianness, size),
            specialized: self.specialized.to_radix(&spec_radix, &endianness, size),
        }
    }

    fn try_constant_bool(&self, _ctx: &mut CostAnalysis) -> Result<bool, AssertionFailure> {
        let specialized = match &self.specialized {
            Value::Int(v) if v.bits() == 1 => !v.is_zero(),
            _ => ice!(
                "Expected constant bool, got specialized={:?}",
                self.specialized
            ),
        };
        let unspecialized = match &self.unspecialized {
            Value::Int(v) if v.bits() == 1 => !v.is_zero(),
            _ => ice!(
                "Expected constant bool, got unspecialized={:?}",
                self.unspecialized
            ),
        };
        // The unspecialized world is a blinding-refinement of the specialized one: both are seeded
        // identically and every value op is symmetric, with the only asymmetry being
        // `blind_unspecialized`, which coarsens a concrete leaf to `Unknown` — never to a _different_
        // concrete. So a branch condition that is a concrete bool in both worlds must agree; a
        // divergence here is a specializer/writeback miscompilation, not a benign dead path.
        assert_eq!(
            specialized, unspecialized,
            "ICE: branch condition diverged between the specialized and unspecialized cost-analysis worlds"
        );
        Ok(specialized)
    }

    fn of_int(v: &IntBits, _ctx: &mut CostAnalysis) -> Self {
        Self {
            unspecialized: Value::Int(v.clone()),
            specialized: Value::Int(v.clone()),
        }
    }

    fn of_field(f: Field, _ctx: &mut CostAnalysis) -> Self {
        Self {
            unspecialized: Value::Field(f),
            specialized: Value::Field(f),
        }
    }

    fn of_blob(_elem_type: Type, values: Vec<Self>, _ctx: &mut CostAnalysis) -> Self {
        let (unspecialized, specialized) = values
            .into_iter()
            .map(|v| (v.unspecialized, v.specialized))
            .unzip();
        Self {
            unspecialized: Value::Blob(unspecialized),
            specialized: Value::Blob(specialized),
        }
    }

    fn expect_blob(&self, _ctx: &mut CostAnalysis) -> Vec<Self> {
        match (&self.unspecialized, &self.specialized) {
            (Value::Blob(unspecialized), Value::Blob(specialized)) => {
                // The two worlds are structurally identical up to blinding (which only coarsens
                // leaves to `Unknown`, never changes a blob's shape), so their lengths must match;
                // a mismatch is a miscompilation, not a recoverable condition.
                assert_eq!(
                    unspecialized.len(),
                    specialized.len(),
                    "ICE: blob length diverged between the specialized and unspecialized cost-analysis worlds"
                );
                unspecialized
                    .iter()
                    .cloned()
                    .zip(specialized.iter().cloned())
                    .map(|(unspecialized, specialized)| Self {
                        unspecialized,
                        specialized,
                    })
                    .collect()
            }
            _ => ice!(
                "Expected blob, got unspecialized={:?}, specialized={:?}",
                self.unspecialized,
                self.specialized
            ),
        }
    }

    fn alloc(value: &Self, _ctx: &mut CostAnalysis) -> Self {
        Self {
            unspecialized: Value::Pointer(Rc::new(RefCell::new(value.unspecialized.clone()))),
            specialized: Value::Pointer(Rc::new(RefCell::new(value.specialized.clone()))),
        }
    }

    fn write_witness(&self, _tp: Option<&Type>, _ctx: &mut CostAnalysis) -> Self {
        Self {
            unspecialized: Value::WitnessOf(Box::new(self.unspecialized.clone())),
            specialized: Value::WitnessOf(Box::new(self.specialized.clone())),
        }
    }

    fn fresh_witness(result_type: &Type, _ctx: &mut CostAnalysis) -> Self {
        let kind = ScalarKind::from_type(result_type);
        Self {
            unspecialized: Value::WitnessOf(Box::new(Value::Unknown(kind))),
            specialized: Value::WitnessOf(Box::new(Value::Unknown(kind))),
        }
    }

    fn write_witness_at(&self, _column: &Self, ctx: &mut CostAnalysis) -> Self {
        self.write_witness(None, ctx)
    }

    fn fresh_witness_at(result_type: &Type, _column: &Self, ctx: &mut CostAnalysis) -> Self {
        Self::fresh_witness(result_type, ctx)
    }

    fn reserve_witnesses_at(_count: usize, _ctx: &mut CostAnalysis) {}

    fn mem_op(&self, _kind: RefCountOp, _ctx: &mut CostAnalysis) {}

    fn spread(&self, value_bits: usize, _instrumenter: &mut CostAnalysis) -> Self {
        Self {
            unspecialized: self.unspecialized.spread_op(value_bits),
            specialized: self.specialized.spread_op(value_bits),
        }
    }

    fn unspread(&self, value_bits: usize, _instrumenter: &mut CostAnalysis) -> (Self, Self) {
        let (unspec_odd, unspec_even) = self.unspecialized.unspread_op(value_bits);
        let (spec_odd, spec_even) = self.specialized.unspread_op(value_bits);
        (
            Self {
                unspecialized: unspec_odd,
                specialized: spec_odd,
            },
            Self {
                unspecialized: unspec_even,
                specialized: spec_even,
            },
        )
    }
}

/// Ordered by function, then by parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FunctionSignature {
    id: FunctionId,
    params: Vec<ValueSignature>,
}

impl FunctionSignature {
    #[cfg(test)]
    pub(crate) fn new(id: FunctionId, params: Vec<ValueSignature>) -> Self {
        Self { id, params }
    }

    pub fn pretty_print(&self, ssa: &HLSSA, all_params: bool) -> String {
        let fn_body = ssa.get_function(self.id);
        let name = fn_body.get_name();
        let params = self
            .params
            .iter()
            .map(|v| v.pretty_print(all_params))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{}#[{}]", name, params)
    }

    pub fn get_fun_id(&self) -> FunctionId {
        self.id
    }

    pub fn get_params(&self) -> &[ValueSignature] {
        &self.params
    }
}

trait OpInstrumenter {
    fn field(&self) -> FieldConfig;
    fn record_constrain(&mut self);
    fn record_high_degree_mul(&mut self);
    /// `unconditional` is true when the lookup's flag is the literal constant `1`; such lookups
    /// spill bit chunks to the free `b·(b−1) = 0` form (no gating witness).
    fn record_lookup(&mut self, target: &LookupTarget<Value>, unconditional: bool);
}

trait FunctionInstrumenter {
    fn get_specialized(&mut self) -> &mut dyn OpInstrumenter;
    fn get_unspecialized(&mut self) -> &mut dyn OpInstrumenter;
    fn record_call(&mut self, sig: FunctionSignature);
    fn seal(self: Box<Self>) -> FunctionCost;
}

/// Raw circuit-cost events for one symbolic execution of a function, exactly as the executor
/// saw them. Recording only counts what happened; turning the events into constraint and table
/// costs is interpretation, done on read by the derivation methods below.
#[derive(Debug, Clone)]
struct Instrumenter {
    field: FieldConfig,
    constrains: usize,
    high_degree_muls: usize,

    /// Rangecheck lookup requests by `(width, is_unconditional)` — `true` when the lookup's flag is
    /// the literal constant `1`, which lets its bit chunks spill to the free `b·(b−1)=0` form.
    rangecheck_lookups: HashMap<(u8, bool), usize>,

    /// Spread lookup requests by `(width, is_unconditional)`; see `rangecheck_lookups`.
    spread_lookups: HashMap<(u8, bool), usize>,

    /// Powers-of-two lookup requests by table size `s`, i.e. `log2` of the shifted width.
    ///
    /// Keyed by `s` alone rather than by `(s, is_unconditional)` like the two above: those spill
    /// into chunks whose cost depends on the flag, but a `Pow2` lookup never spills.
    pow2_lookups: HashMap<u8, usize>,
    array_lookups: usize,
}

impl OpInstrumenter for Instrumenter {
    fn field(&self) -> FieldConfig {
        self.field
    }

    fn record_constrain(&mut self) {
        self.constrains += 1;
    }

    fn record_high_degree_mul(&mut self) {
        self.high_degree_muls += 1;
    }

    fn record_lookup(&mut self, target: &LookupTarget<Value>, unconditional: bool) {
        match target {
            LookupTarget::Rangecheck(bits) => self.record_rangecheck_lookup(*bits, unconditional),
            LookupTarget::DynRangecheck(_) => {
                // `to_radix` lowers its (asserted radix-256) digit checks to static 8-bit
                // rangechecks, so none survive to cost analysis.
                ice_unreachable!(
                    "DynRangecheck is lowered to a static 8-bit rangecheck before spilling"
                )
            }
            LookupTarget::Spread(bits) => {
                assert!(*bits >= 1, "spread width must be at least 1 bit");
                *self
                    .spread_lookups
                    .entry((*bits, unconditional))
                    .or_insert(0) += 1;
            }
            LookupTarget::Pow2(size) => {
                *self.pow2_lookups.entry(*size).or_insert(0) += 1;
            }
            LookupTarget::Array(_) => self.array_lookups += 1,
        }
    }
}

/// Interpretation of the raw events, mirroring the lookup-spilling expansion that runs before
/// R1CS generation. Everything here is derived; the struct stores no interpreted state.
impl Instrumenter {
    /// A fresh instrumenter for `field`, with every event count zeroed.
    ///
    /// Written out rather than derived from `Default`: [`FieldConfig`] has no `Default`, so that a
    /// carrier cannot acquire a field without being handed one.
    fn new(field: FieldConfig) -> Instrumenter {
        Instrumenter {
            field,
            constrains: 0,
            high_degree_muls: 0,
            rangecheck_lookups: HashMap::default(),
            spread_lookups: HashMap::default(),
            pow2_lookups: HashMap::default(),
            array_lookups: 0,
        }
    }

    fn record_rangecheck_lookup(&mut self, bits: u8, unconditional: bool) {
        assert!(bits >= 1, "rangecheck width must be at least 1 bit");
        *self
            .rangecheck_lookups
            .entry((bits, unconditional))
            .or_insert(0) += 1;
    }

    /// 8-bit rangecheck table lookups after spilling: a w-bit rangecheck (w >= 2) becomes one
    /// lookup per full byte plus two for a leftover partial byte. 1-bit rangechecks never reach
    /// the table (see [`Self::rangecheck_one_constraints`]).
    fn final_rangecheck8_lookups(&self) -> usize {
        self.rangecheck_lookups
            .iter()
            .map(|(&(bits, _), &count)| {
                let bits = bits as usize;
                let per_lookup = match bits {
                    1 => 0,
                    8 => 1,
                    _ => bits / 8 + if bits % 8 > 0 { 2 } else { 0 },
                };
                per_lookup * count
            })
            .sum()
    }

    /// 1-bit rangechecks spill to the algebraic b*(b-1) = 0. (Guarded checks spend one more
    /// constraint to gate that, but the estimate doesn't track lookup flags.)
    fn rangecheck_one_constraints(&self) -> usize {
        self.rangecheck_lookups
            .iter()
            .filter(|((bits, _), _)| *bits == 1)
            .map(|(_, &count)| count)
            .sum()
    }

    /// Spread table lookups after spilling: widths >= 16 are split into chunks of at most
    /// 8 bits each.
    fn final_spread_lookups(&self) -> HashMap<u8, usize> {
        let mut r: HashMap<u8, usize> = HashMap::default();
        for (&(bits, _), &count) in self.spread_lookups.iter() {
            if bits >= 16 {
                assert!(
                    bits <= 128,
                    "wide Spread lookup spilling currently supports widths up to 128 bits, got {bits}"
                );
                let bits = bits as usize;
                let mut offset = 0usize;
                while offset < bits {
                    let chunk_bits = (bits - offset).min(8) as u8;
                    *r.entry(chunk_bits).or_insert(0) += count;
                    offset += chunk_bits as usize;
                }
            } else {
                *r.entry(bits).or_insert(0) += count;
            }
        }
        r
    }

    /// One recombination constraint per wide (>= 16 bit) spread that spilling splits up.
    fn spilled_wide_spread_constraints(&self) -> usize {
        self.spread_lookups
            .iter()
            .filter(|((bits, _), _)| *bits >= 16)
            .map(|(_, count)| *count)
            .sum()
    }

    fn total_table_lookups(&self) -> usize {
        self.final_rangecheck8_lookups()
            + self.final_spread_lookups().values().sum::<usize>()
            + self.pow2_lookups.values().sum::<usize>()
            + self.array_lookups
    }

    fn uses_rangecheck_table(&self) -> bool {
        self.rangecheck_lookups.keys().any(|(bits, _)| *bits >= 2)
    }

    // Array table _allocation_ is deliberately not costed anywhere below: tables are
    // circuit-global (allocated once per distinct array, whichever function touches it first),
    // so a per-function instrumenter has no sound way to attribute that cost. Only the
    // recurring per-lookup cost is counted.

    fn table_allocation_constraints(&self) -> usize {
        let range_constraints = if self.uses_rangecheck_table() {
            (1usize << 8) + 1
        } else {
            0
        };
        // Both operands of a spread entry are compile-time constants, so each
        // entry is a single folded constraint: 2^bits per-entry constraints
        // plus one sum constraint.
        let spread_constraints = self
            .final_spread_lookups()
            .keys()
            .filter(|bits| **bits >= 2)
            .map(|bits| (1usize << *bits as usize) + 1)
            .sum::<usize>();

        // A `Pow2` entry folds for the same reason a spread one does: both columns are compile-time
        // constants, so it is `rows + 1` constraints. Costed per-function like spread rather than
        // skipped like array, because the table is keyed by width, so any function reaching one
        // implies it.
        let pow2_constraints = self
            .pow2_lookups
            .keys()
            .map(|size| (1usize << *size as usize) + 1)
            .sum::<usize>();
        range_constraints + spread_constraints + pow2_constraints
    }

    fn lookup_data_constraints(&self) -> usize {
        self.final_rangecheck8_lookups()
            + self
                .final_spread_lookups()
                .values()
                .map(|count| count * 2)
                .sum::<usize>()
            + self
                .pow2_lookups
                .values()
                .map(|count| count * 2)
                .sum::<usize>()
            + self.array_lookups * 2
    }

    fn recurring_constraints(&self) -> usize {
        self.constrains
            + self.high_degree_muls
            + self.rangecheck_one_constraints()
            + self.spilled_wide_spread_constraints()
            + self.lookup_data_constraints()
    }

    fn total_constraints(&self) -> usize {
        self.recurring_constraints() + self.table_allocation_constraints()
    }

    fn allocated_lookup_table_rows(&self) -> usize {
        let range_rows = if self.uses_rangecheck_table() {
            1usize << 8
        } else {
            0
        };

        let spread_rows = self
            .final_spread_lookups()
            .keys()
            .filter(|bits| **bits >= 2)
            .map(|bits| 1usize << *bits as usize)
            .sum::<usize>();

        let pow2_rows = self
            .pow2_lookups
            .keys()
            .map(|size| 1usize << *size as usize)
            .sum::<usize>();

        range_rows + spread_rows + pow2_rows
    }

    fn detail_line(&self) -> String {
        format!(
            "constrain={}, high_deg_mul={}, lookups={}, table_rows={}, table_constraints={}",
            self.constrains,
            self.high_degree_muls,
            self.total_table_lookups(),
            self.allocated_lookup_table_rows(),
            self.table_allocation_constraints()
        )
    }
}

#[derive(Debug, Clone)]
pub struct FunctionCost {
    calls: HashMap<FunctionSignature, usize>,
    raw: Instrumenter,
    specialized: Instrumenter,
}

impl FunctionInstrumenter for FunctionCost {
    fn get_specialized(&mut self) -> &mut dyn OpInstrumenter {
        &mut self.specialized
    }

    fn get_unspecialized(&mut self) -> &mut dyn OpInstrumenter {
        &mut self.raw
    }

    fn record_call(&mut self, sig: FunctionSignature) {
        *self.calls.entry(sig).or_insert(0) += 1;
    }

    fn seal(self: Box<Self>) -> FunctionCost {
        *self
    }
}

pub struct DummyInstrumenter {
    field: FieldConfig,
}

impl FunctionInstrumenter for DummyInstrumenter {
    fn get_specialized(&mut self) -> &mut dyn OpInstrumenter {
        self
    }

    fn get_unspecialized(&mut self) -> &mut dyn OpInstrumenter {
        self
    }

    fn record_call(&mut self, _: FunctionSignature) {}

    fn seal(self: Box<Self>) -> FunctionCost {
        ice!("DummyInstrumenter cannot be sealed");
    }
}

impl OpInstrumenter for DummyInstrumenter {
    fn field(&self) -> FieldConfig {
        self.field
    }

    fn record_constrain(&mut self) {}
    fn record_high_degree_mul(&mut self) {}
    fn record_lookup(&mut self, _: &LookupTarget<Value>, _: bool) {}
}

pub struct CostAnalysis {
    field: FieldConfig,
    entry_point: Option<FunctionSignature>,
    functions: HashMap<FunctionSignature, FunctionCost>,
    cache: HashMap<FunctionSignature, Vec<ValueSignature>>,
    stack: Vec<(FunctionSignature, Box<dyn FunctionInstrumenter>)>,
}

impl symbolic_executor::Context<SpecSplitValue> for CostAnalysis {
    fn on_call(
        &mut self,
        func: FunctionId,
        params: &mut [SpecSplitValue],
        param_types: &[&Type],
        result_types: &[Type],
        unconstrained: bool,
    ) -> Option<Vec<SpecSplitValue>> {
        if unconstrained {
            fn unknown_value(ty: &Type) -> Value {
                match &ty.expr {
                    TypeExpr::Field => Value::Unknown(ScalarKind::Field),
                    TypeExpr::Int(s) => Value::Unknown(ScalarKind::Int(*s)),
                    TypeExpr::Array(elem, size) => {
                        Value::array((0..*size).map(|_| unknown_value(elem)).collect())
                    }
                    TypeExpr::Tuple(_) => ice_non_elided_tuple(),
                    TypeExpr::WitnessOf(inner) => Value::WitnessOf(Box::new(unknown_value(inner))),
                    TypeExpr::Ref(inner) => {
                        Value::Pointer(Rc::new(RefCell::new(unknown_value(inner))))
                    }
                    _ => ice!("Unsupported type for unknown value: {:?}", ty),
                }
            }
            return Some(
                result_types
                    .iter()
                    .map(|ty| {
                        let v = unknown_value(ty);
                        SpecSplitValue {
                            unspecialized: v.clone(),
                            specialized: v,
                        }
                    })
                    .collect(),
            );
        }

        for (pval, _ptype) in params.iter_mut().zip(param_types.iter()) {
            pval.blind();
        }

        // Build signature from the specialized side — this captures concrete
        // non-witness values that the specializer can bake in
        let inputs_sig: Vec<ValueSignature> = params
            .iter()
            .map(|pval| pval.specialized.make_unspecialized_sig())
            .collect();

        let sig = FunctionSignature {
            id: func,
            params: inputs_sig,
        };

        // It's unsafe to use a cache for functions that take pointers,
        // as these could get modified. We can improve in the future by
        // also caching the final results of all input ptrs.
        let ptrs = param_types.iter().any(|tp| tp.contains_ptrs());
        if !ptrs {
            if let Some(cached) = self.cache.get(&sig).cloned() {
                self.register_cached_call(sig.clone());
                return Some(
                    cached
                        .iter()
                        .map(|v| SpecSplitValue {
                            unspecialized: v.to_value(),
                            specialized: v.to_value(),
                        })
                        .collect(),
                );
            }
        }

        self.enter_call(sig);
        None
    }

    fn on_return(&mut self, returns: &mut [SpecSplitValue], _return_types: &[Type]) {
        for rval in returns.iter_mut() {
            rval.blind();
        }

        let sig = self.exit_call();

        let mut caches = vec![];

        for rval in returns.iter() {
            caches.push(rval.specialized.make_unspecialized_sig());
        }

        self.cache.insert(sig.clone(), caches);
    }

    fn on_jmp(
        &mut self,
        _target: crate::compiler::ssa::BlockId,
        params: &mut [SpecSplitValue],
        _param_types: &[&Type],
    ) {
        for pval in params.iter_mut() {
            pval.blind_unspecialized();
        }
    }

    fn lookup(
        &mut self,
        target: LookupTarget<SpecSplitValue>,
        _args: Vec<SpecSplitValue>,
        flag: SpecSplitValue,
    ) {
        // A flag that folds to the constant 1 means the lookup is unconditional, so its spilled bit
        // chunks take the free algebraic form. `as_field_const` treats `U(_,1)`/`Field(1)` alike.
        let field = self.field;
        let one = Some(field.constant(1u64));
        let unspecialized_target = target.map(|v| v.unspecialized.clone());
        self.get_unspecialized().record_lookup(
            &unspecialized_target,
            flag.unspecialized.as_field_const(field) == one,
        );

        let specialized_target = target.map(|v| v.specialized.clone());
        self.get_specialized().record_lookup(
            &specialized_target,
            flag.specialized.as_field_const(field) == one,
        );
    }

    fn todo(&mut self, payload: &str, _result_types: &[Type]) -> Vec<SpecSplitValue> {
        ice!("Todo opcode encountered in CostAnalysis: {}", payload);
    }

    fn slice_push(
        &mut self,
        slice: &SpecSplitValue,
        pushed_values: &[SpecSplitValue],
        dir: SliceOpDir,
    ) -> SpecSplitValue {
        let new_unspec = match &slice.unspecialized {
            Value::Array(values) => {
                let pushed = pushed_values.iter().map(|v| v.unspecialized.clone());
                let new_values = match dir {
                    SliceOpDir::Front => pushed.chain(values.as_ref().iter().cloned()).collect(),
                    SliceOpDir::Back => values.as_ref().iter().cloned().chain(pushed).collect(),
                };
                Value::array(new_values)
            }
            Value::UnknownSlice => Value::UnknownSlice,
            _ => ice!("Cannot push to {:?}", slice.unspecialized),
        };
        let new_spec = match &slice.specialized {
            Value::Array(values) => {
                let pushed = pushed_values.iter().map(|v| v.specialized.clone());
                let new_values = match dir {
                    SliceOpDir::Front => pushed.chain(values.as_ref().iter().cloned()).collect(),
                    SliceOpDir::Back => values.as_ref().iter().cloned().chain(pushed).collect(),
                };
                Value::array(new_values)
            }
            Value::UnknownSlice => Value::UnknownSlice,
            _ => ice!("Cannot push to {:?}", slice.specialized),
        };
        SpecSplitValue {
            unspecialized: new_unspec,
            specialized: new_spec,
        }
    }

    fn slice_len(&mut self, slice: &SpecSplitValue) -> SpecSplitValue {
        let unspec = match &slice.unspecialized {
            Value::Array(values) => Value::int(32, values.len() as u128),
            Value::UnknownSlice => Value::Unknown(ScalarKind::Int(32)),
            _ => ice!("Cannot get length of {:?}", slice.unspecialized),
        };
        let spec = match &slice.specialized {
            Value::Array(values) => Value::int(32, values.len() as u128),
            Value::UnknownSlice => Value::Unknown(ScalarKind::Int(32)),
            _ => ice!("Cannot get length of {:?}", slice.specialized),
        };
        SpecSplitValue {
            unspecialized: unspec,
            specialized: spec,
        }
    }

    fn on_guard(
        &mut self,
        inner: &crate::compiler::ssa::hlssa::OpCode,
        _condition: &SpecSplitValue,
        inputs: Vec<&SpecSplitValue>,
        result_types: Vec<&Type>,
    ) -> Vec<SpecSplitValue> {
        fn unknown_value(ty: &Type) -> Value {
            match &ty.expr {
                TypeExpr::Field | TypeExpr::Int(_) => Value::Unknown(ScalarKind::from_type(ty)),
                TypeExpr::Array(elem, size) => {
                    Value::array((0..*size).map(|_| unknown_value(elem)).collect())
                }
                TypeExpr::Tuple(_) => ice_non_elided_tuple(),
                TypeExpr::WitnessOf(inner) => Value::WitnessOf(Box::new(unknown_value(inner))),
                TypeExpr::Ref(inner) => Value::Pointer(Rc::new(RefCell::new(unknown_value(inner)))),
                _ => ice!("Unsupported type for unknown value: {:?}", ty),
            }
        }

        // Nuke ptr contents for effectful ptr ops
        if let crate::compiler::ssa::hlssa::OpCode::Store { .. } = inner {
            // First input is the ptr
            if let Some(ptr_val) = inputs.first() {
                if let Value::Pointer(p) = &ptr_val.unspecialized {
                    *p.borrow_mut() = Value::Unknown(ScalarKind::Field);
                }
                if let Value::Pointer(p) = &ptr_val.specialized {
                    *p.borrow_mut() = Value::Unknown(ScalarKind::Field);
                }
            }
        }

        // Create unknown values for all results
        result_types
            .iter()
            .map(|ty| {
                let v = unknown_value(ty);
                SpecSplitValue {
                    unspecialized: v.clone(),
                    specialized: v,
                }
            })
            .collect()
    }
}

pub struct SpecializationSummary {
    pub calls: usize,
    pub raw_constraints: usize,
    pub specialized_constraints: usize,
    pub specialization_total_savings: usize,
}

pub struct Summary {
    total_constraints: usize,
    total_savings_to_make: usize,
    pub functions: HashMap<FunctionSignature, SpecializationSummary>,
    /// Whole-program rangecheck lookup requests by `(original width, is_unconditional)`
    /// (call-multiplicity weighted, before any spilling into chunks). Consumed by `LookupSizing`,
    /// which prices unconditional lookups' width-1 chunks at zero (their bit-bounds are free).
    pub global_rangecheck_lookups: HashMap<(u8, bool), usize>,
    /// Whole-program spread lookup requests by `(original width, is_unconditional)`.
    pub global_spread_lookups: HashMap<(u8, bool), usize>,
}

#[derive(Default)]
struct AggregatedConstraintCost {
    recurring_constraints: usize,
    rangecheck_lookups: HashMap<u8, usize>,
    final_spread_lookups: HashMap<u8, usize>,
    pow2_lookups: HashMap<u8, usize>,
}

impl AggregatedConstraintCost {
    fn add(&mut self, cost: &Instrumenter, calls: usize) {
        if calls == 0 {
            return;
        }
        self.recurring_constraints += cost.recurring_constraints() * calls;
        for (&(bits, _), &count) in cost.rangecheck_lookups.iter() {
            *self.rangecheck_lookups.entry(bits).or_insert(0) += count * calls;
        }
        for (bits, count) in cost.final_spread_lookups() {
            *self.final_spread_lookups.entry(bits).or_insert(0) += count * calls;
        }
        for (&size, &count) in cost.pow2_lookups.iter() {
            *self.pow2_lookups.entry(size).or_insert(0) += count * calls;
        }
    }

    fn shared_table_constraints(&self) -> usize {
        let range_constraints = if self.rangecheck_lookups.keys().any(|bits| *bits >= 2) {
            (1usize << 8) + 1
        } else {
            0
        };

        // `rows + 1`, matching `Instrumenter::table_allocation_constraints` and the layout the
        // codegen actually emits (`Table::profile_size`, `LookupTableSpec::constraint_slots`): a
        // spread entry folds to a single constraint because both its columns are compile-time
        // constants.
        let spread_constraints = self
            .final_spread_lookups
            .keys()
            .filter(|bits| **bits >= 2)
            .map(|bits| (1usize << *bits as usize) + 1)
            .sum::<usize>();

        let pow2_constraints = self
            .pow2_lookups
            .keys()
            .map(|size| (1usize << *size as usize) + 1)
            .sum::<usize>();

        range_constraints + spread_constraints + pow2_constraints
    }

    fn total_constraints(&self) -> usize {
        self.recurring_constraints + self.shared_table_constraints()
    }
}

impl Summary {
    pub fn pretty_print(&self, ssa: &HLSSA) -> String {
        let mut r = String::new();
        r += &format!("Total constraints: {}\n", self.total_constraints);
        let savings_pct = if self.total_constraints == 0 {
            0.0
        } else {
            self.total_savings_to_make as f64 / self.total_constraints as f64 * 100.0
        };
        r += &format!(
            "Total savings to make: {} ({:.1}%)\n",
            self.total_savings_to_make, savings_pct
        );
        for (sig, summary) in self
            .functions
            .iter()
            .sorted_by_key(|(_, s)| s.specialization_total_savings)
            .rev()
        {
            r += &format!("Function {}\n", sig.pretty_print(ssa, false));
            r += &format!("  Called times: {}\n", summary.calls);
            r += &format!("  Raw constraints: {}\n", summary.raw_constraints);
            r += &format!(
                "  Specialized constraints: {}\n",
                summary.specialized_constraints
            );
            r += &format!(
                "  Specialization total savings: {}\n",
                summary.specialization_total_savings
            );
        }

        r
    }
}

impl CostAnalysis {
    fn register_cached_call(&mut self, sig: FunctionSignature) {
        if !self.stack.is_empty() {
            let (_, cost) = self.stack.last_mut().unwrap();
            cost.record_call(sig.clone());
        }
    }

    fn enter_call(&mut self, sig: FunctionSignature) {
        let field = self.field;
        if !self.stack.is_empty() {
            let (_, cost) = self.stack.last_mut().unwrap();
            cost.record_call(sig.clone());
        }
        if self.entry_point.is_none() {
            self.entry_point = Some(sig.clone());
        }
        if self.functions.contains_key(&sig) {
            self.stack
                .push((sig, Box::new(DummyInstrumenter { field })));
        } else {
            let instrumenter = FunctionCost {
                calls: HashMap::default(),
                raw: Instrumenter::new(field),
                specialized: Instrumenter::new(field),
            };
            self.stack.push((sig, Box::new(instrumenter)));
        }
    }

    fn exit_call(&mut self) -> FunctionSignature {
        let (sig, instrumenter) = self.stack.pop().unwrap();
        if !self.functions.contains_key(&sig) {
            let instrumenter = instrumenter.seal();
            self.functions.insert(sig.clone(), instrumenter);
        }
        sig
    }

    /// Seal any frames left on the stack after a symbolic execution aborted via an
    /// `AssertionFailure` (so `on_return` never ran). The partial costs are irrelevant — a program
    /// that statically violates a constraint is rejected by R1CS generation — but the per-function
    /// maps must stay consistent (the entry point in particular must be present) so
    /// `summarize`/`walk_call_tree` do not panic on a missing function.
    fn finalize_aborted(&mut self) {
        while !self.stack.is_empty() {
            self.exit_call();
        }
    }

    fn get_specialized(&mut self) -> &mut dyn OpInstrumenter {
        self.stack.last_mut().unwrap().1.as_mut().get_specialized()
    }

    fn get_unspecialized(&mut self) -> &mut dyn OpInstrumenter {
        self.stack
            .last_mut()
            .unwrap()
            .1
            .as_mut()
            .get_unspecialized()
    }

    pub fn seal(self) -> HashMap<FunctionSignature, FunctionCost> {
        self.functions
    }

    pub fn pretty_print(&self, ssa: &HLSSA) -> String {
        let mut r = String::new();
        for (sig, cost) in self.functions.iter() {
            r += &format!("Function {}\n", sig.pretty_print(ssa, false));
            r += &format!("  Calls:\n");
            for (sig, count) in cost.calls.iter() {
                r += &format!("    {}: {} times\n", sig.pretty_print(ssa, false), count);
            }
            r += &format!("  Raw constraints: {}\n", cost.raw.total_constraints());
            r += &format!("  Raw detail: {}\n", cost.raw.detail_line());
            r += &format!(
                "  Specialized constraints: {}\n",
                cost.specialized.total_constraints()
            );
            r += &format!("  Specialized detail: {}\n", cost.specialized.detail_line());
        }
        r
    }

    pub fn summarize(&self) -> Summary {
        let mut r = Summary {
            functions: HashMap::default(),
            total_constraints: 0,
            total_savings_to_make: 0,
            global_rangecheck_lookups: HashMap::default(),
            global_spread_lookups: HashMap::default(),
        };
        for (sig, cost) in self.functions.iter() {
            r.functions.insert(
                sig.clone(),
                SpecializationSummary {
                    calls: 0,
                    raw_constraints: cost.raw.recurring_constraints(),
                    specialized_constraints: cost.specialized.recurring_constraints(),
                    specialization_total_savings: 0,
                },
            );
        }
        self.walk_call_tree(&mut r, 1, self.entry_point.as_ref().unwrap());

        let mut aggregate = AggregatedConstraintCost::default();
        for (sig, summary) in r.functions.iter_mut() {
            summary.specialization_total_savings = summary
                .raw_constraints
                .saturating_sub(summary.specialized_constraints)
                * summary.calls;
            r.total_savings_to_make += summary.specialization_total_savings;
            let raw = &self.functions[sig].raw;
            aggregate.add(raw, summary.calls);
            // Aggregate the _raw_ (un-spilled) lookup widths for the table-size optimizer.
            // Note `AggregatedConstraintCost` pre-splits spreads into bytes via
            // `final_spread_lookups()`; the optimizer needs the original widths instead.
            for (&key, &count) in raw.rangecheck_lookups.iter() {
                *r.global_rangecheck_lookups.entry(key).or_insert(0) += count * summary.calls;
            }
            for (&key, &count) in raw.spread_lookups.iter() {
                *r.global_spread_lookups.entry(key).or_insert(0) += count * summary.calls;
            }
        }
        r.total_constraints = aggregate.total_constraints();
        r
    }

    fn walk_call_tree(&self, summary: &mut Summary, mul: usize, from_sig: &FunctionSignature) {
        let from = self.functions.get(&from_sig).unwrap();
        let from_summary = summary.functions.get_mut(from_sig).unwrap();
        from_summary.calls += mul;
        for (sig, count) in from.calls.iter() {
            self.walk_call_tree(summary, count * mul, sig);
        }
    }
}

pub struct CostEstimator {}

impl CostEstimator {
    pub fn new() -> Self {
        Self {}
    }

    #[instrument(skip_all, name = "CostEstimator::run")]
    pub fn run(&self, ssa: &HLSSA, type_info: &TypeInfo) -> CostAnalysis {
        let main_sig = self.make_main_sig(ssa);
        let mut costs = CostAnalysis {
            field: ssa.field(),
            functions: HashMap::default(),
            stack: vec![],
            entry_point: Some(main_sig.clone()),
            cache: HashMap::default(),
        };

        self.run_fn_from_signature(ssa, type_info, main_sig, &mut costs);

        costs
    }

    fn run_fn_from_signature(
        &self,
        ssa: &HLSSA,
        type_info: &TypeInfo,
        sig: FunctionSignature,
        costs: &mut CostAnalysis,
    ) {
        let inputs: Vec<SpecSplitValue> = sig
            .params
            .iter()
            .map(|param| SpecSplitValue {
                // We need to call `to_value` twice, to avoid pointer aliasing.
                unspecialized: param.to_value(),
                specialized: param.to_value(),
            })
            .collect();
        // Upstream constant folding can make a constraint's operands compile-time constants, so
        // the cost estimator can reach a statically-violated assertion even on symbolic inputs
        // (e.g. an `execution_failure` program with an unsatisfiable constraint). That is not a
        // bug here: the cost accumulated in `costs` so far is kept, and R1CS generation is the
        // canonical reporter that rejects the program. So we stop costing this function rather
        // than crashing compilation.
        if let Err(failure) = SymbolicExecutor::new().run(ssa, type_info, sig.id, inputs, costs) {
            debug!(
                message = %"cost analysis: statically-violated assertion; stopping cost estimation for this function",
                failure = %failure
            );
            costs.finalize_aborted();
        }
    }

    fn type_to_unknown_sig(&self, tp: &Type) -> ValueSignature {
        match &tp.expr {
            TypeExpr::Field => ValueSignature::Unknown(ScalarKind::Field),
            TypeExpr::Int(s) => ValueSignature::Unknown(ScalarKind::Int(*s)),
            TypeExpr::WitnessOf(inner) => {
                ValueSignature::WitnessOf(Box::new(self.type_to_unknown_sig(inner)))
            }
            TypeExpr::Array(elem, len) => {
                let elem_sig = self.type_to_unknown_sig(elem);
                ValueSignature::Array(vec![elem_sig; *len])
            }
            TypeExpr::Slice(elem) => {
                let elem_sig = self.type_to_unknown_sig(elem);
                ValueSignature::Array(vec![elem_sig; 0])
            }
            TypeExpr::Tuple(_) => ice_non_elided_tuple(),
            TypeExpr::Ref(inner) => {
                ValueSignature::PointerTo(Box::new(self.type_to_unknown_sig(inner)))
            }
            _ => ValueSignature::Unknown(ScalarKind::Field),
        }
    }

    fn make_main_sig(&self, ssa: &HLSSA) -> FunctionSignature {
        let id = ssa.get_unique_entrypoint_id();
        let main_fn = ssa.get_function(id);
        let params = main_fn.get_param_types();
        let params = params
            .iter()
            .map(|param| self.type_to_unknown_sig(param))
            .collect();
        FunctionSignature { id, params }
    }
}

impl Analysis for Summary {
    fn dependencies() -> Vec<AnalysisId> {
        vec![TypeInfo::id()]
    }

    fn compute(ssa: &HLSSA, store: &AnalysisStore) -> Self {
        let type_info = store.get::<TypeInfo>();
        let cost_estimator = CostEstimator::new();
        let cost_analysis = cost_estimator.run(ssa, type_info);
        cost_analysis.summarize()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BinaryArithOpKind, CmpKind, CostEstimator, DummyInstrumenter, ScalarKind, Value,
        ValueSignature,
    };
    use crate::compiler::{
        analysis::{flow_analysis::FlowAnalysis, types::Types},
        pass_manager::{AnalysisStore, Pass},
        passes::instruction_lowering::InstructionLowering,
        ssa::{
            Terminator,
            hlssa::{Constant, Endianness, HLSSA, OpCode, Radix, Type},
        },
    };
    use mavros_artifacts::FieldConfig;
    use mavros_int_semantics::{IntBits, IntOp, corners, residue};
    use std::rc::Rc;

    use crate::compiler::util::host_word;

    /// Whether a value is the one-bit pattern `expected`. `Value` has no `PartialEq`.
    fn is_bit(v: &Value, expected: u128) -> bool {
        matches!(v, Value::Int(p) if *p == IntBits::from_u128(1, expected))
    }

    /// Whether a value is the byte `expected`.
    fn is_byte(v: &Value, expected: u128) -> bool {
        matches!(v, Value::Int(p) if *p == IntBits::from_u128(8, expected))
    }

    /// A write to unshared elements happens in place. A write to shared elements copies them first,
    /// so the other holders see no change.
    #[test]
    fn an_array_write_copies_only_shared_elements() {
        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };
        let elements = |array: &Value| match array {
            Value::Array(elements) => Rc::clone(elements),
            _ => panic!("not an array: {array:?}"),
        };

        let array = Value::array(vec![Value::int(8, 1), Value::int(8, 2)]);
        let unshared = Rc::as_ptr(&elements(&array));
        let written = array.array_set(&Value::int(32, 1), &Value::int(8, 7), &mut dummy);
        assert_eq!(Rc::as_ptr(&elements(&written)), unshared);
        assert!(is_byte(&elements(&written)[1], 7));

        let shared = written.clone();
        let rewritten = written.array_set(&Value::int(32, 0), &Value::int(8, 9), &mut dummy);
        assert!(is_byte(&elements(&rewritten)[0], 9));
        assert!(
            is_byte(&elements(&shared)[0], 1),
            "a write reached another holder of the elements"
        );
    }

    /// A write at an index that is not a constant could land in any slot, so every slot takes the
    /// value. Unshared elements are overwritten in place. Shared ones are replaced, so the other
    /// holders see no change.
    #[test]
    fn an_array_write_at_an_unknown_index_reaches_every_slot() {
        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };
        let elements = |array: &Value| match array {
            Value::Array(elements) => Rc::clone(elements),
            _ => panic!("not an array: {array:?}"),
        };
        let unknown_index = Value::Unknown(ScalarKind::Int(32));

        let array = Value::array(vec![Value::int(8, 1), Value::int(8, 2)]);
        let unshared = Rc::as_ptr(&elements(&array));
        let written = array.array_set(&unknown_index, &Value::int(8, 7), &mut dummy);
        assert_eq!(Rc::as_ptr(&elements(&written)), unshared);
        assert!(elements(&written).iter().all(|slot| is_byte(slot, 7)));

        let shared = written.clone();
        let rewritten = written.array_set(&unknown_index, &Value::int(8, 9), &mut dummy);
        assert!(elements(&rewritten).iter().all(|slot| is_byte(slot, 9)));
        assert!(
            elements(&shared).iter().all(|slot| is_byte(slot, 7)),
            "a write reached another holder of the elements"
        );
    }

    /// A signature prints the value it carries, because that string becomes a function's name.
    #[test]
    fn a_signature_prints_the_value_not_the_pattern() {
        let sig = ValueSignature::Int(IntBits::from_u128(8, 200));
        assert_eq!(sig.pretty_print(true), "200");
        assert_eq!(sig.pretty_print(false), "200");

        // Wider than a host word, so a 128-bit cap in the printing would show.
        let wide = ValueSignature::Int(IntBits::all_ones(200));
        assert_eq!(
            wide.pretty_print(true),
            "1606938044258990275541962092341162602522202993782792835301375"
        );
    }

    /// A `Field -> Int` cast reads the whole canonical decomposition, not the low two limbs.
    #[test]
    fn a_field_to_int_cast_agrees_with_the_constant_folder() {
        use crate::compiler::analysis::click_cooper::lattice;
        use crate::compiler::ssa::hlssa::{CastTarget, Constant};

        let field = FieldConfig::bn254();
        let mut dummy = DummyInstrumenter { field };

        for value in [0u128, 1, 0xDEAD_BEEF, (1u128 << 64) + 7, u128::MAX >> 1] {
            let f = field.constant(value);
            for bits in [1usize, 8, 32, 64, 65, 128] {
                let got = Value::Field(f).cast_op(&CastTarget::Int(bits), &mut dummy);
                let want = lattice::eval_cast(&CastTarget::Int(bits), &Constant::Field(f), field)
                    .expect("the folder casts a field constant to any supported width");

                assert!(
                    matches!((&got, &want), (Value::Int(a), Constant::Int(b)) if a == b),
                    "{value:#x} at {bits} bits: interpreter said {got:?}, folder said {want:?}"
                );
            }
        }
    }

    /// An unknown widens too, since `ValueSignature::Unknown` keys a specialization on its kind,
    /// which is the only width it carries.
    #[test]
    fn an_unknown_carries_the_width_it_was_extended_to() {
        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };

        let widened = Value::Unknown(ScalarKind::Int(8)).sext_op(16, &mut dummy);
        assert!(
            matches!(widened, Value::Unknown(ScalarKind::Int(16))),
            "an unknown int8 sign-extended to 16 is an unknown int16, got {widened:?}"
        );

        // Through a witness wrapper, which is how a witness operand reaches the same arm.
        let wrapped =
            Value::WitnessOf(Box::new(Value::Unknown(ScalarKind::Int(8)))).sext_op(64, &mut dummy);
        let Value::WitnessOf(inner) = &wrapped else {
            panic!("the witness wrapper must survive, got {wrapped:?}");
        };
        assert!(matches!(**inner, Value::Unknown(ScalarKind::Int(64))));
    }

    /// Sign extension fills, where a cast zero-extends.
    #[test]
    fn sign_extension_fills_where_a_cast_would_not() {
        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };
        let negative = Value::int(8, 0x80);
        let positive = Value::int(8, 0x7F);

        let widened = negative.sext_op(16, &mut dummy);
        assert!(
            matches!(&widened, Value::Int(p) if *p == IntBits::from_u128(16, 0xFF80)),
            "-128i8 widens to -128i16, got {widened:?}"
        );

        let widened = positive.sext_op(16, &mut dummy);
        assert!(
            matches!(&widened, Value::Int(p) if *p == IntBits::from_u128(16, 0x007F)),
            "a non-negative widens with zeros, got {widened:?}"
        );
    }

    /// An empty window answers zero rather than panicking, and does so at the source's width.
    #[test]
    fn an_empty_bit_range_answers_zero_at_the_source_width() {
        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };

        // A non-zero offset gets a zero width past a guard written on `offset + width`.
        for offset in [0usize, 5, 16] {
            let empty = Value::int(16, 0xABCD).bit_range_op(offset, 0, &mut dummy);
            assert!(
                matches!(&empty, Value::Int(p) if *p == IntBits::zero(16)),
                "an empty window at offset {offset} is zero at sixteen bits, got {empty:?}"
            );
        }

        // A one-bit window still reads a bit, so the arm above rejects only the empty case.
        let bit = Value::int(16, 0xABCD).bit_range_op(6, 1, &mut dummy);
        assert!(
            matches!(&bit, Value::Int(p) if *p == IntBits::from_u128(16, 1)),
            "bit 6 of 0xABCD is set, got {bit:?}"
        );
    }

    /// A cast to no width is refused here, where the target width can be named.
    #[test]
    #[should_panic(expected = "a cast to int0 describes a value with no bits")]
    fn a_cast_to_no_width_is_refused_by_the_estimator() {
        use crate::compiler::ssa::hlssa::CastTarget;

        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };
        let _ = Value::int(8, 1).cast_op(&CastTarget::Int(0), &mut dummy);
    }

    /// The comparison's reading comes from the opcode, so one pair of operands must compare two
    /// different ways under the two orderings.
    ///
    /// The cost model estimates a circuit it does not build, and it is only useful while it agrees
    /// with the one that _is_ built. There is nothing about a `Value::Int` that can tell these two
    /// answers apart — the payload is the same eight bits either way — so if the reading ever comes
    /// from anywhere but `kind` again, this is the pair that catches it.
    #[test]
    fn a_comparison_reads_its_operands_the_way_the_opcode_says() {
        // 0xFB in eight bits is 251 read as a magnitude and -5 read as two's complement, so the
        // two readings disagree about every comparison of it against a small positive.
        let a = Value::int(8, 0xFB);
        let b = Value::int(8, 2);

        let is = |v: Value, expected: u128| is_bit(&v, expected);

        assert!(
            is(a.cmp_op(&b, CmpKind::ULt, Some(8)), 0),
            "251 < 2 is false"
        );
        assert!(is(a.cmp_op(&b, CmpKind::SLt, Some(8)), 1), "-5 < 2 is true");
        assert!(is(a.cmp_op(&b, CmpKind::Eq, Some(8)), 0));
        assert!(is(a.cmp_op(&a, CmpKind::Eq, Some(8)), 1));

        assert!(
            is(b.cmp_op(&a, CmpKind::ULt, Some(8)), 1),
            "2 < 251 is true as magnitudes"
        );
        assert!(
            is(b.cmp_op(&a, CmpKind::SLt, Some(8)), 0),
            "2 < -5 is false as two's complement"
        );
    }

    /// An out-of-range shift amount **reduces** modulo `bits` rather than saturating.
    #[test]
    fn an_out_of_range_shift_amount_reduces_rather_than_saturating() {
        use BinaryArithOpKind::{SShl, SShr, UShl, UShr};

        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };
        fn shift(
            a: &Value,
            b: &Value,
            kind: BinaryArithOpKind,
            dummy: &mut DummyInstrumenter,
        ) -> u128 {
            match a.binary_arith_op(b, &kind, dummy) {
                Value::Int(v) => host_word(&v),
                other => panic!("expected an integer result, got {other:?}"),
            }
        }

        // An amount that is a multiple of the width (`16 % 8 == 0`) shifts by nothing, in every
        // direction and under every reading.
        let value = Value::int(8, 0x5A);
        let multiple = Value::int(8, 16);
        for kind in [SShl, UShl, SShr, UShr] {
            assert_eq!(
                shift(&value, &multiple, kind, &mut dummy),
                0x5A,
                "{kind:?} by 16 at eight bits reduces to a shift by zero"
            );
        }

        // An in-range amount is untouched by any of this, which is what keeps the assertions above
        // from passing on a shift that had simply stopped working.
        let one = Value::int(8, 1);
        assert_eq!(shift(&value, &one, UShl, &mut dummy), 0xB4);
        assert_eq!(shift(&value, &one, UShr, &mut dummy), 0x2D);

        // A negative amount is a large magnitude, so it reduces to `255 % 8 == 7` rather than
        // saturating.
        let negative = Value::int(8, 0xFF);
        assert_eq!(shift(&value, &negative, SShl, &mut dummy), 0x00);
        assert_eq!(shift(&value, &negative, UShr, &mut dummy), 0x00);
        assert_eq!(
            shift(&Value::int(8, 0xF0), &negative, SShr, &mut dummy),
            0xFF,
            "sign-filling a negative value still saturates it at -1, by shifting seven places"
        );
    }

    /// The integer arm hands the model the operands it was given, in the order it was given them,
    /// under the reading the _opcode_ names.
    #[test]
    fn the_integer_arm_delegates_with_the_operands_and_reading_it_was_given() {
        use BinaryArithOpKind::{SDiv, SRem, SShr, SSub, UDiv, URem, UShr, USub};

        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };

        // Written out rather than taken from the `From` impl, so the mapping is pinned.
        for (kind, op) in [
            (USub, IntOp::USub),
            (SSub, IntOp::SSub),
            (UDiv, IntOp::UDiv),
            (SDiv, IntOp::SDiv),
            (URem, IntOp::URem),
            (SRem, IntOp::SRem),
            (UShr, IntOp::UShr),
            (SShr, IntOp::SShr),
        ] {
            for bits in [8usize, 32] {
                for a in corners::values(bits) {
                    for b in corners::values(bits) {
                        let got = match Value::int(bits, a).binary_arith_op(
                            &Value::int(bits, b),
                            &kind,
                            &mut dummy,
                        ) {
                            Value::Int(v) => {
                                assert_eq!(v.bits(), bits, "{kind:?} changed the result's width");
                                host_word(&v)
                            }
                            other => panic!("expected an integer result, got {other:?}"),
                        };

                        assert_eq!(
                            got,
                            residue(
                                op,
                                &IntBits::from_u128(bits, a),
                                &IntBits::from_u128(bits, b),
                            )
                            .map_or(0, |v| host_word(&v)),
                            "{kind:?} at {bits} bits disagreed on {a:#x}, {b:#x}"
                        );
                    }
                }
            }
        }
    }

    /// The same delegation at wide widths: narrowing an operand or the result would price an
    /// operation the program does not perform.
    #[test]
    fn the_integer_arm_delegates_at_wide_widths_too() {
        use BinaryArithOpKind::{SDiv, SRem, SShr, SSub, UDiv, URem, UShr, USub};

        let mut dummy = DummyInstrumenter {
            field: FieldConfig::bn254(),
        };

        for (kind, op) in [
            (USub, IntOp::USub),
            (SSub, IntOp::SSub),
            (UDiv, IntOp::UDiv),
            (SDiv, IntOp::SDiv),
            (URem, IntOp::URem),
            (SRem, IntOp::SRem),
            (UShr, IntOp::UShr),
            (SShr, IntOp::SShr),
        ] {
            let mut checked = 0usize;
            for bits in corners::WIDE_WIDTHS {
                let (values, rhs) = corners::wide_operands(kind.into(), bits);

                for a in &values {
                    for b in &rhs {
                        let got = match Value::Int(a.clone()).binary_arith_op(
                            &Value::Int(b.clone()),
                            &kind,
                            &mut dummy,
                        ) {
                            Value::Int(v) => {
                                assert_eq!(v.bits(), bits, "{kind:?} changed the result's width");
                                v
                            }
                            other => panic!("expected an integer result, got {other:?}"),
                        };

                        // An input the model leaves unspecified is priced as zero.
                        assert_eq!(
                            got,
                            residue(op, a, b).unwrap_or_else(|| IntBits::zero(bits)),
                            "{kind:?} at {bits} bits disagreed on {a:?}, {b:?}"
                        );
                        checked += 1;
                    }
                }
            }

            // Per operation, so an emptied half of the sweep cannot hide.
            assert!(
                checked > 1_000,
                "only {checked} wide pairs of {kind:?} were checked"
            );
        }
    }

    /// Both field casts answer the model at every corner on both fields, never `Unknown`: a cast
    /// the cost interpreter cannot see through prices everything downstream of it as unknown.
    #[test]
    fn the_field_casts_delegate_to_the_model_on_both_fields() {
        use crate::compiler::{
            ssa::hlssa::CastTarget,
            util::test::{FIELDS, element_of, model_field_to_int, model_int_to_field, modulus_of},
        };

        for field in FIELDS {
            let mut dummy = DummyInstrumenter { field };
            let p = modulus_of(field);
            for bits in corners::field_cast_widths(field.field_bit_size() as usize) {
                for pattern in corners::field_cast_patterns(bits, &p) {
                    match Value::Int(pattern.clone()).cast_op(&CastTarget::Field, &mut dummy) {
                        Value::Field(got) => assert_eq!(
                            got,
                            model_int_to_field(field, &pattern),
                            "{field:?}: {pattern:?} as Field"
                        ),
                        other => panic!("{field:?}: {pattern:?} as Field gave {other:?}"),
                    }
                }
                for canonical in corners::field_cast_elements(&p) {
                    let element = element_of(field, &canonical);
                    let target = CastTarget::Int(bits);
                    match Value::Field(element).cast_op(&target, &mut dummy) {
                        Value::Int(got) => assert_eq!(
                            got,
                            model_field_to_int(field, &element, bits),
                            "{field:?}: {canonical} as {target}"
                        ),
                        other => panic!("{field:?}: {canonical} as {target} gave {other:?}"),
                    }
                }
            }
        }
    }

    /// The evaluators that read an element as its integer agree with the model at every corner on
    /// both fields: its bits and bytes, a bit window and a division. A wrong answer here only
    /// misprices, but a mispriced specialization is never the one that pays.
    #[test]
    fn the_element_evaluators_read_the_canonical_integer_on_both_fields() {
        use num_bigint::BigUint;

        use crate::compiler::util::test::{FIELDS, element_of, modulus_of};

        let digits = |value: Value, digit_bits: usize| -> Vec<u128> {
            let Value::Array(digits) = value else {
                panic!("a decomposition answers an array, not {value:?}");
            };
            digits
                .iter()
                .map(|digit| match digit {
                    Value::Int(pattern) if pattern.bits() == digit_bits => {
                        u128::try_from(pattern).expect("a digit fits a host word")
                    }
                    other => panic!("a {digit_bits}-bit digit, not {other:?}"),
                })
                .collect()
        };
        for field in FIELDS {
            let mut dummy = DummyInstrumenter { field };
            let p = modulus_of(field);
            let bits = field.field_bit_size() as usize;
            let bytes = bits.div_ceil(8);
            let elements = corners::field_cast_elements(&p);
            for canonical in &elements {
                let element = element_of(field, canonical);
                let value = Value::Field(element);

                let little: Vec<u128> = (0..bits)
                    .map(|index| u128::from(canonical.bit(index as u64)))
                    .collect();
                assert_eq!(
                    digits(value.to_bits(&Endianness::Little, bits), 1),
                    little,
                    "{field:?}: {canonical} to bits"
                );
                let mut want = canonical.to_bytes_le();
                want.resize(bytes, 0);
                let want: Vec<u128> = want.into_iter().map(u128::from).collect();
                let got = value.to_radix(&Radix::Bytes, &Endianness::Little, bytes);
                assert_eq!(digits(got, 8), want, "{field:?}: {canonical} to bytes");
                let got = value.to_radix(&Radix::Bytes, &Endianness::Big, bytes);
                let mut big = want.clone();
                big.reverse();
                assert_eq!(
                    digits(got, 8),
                    big,
                    "{field:?}: {canonical} to big-endian bytes"
                );

                for (offset, width) in [
                    (0, 1),
                    (0, 8),
                    (3, 10),
                    (bits / 2 - 4, 8),
                    (bits - 8, 8),
                    (bits - 1, 1),
                    (1, bits - 1),
                    (0, bits),
                ] {
                    let want = (canonical >> offset) % (BigUint::from(1u8) << width);
                    match value.bit_range_op(offset, width, &mut dummy) {
                        Value::Field(got) => assert_eq!(
                            got,
                            element_of(field, &want),
                            "{field:?}: bits {offset}..+{width} of {canonical}"
                        ),
                        other => panic!("{field:?}: a window of {canonical} gave {other:?}"),
                    }
                }

                for divisor in elements.iter().filter(|divisor| divisor.bits() > 0) {
                    let divisor_element = element_of(field, divisor);
                    match value.binary_arith_op(
                        &Value::Field(divisor_element),
                        &BinaryArithOpKind::UDiv,
                        &mut dummy,
                    ) {
                        Value::Field(quotient) => assert_eq!(
                            quotient * divisor_element,
                            element,
                            "{field:?}: {canonical} / {divisor}"
                        ),
                        other => panic!("{field:?}: {canonical} / {divisor} gave {other:?}"),
                    }
                }
            }
        }
    }

    /// `ToBits` always produces an array, including when the input's concrete value is unknown.
    /// Keeping that shape is especially important for witnessed unknowns: the witness wrapper
    /// maps over the result to mark each output bit as witness-derived.
    #[test]
    fn witnessed_unknown_to_bits_preserves_array_shape() {
        let value = Value::WitnessOf(Box::new(Value::Unknown(ScalarKind::Field)));

        let result = value.to_bits(&Endianness::Little, 4);

        let Value::Array(bits) = result else {
            panic!("ToBits of a witnessed unknown must produce an array");
        };
        assert_eq!(bits.len(), 4);
        assert!(bits.iter().all(|bit| matches!(
            bit,
            Value::WitnessOf(inner)
                if matches!(inner.as_ref(), Value::Unknown(ScalarKind::Int(1)))
        )));
    }

    #[test]
    fn integer_to_bits_zero_pads_past_u128() {
        let Value::Array(bits) = Value::int(8, 5).to_bits(&Endianness::Little, 130) else {
            panic!("ToBits must produce an array");
        };

        assert_eq!(bits.len(), 130);
        assert!(is_bit(&bits[0], 1));
        assert!(is_bit(&bits[1], 0));
        assert!(is_bit(&bits[2], 1));
        assert!(bits[128..].iter().all(|bit| is_bit(bit, 0)));
    }

    #[test]
    fn field_to_bits_zero_pads_before_big_endian_output() {
        let ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let value = Value::Field(ssa.field().constant(5));
        let Value::Array(bits) = value.to_bits(&Endianness::Big, 260) else {
            panic!("ToBits must produce an array");
        };

        assert_eq!(bits.len(), 260);
        assert!(bits[..257].iter().all(|bit| is_bit(bit, 0)));
        assert!(is_bit(&bits[257], 1));
        assert!(is_bit(&bits[258], 0));
        assert!(is_bit(&bits[259], 1));
    }

    /// Witness lowering makes the decomposition cost visible as one one-bit rangecheck per bit
    /// plus one recomposition constraint. `SpecSplitValue::to_bits` must not charge it again.
    #[test]
    fn lowered_witness_to_bits_cost_is_explicit() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let value = ssa.fresh_value();
        let result = ssa.fresh_value();
        let function = ssa.get_unique_entrypoint_mut();
        function.add_return_type(Type::witness_of(Type::int(1)).array_of(3));
        let entry = function.get_entry_mut();
        entry.push_parameter(value, Type::witness_of(Type::field()));
        entry.push_test_instruction(OpCode::ToBits {
            result,
            value,
            endianness: Endianness::Little,
            count: 3,
        });
        entry.set_terminator(Terminator::Return(vec![result]));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        let flow = FlowAnalysis::run(&ssa);
        let type_info = Types::new().run(&ssa, &flow);
        let costs = CostEstimator::new().run(&ssa, &type_info);
        let function_cost = costs
            .functions
            .values()
            .next()
            .expect("main must be costed");

        assert_eq!(function_cost.raw.recurring_constraints(), 4);
        assert_eq!(function_cost.specialized.recurring_constraints(), 4);
    }

    /// `ToRadix` follows the same accounting path: the pure hint is free, while each lowered
    /// byte rangecheck and the recomposition constraint are recorded explicitly.
    #[test]
    fn lowered_witness_to_radix_cost_is_explicit() {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let value = ssa.fresh_value();
        let result = ssa.fresh_value();
        let function = ssa.get_unique_entrypoint_mut();
        function.add_return_type(Type::witness_of(Type::int(8)).array_of(3));
        let entry = function.get_entry_mut();
        entry.push_parameter(value, Type::witness_of(Type::field()));
        entry.push_test_instruction(OpCode::ToRadix {
            result,
            value,
            radix: Radix::Bytes,
            endianness: Endianness::Little,
            count: 3,
        });
        entry.set_terminator(Terminator::Return(vec![result]));

        InstructionLowering::witness_integer_ops()
            .run(&mut ssa, &AnalysisStore::new())
            .unwrap();
        let flow = FlowAnalysis::run(&ssa);
        let type_info = Types::new().run(&ssa, &flow);
        let costs = CostEstimator::new().run(&ssa, &type_info);
        let function_cost = costs
            .functions
            .values()
            .next()
            .expect("main must be costed");

        for instrumenter in [&function_cost.raw, &function_cost.specialized] {
            assert_eq!(instrumenter.constrains, 1);
            assert_eq!(instrumenter.rangecheck_lookups.get(&(8, true)), Some(&3));
        }
    }

    /// Run the cost estimator over `ssa` with freshly-computed dependencies, then `summarize` it —
    /// exactly the path `Summary::compute` drives. The estimator absorbs static assertion failures
    /// internally, so the point of these tests is simply that the whole path does not panic (in
    /// particular `summarize`/`walk_call_tree`, which would trip over a failed function missing
    /// from the cost map).
    fn run_cost_estimator(ssa: &HLSSA) {
        let flow = FlowAnalysis::run(ssa);
        let type_info = Types::new().run(ssa, &flow);
        let _ = CostEstimator::new().run(ssa, &type_info).summarize();
    }

    /// `main` with a single `Constrain { a, b, c }` over compile-time field constants.
    fn ssa_constraining_constants(a: u64, b: u64, c: u64) -> HLSSA {
        let mut ssa = HLSSA::with_main(FieldConfig::bn254(), "main".to_string());
        let a = ssa.add_const(Constant::Field(ssa.field().constant(a)));
        let b = ssa.add_const(Constant::Field(ssa.field().constant(b)));
        let c = ssa.add_const(Constant::Field(ssa.field().constant(c)));
        let entry = ssa.get_unique_entrypoint_mut().get_entry_mut();
        entry.push_test_instruction(OpCode::Constrain { a, b, c });
        entry.set_terminator(Terminator::Return(vec![]));
        ssa
    }

    /// A `Constrain` over constants whose product does NOT equal the third operand is statically
    /// unsatisfiable (an `execution_failure`-style program). The cost estimator must surface this
    /// through the `AssertionFailure` channel and keep going, NOT crash compilation. Regression for
    /// the `assert_eq!(a * b, c)` panic that the Click-Cooper writebacks exposed on
    /// `execution_failure/regression_5202`.
    #[test]
    fn statically_false_constraint_does_not_crash_cost_estimation() {
        // 2 * 3 = 6 ≠ 7.
        run_cost_estimator(&ssa_constraining_constants(2, 3, 7));
    }

    /// The satisfiable control: a trivially-true constant constraint is elided (costs nothing) and
    /// the estimator runs cleanly.
    #[test]
    fn statically_true_constant_constraint_does_not_crash_cost_estimation() {
        // 2 * 3 = 6.
        run_cost_estimator(&ssa_constraining_constants(2, 3, 6));
    }
}
