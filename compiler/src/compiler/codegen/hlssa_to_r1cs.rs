use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

use num_bigint::BigUint;
use tracing::{instrument, warn};

use mavros_artifacts::{FieldConfig, MavrosField};
use mavros_int_semantics::{self as semantics, CmpOp, IntBits, int_bits::HOST_WORD_BITS};

use crate::compiler::{
    Field,
    analysis::{
        symbolic_executor::{self, AssertionFailure, SymbolicExecutor},
        types::TypeInfo,
    },
    ssa::{
        BlockId, FunctionId,
        hlssa::{
            self, ArithGroup, BinaryArithOpKind, CmpKind, HLSSA, Radix, RefCountOp, SliceOpDir,
            Type, TypeExpr,
        },
    },
    util::{biguint_of_limbs, field_constant, field_residue, host_word, limb_bit},
};

pub use mavros_artifacts::{
    ConstraintsLayout, FlamegraphProfile, FlamegraphStackId, LC, MAX_LOGUP_REPETITIONS, R1C, R1CS,
    SealedR1CS, WitnessLayout,
};

/// Per-function circuit-size profiles produced alongside the R1CS.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct R1CSProfile {
    pub constraints: FlamegraphProfile,
    pub witnesses: FlamegraphProfile,
}

#[derive(Debug)]
pub struct R1CSProfileDisabled<F: MavrosField> {
    r1cs: Box<R1CS<F>>,
}

impl<F: MavrosField> R1CSProfileDisabled<F> {
    pub fn into_r1cs(self) -> R1CS<F> {
        *self.r1cs
    }
}

impl<F: MavrosField> std::fmt::Display for R1CSProfileDisabled<F> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("R1CS profiling was not enabled")
    }
}

impl<F: MavrosField> std::error::Error for R1CSProfileDisabled<F> {}

#[derive(Clone, Debug)]
pub struct ArrayData<F: MavrosField> {
    table_id: Option<usize>,
    data: Vec<Value<F>>,
}

/// What R1CS generation knows of one SSA value as it executes the program symbolically.
#[derive(Clone, Debug)]
pub enum Value<F: MavrosField> {
    /// A Field element value known at compile time.
    Const(Field),

    /// A pure integer at or above the modulus.
    Wide(IntBits),

    /// A value that depends on the witness, as a linear combination of witness columns.
    LC(LC<F>),

    /// An array or slice, element by element.
    Array(Rc<RefCell<ArrayData<F>>>),

    /// A blob constant's elements, read only by `MkSeqOfBlob`, which turns them into an
    /// [`Value::Array`].
    Blob(Vec<Value<F>>),

    /// A reference, as the cell it points to.
    ///
    /// Clones share the cell, so a write through one is seen by a read through any other.
    Ptr(Rc<RefCell<Value<F>>>),

    /// Never constructed, and matched nowhere.
    Invalid,
}

impl<F: MavrosField> Value<F> {
    /// Report an undefined `Div`/`Mod` reaching the R1CS constant folds as a compiler bug.
    ///
    /// `LowerPureGuards` asserts every integer `Div`/`Mod` is defined immediately before the op, so
    /// an undefined one makes the program unsatisfiable and `R1CGen` rejects it at that assert —
    /// which precedes the division in the instruction stream — before this fold is ever asked for a
    /// quotient. Reaching here means that ordering broke, and this says so; the alternatives are
    /// Rust's bare "attempt to divide by zero" from inside codegen or, for `INT_MIN / -1`, a silent
    /// wrap to a plausible-looking answer.
    #[track_caller]
    fn ice_undefined_divmod(kind: BinaryArithOpKind, bits: usize, signed: bool) -> ! {
        let sign = if signed { 'i' } else { 'u' };
        ice!(
            "undefined {kind:?} reached the R1CS constant fold on {sign}{bits}; \
             LowerPureGuards should have rejected the program at the preceding assertion"
        )
    }

    /// Report a [`Value::Wide`] asked for a field element as a compiler bug: an integer reaches a
    /// field operand only through a `Field` cast, which reduces it, so a pass used one without the
    /// cast.
    #[track_caller]
    fn ice_no_element(pattern: &IntBits) -> ! {
        ice!(
            "an int{} value at or above the modulus reached a use in R1CS generation that needs its field element, which it does not have; a pass used it as a field operand without a cast into Field",
            pattern.bits()
        )
    }

    /// An integer answer as an element where one holds it, and as its pattern where none does.
    fn of_pattern(field: FieldConfig, pattern: IntBits) -> Value<F> {
        match field_constant(field, &pattern) {
            Some(element) => Value::Const(element),
            None => Value::Wide(pattern),
        }
    }

    /// The magnitude of a constant, read as an integer.
    fn magnitude(&self) -> BigUint {
        match self {
            Value::Const(c) => biguint_of_limbs(&c.canonical_limbs()),
            Value::Wide(pattern) => pattern.into(),
            r => ice!("expected an integer constant, got {r:?}"),
        }
    }

    /// Equality or an unsigned ordering where either side is a [`Value::Wide`], by magnitude, and
    /// [`None`] otherwise. Shared by the comparison and its assertion, so the two cannot disagree.
    ///
    /// A signed ordering is not answered here: it reads both sides as patterns, which holds a
    /// [`Value::Wide`] as well.
    fn wide_unsigned_cmp(kind: CmpKind, a: &Value<F>, b: &Value<F>) -> Option<bool> {
        if !(matches!(a, Value::Wide(_)) || matches!(b, Value::Wide(_))) {
            return None;
        }
        match kind {
            CmpKind::Eq => Some(a.magnitude() == b.magnitude()),
            CmpKind::ULt => Some(a.magnitude() < b.magnitude()),
            CmpKind::SLt => None,
        }
    }

    pub fn add(&self, other: &Value<F>) -> Value<F> {
        match (self, other) {
            (Value::Const(lhs), Value::Const(rhs)) => Value::Const(lhs + rhs),
            (_, _) => {
                let lhs = self.expect_linear_combination();
                let rhs = other.expect_linear_combination();
                let mut lhs_i = 0;
                let mut rhs_i = 0;
                let mut result = Vec::new();
                while lhs_i < lhs.len() && rhs_i < rhs.len() {
                    if lhs[lhs_i].0 == rhs[rhs_i].0 {
                        let r = lhs[lhs_i].1 + rhs[rhs_i].1;
                        if r != F::ZERO {
                            result.push((lhs[lhs_i].0, r));
                        }
                        lhs_i += 1;
                        rhs_i += 1;
                    } else if lhs[lhs_i].0 < rhs[rhs_i].0 {
                        result.push(lhs[lhs_i]);
                        lhs_i += 1;
                    } else {
                        result.push(rhs[rhs_i]);
                        rhs_i += 1;
                    }
                }
                while lhs_i < lhs.len() {
                    result.push(lhs[lhs_i]);
                    lhs_i += 1;
                }
                while rhs_i < rhs.len() {
                    result.push(rhs[rhs_i]);
                    rhs_i += 1;
                }
                Value::LC(result)
            }
        }
    }

    fn neg(&self) -> Value<F> {
        match self {
            Value::Const(c) => Value::Const(-*c),
            Value::LC(lc) => Value::LC(lc.iter().map(|(i, c)| (*i, -*c)).collect()),
            _ => ice!("expected linear combination"),
        }
    }

    pub fn sub(&self, other: &Value<F>) -> Value<F> {
        self.add(&other.neg())
    }

    pub fn div(&self, other: &Value<F>) -> Value<F> {
        let Value::Const(rhs) = other else { ice!("expected constant") };
        // `LowerPureGuards` asserts every field division is defined, so `R1CGen` rejects a program
        // with a zero divisor at that assertion, which precedes the division. Reaching here with
        // one means that ordering broke.
        let Some(inverse) = rhs.inverse() else {
            ice!(
                "zero divisor reached the R1CS field division fold; \
                 LowerPureGuards should have rejected the program at the preceding assertion"
            )
        };
        self.mul(&Value::Const(inverse))
    }

    pub fn expect_constant(&self) -> Field {
        match self {
            Value::Const(c) => *c,
            Value::Wide(pattern) => Self::ice_no_element(pattern),
            _ => ice!("expected constant"),
        }
    }

    pub fn expect_u1(&self) -> bool {
        let v = self.expect_in_u128("u1");
        assert!(v <= 1, "expected u1, but value is {v}");
        v == 1
    }

    /// The canonical value of a constant as a `u128`, or `None` if it needs more than 128 bits.
    ///
    /// Both the read and the check that nothing was lost come from the model, so agreement with
    /// `lattice::int_cast_bits` is structural; nothing keeps the two in sync by hand. Deriving
    /// "which limbs are outside 128 bits" here as well would let a caller and its reader drift
    /// apart; see `field_limbs_fit`.
    ///
    /// The limb _count_ is a property of the field, and both entry points take a slice of any
    /// length: a field whose `BigInt` is narrower than this one has fewer limbs, where `limbs[2]`
    /// would panic.
    ///
    /// # Why the width is spelled as a host word
    ///
    /// [`HOST_WORD_BITS`] below asks whether this element fits the word it is returned in; no
    /// integer-width cap is involved. Every caller wants a _small number_ out of a field element
    /// (an array index or a bit), and an element that does not fit a word has no answer for them
    /// however wide integers get.
    ///
    /// How wide an integer **operand** may be is a different question with a different bound,
    /// answered by [`Value::expect_pattern`], which reads the element's limbs directly and is
    /// bounded by the field. Routing an operand through here would bound it by a number unrelated
    /// to operands.
    fn const_u128(&self, what: &str) -> Option<u128> {
        match self {
            Value::Const(c) => {
                let limbs = c.canonical_limbs();
                IntBits::field_limbs_fit(&limbs, HOST_WORD_BITS)
                    .then(|| host_word(&IntBits::from_field_limbs(&limbs, HOST_WORD_BITS)))
            }
            Value::Wide(pattern) => ice!(
                "expected {what}, got an int{} at or above the modulus",
                pattern.bits()
            ),
            r => ice!("expected {what}, got {r:?}"),
        }
    }

    /// The canonical value as a `u128`, panicking with the caller's name if it does not fit.
    fn expect_in_u128(&self, what: &str) -> u128 {
        self.const_u128(what).unwrap_or_else(|| {
            let Value::Const(c) = self else {
                ice_unreachable!("const_u128 panics on a non-constant")
            };
            ice!(
                "expected {what}, but field value is {}",
                biguint_of_limbs(&c.canonical_limbs())
            )
        })
    }

    /// Narrow to `T`, panicking with the caller's name if the value does not fit it.
    fn expect_narrow<T: TryFrom<u128>>(&self, what: &str) -> T {
        let v = self.expect_in_u128(what);
        T::try_from(v).unwrap_or_else(|_| ice!("expected {what}, but field value is {v}"))
    }

    pub fn expect_u8(&self) -> u8 {
        self.expect_narrow("u8")
    }

    pub fn expect_u32(&self) -> u32 {
        self.expect_narrow("u32")
    }

    pub fn expect_u64(&self) -> u64 {
        self.expect_narrow("u64")
    }

    pub fn expect_u128(&self) -> u128 {
        self.expect_in_u128("u128")
    }

    /// The canonical value as a `bits`-wide pattern.
    ///
    /// This evaluator holds its integers as field elements where one fits them, so for those a
    /// pattern exists only during a call into the model; a [`Value::Wide`] already is one and is
    /// read at `bits` the same way. Masking to `bits` enforces the reading, as the model takes its
    /// operands already normalized and does no masking itself: a bit above the declared width is
    /// not part of the value, whether at index 60 or 600.
    ///
    /// An element carrying more than `bits` is read as its low `bits`, and never refused: the cast
    /// semantics in `docs/int-semantics.md`, and the reading `int_cast_bits` gives in the folder.
    /// This is not a bounds check. A constant that reaches a _constraint_ without passing through
    /// here is not truncated by anything.
    fn expect_pattern(&self, bits: usize) -> IntBits {
        match self {
            Value::Const(c) => IntBits::from_field_limbs(&c.canonical_limbs(), bits),
            Value::Wide(pattern) => pattern.cast(bits),
            r => ice!("expected an int{bits}, got {r:?}"),
        }
    }

    pub fn mul(&self, other: &Value<F>) -> Value<F> {
        match (self, other) {
            (Value::Const(lhs), Value::Const(rhs)) => Value::Const(lhs * rhs),
            (Value::Const(c), Value::LC(lc)) | (Value::LC(lc), Value::Const(c)) => {
                if c.is_zero() {
                    return Value::Const(*c);
                }
                let c = F::from_element(*c);
                let mut result = Vec::new();
                for (i, cl) in lc.iter() {
                    result.push((*i, c * *cl));
                }
                Value::LC(result)
            }
            (_, _) => ice!("expected constant or linear combination and constant"),
        }
    }

    pub fn expect_ptr(&self) -> Rc<RefCell<Value<F>>> {
        match self {
            Value::Ptr(ptr) => ptr.clone(),
            _ => ice!("expected ptr"),
        }
    }

    pub fn expect_array(&self) -> Rc<RefCell<ArrayData<F>>> {
        match self {
            Value::Array(array) => array.clone(),
            _ => ice!("expected array"),
        }
    }

    /// As for [`Self::expect_array`], taking the array instead of a reference.
    fn into_array(self) -> Rc<RefCell<ArrayData<F>>> {
        match self {
            Value::Array(array) => array,
            _ => ice!("expected array"),
        }
    }

    pub fn expect_blob(&self) -> Vec<Value<F>> {
        match self {
            Value::Blob(elements) => elements.clone(),
            _ => ice!("expected blob"),
        }
    }
    pub fn expect_linear_combination(&self) -> LC<F> {
        match self {
            Value::Const(c) => vec![(0, F::from_element(*c))],
            Value::Wide(pattern) => Self::ice_no_element(pattern),
            Value::LC(lc) => lc.clone(),
            _ => ice!("expected constant or linear combination"),
        }
    }

    /// A boolean as the field's one or zero.
    fn of_bool(field: FieldConfig, holds: bool) -> Value<F> {
        Value::Const(if holds { field.one() } else { field.zero() })
    }

    pub fn mk_array(data: Vec<Value<F>>) -> Value<F> {
        Value::Array(Rc::new(RefCell::new(ArrayData {
            table_id: None,
            data,
        })))
    }
}

/// The failure of an access at `index` into a sequence of `length`.
fn past_the_end(index: usize, length: usize) -> AssertionFailure {
    AssertionFailure::new(format!(
        "index {index} is past the end of a sequence of length {length}"
    ))
}

fn flatten_array_into_table<F: MavrosField>(arr: &ArrayData<F>, out: &mut Vec<LC<F>>) {
    for elem in arr.data.iter() {
        match elem {
            Value::Array(inner) => flatten_array_into_table(&inner.borrow(), out),
            _ => out.push(elem.expect_linear_combination()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LookupConstraint<F: MavrosField> {
    pub table_id: usize,
    pub elements: Vec<LC<F>>,
    pub flag: LC<F>,
    /// The profile's (constraints, witnesses) stacks of the lookup's call site, when profiling.
    profile_stacks: Option<(FlamegraphStackId, FlamegraphStackId)>,
}

#[derive(Clone, Debug)]
pub enum Table<F: MavrosField> {
    Range(u64),
    OfElems(Vec<LC<F>>),
    Spread(u8),
    /// `(n, 2^n)` for `n` in `0..2^size`, where `size` is `log2` of the shifted operand's width.
    Pow2(u8),
}

impl<F: MavrosField> Table<F> {
    fn row_count(&self) -> usize {
        match self {
            Table::Range(bits) => 1usize << bits,
            Table::OfElems(elements) => elements.len(),
            Table::Spread(bits) => 1usize << bits,
            Table::Pow2(size) => 1usize << size,
        }
    }

    fn width(&self) -> usize {
        match self {
            Table::Range(_) => 1,
            Table::OfElems(_) | Table::Spread(_) | Table::Pow2(_) => 2,
        }
    }

    /// The (constraints, witnesses) of one LogUp repetition of the table.
    fn repetition_profile_size(&self) -> (u64, u64) {
        let rows = self.row_count() as u64;
        match self {
            Table::Range(_) | Table::Spread(_) | Table::Pow2(_) => (rows + 1, rows),
            Table::OfElems(_) => (2 * rows + 1, 2 * rows),
        }
    }

    /// The (constraints, witnesses) of the multiplicities and one LogUp repetition.
    fn profile_size(&self) -> (u64, u64) {
        let (constraints, witnesses) = self.repetition_profile_size();
        (constraints, witnesses + self.row_count() as u64)
    }

    fn profile_name(&self, table_index: usize) -> String {
        match self {
            Table::Range(bits) => format!("<range table: {bits} bits>"),
            Table::OfElems(elements) => {
                format!("<array table #{table_index}: {} rows>", elements.len())
            }
            Table::Spread(bits) => format!("<spread table: {bits} bits>"),
            Table::Pow2(size) => {
                format!("<pow2 table: {}-bit shifts>", 1usize << size)
            }
        }
    }
}

#[derive(Clone)]
pub struct R1CGen<F: MavrosField> {
    /// The field the program operates over.
    field: FieldConfig,
    constraints: Vec<R1C<F>>,
    tables: Vec<Table<F>>,
    lookups: Vec<LookupConstraint<F>>,
    next_witness: usize,
    entry_region: usize,
    function_names: BTreeMap<FunctionId, String>,
    call_stack: Vec<String>,
    call_stack_ids: Vec<(FlamegraphStackId, FlamegraphStackId)>,
    profile_root: String,
    profile: Option<R1CSProfile>,
}

impl<F: MavrosField> symbolic_executor::Context<Value<F>> for R1CGen<F> {
    fn on_call(
        &mut self,
        func: FunctionId,
        _params: &mut [Value<F>],
        _param_types: &[&Type],
        _result_types: &[Type],
        unconstrained: bool,
    ) -> Option<Vec<Value<F>>> {
        assert!(
            !unconstrained,
            "ICE: unconstrained calls should be DCE'd before R1CS gen"
        );
        if self.profile.is_some() {
            let name = self
                .function_names
                .get(&func)
                .cloned()
                .unwrap_or_else(|| format!("fn{}", func.0));
            self.push_profile_frame(name);
        }
        None
    }

    fn on_return(&mut self, _returns: &mut [Value<F>], _return_types: &[Type]) {
        if self.profile.is_some() {
            self.pop_profile_frame();
        }
    }

    fn on_jmp(&mut self, _target: BlockId, _params: &mut [Value<F>], _param_types: &[&Type]) {}

    fn lookup(
        &mut self,
        target: hlssa::LookupTarget<Value<F>>,
        args: Vec<Value<F>>,
        flag: Value<F>,
    ) {
        let flag_lc = flag.expect_linear_combination();
        let els: Vec<_> = args
            .into_iter()
            .map(|e| e.expect_linear_combination())
            .collect();
        let lookup_size = els.len() as u64;
        let table_id = match target {
            hlssa::LookupTarget::Rangecheck(i) => {
                // Find or create the rangecheck table of this size. The lookup-sizing analysis
                // may select several distinct sizes, so multiple range tables can coexist.
                self.find_or_create_range_table(i as u64)
            }
            hlssa::LookupTarget::DynRangecheck(_) => {
                // `to_radix` lowers its (asserted radix-256) digit checks to static 8-bit
                // rangechecks, so no `DynRangecheck` survives to R1CS generation.
                ice_unreachable!(
                    "DynRangecheck is lowered to a static 8-bit rangecheck before R1CS gen"
                )
            }
            hlssa::LookupTarget::Spread(bits) => {
                let existing = self.tables.iter().position(|t| match t {
                    Table::Spread(n) => *n == bits,
                    _ => false,
                });
                if let Some(idx) = existing {
                    idx
                } else {
                    self.add_table(Table::Spread(bits))
                }
            }
            hlssa::LookupTarget::Pow2(size) => {
                let existing = self.tables.iter().position(|t| match t {
                    Table::Pow2(n) => *n == size,
                    _ => false,
                });
                if let Some(idx) = existing {
                    idx
                } else {
                    self.add_table(Table::Pow2(size))
                }
            }
            hlssa::LookupTarget::Array(arr) => {
                let arr = arr.expect_array();
                if arr.borrow().table_id.is_none() {
                    let mut elems = Vec::new();
                    flatten_array_into_table(&arr.borrow(), &mut elems);
                    let idx = self.add_table(Table::OfElems(elems));
                    arr.borrow_mut().table_id = Some(idx);
                    idx
                } else {
                    arr.borrow().table_id.unwrap()
                }
            }
        };
        self.record_constraints(lookup_size);
        self.record_witnesses(lookup_size);
        let profile_stacks = self.profile.is_some().then(|| {
            *self
                .call_stack_ids
                .last()
                .expect("a lookup sits in a call frame")
        });
        self.lookups.push(LookupConstraint {
            table_id,
            elements: els,
            flag: flag_lc,
            profile_stacks,
        });
    }

    fn todo(&mut self, payload: &str, _result_types: &[Type]) -> Vec<Value<F>> {
        ice!("Todo opcode encountered in R1CSGen: {}", payload);
    }

    fn slice_push(&mut self, slice: &Value<F>, values: &[Value<F>], dir: SliceOpDir) -> Value<F> {
        match dir {
            SliceOpDir::Front => {
                let mut r = values.to_vec();
                r.extend(slice.expect_array().borrow().data.iter().map(|v| v.clone()));
                Value::mk_array(r)
            }
            SliceOpDir::Back => {
                let mut r = slice.expect_array().borrow().data.clone();
                r.extend(values.iter().map(|v| v.clone()));
                Value::mk_array(r)
            }
        }
    }

    fn slice_len(&mut self, slice: &Value<F>) -> Value<F> {
        let array = slice.expect_array();
        Value::Const(self.field.constant(array.borrow().data.len() as u128))
    }

    fn on_guard(
        &mut self,
        _inner: &crate::compiler::ssa::hlssa::OpCode,
        _condition: &Value<F>,
        _inputs: Vec<&Value<F>>,
        _result_types: Vec<&Type>,
    ) -> Vec<Value<F>> {
        ice!("Guard should not appear in R1CS gen (should be lowered before)")
    }
}

impl<F: MavrosField> symbolic_executor::Value<R1CGen<F>> for Value<F> {
    fn cmp(&self, b: &Self, kind: CmpKind, bits: Option<usize>, ctx: &mut R1CGen<F>) -> Self {
        if let Some(holds) = Value::wide_unsigned_cmp(kind, self, b) {
            return Value::of_bool(ctx.field(), holds);
        }
        let holds = match kind {
            CmpKind::Eq => self.expect_constant() == b.expect_constant(),
            // `ULt` compares the field encodings, which is the magnitude for an unsigned integer.
            CmpKind::ULt => self.expect_constant() < b.expect_constant(),
            // Read as patterns, which holds an element and a [`Value::Wide`] alike.
            CmpKind::SLt => {
                let bits = bits.expect("ICE: signed comparison without an operand width");
                self.expect_pattern(bits)
                    .compare(CmpOp::SLt, &b.expect_pattern(bits))
            }
        };
        Value::of_bool(ctx.field(), holds)
    }

    /// Evaluate a binary arithmetic operation on constants.
    ///
    /// Unlike the constant folders in `click_cooper::lattice` and the `Specializer`, this is not
    /// speculative: it is the _final_ evaluation, and it runs **after** the guard IR. So it must
    /// not decline: an operation reaching here has already had its rejection enforced (or proved
    /// unnecessary) by the assertion `LowerPureGuards` planted ahead of it, and something has to be
    /// written. That puts it under [`mavros_int_semantics::residue`]'s obligation, exactly;
    /// [`mavros_int_semantics::eval`]'s is the one for folders that may decline:
    ///
    /// - Accepted inputs produce Noir's value;
    /// - Rejected ones the model still specifies produce the pattern every other backend produces,
    ///   so that a program mavros wrongly accepted is at least wrong the same way everywhere;
    /// - The two the model deliberately leaves unspecified, because there the whole obligation sits
    ///   on the guard IR and reaching this point means that ordering broke.
    fn arith(
        &self,
        b: &Self,
        binary_arith_op_kind: BinaryArithOpKind,
        out_type: &Type,
        ctx: &mut R1CGen<F>,
    ) -> Self {
        match &out_type.strip_witness().expr {
            TypeExpr::Int(bits) => {
                let bits = *bits;
                // The value alone bounds this: an `int16384` carrying 5 folds as a `u8` carrying 5
                // does. Each operand is an element or, past the modulus, a [`Value::Wide`], read as
                // a pattern at `bits`.
                assert!(bits > 0, "an int0 describes a value with no bits");
                assert!(
                    matches!(
                        (self, b),
                        (
                            Value::Const(_) | Value::Wide(_),
                            Value::Const(_) | Value::Wide(_)
                        )
                    ),
                    "Non-constant integer {:?} is not supported in R1CS arith",
                    binary_arith_op_kind
                );

                // Both operands are read at `bits`, the result's width, which they share (the type
                // analysis enforces it for a shift's amount). `expect_pattern` masks to `bits`, as
                // the model takes its operands already normalized.
                let raw = semantics::residue(
                    binary_arith_op_kind.into(),
                    &self.expect_pattern(bits),
                    &b.expect_pattern(bits),
                )
                .unwrap_or_else(|| {
                    Self::ice_undefined_divmod(
                        binary_arith_op_kind,
                        bits,
                        binary_arith_op_kind.is_signed(),
                    )
                });

                // Operands below the modulus still combine into magnitudes at or above it, which
                // are carried as their patterns.
                Value::of_pattern(ctx.field(), raw)
            }
            TypeExpr::Field | TypeExpr::WitnessOf(_) => match binary_arith_op_kind.group() {
                ArithGroup::Add => self.add(b),
                ArithGroup::Sub => self.sub(b),
                ArithGroup::Mul => self.mul(b),
                ArithGroup::Div => self.div(b),
                ArithGroup::Rem => {
                    ice!("Modulo is not defined on field elements")
                }
                ArithGroup::And
                | ArithGroup::Or
                | ArithGroup::Xor
                | ArithGroup::Shl
                | ArithGroup::Shr => {
                    ice!("Bitwise operations are not supported on field elements")
                }
            },
            _ => ice!("Unsupported type in R1CS arith"),
        }
    }

    fn assert_bool(&self, ctx: &mut R1CGen<F>) -> Result<(), AssertionFailure> {
        let v = self.expect_constant();
        if v == ctx.field().zero() {
            return Err(AssertionFailure::new("assert failed: value is zero"));
        }
        Ok(())
    }

    fn assert_cmp(
        kind: CmpKind,
        a: &Self,
        b: &Self,
        bits: Option<usize>,
        _ctx: &mut R1CGen<F>,
    ) -> Result<(), AssertionFailure> {
        if let Some(holds) = Value::wide_unsigned_cmp(kind, a, b) {
            return if holds {
                Ok(())
            } else {
                Err(AssertionFailure::new(format!(
                    "assert_cmp {kind:?} failed on {:?} and {:?}",
                    a.magnitude(),
                    b.magnitude()
                )))
            };
        }
        match kind {
            CmpKind::Eq => {
                let a_val = a.expect_constant();
                let b_val = b.expect_constant();
                if a_val != b_val {
                    return Err(AssertionFailure::new(format!(
                        "assert_cmp eq failed: {a_val:?} != {b_val:?}"
                    )));
                }
            }
            CmpKind::ULt => {
                let a_val = a.expect_constant();
                let b_val = b.expect_constant();
                if a_val >= b_val {
                    return Err(AssertionFailure::new(format!(
                        "assert_cmp lt failed: {a_val:?} >= {b_val:?}"
                    )));
                }
            }
            CmpKind::SLt => {
                let bits = bits.expect("ICE: signed comparison without an operand width");
                let (a_val, b_val) = (a.expect_pattern(bits), b.expect_pattern(bits));

                // Read as two's complement, by the same model call above, so an assertion and the
                // comparison it asserts on cannot disagree.
                if !a_val.compare(CmpOp::SLt, &b_val) {
                    return Err(AssertionFailure::new(format!(
                        "assert_cmp lt (signed) failed: {a_val:?} >= {b_val:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    fn assert_r1c(
        a: &Self,
        b: &Self,
        c: &Self,
        _ctx: &mut R1CGen<F>,
    ) -> Result<(), AssertionFailure> {
        let a = a.expect_constant();
        let b = b.expect_constant();
        let c = c.expect_constant();
        if a * b != c {
            return Err(AssertionFailure::new(format!(
                "assert_r1c failed: {a:?} * {b:?} != {c:?}"
            )));
        }
        Ok(())
    }

    /// A read at a pure index is the element. One past the end fails every execution reaching it,
    /// which the interpreter reports by trapping.
    fn array_get(
        &self,
        index: &Self,
        _out_type: &Type,
        _ctx: &mut R1CGen<F>,
    ) -> Result<Self, AssertionFailure> {
        let index = index.expect_u32() as usize;
        let array = self.expect_array();
        let data = &array.borrow().data;
        data.get(index)
            .cloned()
            .ok_or_else(|| past_the_end(index, data.len()))
    }

    /// R1CS generation runs on a parameterless entry.
    fn blob_read(&self, _offset: &Self, _out_type: &Type, _ctx: &mut R1CGen<F>) -> Self {
        ice!("a blob read reached R1CS generation")
    }

    /// As [`Self::array_get`] but a write, performed in place if nothing else references the array.
    ///
    /// Clears `table_id`, as the cached lookup table has the old array contents.
    fn array_set(
        self,
        index: &Self,
        value: &Self,
        _out_type: &Type,
        _ctx: &mut R1CGen<F>,
    ) -> Result<Self, AssertionFailure> {
        let mut array = self.into_array();
        let index = index.expect_u32() as usize;
        let contents = Rc::make_mut(&mut array).get_mut();
        let length = contents.data.len();
        *contents
            .data
            .get_mut(index)
            .ok_or_else(|| past_the_end(index, length))? = value.clone();
        contents.table_id = None;
        Ok(Value::Array(array))
    }

    /// The `width` bits starting at `offset`, as an element again where one holds them.
    ///
    /// Reads the same as `click_cooper::lattice::eval_bit_range`'s field arm, through the same two
    /// calls: the source is read as a pattern up to the window's top, and the window is minted back
    /// through `Value::of_pattern`. A window of an element is below the modulus; only a window of a
    /// [`Value::Wide`] can exceed it.
    fn bit_range(
        &self,
        offset: usize,
        width: usize,
        _out_type: &Type,
        ctx: &mut R1CGen<F>,
    ) -> Self {
        let read = offset
            .checked_add(width)
            .expect("ICE: a bit range whose top overflows a usize");
        let window = self.expect_pattern(read).bit_range(offset, width);
        Value::of_pattern(ctx.field(), window)
    }

    /// Widen `from` bits to `to`, replicating the sign bit using the integer semantic model.
    fn sext(&self, from: usize, to: usize, _out_type: &Type, ctx: &mut R1CGen<F>) -> Self {
        assert!(from > 0, "an int0 has no sign bit to extend");
        assert!(
            to >= from,
            "sign extension must widen: int{from} -> int{to}"
        );

        let extended = self.expect_pattern(from).sign_extend(to);
        Value::of_pattern(ctx.field(), extended)
    }

    fn cast(&self, cast_target: &hlssa::CastTarget, _out_type: &Type, ctx: &mut R1CGen<F>) -> Self {
        // Witness strips (ValueOf, also under Maps) only feed hint chains and
        // unconstrained call arguments, so they must be dead (and DCE'd) by
        // R1CS generation. The remaining casts — witness injections and Maps
        // thereof included — don't change the symbolic value.
        assert!(
            !cast_target.is_value_of(),
            "ICE: witness strip {cast_target} should not reach R1CS gen"
        );
        match (cast_target, self) {
            // Read at the target's width, truncating a narrowing. Pure frontend casts can
            // arrive without a bit window; WideWitnessInts also uses this to cut pure limbs.
            (hlssa::CastTarget::Int(bits), Value::Const(_) | Value::Wide(_)) => {
                Value::of_pattern(ctx.field(), self.expect_pattern(*bits))
            }
            // A pattern at or above the modulus reduces; one below it is already its element.
            (hlssa::CastTarget::Field, Value::Wide(pattern)) => {
                Value::Const(field_residue(ctx.field(), pattern))
            }
            (hlssa::CastTarget::FieldLimbs, _) => {
                ice!("a {cast_target} cast should have been lowered by WideWitnessInts")
            }
            (hlssa::CastTarget::IntUnchecked(_), _) => {
                ice!("a {cast_target} cast should have been rewritten by LowerWitnessNarrowingCast")
            }
            _ => self.clone(),
        }
    }

    fn constrain(
        a: &Self,
        b: &Self,
        c: &Self,
        ctx: &mut R1CGen<F>,
    ) -> Result<(), AssertionFailure> {
        let a = a.expect_linear_combination();
        let b = b.expect_linear_combination();
        let c = c.expect_linear_combination();
        ctx.constraints.push(R1C { a, b, c });
        ctx.record_constraints(1);
        Ok(())
    }

    fn to_bits(
        &self,
        endianness: hlssa::Endianness,
        size: usize,
        _out_type: &Type,
        ctx: &mut R1CGen<F>,
    ) -> Self {
        let value_const = self.expect_constant();
        let limbs = value_const.canonical_limbs();
        let bits: Vec<bool> = (0..size).map(|bit| limb_bit(&limbs, bit)).collect();
        // Handle endianness
        let final_bits = match endianness {
            crate::compiler::ssa::hlssa::Endianness::Little => bits,
            crate::compiler::ssa::hlssa::Endianness::Big => {
                let mut reversed = bits;
                reversed.reverse();
                reversed
            }
        };
        // Convert bits to array of field elements (0 or 1)
        let mut bit_values = Vec::new();
        for bit in final_bits {
            bit_values.push(Value::of_bool(ctx.field(), bit));
        }
        Value::mk_array(bit_values)
    }

    /// Every bit below the result's width, flipped using the semantic model.
    fn not(&self, out_type: &Type, ctx: &mut R1CGen<F>) -> Self {
        let bits = out_type.get_bit_size(ctx.field());
        let complemented = self.expect_pattern(bits).complement();
        Value::of_pattern(ctx.field(), complemented)
    }

    fn of_int(v: &IntBits, ctx: &mut R1CGen<F>) -> Self {
        Value::of_pattern(ctx.field(), v.clone())
    }

    fn of_field(f: Field, _ctx: &mut R1CGen<F>) -> Self {
        Value::Const(f)
    }

    fn of_blob(_elem_type: Type, elements: Vec<Self>, _ctx: &mut R1CGen<F>) -> Self {
        Value::Blob(elements)
    }

    fn expect_blob(&self, _ctx: &mut R1CGen<F>) -> Vec<Self> {
        self.expect_blob()
    }

    fn mk_array(
        a: Vec<Self>,
        _ctx: &mut R1CGen<F>,
        _seq_type: hlssa::SequenceTargetType,
        _elem_type: &Type,
    ) -> Self {
        Value::mk_array(a)
    }

    fn alloc(value: &Self, _ctx: &mut R1CGen<F>) -> Self {
        Value::Ptr(Rc::new(RefCell::new(value.clone())))
    }

    fn ptr_write(&self, value: &Self, _ctx: &mut R1CGen<F>) {
        let ptr = self.expect_ptr();
        *ptr.borrow_mut() = value.clone();
    }

    fn ptr_read(&self, _out_type: &Type, _ctx: &mut R1CGen<F>) -> Self {
        let ptr = self.expect_ptr();
        ptr.borrow().clone()
    }

    fn try_constant_bool(&self, ctx: &mut R1CGen<F>) -> Result<bool, AssertionFailure> {
        Ok(self.expect_constant() == ctx.field().one())
    }

    fn select(&self, if_t: &Self, if_f: &Self, _out_type: &Type, ctx: &mut R1CGen<F>) -> Self {
        let one = ctx.field().one();
        if matches!(if_t, Value::Wide(_)) || matches!(if_f, Value::Wide(_)) {
            return if self.expect_constant() == one {
                if_t.clone()
            } else {
                if_f.clone()
            };
        }
        self.mul(if_t).add(&Value::Const(one).sub(self).mul(if_f))
    }

    fn write_witness(&self, _tp: Option<&Type>, ctx: &mut R1CGen<F>) -> Self {
        let witness_var = ctx.next_witness();
        ctx.record_witnesses(1);
        Value::LC(vec![(witness_var, F::from_element(ctx.field().one()))])
    }

    fn fresh_witness(_result_type: &Type, ctx: &mut R1CGen<F>) -> Self {
        let witness_var = ctx.next_witness();
        ctx.record_witnesses(1);
        Value::LC(vec![(witness_var, F::from_element(ctx.field().one()))])
    }

    fn write_witness_at(&self, column: &Self, ctx: &mut R1CGen<F>) -> Self {
        Self::fresh_witness_at(&Type::field(), column, ctx)
    }

    fn fresh_witness_at(_result_type: &Type, column: &Self, ctx: &mut R1CGen<F>) -> Self {
        let witness_var = ctx.entry_column(column);
        ctx.record_witnesses(1);
        Value::LC(vec![(witness_var, F::from_element(ctx.field().one()))])
    }

    fn reserve_witnesses_at(count: usize, ctx: &mut R1CGen<F>) {
        if ctx.next_witness != 0 {
            ice!(
                "the entry region is reserved after {} witness columns",
                ctx.next_witness
            );
        }
        ctx.next_witness = count;
        ctx.entry_region = count;
    }

    fn mem_op(&self, _kind: RefCountOp, _ctx: &mut R1CGen<F>) {}

    fn rangecheck(&self, max_bits: usize, _ctx: &mut R1CGen<F>) -> Result<(), AssertionFailure> {
        let self_const = self.expect_constant();
        let limbs = self_const.canonical_limbs();
        let check = (max_bits..limbs.len() * u64::BITS as usize).all(|bit| !limb_bit(&limbs, bit));
        if !check {
            return Err(AssertionFailure::new(format!(
                "rangecheck failed: {self_const:?} does not fit in {max_bits} bits"
            )));
        }
        Ok(())
    }

    fn to_radix(
        &self,
        radix: &Radix<Self>,
        endianness: crate::compiler::ssa::hlssa::Endianness,
        size: usize,
        _out_type: &Type,
        ctx: &mut R1CGen<F>,
    ) -> Self {
        match radix {
            Radix::Bytes => {
                let mut bytes: Vec<u8> = self
                    .expect_constant()
                    .canonical_limbs()
                    .iter()
                    .flat_map(|limb| limb.to_le_bytes())
                    .collect();
                if bytes.len() > size {
                    bytes.truncate(size);
                } else {
                    bytes.resize(size, 0);
                }
                if matches!(endianness, crate::compiler::ssa::hlssa::Endianness::Big) {
                    bytes.reverse();
                }
                Value::mk_array(
                    bytes
                        .into_iter()
                        .map(|byte| Value::Const(ctx.field().constant(byte)))
                        .collect(),
                )
            }
            Radix::Dyn(_) => todo!("dynamic ToRadix R1CS generation not yet implemented"),
        }
    }

    // The operand is read at `value_bits`, which masks the bits above it as the model does.
    fn spread(&self, value_bits: usize, ctx: &mut R1CGen<F>) -> Self {
        let spread = self.expect_pattern(value_bits).spread(value_bits);
        Value::of_pattern(ctx.field(), spread)
    }

    fn unspread(&self, value_bits: usize, ctx: &mut R1CGen<F>) -> (Self, Self) {
        let (odd, even) = self.expect_pattern(value_bits).unspread(value_bits);
        (
            Value::of_pattern(ctx.field(), odd),
            Value::of_pattern(ctx.field(), even),
        )
    }
}

impl<F: MavrosField> R1CGen<F> {
    /// A generator emitting coefficients in `F`, for a program over `field`.
    ///
    /// # Panics
    ///
    /// If `F` is not `field`'s raw type.
    pub fn new(field: FieldConfig) -> Self {
        assert_eq!(
            F::ID,
            field.id(),
            "ICE: R1CS generation in {:?} for a program over {:?}",
            F::ID,
            field.id()
        );
        Self {
            field,
            constraints: vec![],
            next_witness: 0,
            entry_region: 0,
            tables: vec![],
            lookups: vec![],
            function_names: BTreeMap::new(),
            call_stack: Vec::new(),
            call_stack_ids: Vec::new(),
            profile_root: "<r1cs>".to_string(),
            profile: None,
        }
    }

    /// The field the program operates over.
    pub fn field(&self) -> FieldConfig {
        self.field
    }

    pub fn enable_profile(&mut self) {
        self.profile = Some(R1CSProfile::default());
    }

    fn push_profile_frame(&mut self, name: String) {
        self.call_stack.push(name);
        let profile = self
            .profile
            .as_mut()
            .expect("profile frames are recorded only when profiling is enabled");
        let constraint_stack_id = profile
            .constraints
            .intern_stack(self.call_stack.iter().cloned())
            .expect("R1CS profile call stack is non-empty");
        let witness_stack_id = profile
            .witnesses
            .intern_stack(self.call_stack.iter().cloned())
            .expect("R1CS profile call stack is non-empty");
        self.call_stack_ids
            .push((constraint_stack_id, witness_stack_id));
    }

    fn pop_profile_frame(&mut self) {
        self.call_stack
            .pop()
            .expect("ICE: R1CS profiler call stack underflow");
        self.call_stack_ids
            .pop()
            .expect("ICE: R1CS profiler stack ID underflow");
    }

    fn record_constraints(&mut self, count: u64) {
        if let Some(profile) = &mut self.profile {
            let stack_id = self
                .call_stack_ids
                .last()
                .expect("constraints are recorded inside an R1CS call frame")
                .0;
            profile.constraints.record_interned(stack_id, count);
        }
    }

    fn record_witnesses(&mut self, count: u64) {
        if let Some(profile) = &mut self.profile {
            let stack_id = self
                .call_stack_ids
                .last()
                .expect("witnesses are recorded inside an R1CS call frame")
                .1;
            profile.witnesses.record_interned(stack_id, count);
        }
    }

    fn add_table(&mut self, table: Table<F>) -> usize {
        let table_index = self.tables.len();
        let (constraints, witnesses) = table.profile_size();
        if let Some(profile) = &mut self.profile {
            let stack = [
                self.profile_root.clone(),
                "<lookup tables>".to_string(),
                table.profile_name(table_index),
            ];
            profile.constraints.record(stack.clone(), constraints);
            profile.witnesses.record(stack, witnesses);
        }
        self.tables.push(table);
        table_index
    }

    /// Return the id of the rangecheck table for `bits`-bit values (i.e. `2^bits` rows), creating
    /// it if absent.
    fn find_or_create_range_table(&mut self, bits: u64) -> usize {
        if let Some(idx) = self
            .tables
            .iter()
            .position(|t| matches!(t, Table::Range(b) if *b == bits))
        {
            idx
        } else {
            self.add_table(Table::Range(bits))
        }
    }

    #[instrument(skip_all, name = "R1CGen::run")]
    pub fn run(&mut self, ssa: &HLSSA, type_info: &TypeInfo) -> Result<(), AssertionFailure> {
        let entry_point = ssa.get_unique_entrypoint_id();
        if self.profile.is_some() {
            self.function_names = ssa
                .iter_functions()
                .map(|(id, function)| (*id, function.get_name().to_string()))
                .collect();
            self.profile_root = ssa.get_function(entry_point).get_name().to_string();
        }
        assert!(
            ssa.get_function(entry_point).get_param_types().len() == 0,
            "Main should not have parameters as WitnessWriteToFresh pass should remove them"
        );
        let main_params = vec![];
        let executor = SymbolicExecutor::new();
        let result = executor.run(ssa, type_info, entry_point, main_params, self);
        debug_assert!(
            self.profile.is_none()
                || result.is_err()
                || (self.call_stack.is_empty() && self.call_stack_ids.is_empty())
        );
        result
    }

    pub fn get_r1cs(self) -> Vec<R1C<F>> {
        self.constraints
    }

    pub fn get_witness_size(&self) -> usize {
        self.next_witness
    }

    /// Number of lookup query sites — one term per site on the lookup side of the LogUp
    /// identity. Together with the table-entry count this is the argument's soundness degree
    /// `D`. Must be read before [`R1CGen::seal`] consumes `self`.
    pub fn num_lookups(&self) -> usize {
        self.lookups.len()
    }

    fn next_witness(&mut self) -> usize {
        let result = self.next_witness;
        self.next_witness += 1;
        result
    }

    /// Check a column of the entry region is in bounds.
    fn entry_column(&self, column: &Value<F>) -> usize {
        let column = column.expect_u32() as usize;
        if column >= self.entry_region {
            ice!(
                "a write to column {column} of an entry region of {}",
                self.entry_region
            );
        }
        column
    }

    /// Whether the program looks anything up, so that sealing emits a LogUp argument.
    pub fn has_lookup_tables(&self) -> bool {
        !self.tables.is_empty()
    }

    /// Number of table entries, one term per entry on the table side of the LogUp identity.
    pub fn num_table_entries(&self) -> usize {
        self.tables.iter().map(Table::row_count).sum()
    }

    /// Seals the system with `logup_repetitions` independent repetitions of the LogUp argument: one
    /// to [`MAX_LOGUP_REPETITIONS`], and ignored when the program has no lookup table.
    pub fn seal(self, logup_repetitions: usize) -> R1CS<F> {
        self.seal_impl(logup_repetitions).0
    }

    pub fn seal_with_profile(
        self,
        logup_repetitions: usize,
    ) -> Result<(R1CS<F>, R1CSProfile), R1CSProfileDisabled<F>> {
        let (r1cs, profile) = self.seal_impl(logup_repetitions);
        match profile {
            Some(profile) => Ok((r1cs, profile)),
            None => Err(R1CSProfileDisabled {
                r1cs: Box::new(r1cs),
            }),
        }
    }

    fn seal_impl(mut self, logup_repetitions: usize) -> (R1CS<F>, Option<R1CSProfile>) {
        assert!(
            (1..=MAX_LOGUP_REPETITIONS).contains(&logup_repetitions),
            "LogUp takes one to {MAX_LOGUP_REPETITIONS} repetitions, not {logup_repetitions}"
        );
        // The rows below are `LC`s, which hold raw coefficients.
        let field = self.field;
        let one = F::from_element(field.one());
        let constant = |value: u64| F::from_element(field.constant(value));

        // Algebraic section
        let mut witness_layout = WitnessLayout {
            algebraic_size: self.next_witness,
            multiplicities_size: 0,
            challenges_size: 0,
            logup_repetitions: 0,
            tables_data_size: 0,
            lookups_data_size: 0,
        };
        let mut constraints_layout = ConstraintsLayout {
            algebraic_size: self.constraints.len(),
            tables_data_size: 0,
            lookups_data_size: 0,
        };
        let mut result = self.constraints;

        // multiplicities init + compute the needed challenges
        struct TableInfo<F: MavrosField> {
            multiplicities_witness_off: usize,
            table: Table<F>,
            /// Per repetition.
            sum_constraint_idx: Vec<usize>,
        }
        let mut table_infos = vec![];
        let mut max_width = 0;
        for table in self.tables {
            let len = table.row_count();
            max_width = max_width.max(table.width());
            table_infos.push(TableInfo {
                multiplicities_witness_off: witness_layout.multiplicities_size
                    + witness_layout.algebraic_size,
                table,
                sum_constraint_idx: Vec::with_capacity(logup_repetitions),
            });
            witness_layout.multiplicities_size += len;
        }

        if table_infos.is_empty() {
            let r1cs = R1CS {
                witness_layout,
                constraints_layout,
                constraints: result,
            };
            if let Some(profile) = &self.profile {
                assert_eq!(
                    profile.constraints.total_weight(),
                    r1cs.constraints_layout.size() as u64
                );
                assert_eq!(
                    profile.witnesses.total_weight(),
                    r1cs.witness_layout.size() as u64
                );
            }
            return (r1cs, self.profile);
        }

        // challenges init
        // Repetition `k` checks the shared multiplicities against `alpha_k` (and the
        // column-folding `beta_k` when a table has a value column), laid out `[alpha_0, beta_0,
        // alpha_1, beta_1, ...]`. Each repetition adds about `log2(p) - log2(D)` bits of soundness.
        // A shared `beta` would leave the column-folding collision term un-amplified, capping the
        // soundness however many repetitions there are.
        witness_layout.logup_repetitions = logup_repetitions;
        let challenges_per_repetition = if max_width > 1 { 2 } else { 1 };
        let challenges: Vec<(usize, usize)> = (0..logup_repetitions)
            .map(|repetition| {
                let alpha =
                    witness_layout.challenges_start() + repetition * challenges_per_repetition;
                // `usize::MAX` is never a column: a row naming it fails to evaluate.
                let beta = if max_width > 1 { alpha + 1 } else { usize::MAX };
                (alpha, beta)
            })
            .collect();
        witness_layout.challenges_size = logup_repetitions * challenges_per_repetition;

        if let Some(profile) = &mut self.profile {
            profile.witnesses.record(
                [self.profile_root.clone(), "<lookup challenges>".to_string()],
                witness_layout.challenges_size as u64,
            );

            for (table_index, table_info) in table_infos.iter().enumerate() {
                let (constraints, witnesses) = table_info.table.repetition_profile_size();
                let repeats = logup_repetitions as u64 - 1;
                let stack = [
                    self.profile_root.clone(),
                    "<lookup tables>".to_string(),
                    table_info.table.profile_name(table_index),
                ];
                profile
                    .constraints
                    .record(stack.clone(), repeats * constraints);
                profile.witnesses.record(stack, repeats * witnesses);
            }

            for lookup in &self.lookups {
                let (constraints, witnesses) = lookup
                    .profile_stacks
                    .expect("a profiled generator records each lookup's stacks");
                let weight = (logup_repetitions as u64 - 1) * lookup.elements.len() as u64;
                profile.constraints.record_interned(constraints, weight);
                profile.witnesses.record_interned(witnesses, weight);
            }
        }

        // tables contents init
        for &(alpha, beta) in &challenges {
            for table_info in table_infos.iter_mut() {
                match &table_info.table {
                    Table::Range(bits) => {
                        // for each element i, we need one witness `y = mᵢ / (α - i)`
                        // and one constraint saying `y * (α - i) - mᵢ = 0`
                        let len = 1 << bits;
                        let mut sum_lhs: LC<F> = vec![];
                        for i in 0..len {
                            let y = witness_layout.next_table_data();
                            let m = table_info.multiplicities_witness_off + i;
                            result.push(R1C {
                                a: vec![(y, one)],
                                b: vec![(alpha, one), (0, -constant(i as u64))],
                                c: vec![(m, one)],
                            });
                            sum_lhs.push((y, one));
                        }
                        result.push(R1C {
                            a: sum_lhs,
                            b: vec![(0, one)],
                            c: vec![], // this is prepared for the looked up values to come into
                        });
                        table_info.sum_constraint_idx.push(result.len() - 1);
                    }
                    Table::OfElems(els) => {
                        // for each element (i, v), we need two witness/constraint pairs:
                        // -> x = β * v, with the constraint `β * v - x = 0`
                        // -> y = mᵢ / (α - i - x), with the constraint
                        //    `y * (α - i - x) - mᵢ = 0`
                        let mut sum_lhs: LC<F> = vec![];
                        for (i, v) in els.iter().enumerate() {
                            let x = witness_layout.next_table_data();
                            let y = witness_layout.next_table_data();
                            let m = table_info.multiplicities_witness_off + i;
                            result.push(R1C {
                                a: vec![(beta, one)],
                                b: v.clone(),
                                c: vec![(x, -one)],
                            });
                            result.push(R1C {
                                a: vec![(y, one)],
                                b: vec![(alpha, one), (0, -constant(i as u64)), (x, -one)],
                                c: vec![(m, one)],
                            });
                            sum_lhs.push((y, one));
                        }
                        result.push(R1C {
                            a: sum_lhs,
                            b: vec![(0, one)],
                            c: vec![], // this is prepared for the looked up values to come into
                        });
                        table_info.sum_constraint_idx.push(result.len() - 1);
                    }
                    Table::Spread(bits) => {
                        // Spread table: for each entry i in 0..2^bits, value = spread(i). Both
                        // operands (key=i, value=spread(i)) are compile-time constants, so the
                        // `x = β·spread(i)` intermediate of the generic key-value table
                        // (`OfElems`) collapses: β·spread(i) is linear in the witness and folds
                        // directly into the denominator. One witness/constraint per entry, where
                        // `OfElems` needs two:
                        // -> y = mᵢ / (α - i + β·spread(i)),
                        //    constraint `y · (α - i + β·spread(i)) - mᵢ = 0`
                        let len = 1usize << bits;
                        let mut sum_lhs: LC<F> = vec![];
                        for i in 0..len {
                            let key =
                                u32::try_from(i).expect("a spread table's key fits a half-word");
                            let spread_val = mavros_limb_arith::spread_u32_to_u64(key);
                            let y = witness_layout.next_table_data();
                            let m = table_info.multiplicities_witness_off + i;
                            result.push(R1C {
                                a: vec![(y, one)],
                                b: vec![
                                    (alpha, one),
                                    (0, -constant(i as u64)),
                                    (beta, constant(spread_val)),
                                ],
                                c: vec![(m, one)],
                            });
                            sum_lhs.push((y, one));
                        }
                        result.push(R1C {
                            a: sum_lhs,
                            b: vec![(0, one)],
                            c: vec![],
                        });
                        table_info.sum_constraint_idx.push(result.len() - 1);
                    }
                    Table::Pow2(size) => {
                        // Powers-of-two table: for each entry n in 0..2^size, value = 2^n. Folded
                        // exactly like the spread table above as both operands are compile-time
                        // constants, so beta*2^n folds straight into the denominator:
                        //
                        // -> y = m_n / (alpha - n + beta*2^n),
                        //    constraint `y * (alpha - n + beta*2^n) - m_n = 0`
                        //
                        // The largest value is 2^(2^size - 1), which is 2^127 at the widest size
                        // `MAX_POW2_TABLE_SIZE` admits; that ceiling is set so the widest row
                        // clears the modulus, so no row wraps. `two_pow` would wrap silently if it
                        // ever did.
                        let len = 1usize << size;
                        let mut sum_lhs: LC<F> = vec![];
                        for n in 0..len {
                            let y = witness_layout.next_table_data();
                            let m = table_info.multiplicities_witness_off + n;
                            result.push(R1C {
                                a: vec![(y, one)],
                                b: vec![
                                    (alpha, one),
                                    (0, -constant(n as u64)),
                                    (beta, F::from_element(field.two_pow(n))),
                                ],
                                c: vec![(m, one)],
                            });
                            sum_lhs.push((y, one));
                        }
                        result.push(R1C {
                            a: sum_lhs,
                            b: vec![(0, one)],
                            c: vec![],
                        });
                        table_info.sum_constraint_idx.push(result.len() - 1);
                    }
                }
            }
        }

        constraints_layout.tables_data_size = result.len() - constraints_layout.algebraic_size;

        // lookups init
        for (repetition, &(alpha, beta)) in challenges.iter().enumerate() {
            for lookup in &self.lookups {
                let y_wit = match lookup.elements.len() {
                    1 => {
                        let y = witness_layout.next_lookups_data();
                        let mut b = vec![(alpha, one)];
                        for (w, coeff) in lookup.elements[0].iter() {
                            b.push((*w, -*coeff));
                        }
                        // y * (α - key) = flag
                        result.push(R1C {
                            a: vec![(y, one)],
                            b,
                            c: lookup.flag.clone(),
                        });
                        y
                    }
                    2 => {
                        let x = witness_layout.next_lookups_data();
                        let y = witness_layout.next_lookups_data();
                        // β * value = -x  (defines x = -β*value)
                        result.push(R1C {
                            a: vec![(beta, one)],
                            b: lookup.elements[1].clone(),
                            c: vec![(x, -one)],
                        });

                        // y * (α - x - key) = flag
                        let mut b = vec![(alpha, one), (x, -one)];
                        for (w, coeff) in lookup.elements[0].iter() {
                            b.push((*w, -*coeff));
                        }
                        result.push(R1C {
                            a: vec![(y, one)],
                            b,
                            c: lookup.flag.clone(),
                        });
                        y
                    }
                    _ => ice!("unsupported lookup width {}", lookup.elements.len()),
                };

                result[table_infos[lookup.table_id].sum_constraint_idx[repetition]]
                    .c
                    .push((y_wit, one));
            }
        }

        constraints_layout.lookups_data_size =
            result.len() - constraints_layout.algebraic_size - constraints_layout.tables_data_size;

        let r1cs = R1CS {
            witness_layout,
            constraints_layout,
            constraints: result,
        };
        if let Some(profile) = &self.profile {
            assert_eq!(
                profile.constraints.total_weight(),
                r1cs.constraints_layout.size() as u64
            );
            assert_eq!(
                profile.witnesses.total_weight(),
                r1cs.witness_layout.size() as u64
            );
        }
        (r1cs, self.profile)
    }
}

/// bn254's raw form of a middle-end element, for the tests' hand-built linear combinations.
#[cfg(test)]
trait ToArk {
    fn to_ark(self) -> mavros_artifacts::Bn254;
}

#[cfg(test)]
impl ToArk for Field {
    fn to_ark(self) -> mavros_artifacts::Bn254 {
        <mavros_artifacts::Bn254 as MavrosField>::from_element(self)
    }
}

#[cfg(test)]
mod r1cs_profile_tests {
    use mavros_artifacts::Bn254;

    use super::{ArrayData, FieldConfig, R1CGen, ToArk, Value, hlssa, symbolic_executor};
    use std::{cell::RefCell, rc::Rc};

    fn witness(generator: &mut R1CGen<Bn254>) -> Value<Bn254> {
        let witness = generator.next_witness();
        generator.record_witnesses(1);
        Value::LC(vec![(witness, generator.field().one().to_ark())])
    }

    fn array_table(values: &[u64]) -> Value<Bn254> {
        Value::Array(Rc::new(RefCell::new(ArrayData {
            table_id: None,
            data: values
                .iter()
                .map(|value| Value::Const(FieldConfig::bn254().constant(*value)))
                .collect(),
        })))
    }

    fn lookup(
        generator: &mut R1CGen<Bn254>,
        target: hlssa::LookupTarget<Value<Bn254>>,
        args: Vec<Value<Bn254>>,
    ) {
        <R1CGen<Bn254> as symbolic_executor::Context<Value<Bn254>>>::lookup(
            generator,
            target,
            args,
            Value::Const(generator.field().one()),
        );
    }

    #[test]
    fn all_lookup_profiles_match_the_sealed_r1cs_layout() {
        for repetitions in 1..=3 {
            all_lookup_profiles_match_the_sealed_r1cs_layout_at(repetitions);
        }
    }

    fn all_lookup_profiles_match_the_sealed_r1cs_layout_at(repetitions: usize) {
        let mut generator = R1CGen::new(FieldConfig::bn254());
        generator.enable_profile();
        generator.profile_root = "main".to_string();
        generator.push_profile_frame("main".to_string());

        let range_value = witness(&mut generator);
        lookup(
            &mut generator,
            hlssa::LookupTarget::Rangecheck(2),
            vec![range_value],
        );

        let spread_key = witness(&mut generator);
        let spread_value = witness(&mut generator);
        lookup(
            &mut generator,
            hlssa::LookupTarget::Spread(2),
            vec![spread_key, spread_value],
        );

        let pow2_amount = witness(&mut generator);
        let pow2_factor = witness(&mut generator);
        lookup(
            &mut generator,
            hlssa::LookupTarget::Pow2(2),
            vec![pow2_amount, pow2_factor],
        );

        for values in [[10, 20, 30], [40, 50, 60]] {
            let table = array_table(&values);
            let index = witness(&mut generator);
            let value = witness(&mut generator);
            lookup(
                &mut generator,
                hlssa::LookupTarget::Array(table),
                vec![index, value],
            );
        }
        generator.pop_profile_frame();

        let (r1cs, profile) = generator.seal_with_profile(repetitions).unwrap();
        assert_eq!(
            profile.constraints.total_weight(),
            r1cs.constraints_layout.size() as u64
        );
        assert_eq!(
            profile.witnesses.total_weight(),
            r1cs.witness_layout.size() as u64
        );

        let constraints = profile.constraints.to_folded();
        assert!(constraints.contains("main;<lookup tables>;<range table: 2 bits>"));
        assert!(constraints.contains("main;<lookup tables>;<spread table: 2 bits>"));
        assert!(constraints.contains("main;<lookup tables>;<pow2 table: 4-bit shifts>"));
        assert!(constraints.contains("main;<lookup tables>;<array table #3: 3 rows>"));
        assert!(constraints.contains("main;<lookup tables>;<array table #4: 3 rows>"));
        // The lookup sites' rows, once per repetition.
        assert!(constraints.contains(&format!("main {}\n", 9 * repetitions)));
    }
}

// LOG-UP SOUNDNESS REPORTING AND ESTIMATION
// ================================================================================================

/// The outcome of sizing the LogUp lookup argument for a requested bits-of-security
/// target. See `compute_logup_soundness` for the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoundnessReport {
    /// The requested bits of security (from `--logup-soundness`).
    pub requested_bits: u32,

    /// `floor(log2 p)` for the working field — a lower bound on `log2|F|`.
    pub field_bits: u32,

    /// `D = table_entries + num_lookups`, the degree of the cleared-denominator polynomial.
    pub soundness_degree: usize,

    /// Bits of security one repetition buys: `floor(log2 p) - ceil(log2 D)`.
    pub per_repetition_bits: u32,

    /// `K = max(1, ceil(requested_bits / per_repetition_bits))` — the minimum number of LogUp
    /// repetitions.
    pub repetitions: u32,

    /// `K * per_repetition_bits` — a lower bound on the security actually delivered.
    pub achieved_bits: u32,

    /// `Some((k, bits))` when the request forces a nearly-empty extra repetition: dropping to
    /// `k = repetitions - 1` repetitions would still deliver `bits` bits, because the request sits
    /// in the lower half of the final repetition's contribution.
    pub near_optimal_alternative: Option<(u32, u32)>,
}

/// `ceil(log2 n)` for `n >= 1`, computed with integer bit-length arithmetic (never `f64`,
/// so the emitted circuit stays bit-reproducible across platforms). `n <= 1` -> 0.
fn ceil_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        usize::BITS - (n - 1).leading_zeros()
    }
}

/// Compute the LogUp repetition count for the working field's bit size. Fails when the field is
/// too small for any number of repetitions to reach the target, or when reaching it takes more than
/// [`MAX_LOGUP_REPETITIONS`].
pub fn logup_soundness_report(
    field: FieldConfig,
    requested_bits: u32,
    degree: usize,
) -> Result<SoundnessReport, String> {
    // floor(log2 p): p in [2^(field_bit_size-1), 2^field_bit_size), so floor(log2 p) =
    // field_bit_size - 1. Using the floor keeps `achieved_bits` a lower bound and never
    // over-claims security.
    let field_bits = field.field_bit_size() - 1;
    compute_logup_soundness(requested_bits, field_bits, degree)
}

/// Pure LogUp soundness computation (unit-tested with synthetic `field_bits`).
///
/// LogUp proves a log-derivative rational identity at a random challenge; clearing denominators
/// yields a nonzero polynomial of total degree `<= D = table_entries + num_lookups`, so one
/// challenge fails with probability `<= D/|F|` (Schwartz-Zippel). K independent repetitions give
/// `(D/|F|)^K`, i.e. `K * (log2|F| - log2 D)` bits. All rounding is toward _under_-estimating
/// security (floor `log2 p`, ceil `log2 D`) to ensure we never report more bits than are actually
/// delivered.
///
/// A challenge that zeroes the denominator of a row whose numerator is zero (a table entry of
/// multiplicity zero, a lookup with a zero flag) leaves that row's inverse free, which adds at most
/// another `D/|F|`. Flooring `log2 p` absorbs that factor of two on Goldilocks to within `10^-9`
/// bits, and bn254 and BLS12-381 over-report by at most 0.41 and 0.15 bits per repetition
/// respectively, far inside their margins. Under Fiat-Shamir these are bits per hash query: a
/// prover grinding `2^t` transcripts gains `t` bits.
fn compute_logup_soundness(
    requested_bits: u32,
    field_bits: u32,
    degree: usize,
) -> Result<SoundnessReport, String> {
    let d_bits = ceil_log2(degree);
    if field_bits <= d_bits {
        return Err(format!(
            "LogUp soundness: field is too small \u{2014} floor(log2 p) = {field_bits} bits is not \
             larger than ceil(log2 D) = {d_bits} bits for a lookup argument of degree \
             D = {degree}; a single repetition distinguishes < 1 bit, so no number of repetitions \
             recovers soundness"
        ));
    }
    let per_repetition_bits = field_bits - d_bits;
    let repetitions = requested_bits.div_ceil(per_repetition_bits).max(1);
    // The cap also bounds the products below well inside `u32`.
    if repetitions as usize > MAX_LOGUP_REPETITIONS {
        return Err(format!(
            "LogUp soundness: {requested_bits} bits needs {repetitions} repetitions of \
             {per_repetition_bits} bits each for a lookup argument of degree D = {degree}; at most \
             {MAX_LOGUP_REPETITIONS} are supported"
        ));
    }
    let achieved_bits = repetitions * per_repetition_bits;

    // Near-optimal: the request lands in the lower half of the final repetition's
    // contribution, so it buys a whole extra repetition for less than half its worth.
    let near_optimal_alternative = if repetitions >= 2 {
        let prev = (repetitions - 1) * per_repetition_bits;
        let gap = requested_bits.saturating_sub(prev);
        if gap > 0 && gap <= per_repetition_bits / 2 {
            Some((repetitions - 1, prev))
        } else {
            None
        }
    } else {
        None
    };

    Ok(SoundnessReport {
        requested_bits,
        field_bits,
        soundness_degree: degree,
        per_repetition_bits,
        repetitions,
        achieved_bits,
        near_optimal_alternative,
    })
}

#[cfg(test)]
mod logup_soundness_tests {
    use mavros_artifacts::FieldConfig;

    use super::{MAX_LOGUP_REPETITIONS, compute_logup_soundness, logup_soundness_report};

    #[test]
    fn bn254_needs_a_single_repetition_for_realistic_targets() {
        // bn254: floor(log2 p) = 253. A large circuit (D = 2^24 -> ceil(log2 D) = 24)
        // still buys 229 bits per repetition, so every sane request is a single repetition.
        let field_bits = 253;
        let degree = 1 << 24;
        for requested in [1, 80, 128, 223, 229] {
            let r = compute_logup_soundness(requested, field_bits, degree).unwrap();
            assert_eq!(
                r.repetitions, 1,
                "requested {requested} should need 1 repetition"
            );
            assert_eq!(r.per_repetition_bits, 229);
            assert!(r.near_optimal_alternative.is_none());
        }
    }

    #[test]
    fn bn254_yields_a_single_repetition_at_the_default() {
        // BN254 at the 128-bit default must be a genuine no-op.
        let r = logup_soundness_report(FieldConfig::bn254(), 128, 1 << 20).unwrap();
        assert_eq!(r.field_bits, 253);
        assert_eq!(r.repetitions, 1);
    }

    /// BLS12-381 (`floor(log2 p) = 254`) at the 128-bit default needs one repetition, as bn254
    /// does.
    #[test]
    fn bls12_381_yields_a_single_repetition_at_the_default() {
        let r = logup_soundness_report(FieldConfig::bls12_381(), 128, 1 << 20).unwrap();
        assert_eq!(r.field_bits, 254);
        assert_eq!(r.repetitions, 1);
    }

    /// Goldilocks (`floor(log2 p) = 63`) at the 128-bit default: three repetitions while
    /// `ceil(log2 D) <= 20` (at least 43 bits each), four up to `D = 2^31`.
    #[test]
    fn goldilocks_repeats_the_argument_three_or_four_times_at_the_default() {
        let repetitions = |degree| {
            logup_soundness_report(FieldConfig::goldilocks(), 128, degree)
                .unwrap()
                .repetitions
        };
        assert_eq!(repetitions(100), 3);
        assert_eq!(repetitions(1 << 20), 3);
        assert_eq!(repetitions((1 << 20) + 1), 4);
        assert_eq!(repetitions(1 << 31), 4);
    }

    #[test]
    fn goldilocks_scales_repetitions_with_the_target() {
        // Synthetic goldilocks: floor(log2 p) = 63, D ~= 2^22 -> ceil(log2 D) = 22, so
        // per-repetition = 41 bits (the sound floor of the informal ~42-bit estimate).
        let field_bits = 63;
        let degree = 1 << 22;
        let pc = 41;
        assert_eq!(
            compute_logup_soundness(pc, field_bits, degree)
                .unwrap()
                .per_repetition_bits,
            pc
        );
        // K = ceil(requested / 41).
        assert_eq!(
            compute_logup_soundness(41, field_bits, degree)
                .unwrap()
                .repetitions,
            1
        );
        assert_eq!(
            compute_logup_soundness(42, field_bits, degree)
                .unwrap()
                .repetitions,
            2
        );
        assert_eq!(
            compute_logup_soundness(123, field_bits, degree)
                .unwrap()
                .repetitions,
            3
        );
        assert_eq!(
            compute_logup_soundness(124, field_bits, degree)
                .unwrap()
                .repetitions,
            4
        );
        let r128 = compute_logup_soundness(128, field_bits, degree).unwrap();
        assert_eq!(r128.repetitions, 4);
        assert_eq!(r128.achieved_bits, 164);
    }

    #[test]
    fn near_optimal_fires_just_above_a_repetition_boundary() {
        let field_bits = 63;
        let degree = 1 << 22; // per-repetition = 41
        // 128 is 5 above the 3-repetition mark (123); 5 <= 41/2, so warn and suggest 123/K=3.
        let r = compute_logup_soundness(128, field_bits, degree).unwrap();
        assert_eq!(r.near_optimal_alternative, Some((3, 123)));
        // 145 is 22 above the 3-repetition mark; 22 > 41/2 = 20, so no suggestion.
        let r = compute_logup_soundness(145, field_bits, degree).unwrap();
        assert_eq!(r.repetitions, 4);
        assert!(r.near_optimal_alternative.is_none());
        // Exactly on a boundary (123 = 3*41) is a single-repetition overshoot of 0 -> K=3, none.
        let r = compute_logup_soundness(123, field_bits, degree).unwrap();
        assert!(r.near_optimal_alternative.is_none());
    }

    /// A target past [`MAX_LOGUP_REPETITIONS`] repetitions is refused, including one whose bit
    /// count overflows `u32` once multiplied out.
    #[test]
    fn a_target_past_the_repetition_cap_is_refused() {
        let field_bits = 63;
        let degree = 1 << 22; // per-repetition = 41
        let at_cap = MAX_LOGUP_REPETITIONS as u32 * 41;
        let r = compute_logup_soundness(at_cap, field_bits, degree).unwrap();
        assert_eq!(r.repetitions as usize, MAX_LOGUP_REPETITIONS);
        assert!(compute_logup_soundness(at_cap + 1, field_bits, degree).is_err());
        assert!(compute_logup_soundness(u32::MAX, 253, 1 << 24).is_err());
    }

    #[test]
    fn degenerate_when_degree_exceeds_the_field() {
        // D >= |F|: a single evaluation point can't distinguish the instance; hard error.
        assert!(compute_logup_soundness(128, 20, 1 << 22).is_err());
        // Boundary: field_bits == d_bits is still an error (per-repetition would be 0 bits).
        assert!(compute_logup_soundness(128, 22, 1 << 22).is_err());
        // One bit per repetition, within the repetition cap.
        assert!(compute_logup_soundness(16, 23, 1 << 22).is_ok());
    }
}

#[cfg(test)]
mod comparison_tests {
    use mavros_artifacts::Bn254;
    use mavros_int_semantics::{CmpOp, corners};

    use super::{CmpKind, FieldConfig, R1CGen, Value, symbolic_executor};

    fn bn254_value(v: u64) -> Value<Bn254> {
        Value::Const(FieldConfig::bn254().constant(v))
    }

    fn cmp(a: &Value<Bn254>, b: &Value<Bn254>, kind: CmpKind, bits: Option<usize>) -> bool {
        let mut generator = R1CGen::new(FieldConfig::bn254());
        <Value<Bn254> as symbolic_executor::Value<R1CGen<Bn254>>>::cmp(
            a,
            b,
            kind,
            bits,
            &mut generator,
        )
        .expect_u1()
    }

    fn assert_cmp_holds(
        a: &Value<Bn254>,
        b: &Value<Bn254>,
        kind: CmpKind,
        bits: Option<usize>,
    ) -> bool {
        let mut generator = R1CGen::new(FieldConfig::bn254());
        <Value<Bn254> as symbolic_executor::Value<R1CGen<Bn254>>>::assert_cmp(
            kind,
            a,
            b,
            bits,
            &mut generator,
        )
        .is_ok()
    }

    /// Both comparison paths read their operands as the opcode says. An integer type carries no
    /// sign, so reading by type would let an unsigned `ULt` over a byte with its high bit set pass
    /// as negative.
    #[test]
    fn a_comparison_reads_its_operands_the_way_the_opcode_says() {
        // 0xFB in eight bits is 251 read as a magnitude and -5 read as two's complement, so the
        // two readings disagree about every comparison of it against a small positive.
        let a = bn254_value(0xFB);
        let b = bn254_value(2);

        assert!(!cmp(&a, &b, CmpKind::ULt, Some(8)), "251 < 2 is false");
        assert!(cmp(&a, &b, CmpKind::SLt, Some(8)), "-5 < 2 is true");
        assert!(!cmp(&a, &b, CmpKind::Eq, Some(8)));
        assert!(cmp(&a, &a, CmpKind::Eq, Some(8)));

        assert!(
            !assert_cmp_holds(&a, &b, CmpKind::ULt, Some(8)),
            "an unsigned assertion that 251 < 2 must fail"
        );
        assert!(
            assert_cmp_holds(&a, &b, CmpKind::SLt, Some(8)),
            "a signed assertion that -5 < 2 must hold"
        );
        assert!(!assert_cmp_holds(&a, &b, CmpKind::Eq, Some(8)));
        assert!(assert_cmp_holds(&a, &a, CmpKind::Eq, Some(8)));
    }

    /// Both comparison paths agree with the model at every wide width, under every reading, on
    /// either side of the modulus.
    #[test]
    fn a_comparison_agrees_with_the_model_at_wide_widths() {
        let field = FieldConfig::bn254();
        let mut checked = 0usize;
        for bits in corners::WIDE_WIDTHS {
            let values = corners::wide_values(bits);
            for a in &values {
                for b in &values {
                    let (x, y) = (
                        Value::of_pattern(field, a.clone()),
                        Value::of_pattern(field, b.clone()),
                    );
                    for (kind, op) in [
                        (CmpKind::Eq, CmpOp::Eq),
                        (CmpKind::ULt, CmpOp::ULt),
                        (CmpKind::SLt, CmpOp::SLt),
                    ] {
                        let want = a.compare(op, b);
                        assert_eq!(
                            cmp(&x, &y, kind, Some(bits)),
                            want,
                            "{kind:?} at {bits} bits on {a:?}, {b:?}"
                        );
                        assert_eq!(
                            assert_cmp_holds(&x, &y, kind, Some(bits)),
                            want,
                            "asserted {kind:?} at {bits} bits on {a:?}, {b:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked > 1_000,
            "only {checked} wide comparisons were checked"
        );
    }

    /// A field comparison gives the same answers on both paths, though `assert_cmp` picks its arm
    /// by the opcode alone.
    #[test]
    fn a_field_comparison_needs_no_width() {
        let a = bn254_value(2);
        let b = bn254_value(0xFB);

        assert!(cmp(&a, &b, CmpKind::ULt, None));
        assert!(assert_cmp_holds(&a, &b, CmpKind::ULt, None));
        assert!(!assert_cmp_holds(&b, &a, CmpKind::ULt, None));
        assert!(assert_cmp_holds(&a, &a, CmpKind::Eq, None));
    }
}

// TESTS
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use mavros_artifacts::Bn254;
    use symbolic_executor::{Context as _, Value as _};

    // These tests compute over bn254.
    type Value = super::Value<Bn254>;
    type R1CGen = super::R1CGen<Bn254>;

    fn bn254() -> FieldConfig {
        FieldConfig::bn254()
    }

    fn bn254_value(value: u64) -> Value {
        Value::Const(bn254().constant(value))
    }

    /// A field element wider than a host word is **refused readably**, neither read as a residue
    /// nor ICEd on.
    ///
    /// This ties the width `const_u128` reads at to its return type. Were it an integer type cap,
    /// raising that cap would make `field_limbs_fit` vacuously true here and send every oversized
    /// constant into `host_word`, turning the `None` below into a compiler bug. The value is a
    /// bn254 element, so this path is reachable.
    #[test]
    fn a_constant_too_wide_for_a_host_word_is_declined() {
        // The widest value a host word holds, and the first one past it.
        let field = FieldConfig::bn254();
        let widest = field.constant(u128::MAX);
        let one_past = widest + field.one();

        assert_eq!(Value::Const(one_past).const_u128("test"), None);

        // The bound is exact: the value just below it still reads correctly.
        assert_eq!(Value::Const(widest).const_u128("test"), Some(u128::MAX));
    }

    /// A field division by a constant is a product with its inverse, whether the dividend is a
    /// constant or a linear combination.
    #[test]
    fn a_field_division_multiplies_by_the_inverse() {
        let field = FieldConfig::bn254();
        let (three, seven) = (field.constant(3u64), field.constant(7u64));
        let quotient = Value::Const(seven).div(&Value::Const(three));
        assert_eq!(quotient.expect_constant() * three, seven);

        let witness = Value::LC(vec![(1, seven.to_ark()), (4, three.to_ark())]);
        let scaled = witness
            .div(&Value::Const(three))
            .expect_linear_combination();
        let third = three.inverse().expect("three is a unit").to_ark();
        assert_eq!(
            scaled,
            vec![(1, seven.to_ark() * third), (4, field.one().to_ark())]
        );
    }

    #[test]
    #[should_panic(expected = "ICE: zero divisor reached the R1CS field division fold")]
    fn a_constant_field_division_by_zero_ices() {
        let field = FieldConfig::bn254();
        Value::Const(field.one()).div(&Value::Const(field.zero()));
    }

    #[test]
    #[should_panic(expected = "ICE: zero divisor reached the R1CS field division fold")]
    fn a_witness_field_division_by_zero_ices() {
        let field = FieldConfig::bn254();
        Value::LC(vec![(1, field.one().to_ark())]).div(&Value::Const(field.zero()));
    }

    /// A product with zero is the constant zero, so it emits no linear combination at all.
    #[test]
    fn a_witness_times_zero_is_the_constant_zero() {
        let field = FieldConfig::bn254();
        let product = Value::LC(vec![(1, field.one().to_ark())]).mul(&Value::Const(field.zero()));
        assert!(matches!(product, Value::Const(c) if c == field.zero()));
    }

    /// A write to an unshared array happens in place and clears its cached lookup table. A write to
    /// a shared array copies it first, so the other holders see no change.
    #[test]
    fn an_array_write_copies_only_shared_elements() {
        let mut generator = R1CGen::new(bn254());
        let array_type = Type::field().array_of(2);
        let cell = |array: &Value| match array {
            Value::Array(cell) => Rc::clone(cell),
            _ => panic!("not an array: {array:?}"),
        };
        let at = |array: &Value, slot: usize| cell(array).borrow().data[slot].expect_constant();

        let array = Value::mk_array(vec![bn254_value(1), bn254_value(2)]);
        cell(&array).borrow_mut().table_id = Some(0);
        let unshared = Rc::as_ptr(&cell(&array));
        let written = array
            .array_set(
                &bn254_value(1),
                &bn254_value(7),
                &array_type,
                &mut generator,
            )
            .unwrap();
        assert_eq!(Rc::as_ptr(&cell(&written)), unshared);
        assert_eq!(at(&written, 1), bn254().constant(7u64));
        assert_eq!(cell(&written).borrow().table_id, None);

        let shared = written.clone();
        let rewritten = written
            .array_set(
                &bn254_value(0),
                &bn254_value(9),
                &array_type,
                &mut generator,
            )
            .unwrap();
        assert_eq!(at(&rewritten, 0), bn254().constant(9u64));
        assert_eq!(
            at(&shared, 0),
            bn254().constant(1u64),
            "a write reached another holder of the array"
        );
    }

    /// A select by a constant condition is the arm it names, over elements and wide patterns alike.
    #[test]
    fn a_constant_select_is_the_arm_its_condition_names() {
        let mut generator = R1CGen::new(bn254());
        let (yes, no) = (bn254_value(5), bn254_value(9));
        let wide = Value::of_pattern(bn254(), IntBits::from_u128(256, 1).shifted_left(254));
        for (condition, want) in [(bn254().one(), 5u64), (bn254().zero(), 9)] {
            let picked = Value::Const(condition).select(&yes, &no, &Type::field(), &mut generator);
            assert_eq!(picked.expect_constant(), bn254().constant(want));
        }
        let picked =
            Value::Const(bn254().one()).select(&wide, &no, &Type::int(256), &mut generator);
        assert!(matches!(picked, Value::Wide(_)));
        let picked =
            Value::Const(bn254().zero()).select(&wide, &no, &Type::int(256), &mut generator);
        assert_eq!(picked.expect_constant(), bn254().constant(9u64));
    }

    /// A witness condition selects as `c·t + (1 − c)·f`.
    #[test]
    fn a_witness_select_is_the_affine_blend_of_its_arms() {
        let mut generator = R1CGen::new(bn254());
        let condition = Value::LC(vec![(1, bn254().one().to_ark())]);
        let picked = condition.select(
            &bn254_value(5),
            &bn254_value(9),
            &Type::field(),
            &mut generator,
        );
        assert_eq!(
            picked.expect_linear_combination(),
            vec![
                (0, bn254().constant(9u64).to_ark()),
                (1, -bn254().constant(4u64).to_ark())
            ]
        );
    }

    #[test]
    fn a_constant_boolean_is_true_exactly_at_one() {
        let mut generator = R1CGen::new(bn254());
        assert!(
            Value::Const(bn254().one())
                .try_constant_bool(&mut generator)
                .unwrap()
        );
        assert!(
            !Value::Const(bn254().zero())
                .try_constant_bool(&mut generator)
                .unwrap()
        );
        assert!(
            Value::Const(bn254().one())
                .assert_bool(&mut generator)
                .is_ok()
        );
        assert!(
            Value::Const(bn254().zero())
                .assert_bool(&mut generator)
                .is_err()
        );
    }

    /// Bits and bytes come out as the field's zero and one, and as the bytes' values, in the
    /// order the endianness names.
    #[test]
    fn a_constant_decomposes_into_its_digits_in_either_order() {
        let mut generator = R1CGen::new(bn254());
        let digits = |value: Value| -> Vec<u64> {
            value
                .expect_array()
                .borrow()
                .data
                .iter()
                .map(Value::expect_u64)
                .collect()
        };
        let six = bn254_value(6);
        for (endianness, want) in [
            (hlssa::Endianness::Little, vec![0, 1, 1, 0, 0]),
            (hlssa::Endianness::Big, vec![0, 0, 1, 1, 0]),
        ] {
            let bits = six.to_bits(endianness, 5, &Type::field(), &mut generator);
            assert_eq!(digits(bits), want);
        }
        let value = bn254_value(0x0102);
        for (endianness, want) in [
            (hlssa::Endianness::Little, vec![2, 1, 0]),
            (hlssa::Endianness::Big, vec![0, 1, 2]),
        ] {
            let bytes =
                value.to_radix(&Radix::Bytes, endianness, 3, &Type::field(), &mut generator);
            assert_eq!(digits(bytes), want);
        }
    }

    #[test]
    fn a_slice_length_is_its_element_count() {
        let mut generator = R1CGen::new(bn254());
        let slice = Value::mk_array(vec![bn254_value(7), bn254_value(8), bn254_value(9)]);
        assert_eq!(generator.slice_len(&slice).expect_u64(), 3);
    }

    /// A constant sits on column 0, scales every coefficient it multiplies, and a coefficient that
    /// cancels leaves no entry.
    #[test]
    fn linear_combination_arithmetic_keeps_constants_on_column_zero() {
        let (one, two) = (bn254().one().to_ark(), bn254().constant(2u64).to_ark());
        let witness = Value::LC(vec![(1, one), (2, two)]);
        assert_eq!(
            witness.add(&bn254_value(4)).expect_linear_combination(),
            vec![(0, bn254().constant(4u64).to_ark()), (1, one), (2, two)]
        );
        assert_eq!(
            witness.mul(&bn254_value(5)).expect_linear_combination(),
            vec![
                (1, bn254().constant(5u64).to_ark()),
                (2, bn254().constant(10u64).to_ark())
            ]
        );
        assert_eq!(
            witness
                .sub(&Value::LC(vec![(1, one)]))
                .expect_linear_combination(),
            vec![(2, two)]
        );
    }

    #[test]
    fn a_written_witness_is_its_column_with_coefficient_one() {
        let mut generator = R1CGen::new(bn254());
        let written = bn254_value(3).write_witness(None, &mut generator);
        let fresh = Value::fresh_witness(&Type::field(), &mut generator);
        let one = bn254().one().to_ark();
        assert_eq!(written.expect_linear_combination(), vec![(0, one)]);
        assert_eq!(fresh.expect_linear_combination(), vec![(1, one)]);
    }

    /// A witness under construction: `None` marks a column not yet known.
    type PartialWitness = Vec<Option<Bn254>>;

    /// The multiplicity columns, relative to the section, of the entries the lookups of
    /// [`sealed_lookup_argument`] hit: each table has 4 rows except the array's 3, in lookup order.
    const HITS: [usize; 4] = [2, 4 + 3, 8 + 3, 12 + 1];

    /// A system with `repetitions` LogUp repetitions looking up `2` in a 2-bit range table,
    /// `(3, 5)` in a 2-bit spread table, `(3, 8)` in a 2-bit pow2 table and `(1, 20)` in
    /// `[10, 20, 30]`, and its witness with the cells, the challenges (distinct primes) and zero
    /// multiplicities known.
    fn sealed_lookup_argument(repetitions: usize) -> (R1CS<Bn254>, PartialWitness) {
        sealed_lookups(repetitions, true)
    }

    /// [`sealed_lookup_argument`], or with `value_columns` false its range lookup alone.
    fn sealed_lookups(repetitions: usize, value_columns: bool) -> (R1CS<Bn254>, PartialWitness) {
        let mut generator = R1CGen::new(bn254());
        // Column 0 is the constant one.
        assert_eq!(generator.next_witness(), 0);
        let mut known = vec![(0, bn254().one())];
        let mut cell = |generator: &mut R1CGen, value: u64| {
            let column = generator.next_witness();
            known.push((column, bn254().constant(value)));
            Value::LC(vec![(column, bn254().one().to_ark())])
        };
        let range = cell(&mut generator, 2);
        let flag = Value::Const(bn254().one());
        generator.lookup(
            hlssa::LookupTarget::Rangecheck(2),
            vec![range],
            flag.clone(),
        );
        if value_columns {
            let spread = (cell(&mut generator, 3), cell(&mut generator, 5));
            let pow2 = (cell(&mut generator, 3), cell(&mut generator, 8));
            let array = (cell(&mut generator, 1), cell(&mut generator, 20));
            generator.lookup(
                hlssa::LookupTarget::Spread(2),
                vec![spread.0, spread.1],
                flag.clone(),
            );
            generator.lookup(
                hlssa::LookupTarget::Pow2(2),
                vec![pow2.0, pow2.1],
                flag.clone(),
            );
            let table = Value::mk_array(vec![bn254_value(10), bn254_value(20), bn254_value(30)]);
            generator.lookup(
                hlssa::LookupTarget::Array(table),
                vec![array.0, array.1],
                flag,
            );
        }

        let r1cs = generator.seal(repetitions);
        let layout = &r1cs.witness_layout;
        let mut w: PartialWitness = vec![None; layout.size()];
        for (column, value) in known {
            w[column] = Some(value.to_ark());
        }
        for i in layout.multiplicities_start()..layout.multiplicities_end() {
            w[i] = Some(<Bn254 as ark_ff::Zero>::zero());
        }
        const PRIMES: [u64; 8] = [
            1009,
            7919,
            104729,
            1299709,
            15485863,
            179424673,
            2038074743,
            22801763489,
        ];
        for (i, challenge) in (layout.challenges_start()..layout.challenges_end()).zip(PRIMES) {
            w[i] = Some(bn254().constant(challenge).to_ark());
        }
        (r1cs, w)
    }

    fn evaluate(lc: &LC<Bn254>, w: &[Option<Bn254>]) -> Option<Bn254> {
        lc.iter().map(|(i, c)| w[*i].map(|v| *c * v)).sum()
    }

    /// Fills, in row order, each row's single unknown column: every table and lookup row defines
    /// one.
    fn solve(r1cs: &R1CS<Bn254>, w: &mut PartialWitness) {
        let fresh = |lc: &LC<Bn254>, w: &[Option<Bn254>]| match lc.as_slice() {
            [(column, coefficient)] if w[*column].is_none() => Some((*column, *coefficient)),
            _ => None,
        };
        for row in &r1cs.constraints {
            if let Some((column, k)) = fresh(&row.a, w) {
                w[column] = Some(evaluate(&row.c, w).unwrap() / (k * evaluate(&row.b, w).unwrap()));
            } else if let Some((column, k)) = fresh(&row.c, w) {
                w[column] = Some(evaluate(&row.a, w).unwrap() * evaluate(&row.b, w).unwrap() / k);
            }
        }
    }

    fn failing_rows(r1cs: &R1CS<Bn254>, w: &[Option<Bn254>]) -> Vec<usize> {
        let at = |lc: &LC<Bn254>| evaluate(lc, w).expect("every column is known");
        (0..r1cs.constraints.len())
            .filter(|index| {
                let row = &r1cs.constraints[*index];
                at(&row.a) * at(&row.b) != at(&row.c)
            })
            .collect()
    }

    fn strides(r1cs: &R1CS<Bn254>) -> mavros_artifacts::LogupStrides {
        mavros_artifacts::LogupStrides::new(&r1cs.witness_layout, &r1cs.constraints_layout)
    }

    /// The column of repetition `k`'s `α`.
    fn alpha(r1cs: &R1CS<Bn254>, k: usize) -> usize {
        r1cs.witness_layout.challenges_start() + strides(r1cs).alpha(k)
    }

    /// The rows of repetition `k`: its table rows, then its lookup rows.
    fn repetition_rows(r1cs: &R1CS<Bn254>, k: usize) -> Vec<usize> {
        let (layout, strides) = (&r1cs.constraints_layout, strides(r1cs));
        let (tables, lookups) = (strides.constraint_tables, strides.constraint_lookups);
        let tables_start = layout.tables_data_start() + k * tables;
        let lookups_start = layout.lookups_data_start() + k * lookups;
        (tables_start..tables_start + tables)
            .chain(lookups_start..lookups_start + lookups)
            .collect()
    }

    /// Every sealed LogUp row is satisfiable once the lookups' keys hit their tables, at every
    /// repetition count: each table and lookup row defines one fresh column, and each repetition's
    /// sum rows then balance only if every table row's denominator `α − key + β·value` matches the
    /// lookup side's.
    #[test]
    fn a_sealed_lookup_argument_balances_on_entries_in_its_tables() {
        let (single, _) = sealed_lookup_argument(1);
        for repetitions in 1..=4 {
            let (r1cs, mut w) = sealed_lookup_argument(repetitions);
            let (wl, strides) = (&r1cs.witness_layout, strides(&r1cs));
            assert_eq!(wl.logup_repetitions, repetitions);
            assert_eq!(wl.challenges_size, 2 * repetitions);
            assert_eq!(
                wl.multiplicities_size,
                single.witness_layout.multiplicities_size
            );
            assert_eq!(
                strides.witness_tables,
                single.witness_layout.tables_data_size
            );
            assert_eq!(
                strides.witness_lookups,
                single.witness_layout.lookups_data_size
            );
            assert_eq!(
                strides.constraint_tables,
                single.constraints_layout.tables_data_size
            );
            assert_eq!(
                strides.constraint_lookups,
                single.constraints_layout.lookups_data_size
            );
            for hit in HITS {
                w[wl.multiplicities_start() + hit] = Some(bn254().one().to_ark());
            }
            solve(&r1cs, &mut w);
            assert_eq!(
                failing_rows(&r1cs, &w),
                Vec::<usize>::new(),
                "at K = {repetitions}"
            );
        }
    }

    /// The challenge columns repetition `k`'s rows name, in order.
    fn named_challenges(r1cs: &R1CS<Bn254>, k: usize) -> Vec<usize> {
        let layout = &r1cs.witness_layout;
        let challenges = layout.challenges_start()..layout.challenges_end();
        let mut named = std::collections::BTreeSet::new();
        for row in repetition_rows(r1cs, k) {
            let row = &r1cs.constraints[row];
            for (column, _) in row.a.iter().chain(&row.b).chain(&row.c) {
                if challenges.contains(column) {
                    named.insert(*column);
                }
            }
        }
        named.into_iter().collect()
    }

    /// Repetition `k`'s rows name exactly the challenges `α_k` and `β_k`: a row reaching another
    /// repetition's challenge would let one repetition's answer stand in for another's.
    #[test]
    fn each_repetition_reads_only_alpha_k_and_beta_k() {
        let (r1cs, _) = sealed_lookup_argument(3);
        for k in 0..3 {
            let alpha = alpha(&r1cs, k);
            assert_eq!(
                named_challenges(&r1cs, k),
                [alpha, alpha + 1],
                "repetition {k}"
            );
        }
    }

    /// Without a value-column table a repetition is `α_k` alone: one challenge per repetition, each
    /// repetition's rows name exactly theirs, and the argument balances.
    #[test]
    fn a_range_only_argument_takes_one_challenge_per_repetition() {
        let (r1cs, mut w) = sealed_lookups(3, false);
        let layout = r1cs.witness_layout;
        assert_eq!(layout.challenges_size, 3);
        for k in 0..3 {
            assert_eq!(
                named_challenges(&r1cs, k),
                [alpha(&r1cs, k)],
                "repetition {k}"
            );
        }
        w[layout.multiplicities_start() + HITS[0]] = Some(bn254().one().to_ark());
        solve(&r1cs, &mut w);
        assert_eq!(failing_rows(&r1cs, &w), Vec::<usize>::new());
    }

    /// An answer valid for one repetition's challenges fails another's: copying repetition 0's
    /// table and lookup columns into repetition 1 breaks repetition 1's rows.
    #[test]
    fn a_repetition_answered_with_another_repetitions_columns_is_rejected() {
        let (r1cs, mut w) = sealed_lookup_argument(2);
        let layout = r1cs.witness_layout;
        for hit in HITS {
            w[layout.multiplicities_start() + hit] = Some(bn254().one().to_ark());
        }
        solve(&r1cs, &mut w);
        let strides = strides(&r1cs);
        for (start, per) in [
            (layout.tables_data_start(), strides.witness_tables),
            (layout.lookups_data_start(), strides.witness_lookups),
        ] {
            for i in 0..per {
                w[start + per + i] = w[start + i];
            }
        }
        let failing = failing_rows(&r1cs, &w);
        assert!(!failing.is_empty());
        assert!(
            failing
                .iter()
                .all(|row| repetition_rows(&r1cs, 1).contains(row))
        );
    }

    /// A forged multiplicity tuned to repetition 0's `α` balances repetition 0 but not
    /// repetition 1. The range lookup of `2` is credited to entry 1 with the multiplicity
    /// `(α_0 − 1)/(α_0 − 2)`, which makes the table side equal `1/(α_0 − 2)` at `α_0` only.
    #[test]
    fn a_multiplicity_forged_for_one_challenge_is_rejected_by_another() {
        let (r1cs, mut w) = sealed_lookup_argument(2);
        let layout = r1cs.witness_layout;
        let one = bn254().one().to_ark();
        for hit in &HITS[1..] {
            w[layout.multiplicities_start() + hit] = Some(one);
        }
        let alpha = w[alpha(&r1cs, 0)].unwrap();
        let forged = (alpha - one) / (alpha - one - one);
        w[layout.multiplicities_start() + 1] = Some(forged);
        solve(&r1cs, &mut w);
        let failing = failing_rows(&r1cs, &w);
        assert!(!failing.is_empty());
        assert!(
            failing
                .iter()
                .all(|row| repetition_rows(&r1cs, 1).contains(row))
        );
    }
}

// INT-SEMANTICS CONFORMANCE
// ================================================================================================

#[cfg(test)]
mod int_semantics_conformance {
    use mavros_int_semantics::{IntBits, IntOp, Sign, corners, residue};

    use mavros_artifacts::Bn254;

    use super::{BinaryArithOpKind, FieldConfig, Type, field_constant, symbolic_executor};

    // These tests compute over bn254.
    type Value = super::Value<Bn254>;
    type R1CGen = super::R1CGen<Bn254>;

    /// Every operation, spelled out so a new variant cannot quietly skip the sweep.
    const ALL_ARITH: [BinaryArithOpKind; 17] = [
        BinaryArithOpKind::UAdd,
        BinaryArithOpKind::SAdd,
        BinaryArithOpKind::USub,
        BinaryArithOpKind::SSub,
        BinaryArithOpKind::UMul,
        BinaryArithOpKind::SMul,
        BinaryArithOpKind::UDiv,
        BinaryArithOpKind::SDiv,
        BinaryArithOpKind::URem,
        BinaryArithOpKind::SRem,
        BinaryArithOpKind::UShl,
        BinaryArithOpKind::SShl,
        BinaryArithOpKind::UShr,
        BinaryArithOpKind::SShr,
        BinaryArithOpKind::And,
        BinaryArithOpKind::Or,
        BinaryArithOpKind::Xor,
    ];

    /// The model's `residue`, taking and returning host words.
    fn model(op: BinaryArithOpKind, bits: usize, a: u128, b: u128) -> Option<u128> {
        residue(
            op.into(),
            &IntBits::from_u128(bits, a),
            &IntBits::from_u128(bits, b),
        )
        .map(|v| u128::try_from(&v).expect("a narrow answer fits a host word"))
    }

    /// Fold one operation the way `R1CGen` does, and read the answer back as a raw pattern.
    fn fold(op: BinaryArithOpKind, bits: usize, a: u128, b: u128) -> u128 {
        let mut generator = R1CGen::new(FieldConfig::bn254());
        <Value as symbolic_executor::Value<R1CGen>>::arith(
            &Value::Const(generator.field().constant(a)),
            &Value::Const(generator.field().constant(b)),
            op,
            &Type::int(bits),
            &mut generator,
        )
        .expect_u128()
    }

    fn operand_pairs(op: BinaryArithOpKind, bits: usize) -> Vec<(u128, u128)> {
        let rhs = if IntOp::from(op).is_shift() {
            corners::shift_amounts(bits)
        } else {
            corners::values(bits)
        };
        corners::values(bits)
            .into_iter()
            .flat_map(|a| rhs.iter().map(move |b| (a, *b)))
            .collect()
    }

    /// Whether the model declines to specify this input: the ICE case, which has no value.
    fn unspecified(op: BinaryArithOpKind, bits: usize, a: u128, b: u128) -> bool {
        model(op, bits, a, b).is_none()
    }

    /// The R1CS fold answers exactly what a total backend must answer.
    ///
    /// This is the exact relation; the speculative folders owe only a refinement of it. This
    /// evaluator runs after the guard IR and cannot decline; [`Value::arith`] explains why that
    /// puts it under `residue`'s obligation.
    #[test]
    fn the_r1cs_fold_agrees_with_the_model() {
        let mut checked = 0usize;

        for op in ALL_ARITH {
            for &bits in corners::widths() {
                for (a, b) in operand_pairs(op, bits) {
                    let Some(want) = model(op, bits, a, b) else {
                        continue;
                    };
                    let got = fold(op, bits, a, b);
                    assert_eq!(
                        got, want,
                        "{op:?} at {bits} bits: {a:#x} {b:#x} folded to {got:#x}, model says \
                         {want:#x}"
                    );
                    checked += 1;
                }
            }
        }

        // An implementation that answered nothing would satisfy the loop above vacuously, so the
        // test asserts the count.
        assert!(
            checked > 25_000,
            "the sweep only reached {checked} specified points"
        );
    }

    /// The two shapes the model leaves unspecified are exactly the two that ICE.
    ///
    /// Stated as a sweep so that the model decides which inputs those are; a pair of
    /// `#[should_panic]` cases would fix them by hand. If `residue` gains or loses an unspecified
    /// shape, this fails.
    #[test]
    fn the_unspecified_inputs_are_exactly_the_divmod_ones() {
        let mut found = 0usize;

        for op in ALL_ARITH {
            for &bits in corners::widths() {
                for (a, b) in operand_pairs(op, bits) {
                    if !unspecified(op, bits, a, b) {
                        continue;
                    }
                    found += 1;

                    assert!(
                        matches!(
                            IntOp::from(op),
                            IntOp::UDiv | IntOp::SDiv | IntOp::URem | IntOp::SRem
                        ),
                        "{op:?} at {bits} bits: {a:#x} {b:#x} is unspecified but is not a division"
                    );

                    let signed = matches!(op.sign(), Sign::Signed);
                    let min = 1u128 << (bits - 1);
                    let is_zero_divisor = b & mavros_int_semantics::mask(bits) == 0;
                    let is_div_overflow = signed
                        && a & mavros_int_semantics::mask(bits) == min
                        && b == !0 >> (128 - bits);
                    assert!(
                        is_zero_divisor || is_div_overflow,
                        "{op:?} at {bits} bits: {a:#x} {b:#x} is unspecified for neither reason"
                    );
                }
            }
        }

        assert!(
            found > 100,
            "the sweep only reached {found} unspecified points"
        );
    }

    /// An unspecified input is a compiler bug, and the fold says so; it never answers with a
    /// plausible value.
    #[test]
    #[should_panic(expected = "ICE: undefined")]
    fn a_zero_divisor_ices() {
        fold(BinaryArithOpKind::UDiv, 8, 7, 0);
    }

    #[test]
    #[should_panic(expected = "ICE: undefined")]
    fn signed_division_overflow_ices() {
        fold(BinaryArithOpKind::SDiv, 8, 0x80, 0xFF);
    }

    #[test]
    fn an_out_of_range_shift_amount_reduces_to_the_width() {
        assert_eq!(fold(BinaryArithOpKind::UShl, 8, 1, 8), 1);
        assert_eq!(fold(BinaryArithOpKind::UShl, 8, 1, 9), 2);
        assert_eq!(fold(BinaryArithOpKind::UShr, 8, 0x80, 8), 0x80);

        // The signed right shift is the control: a failure in `<<` alone implicates the direction
        // and clears the reduction.
        assert_eq!(fold(BinaryArithOpKind::SShr, 8, 0xFF, 8), 0xFF);
    }

    // THE WIDE HALF
    // --------------------------------------------------------------------------------------
    //
    // This evaluator is bounded by the value alone: a constant reaches every pattern below the
    // modulus at any width. The wide corner set deliberately runs past the modulus.

    /// Fold one operation the way `R1CGen` does, with patterns on both sides of the call.
    fn fold_wide(op: BinaryArithOpKind, bits: usize, a: &IntBits, b: &IntBits) -> IntBits {
        let field = FieldConfig::bn254();
        let mut generator = R1CGen::new(field);
        let operand = |p: &IntBits| Value::of_pattern(field, p.clone());

        <Value as symbolic_executor::Value<R1CGen>>::arith(
            &operand(a),
            &operand(b),
            op,
            &Type::int(bits),
            &mut generator,
        )
        .expect_pattern(bits)
    }

    /// The exact relation again, at every wide width up to 16384, on both sides of the modulus.
    /// Values past it are carried as patterns, so nothing is skipped.
    #[test]
    fn the_r1cs_fold_agrees_with_the_model_at_wide_widths() {
        let field = FieldConfig::bn254();
        let mut checked = 0usize;
        let mut past_the_modulus = 0usize;

        for op in ALL_ARITH {
            for bits in corners::WIDE_WIDTHS {
                let (values, rhs) = corners::wide_operands(op.into(), bits);

                for a in &values {
                    for b in &rhs {
                        let Some(want) = residue(op.into(), a, b) else {
                            // Divmod shapes the model leaves unspecified ICE here; the narrow
                            // sweep pins that.
                            continue;
                        };

                        if [a, b, &want]
                            .iter()
                            .any(|p| field_constant(field, p).is_none())
                        {
                            past_the_modulus += 1;
                        }

                        assert_eq!(
                            fold_wide(op, bits, a, b),
                            want,
                            "{op:?} at {bits} bits disagreed on {a:?}, {b:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }

        assert!(
            checked > 1_000,
            "the wide sweep only reached {checked} specified points"
        );

        // The corners must reach past the modulus to exercise the patterns.
        assert!(
            past_the_modulus > 0,
            "no wide corner reached past the modulus"
        );
    }

    /// The bound is on the value alone: the widest type folds when its value fits.
    #[test]
    fn the_widest_type_folds_when_its_value_fits() {
        let bits = crate::compiler::ssa::hlssa::MAX_SUPPORTED_INT_BITS;
        let three = IntBits::from_u128(bits, 3);
        let four = IntBits::from_u128(bits, 4);

        assert_eq!(
            fold_wide(BinaryArithOpKind::UAdd, bits, &three, &four),
            IntBits::from_u128(bits, 7)
        );
    }

    /// `2^253` is below the modulus and `2^254` above it, so two representable operands sum to a
    /// value that is not a field element, which is carried as its pattern.
    #[test]
    fn an_answer_above_the_modulus_is_carried_as_its_pattern() {
        let half = IntBits::from_u128(256, 1).shifted_left(253);
        assert!(
            field_constant(FieldConfig::bn254(), &half).is_some(),
            "the operand must itself be representable, or this pins the wrong boundary"
        );

        let sum = fold_wide(BinaryArithOpKind::UAdd, 256, &half, &half);
        assert_eq!(sum, IntBits::from_u128(256, 1).shifted_left(254));
    }

    /// A value past the modulus is an ICE where it would have to become an element without a cast,
    /// as in a constraint. A cast to `Field` reduces it.
    #[test]
    #[should_panic(expected = "value at or above the modulus reached a use in R1CS generation")]
    fn a_value_past_the_modulus_has_no_element_to_give() {
        let past = Value::of_pattern(
            FieldConfig::bn254(),
            IntBits::from_u128(256, 1).shifted_left(254),
        );
        assert!(matches!(past, Value::Wide(_)));
        let _ = past.expect_linear_combination();
    }

    /// A narrowing cast of a constant truncates it, whether the constant has an element or not, and
    /// what comes back has one again.
    #[test]
    fn an_integer_cast_reads_a_constant_at_its_target_width() {
        let field = FieldConfig::bn254();
        let mut generator = R1CGen::new(field);
        let cast = |value: &Value, generator: &mut R1CGen| {
            <Value as symbolic_executor::Value<R1CGen>>::cast(
                value,
                &crate::compiler::ssa::hlssa::CastTarget::Int(64),
                &Type::int(64),
                generator,
            )
            .expect_constant()
        };

        let low = IntBits::from_u128(320, 0xdead_beef);
        let past = IntBits::from_u128(320, 1).shifted_left(300).or(&low);
        let within = IntBits::from_u128(200, 1)
            .shifted_left(100)
            .or(&low.cast(200));
        for value in [past, within] {
            let value = Value::of_pattern(field, value);
            assert_eq!(cast(&value, &mut generator), field.constant(0xdead_beefu64));
        }
    }

    /// The spread pair reads a constant at the width the op names, including the bits past its low
    /// host limb.
    #[test]
    fn a_spread_constant_agrees_with_the_model_past_one_host_limb() {
        let field = FieldConfig::bn254();
        let mut generator = R1CGen::new(field);
        let pattern = IntBits::from_u128(128, 0xF0F0_1234_5678_9ABC_DEF0_0F0F_A5A5_C3C3);
        let value = Value::of_pattern(field, pattern.clone());

        let spread =
            <Value as symbolic_executor::Value<R1CGen>>::spread(&value, 100, &mut generator);
        assert_eq!(spread.expect_pattern(256), pattern.spread(100).cast(256));

        let (odd, even) =
            <Value as symbolic_executor::Value<R1CGen>>::unspread(&value, 128, &mut generator);
        let (want_odd, want_even) = pattern.unspread(128);
        assert_eq!(odd.expect_pattern(64), want_odd);
        assert_eq!(even.expect_pattern(64), want_even);
    }

    /// Both field casts of a constant answer the model at every corner on every field. The fold
    /// may not decline, so a pattern past the modulus answers its residue.
    #[test]
    fn the_field_casts_agree_with_the_model_on_every_field() {
        mavros_artifacts::for_each_field!(|F| check_field_casts::<F>());
    }

    fn check_field_casts<F: mavros_artifacts::MavrosField>() {
        let field = F::CONFIG;
        use crate::compiler::{
            ssa::hlssa::CastTarget,
            util::test::{element_of, model_field_to_int, model_int_to_field, modulus_of},
        };

        let mut generator = super::R1CGen::<F>::new(field);
        let p = modulus_of(field);
        for bits in corners::field_cast_widths(field.field_bit_size() as usize) {
            for pattern in corners::field_cast_patterns(bits, &p) {
                let value = super::Value::<F>::of_pattern(field, pattern.clone());
                let cast = <super::Value<F> as symbolic_executor::Value<super::R1CGen<F>>>::cast(
                    &value,
                    &CastTarget::Field,
                    &Type::field(),
                    &mut generator,
                );
                assert_eq!(
                    cast.expect_constant(),
                    model_int_to_field(field, &pattern),
                    "{field:?}: {pattern:?} as Field"
                );
            }
            for canonical in corners::field_cast_elements(&p) {
                let element = element_of(field, &canonical);
                let cast = <super::Value<F> as symbolic_executor::Value<super::R1CGen<F>>>::cast(
                    &super::Value::<F>::Const(element),
                    &CastTarget::Int(bits),
                    &Type::int(bits),
                    &mut generator,
                );
                assert_eq!(
                    cast.expect_pattern(bits),
                    model_field_to_int(field, &element, bits),
                    "{field:?}: {canonical} as u{bits}"
                );
            }
        }
    }

    /// Every fold that reads a constant element as its integer agrees with the model at every
    /// corner on every field: its bits and bytes, a bit window, an ordering, a division, and an
    /// unsigned comparison with a pattern past the modulus, which only the magnitudes answer.
    #[test]
    fn the_element_folds_read_the_canonical_integer_on_every_field() {
        mavros_artifacts::for_each_field!(|F| check_element_folds::<F>());
    }

    fn check_element_folds<F: mavros_artifacts::MavrosField>() {
        let field = F::CONFIG;
        use num_bigint::BigUint;
        use symbolic_executor::Value as _;

        use crate::compiler::{
            ssa::hlssa::{CmpKind, Endianness, Radix},
            util::test::{element_of, modulus_of},
        };

        let mut generator = super::R1CGen::<F>::new(field);
        let p = modulus_of(field);
        let bits = field.field_bit_size() as usize;
        let bytes = bits.div_ceil(8);
        let digits = |value: super::Value<F>| -> Vec<u64> {
            value
                .expect_array()
                .borrow()
                .data
                .iter()
                .map(super::Value::<F>::expect_u64)
                .collect()
        };
        let past = super::Value::<F>::of_pattern(field, IntBits::from_biguint(bits + 1, &p));
        let elements = corners::field_cast_elements(&p);
        for canonical in &elements {
            let element = element_of(field, canonical);
            let value = super::Value::<F>::Const(element);

            let little: Vec<u64> = (0..bits)
                .map(|index| u64::from(canonical.bit(index as u64)))
                .collect();
            let big: Vec<u64> = little.iter().rev().copied().collect();
            for (endianness, want) in [(Endianness::Little, &little), (Endianness::Big, &big)] {
                let got = value.to_bits(endianness, bits, &Type::field(), &mut generator);
                assert_eq!(
                    &digits(got),
                    want,
                    "{field:?}: {canonical} to {endianness:?} bits"
                );
            }
            let mut want = canonical.to_bytes_le();
            want.resize(bytes, 0);
            let got = value.to_radix(
                &Radix::Bytes,
                Endianness::Little,
                bytes,
                &Type::field(),
                &mut generator,
            );
            let want: Vec<u64> = want.into_iter().map(u64::from).collect();
            assert_eq!(digits(got), want, "{field:?}: {canonical} to bytes");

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
                let got = value.bit_range(offset, width, &Type::field(), &mut generator);
                assert_eq!(
                    got.expect_constant(),
                    element_of(field, &want),
                    "{field:?}: bits {offset}..+{width} of {canonical}"
                );
            }

            let ordered = |a: &super::Value<F>, b: &super::Value<F>, kind| {
                <super::Value<F> as symbolic_executor::Value<super::R1CGen<F>>>::cmp(
                    a,
                    b,
                    kind,
                    None,
                    &mut super::R1CGen::<F>::new(field),
                )
                .expect_constant()
                    == field.one()
            };
            assert!(
                !ordered(&value, &past, CmpKind::Eq),
                "{field:?}: {canonical} == p"
            );
            assert!(
                ordered(&value, &past, CmpKind::ULt),
                "{field:?}: {canonical} < p"
            );
            assert!(
                !ordered(&past, &value, CmpKind::ULt),
                "{field:?}: p < {canonical}"
            );

            for divisor in &elements {
                let other = super::Value::<F>::Const(element_of(field, divisor));
                assert_eq!(
                    ordered(&value, &other, CmpKind::ULt),
                    canonical < divisor,
                    "{field:?}: {canonical} < {divisor}"
                );
                if divisor.bits() == 0 {
                    continue;
                }
                let quotient = value.div(&other).expect_constant();
                assert_eq!(
                    quotient * element_of(field, divisor),
                    element,
                    "{field:?}: {canonical} / {divisor}"
                );
            }
        }
    }
}
