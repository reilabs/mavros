//! The constant-propagation lattice element and its constant-evaluation transfer functions.

use std::sync::{Arc, OnceLock};

use mavros_artifacts::FieldConfig;

use mavros_int_semantics::{self as semantics, CmpOp, IntBits};

use crate::compiler::{
    ssa::hlssa::{
        ArithGroup, BinaryArithOpKind, Blob, CastTarget, CmpKind, Constant, MAX_SUPPORTED_INT_BITS,
        SliceOpDir, Type,
    },
    util::{field_constant, field_residue},
};

// CONSTNESS
// ================================================================================================

/// A value's _constness_: where it sits in the constant-propagation lattice.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Constness {
    /// Not (yet) known to be reachable with any value.
    Top,

    /// Proven to always hold this constant.
    Const(Arc<Constant>),

    /// Overdefined: holds a runtime-dependent (or non-foldable) value.
    Bottom,
}

// CONSTANT EVALUATION
// ================================================================================================

pub(crate) fn const_join(a: Constness, b: Constness) -> Constness {
    match (a, b) {
        (Constness::Top, x) | (x, Constness::Top) => x,
        (Constness::Bottom, _) | (_, Constness::Bottom) => Constness::Bottom,
        (Constness::Const(c1), Constness::Const(c2)) => {
            if c1 == c2 {
                Constness::Const(c1)
            } else {
                Constness::Bottom
            }
        }
    }
}

pub(crate) fn const_bool(c: &Constant) -> Option<bool> {
    match c {
        Constant::Int(v) if v.bits() == 1 => Some(!v.is_zero()),
        Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

pub(crate) fn bool_constness(value: bool) -> Constness {
    Constness::Const(bool_constant(value))
}

pub(crate) fn bool_constant(value: bool) -> Arc<Constant> {
    static FALSE: OnceLock<Arc<Constant>> = OnceLock::new();
    static TRUE: OnceLock<Arc<Constant>> = OnceLock::new();
    let slot = if value { &TRUE } else { &FALSE };
    slot.get_or_init(|| Arc::new(Constant::int(1, value as u128)))
        .clone()
}

/// Fold a binary arithmetic op.
///
/// Integer results must fit the operand width: an overflowing pure op is an erroneous evaluation
/// with a backend-specific residue, so an overflowing fold is refused rather than guessed at.
///
/// `Shl` is the exception, because for it overflow is not an error. A left shift _wraps_ — Noir
/// reports a runtime error only when the _amount_ reaches the width — so it folds to the truncated
/// value rather than declining, agreeing with every backend and with the witness lowering in
/// `witness_bitwise::wrap_shifted_product`.
pub(crate) fn eval_binary(
    kind: BinaryArithOpKind,
    a: &Constant,
    b: &Constant,
    field: FieldConfig,
) -> Option<Constant> {
    use ArithGroup::*;

    let group = kind.group();

    match (a, b) {
        // A `Constant::Int` is a raw bit pattern and says nothing about how to read itself; the
        // _operation_ decides, and these two folds are the two readings of the same patterns.
        (Constant::Int(x), Constant::Int(y)) => fold_int(kind, x, y),
        (Constant::Field(x), Constant::Field(y)) => match group {
            Add => Some(Constant::Field(*x + *y)),
            Sub => Some(Constant::Field(*x - *y)),
            Mul => Some(Constant::Field(*x * *y)),
            Div => {
                if *y == field.zero() {
                    None
                } else {
                    Some(Constant::Field(*x / *y))
                }
            }
            Rem | And | Or | Xor | Shl | Shr => None,
        },
        // Mixed-kind pairs and non-scalar constants do not fold.
        (
            Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_),
            Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_),
        ) => None,
    }
}

/// Whether a fold may act on this pair of widths.
fn foldable_widths(s1: usize, s2: usize) -> bool {
    (1..=MAX_SUPPORTED_INT_BITS).contains(&s1) && s1 == s2
}

/// Fold a pair of raw patterns under one reading.
///
/// The arithmetic is [`mavros_int_semantics::eval`]'s. Everything this analysis adds is the refusal
/// to fold what the model _rejects_: an overflowing checked `Add`, a zero divisor, `INT_MIN / -1`,
/// an out-of-range shift amount. These are runtime errors in Noir, and folding one would delete the
/// rejection along with the operation.
///
/// `Shl` is not an exception though it may look like one. A left shift that pushes bits off the top
/// **wraps**, and Noir reports an error only when the _amount_ reaches the width, so the model
/// accepts it and returns the truncated value.
///
/// An unchecked operation has no rejection to keep, so it folds to the wrapped [`semantics::residue`].
fn fold_int(kind: BinaryArithOpKind, x: &IntBits, y: &IntBits) -> Option<Constant> {
    if !foldable_widths(x.bits(), y.bits()) {
        return None;
    }
    let v = if kind.is_unchecked() {
        semantics::residue(kind.into(), x, y)?
    } else {
        semantics::eval(kind.into(), x, y).value()?
    };
    Some(Constant::Int(v))
}

/// Folds a constant comparison operation.
///
/// As in [`eval_binary`], the _comparison_ decides how the patterns are read: `ULt` compares them
/// as magnitudes and `SLt` as two's complement. `Eq` compares the patterns themselves, so it needs
/// no reading at all — only equal widths.
pub(crate) fn eval_cmp(kind: CmpKind, a: &Constant, b: &Constant) -> Option<Constant> {
    let res = |v: bool| Some(Constant::int(1, v as u128));

    match (kind, a, b) {
        // `Eq` needs no reading at all, but it is routed through the model with the rest so that
        // "how are two patterns compared" has exactly one answer in this compiler.
        (kind, Constant::Int(x), Constant::Int(y)) if x.bits() == y.bits() => {
            let op = CmpOp::from(kind);
            (1..=MAX_SUPPORTED_INT_BITS)
                .contains(&x.bits())
                .then(|| x.compare(op, y))
                .and_then(res)
        }
        (CmpKind::Eq, Constant::Field(x), Constant::Field(y)) => res(x == y),
        (CmpKind::ULt, Constant::Field(x), Constant::Field(y)) => {
            // Two elements of one field have the same number of limbs, so comparing from the top
            // gives the numeric ordering.
            res(x
                .canonical_limbs()
                .iter()
                .rev()
                .lt(y.canonical_limbs().iter().rev()))
        }

        // Width-mismatched, mixed-kind, and non-scalar comparisons do not fold
        (
            CmpKind::Eq | CmpKind::ULt | CmpKind::SLt,
            Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_),
            Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_),
        ) => None,
    }
}

/// Folds a constant cast.
///
/// HLSSA casts are raw-bits conversions (`SExt` is separate): an integer's unsigned reading reduces
/// modulo the field's modulus, a field's canonical value truncates to its low bits or zero-extends,
/// and an integer-to-integer cast zero-extends or truncates.
///
/// `FieldLimbs` is not one element, so it never folds.
pub(crate) fn eval_cast(target: &CastTarget, v: &Constant, field: FieldConfig) -> Option<Constant> {
    match target {
        CastTarget::Nop => Some(v.clone()),
        CastTarget::WitnessOf
        | CastTarget::ArrayToSlice
        | CastTarget::ValueOf
        | CastTarget::Map(_)
        | CastTarget::FieldLimbs => None,
        CastTarget::Field => match v {
            Constant::Int(x) => Some(Constant::Field(field_residue(field, x))),
            Constant::Field(_) => Some(v.clone()),
            Constant::FnPtr(_) | Constant::Blob(_) => None,
        },
        CastTarget::Int(n) | CastTarget::IntUnchecked(n) => int_cast_bits(v, *n).map(Constant::Int),
    }
}

/// Extracts the low `n` bits of a constant's value as an `n`-bit pattern, or `None` if the
/// constant is not numeric.
fn int_cast_bits(v: &Constant, n: usize) -> Option<IntBits> {
    if !(1..=MAX_SUPPORTED_INT_BITS).contains(&n) {
        return None;
    }
    match v {
        Constant::Int(x) => Some(x.cast(n)),
        Constant::Field(f) => Some(IntBits::from_field_limbs(&f.canonical_limbs(), n)),
        Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

/// Folds a constant sign extension operation.
///
/// Extends from the constant's width, never the instruction's `from_bits`: the wrong bit would
/// silently mint a wrong constant. `analysis::types` makes the two agree in IR that type-checks,
/// so a mismatch is declined rather than asserted, like any shape this analysis cannot account
/// for, and the loud failure stays in the type analysis.
pub(crate) fn eval_sext(v: &Constant, from_bits: usize, to_bits: usize) -> Option<Constant> {
    if from_bits == 0 || from_bits > to_bits || to_bits > MAX_SUPPORTED_INT_BITS {
        return None;
    }
    match v {
        Constant::Int(x) if x.bits() == from_bits => Some(Constant::Int(x.sign_extend(to_bits))),
        Constant::Int(_) | Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

/// Folds a constant `BitRange` operation.
///
/// `BitRange` keeps the source type (it is the IR's truncation primitive), so only the payload
/// bits change and a field source folds to a field.
///
/// A **field** source is read through [`IntBits::from_field_limbs`], the canonical LE
/// decomposition `int_cast_bits` uses for the `Field -> Int` cast, and minted back through
/// [`field_constant`].
///
/// [`IntBits::bit_range`] accepts any **offset**, as a pattern shifted past its width is empty, so
/// declining a large one only avoids minting a useless constant.
///
/// A **zero** width is refused outright, as an empty window is not a pattern and asking for one
/// panics. `analysis::types` rejects such a `BitRange`, so this is unreachable in IR that
/// type-checks.
pub(crate) fn eval_bit_range(
    v: &Constant,
    offset: usize,
    width: usize,
    field: FieldConfig,
) -> Option<Constant> {
    if width == 0 || offset >= MAX_SUPPORTED_INT_BITS {
        return None;
    }
    match v {
        // `BitRange` keeps the source type, so the window is widened back: the model answers a
        // `width`-wide pattern, where the IR wants the same number at the source's width.
        Constant::Int(x) if offset.saturating_add(width) <= x.bits() => {
            Some(Constant::Int(x.bit_range(offset, width).cast(x.bits())))
        }
        Constant::Int(_) => None,

        Constant::Field(f) => {
            // Only an upper bound: the refusal above makes `width`, and so `read`, at least one.
            // The window is read at the integer type cap, the widest pattern this analysis holds;
            // a field source has no bits that high, so a wider read would only add zeros.
            let read = offset.checked_add(width)?;
            if read > MAX_SUPPORTED_INT_BITS {
                return None;
            }

            let low = IntBits::from_field_limbs(&f.canonical_limbs(), read);
            let extracted = low.bit_range(offset, width);

            // `low` is `f` truncated and `extracted` a window of it, so it stays below the modulus;
            // were it not, the fold would decline.
            field_constant(field, &extracted).map(Constant::Field)
        }

        Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

/// Folds a constant binary negation.
pub(crate) fn eval_not(v: &Constant) -> Option<Constant> {
    match v {
        Constant::Int(x) => Some(Constant::Int(x.complement())),
        Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

// AGGREGATE CONSTANT EVALUATION
// ================================================================================================

/// The maximum element count of an aggregate the analysis will materialise as a constant.
///
/// Aggregate folding keeps the whole `Vec<Constant>` in the lattice, so an unbounded `MkRepeated`
/// count (or a very long `MkSeq` / `SlicePush`) could blow up memory for no analysis benefit.
/// Constant lookup tables of interest are far smaller than this, so the cap only rejects
/// pathological sizes — which stay `Bottom`, hence sound.
const AGGREGATE_FOLD_CAP: usize = 1 << 12;

/// Reads a constant integer index as a `usize`, or `None` if it is non-integer or too large.
fn const_index(index: &Constant) -> Option<usize> {
    match index {
        Constant::Int(x) => usize::try_from(x).ok(),
        Constant::Field(_) | Constant::FnPtr(_) | Constant::Blob(_) => None,
    }
}

/// Folds an `ArrayGet`: projects element `index` out of a constant aggregate.
///
/// `None` (→ `Bottom`) when the array is not an aggregate constant or the index is out of bounds —
/// an out-of-bounds constant index is an erroneous program, so refusing the fold is sound.
pub(crate) fn eval_array_get(array: &Constant, index: &Constant) -> Option<Constant> {
    let Constant::Blob(blob) = array else {
        return None;
    };
    blob.elements.get(const_index(index)?).cloned()
}

/// Folds an `ArraySet`: a constant aggregate with element `index` replaced by `value`.
pub(crate) fn eval_array_set(
    array: Constant,
    index: &Constant,
    value: Constant,
) -> Option<Constant> {
    let Constant::Blob(mut blob) = array else {
        return None;
    };

    let idx = const_index(index)?;
    if idx >= blob.elements.len() {
        return None;
    }

    blob.elements[idx] = value;
    Some(Constant::Blob(blob))
}

/// Folds a `SliceLen`: the element count of a constant aggregate.
pub(crate) fn eval_slice_len(slice: &Constant) -> Option<Constant> {
    let Constant::Blob(blob) = slice else {
        return None;
    };

    // The result is always a u32 according to the type system.
    Some(Constant::int(32, blob.len() as u128))
}

/// Folds a `SlicePush`: a constant aggregate extended by `values` at the front or back.
///
/// `Front` prepends the pushed values (in order) before the original elements; `Back` appends them
/// after — matching the backends' slice-push semantics.
pub(crate) fn eval_slice_push(
    dir: SliceOpDir,
    slice: Constant,
    values: Vec<Constant>,
) -> Option<Constant> {
    let Constant::Blob(blob) = slice else {
        return None;
    };
    if blob.len() + values.len() > AGGREGATE_FOLD_CAP {
        return None;
    }
    let elements: Vec<Constant> = match dir {
        SliceOpDir::Front => values.into_iter().chain(blob.elements).collect(),
        SliceOpDir::Back => blob.elements.into_iter().chain(values).collect(),
    };
    Some(Constant::Blob(Blob::new(blob.elem_type, elements)))
}

/// Folds a `SlicePop`: a non-empty constant aggregate split into the shrunk slice and the popped
/// element. A statically empty aggregate is an erroneous program.
pub(crate) fn eval_slice_pop(dir: SliceOpDir, slice: Constant) -> Option<(Constant, Constant)> {
    let Constant::Blob(mut blob) = slice else {
        return None;
    };
    let elem = match dir {
        SliceOpDir::Back => blob.elements.pop()?,
        SliceOpDir::Front => {
            if blob.is_empty() {
                return None;
            }
            blob.elements.remove(0)
        }
    };
    Some((Constant::Blob(blob), elem))
}

/// Folds a `SliceInsert`: a constant aggregate with `value` inserted at a constant `index`.
/// An index larger than `len` is erroneous and refuses the fold.
pub(crate) fn eval_slice_insert(
    slice: Constant,
    index: &Constant,
    value: Constant,
) -> Option<Constant> {
    let Constant::Blob(mut blob) = slice else {
        return None;
    };
    let idx = const_index(index)?;
    if idx > blob.len() || blob.len() + 1 > AGGREGATE_FOLD_CAP {
        return None;
    }
    blob.elements.insert(idx, value);
    Some(Constant::Blob(blob))
}

/// Folds a `SliceRemove`: a constant aggregate split into the slice without element `index` and
/// the removed element.
pub(crate) fn eval_slice_remove(slice: Constant, index: &Constant) -> Option<(Constant, Constant)> {
    let Constant::Blob(mut blob) = slice else {
        return None;
    };
    let idx = const_index(index)?;
    // Also covers the empty aggregate: every index is out of bounds when `len` is 0.
    if idx >= blob.len() {
        return None;
    }
    let elem = blob.elements.remove(idx);
    Some((Constant::Blob(blob), elem))
}

/// Folds a `MkSeq`: an aggregate constant from constant elements.
pub(crate) fn eval_mk_seq(elem_type: &Type, elems: Vec<Constant>) -> Option<Constant> {
    if elems.len() > AGGREGATE_FOLD_CAP {
        return None;
    }
    Some(Constant::Blob(Blob::new(elem_type.clone(), elems)))
}

/// Folds a `MkRepeated`: an aggregate constant of `count` copies of a constant element.
pub(crate) fn eval_mk_repeated(
    elem_type: &Type,
    element: &Constant,
    count: usize,
) -> Option<Constant> {
    if count > AGGREGATE_FOLD_CAP {
        return None;
    }
    Some(Constant::Blob(Blob::new(
        elem_type.clone(),
        vec![element.clone(); count],
    )))
}

#[cfg(test)]
mod tests {
    use mavros_int_semantics::{Outcome, SignedValue, corners, int_bits::HOST_WORD_BITS};

    use super::*;

    #[test]
    fn field_less_than_folds_canonical_values_without_truncation() {
        let field = FieldConfig::bn254();
        let values = [
            field.zero(),
            field.constant(5),
            field.two_pow(200),
            -field.one(),
        ];
        for (i, a) in values.iter().enumerate() {
            for (j, b) in values.iter().enumerate() {
                assert_eq!(
                    eval_cmp(CmpKind::ULt, &Constant::Field(*a), &Constant::Field(*b)),
                    Some(Constant::int(1, u128::from(i < j)))
                );
            }
        }
    }

    /// An `i8` constant, written as the value it denotes rather than its raw bits.
    fn i8c(v: i128) -> Constant {
        Constant::Int(IntBits::from_signed(8, &SignedValue::from(v)))
    }

    #[test]
    fn a_fold_runs_at_every_width_the_type_system_admits() {
        // Checked at 256 bits, with a set bit past any host word, under either reading.
        let bits = 256;
        let high = Constant::Int(IntBits::from_u128(bits, 1).shifted_left(200));
        let one = Constant::Int(IntBits::from_u128(bits, 1));
        let field = FieldConfig::bn254();

        let sum = eval_binary(BinaryArithOpKind::UAdd, &high, &one, field)
            .expect("a 256-bit addition folds");
        let Constant::Int(sum) = sum else {
            panic!("an integer fold answers an integer");
        };
        assert_eq!(sum.bits(), bits);
        assert!(sum.bit(200) == Some(true) && sum.bit(0) == Some(true));

        // The signed reading folds at the same width, and still declines what the model rejects:
        // `2^200 + 1` is in range at 256 bits, and the signed maximum plus one is not.
        assert_eq!(
            eval_binary(BinaryArithOpKind::SAdd, &high, &one, field),
            Some(Constant::Int(sum)),
        );
        let max = Constant::Int(IntBits::from_signed(bits, &IntBits::signed_max(bits)));
        assert_eq!(
            eval_binary(BinaryArithOpKind::SAdd, &max, &one, field),
            None,
            "a signed fold must decline an overflow at a wide width too"
        );
    }

    /// The other half of the wide fold.
    #[test]
    fn a_cast_to_field_reduces_at_the_modulus_and_is_not_bounded_by_a_host_word() {
        let field = FieldConfig::bn254();

        // The widest pattern a host word holds folds, and folds to the right element.
        let widest = Constant::Int(IntBits::all_ones(HOST_WORD_BITS));
        assert_eq!(
            eval_cast(&CastTarget::Field, &widest, field),
            Some(Constant::Field(field.constant(u128::MAX)))
        );

        // So does one far past it, at a width the fold above really produces.
        let wide = IntBits::from_u128(256, 1).shifted_left(200);
        let folded = eval_cast(&CastTarget::Field, &Constant::Int(wide.clone()), field);
        let Some(Constant::Field(element)) = folded else {
            panic!("a 256-bit pattern below the modulus has a field constant, got {folded:?}");
        };
        assert_eq!(
            IntBits::from_field_limbs(&element.canonical_limbs(), 256),
            wide
        );

        // At and past the modulus the answer is the residue: `2^256 - 1` is `2^256 - 1 - 5p`.
        let top = IntBits::all_ones(256);
        let residue = field.two_pow(256) - field.one();
        assert_eq!(
            eval_cast(&CastTarget::Field, &Constant::Int(top), field),
            Some(Constant::Field(residue))
        );

        // The injective image is one element per limb, which no constant holds.
        assert_eq!(
            eval_cast(&CastTarget::FieldLimbs, &Constant::int(8, 1), field),
            None
        );
    }

    /// Both field casts are total, so the folder answers every corner on every field, with the
    /// model's answer.
    #[test]
    fn the_field_casts_fold_to_the_reference_model_on_every_field() {
        use crate::compiler::util::test::{
            FIELDS, element_of, model_field_to_int, model_int_to_field, modulus_of,
        };

        for field in FIELDS {
            let p = modulus_of(field);
            let widths = corners::field_cast_widths(field.field_bit_size() as usize);
            let mut checked = 0usize;
            for &bits in &widths {
                for pattern in corners::field_cast_patterns(bits, &p) {
                    assert_eq!(
                        eval_cast(&CastTarget::Field, &Constant::Int(pattern.clone()), field),
                        Some(Constant::Field(model_int_to_field(field, &pattern))),
                        "{field:?}: {pattern:?} as Field"
                    );
                    checked += 1;
                }
                for canonical in corners::field_cast_elements(&p) {
                    let element = element_of(field, &canonical);
                    let target = CastTarget::Int(bits);
                    assert_eq!(
                        eval_cast(&target, &Constant::Field(element), field),
                        Some(Constant::Int(model_field_to_int(field, &element, bits))),
                        "{field:?}: {canonical} as {target}"
                    );
                    checked += 1;
                }
            }
            assert!(checked > 500, "only {checked} casts on {field:?}");
        }
    }

    /// The folds that read an element as its integer agree with the model at every corner on every
    /// field: a bit window, an ordering and a division.
    #[test]
    fn the_element_folds_read_the_canonical_integer_on_every_field() {
        use num_bigint::BigUint;

        use crate::compiler::util::test::{FIELDS, element_of, modulus_of};

        for field in FIELDS {
            let p = modulus_of(field);
            let bits = field.field_bit_size() as usize;
            let elements = corners::field_cast_elements(&p);
            for canonical in &elements {
                let element = Constant::Field(element_of(field, canonical));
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
                    assert_eq!(
                        eval_bit_range(&element, offset, width, field),
                        Some(Constant::Field(element_of(field, &want))),
                        "{field:?}: bits {offset}..+{width} of {canonical}"
                    );
                }
                for other in &elements {
                    let divisor = Constant::Field(element_of(field, other));
                    assert_eq!(
                        eval_cmp(CmpKind::ULt, &element, &divisor),
                        Some(Constant::int(1, u128::from(canonical < other))),
                        "{field:?}: {canonical} < {other}"
                    );
                    let quotient = eval_binary(BinaryArithOpKind::UDiv, &element, &divisor, field);
                    if other.bits() == 0 {
                        assert_eq!(quotient, None, "{field:?}: {canonical} / 0");
                        continue;
                    }
                    let Some(Constant::Field(quotient)) = quotient else {
                        panic!("{field:?}: {canonical} / {other} gave {quotient:?}");
                    };
                    assert_eq!(
                        Constant::Field(quotient * element_of(field, other)),
                        element,
                        "{field:?}: {canonical} / {other}"
                    );
                }
            }
        }
    }

    /// Every arithmetic group, so a new one is a compile error here rather than a silent gap in
    /// the sweep below.
    const ALL_GROUPS: [ArithGroup; 10] = [
        ArithGroup::Add,
        ArithGroup::Sub,
        ArithGroup::Mul,
        ArithGroup::Div,
        ArithGroup::Rem,
        ArithGroup::Shl,
        ArithGroup::Shr,
        ArithGroup::And,
        ArithGroup::Or,
        ArithGroup::Xor,
    ];

    /// Every kind the sweeps fold: each group's checked form under both signs, then the unchecked
    /// forms.
    fn swept_kinds() -> impl Iterator<Item = BinaryArithOpKind> {
        ALL_GROUPS.into_iter().flat_map(|group| {
            [false, true].into_iter().flat_map(move |signed| {
                std::iter::once(BinaryArithOpKind::checked_with_sign(group, signed))
                    .chain(BinaryArithOpKind::unchecked_with_sign(group, signed))
            })
        })
    }

    /// The refinement relation this analysis holds with respect to the reference model.
    ///
    /// Folding runs long before the guard IR exists, so declining is always allowed. However, the
    /// following are not:
    ///
    /// 1. Answering a value the model does not, as this would result in a quiet miscompile.
    /// 2. Folding an input the model **rejects**, as Noir turns those into a runtime constrain
    ///    failure, so folding one deletes a rejection the program was required to have.
    ///
    /// The counter at the end is what stops the whole sweep passing vacuously: an implementation
    /// that declined everything would satisfy both rules and optimize nothing.
    #[test]
    fn folding_refines_the_reference_model() {
        let field = FieldConfig::bn254();
        let mut folds = 0usize;

        for kind in swept_kinds() {
            for &bits in corners::widths() {
                for &x in &corners::values(bits) {
                    for &y in &corners::values(bits) {
                        // `corners` deals in host words, so the pair is built once and both the
                        // model and the folder are asked about the same two patterns.
                        let (x, y) = (IntBits::from_u128(bits, x), IntBits::from_u128(bits, y));
                        folds += check_one_fold(kind, bits, &x, &y, field);
                    }
                }

                // A mixed-width pair, shifts included, panics downstream, so it never folds.
                let other = if bits == 8 { 16 } else { 8 };
                assert!(
                    eval_binary(
                        kind,
                        &Constant::int(bits, 1),
                        &Constant::int(other, 1),
                        field
                    )
                    .is_none(),
                    "{kind:?} folded a {bits}-by-{other} pair"
                );
            }
        }

        assert!(
            folds > 10_000,
            "only {folds} folds: the sweep is passing vacuously"
        );
    }

    /// One pair, checked against the model; the answer is how many folds it contributed.
    fn check_one_fold(
        kind: BinaryArithOpKind,
        bits: usize,
        x: &IntBits,
        y: &IntBits,
        field: FieldConfig,
    ) -> usize {
        let want = if kind.is_unchecked() {
            Outcome::Value(
                semantics::residue(kind.into(), x, y).expect("add, sub and mul are total"),
            )
        } else {
            semantics::eval(kind.into(), x, y)
        };
        let got = eval_binary(
            kind,
            &Constant::Int(x.clone()),
            &Constant::Int(y.clone()),
            field,
        );

        let ctx = format!("{kind:?} {bits} {x:?} {y:?}");
        match (want, got) {
            (_, None) => 0,
            (Outcome::Rejected(why), Some(folded)) => panic!(
                "{ctx}: folded to {folded:?} an input the model rejects ({why:?}), deleting a rejection Noir requires"
            ),
            (Outcome::Value(v), Some(Constant::Int(folded))) => {
                assert_eq!(folded, v, "{ctx}: wrong fold");
                1
            }
            (Outcome::Value(_), Some(other)) => {
                panic!("{ctx}: folded an integer pair to {other:?}")
            }
        }
    }

    /// The same relation at the widths only the wide corner set names, showing the folder is
    /// width-generic up to the cap. A separate sweep, as a 16384-bit corner is not a host word.
    #[test]
    fn folding_refines_the_reference_model_at_wide_widths() {
        let field = FieldConfig::bn254();
        let mut folds = 0usize;

        for kind in swept_kinds() {
            for bits in corners::WIDE_WIDTHS {
                let (values, rhs) = corners::wide_operands(kind.into(), bits);

                for x in &values {
                    for y in &rhs {
                        folds += check_one_fold(kind, bits, x, y, field);
                    }
                }
            }
        }

        assert!(
            folds > 1_000,
            "only {folds} wide folds: the sweep is passing vacuously"
        );
    }

    /// Fold two `i8` constants, decoding the result back to the value it denotes.
    /// `None` means the fold was refused.
    fn fold(kind: BinaryArithOpKind, a: i128, b: i128) -> Option<i128> {
        match eval_binary(kind, &i8c(a), &i8c(b), FieldConfig::bn254()) {
            // Back to an `i128` so the expectations below stay written as plain numbers; every
            // reading of an 8-bit pattern fits one by a wide margin.
            Some(Constant::Int(pattern)) => {
                Some(i128::try_from(&pattern.to_signed()).expect("an 8-bit reading fits an i128"))
            }
            Some(other) => panic!("expected a signed constant, got {other:?}"),
            None => None,
        }
    }

    #[test]
    fn signed_shr_sign_fills() {
        use BinaryArithOpKind::SShr;
        assert_eq!(fold(SShr, -8, 1), Some(-4));
        assert_eq!(fold(SShr, -8, 2), Some(-2));
        assert_eq!(fold(SShr, -8, 3), Some(-1));
        // Sign-fill saturates at -1 however far it goes, within range.
        assert_eq!(fold(SShr, -8, 7), Some(-1));
        // -1 is all-ones, so it is a fixed point.
        assert_eq!(fold(SShr, -1, 5), Some(-1));
        // Non-negative values behave like a logical shift.
        assert_eq!(fold(SShr, 8, 1), Some(4));
        assert_eq!(fold(SShr, 0, 5), Some(0));
        // Rounds toward negative infinity, unlike signed division which truncates
        // toward zero: -7 >> 1 is -4 but -7 / 2 is -3.
        assert_eq!(fold(SShr, -7, 1), Some(-4));
        assert_eq!(fold(BinaryArithOpKind::SDiv, -7, 2), Some(-3));
    }

    #[test]
    fn shifts_refuse_out_of_range_amounts() {
        use BinaryArithOpKind::{SShl, SShr};
        // At or past the width.
        assert_eq!(fold(SShr, -8, 8), None);
        assert_eq!(fold(SShl, 1, 8), None);
        // A negative amount. This is the case that matters: as raw bits `-1` is
        // 0xFF, which would read as a shift by 255 if it were not decoded, and
        // masking that to the width would produce a plausible-looking shift by 7.
        assert_eq!(fold(SShr, -8, -1), None);
        assert_eq!(fold(SShl, 1, -1), None);
    }

    #[test]
    fn signed_shl_wraps_rather_than_refusing() {
        use BinaryArithOpKind::SShl;
        assert_eq!(fold(SShl, -8, 1), Some(-16));
        assert_eq!(fold(SShl, 1, 6), Some(64));
        // 1 << 7 is 128, one past `i8::MAX`, so it wraps to `i8::MIN`. Two positive operands
        // producing a negative result is exactly the case a `fits_signed` gate would refuse, and
        // a left shift owes no such gate.
        assert_eq!(fold(SShl, 1, 7), Some(-128));
        assert_eq!(fold(SShl, 2, 6), Some(-128));
        // Everything shifted out: `-16` is 0xF0, and 0xF0 << 4 keeps nothing.
        assert_eq!(fold(SShl, -16, 4), Some(0));
        assert_eq!(fold(SShl, -16, 3), Some(-128));
        // These two are pinned against Noir's own execution by `noir_tests/signed_shift`
        // (`e << 4 == 0` and `e << 3 == -128` for `e: i8 = -16`).
    }

    #[test]
    fn unsigned_shl_wraps_rather_than_refusing() {
        use BinaryArithOpKind::UShl;
        let fold_u8 = |a: u128, b: u128| {
            eval_binary(
                UShl,
                &Constant::int(8, a),
                &Constant::int(8, b),
                FieldConfig::bn254(),
            )
        };
        assert_eq!(fold_u8(40, 1), Some(Constant::int(8, 80)));
        // 40 << 3 is 320, which keeps only its low eight bits.
        assert_eq!(fold_u8(40, 3), Some(Constant::int(8, 64)));
        assert_eq!(fold_u8(255, 7), Some(Constant::int(8, 128)));
        // The amount is still a hard refusal.
        assert_eq!(fold_u8(1, 8), None);
    }

    #[test]
    fn int_min_over_minus_one_never_folds() {
        use BinaryArithOpKind::{SDiv, SRem};
        // The quotient overflows, and the remainder is defined in terms of it —
        // so neither may fold, even though the remainder itself would be 0.
        assert_eq!(fold(SDiv, -128, -1), None);
        assert_eq!(fold(SRem, -128, -1), None);
        // The same operands are fine anywhere off that exact pair.
        assert_eq!(fold(SDiv, -127, -1), Some(127));
        assert_eq!(fold(SRem, -127, -1), Some(0));
        assert_eq!(fold(SDiv, -128, 1), Some(-128));
        assert_eq!(fold(SRem, -128, 2), Some(0));
    }

    #[test]
    fn division_by_zero_never_folds() {
        use BinaryArithOpKind::{SDiv, SRem};
        assert_eq!(fold(SDiv, 5, 0), None);
        assert_eq!(fold(SRem, 5, 0), None);
        assert_eq!(fold(SDiv, -5, 0), None);
        assert_eq!(fold(SRem, -5, 0), None);
    }
    #[test]
    fn one_pair_of_patterns_folds_the_way_the_operation_says() {
        // A `Constant::Int` is a bit pattern with no reading attached, so only the opcode says how
        // to fold a pair: identical operands, two opcodes, two different correct answers.
        let f = FieldConfig::bn254();
        let pair = |kind| eval_binary(kind, &Constant::int(8, 0xFB), &Constant::int(8, 0x02), f);
        // 0xFB is -5 read as two's complement and 251 read as a magnitude.
        // -5 / 2 == -2 (0xFE); 251 / 2 == 125 (0x7D).
        assert_eq!(pair(BinaryArithOpKind::SDiv), Some(Constant::int(8, 0xFE)));
        assert_eq!(pair(BinaryArithOpKind::UDiv), Some(Constant::int(8, 0x7D)));

        // The same for a comparison: -5 < 2 but 251 > 2.
        let cmp = |kind| eval_cmp(kind, &Constant::int(8, 0xFB), &Constant::int(8, 0x02));
        assert_eq!(cmp(CmpKind::SLt), Some(Constant::int(1, 1)));
        assert_eq!(cmp(CmpKind::ULt), Some(Constant::int(1, 0)));
    }

    #[test]
    fn a_sign_extension_folds_from_the_constants_own_width() {
        // `from_bits` repeats the operand's width. `analysis::types` rejects a mismatch, so the
        // fold only has to decline one rather than mint a constant filled from the wrong bit.
        let byte = Constant::int(8, 0x80);
        assert_eq!(
            eval_sext(&byte, 8, 16),
            Some(Constant::int(16, 0xFF80)),
            "the sign bit of an eight-bit pattern is bit 7"
        );
        assert_eq!(
            eval_sext(&byte, 16, 16),
            None,
            "an eight-bit constant is not a sixteen-bit one, whatever the instruction says"
        );
    }

    #[test]
    fn an_empty_bit_range_declines_rather_than_panicking() {
        // `IntBits::bit_range` panics on an empty window rather than answering zero.
        // `analysis::types` rejects such a `BitRange` first, but the fold must not rely on that.
        // The _field_ arm is the risk: its `1..=MAX` guard is on `offset + width`, which a
        // non-zero offset keeps in range even when the width is zero.
        let f = FieldConfig::bn254();
        for source in [Constant::int(16, 0xABCD), Constant::Field(f.constant(7u64))] {
            for offset in [0usize, 5] {
                assert_eq!(
                    eval_bit_range(&source, offset, 0, f),
                    None,
                    "a zero-width window of {source:?} at offset {offset}"
                );
            }
        }

        // And a one-bit window still folds, so the guard above rejects the empty case only.
        assert_eq!(
            eval_bit_range(&Constant::int(16, 0xABCD), 5, 1, f),
            Some(Constant::int(16, 0)),
            "bit 5 of 0xABCD is clear"
        );
        assert_eq!(
            eval_bit_range(&Constant::int(16, 0xABCD), 6, 1, f),
            Some(Constant::int(16, 1)),
            "bit 6 of 0xABCD is set"
        );
    }

    #[test]
    fn a_bit_range_folds_against_the_constants_own_width() {
        // The window's bound is read off the constant, as `eval_sext`'s width is. `analysis::types`
        // rejects a window past the operand's width, so folding one would mint a constant for a
        // shape nothing builds, and `cast` would reserve limbs for the width asked of it.
        let f = FieldConfig::bn254();
        let byte = Constant::int(8, 0xAB);

        assert_eq!(
            eval_bit_range(&byte, 0, 8, f),
            Some(byte.clone()),
            "the whole of an eight-bit constant is itself"
        );
        assert_eq!(
            eval_bit_range(&byte, 4, 4, f),
            Some(Constant::int(8, 0xA)),
            "the top nibble, right-aligned and held at the source's width"
        );

        // Past the end, by the width and by the offset in turn, and by a sum that saturates.
        assert_eq!(
            eval_bit_range(&byte, 0, 9, f),
            None,
            "wider than the source"
        );
        assert_eq!(eval_bit_range(&byte, 5, 4, f), None, "reaches past the top");
        assert_eq!(
            eval_bit_range(&byte, 1, usize::MAX, f),
            None,
            "a window whose end does not fit a usize"
        );
    }
}
