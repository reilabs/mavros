#![allow(unused_variables)]

use mavros_opcode_gen::interpreter;
use serde::{Deserialize, Deserializer, Serialize};

use std::{any::TypeId, collections::BTreeMap, fmt::Display, ptr};

use mavros_artifacts::{Bls12_381, Bn254, FieldId, Goldilocks};

use crate::{
    ConstraintsLayout, FlamegraphProfile, FlamegraphStackId, LogupStrides, TableKind,
    WitnessLayout,
    array::{BlockPool, BoxedLayout, BoxedValue, DataType},
    int_limbs,
    interpreter::{Frame, Handler},
};

/// A user-facing source position attached to generated VM code.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceLocation {
    pub file: String,
    pub line: u64,
    pub column: u64,
}

impl SourceLocation {
    pub fn new(file: impl Into<String>, line: u64, column: u64) -> Self {
        Self {
            file: file.into(),
            line,
            column,
        }
    }
}

pub(crate) fn relativize_source_path(path: &mut String, root: &std::path::Path) {
    if path.starts_with('<') && path.ends_with('>') {
        return;
    }
    if let Ok(relative) = std::path::Path::new(path.as_str()).strip_prefix(root) {
        *path = relative.to_string_lossy().into_owned();
    }
}

impl Display for SourceLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.file.starts_with('<') && self.file.ends_with('>') {
            write!(f, "{}", self.file)
        } else {
            write!(f, "{}:{}:{}", self.file, self.line, self.column)
        }
    }
}

/// One frame in a VM stack trace, ordered from the trapping frame to the entry point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StackFrame {
    pub function: String,
    pub location: SourceLocation,
}

impl Display for StackFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.function, self.location)
    }
}

/// A compact, run-length encoded map from VM bytecode word offsets to Noir source locations.
///
/// This is serialized separately from the executable bytecode so production programs never pay
/// for source paths and locations. A location applies from its `code_offset` up to the next
/// location in the same function.
pub const DEBUG_INFO_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugInfo {
    #[serde(deserialize_with = "deserialize_debug_info_format_version")]
    format_version: u32,
    pub files: Vec<String>,
    pub functions: Vec<DebugFunction>,
}

fn deserialize_debug_info_format_version<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let version = u32::deserialize(deserializer)?;
    if version != DEBUG_INFO_FORMAT_VERSION {
        return Err(serde::de::Error::custom(format!(
            "unsupported VM debug info format version {version}; expected {DEBUG_INFO_FORMAT_VERSION}"
        )));
    }
    Ok(version)
}

impl Default for DebugInfo {
    fn default() -> Self {
        Self {
            format_version: DEBUG_INFO_FORMAT_VERSION,
            files: Vec::new(),
            functions: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugFunction {
    pub name: String,
    pub code_offset: usize,
    pub locations: Vec<DebugLocation>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DebugLocation {
    pub code_offset: usize,
    pub file_index: usize,
    pub line: u64,
    pub column: u64,
}

impl DebugInfo {
    pub fn format_version(&self) -> u32 {
        self.format_version
    }

    /// Strip a common root from real source paths while preserving synthetic `<...>` locations.
    pub fn relativize_source_paths(&mut self, root: &std::path::Path) {
        for file in &mut self.files {
            relativize_source_path(file, root);
        }
    }

    /// Resolve a word offset in the serialized program to its function and nearest source
    /// location. Callers can pass an address inside an opcode, not only its first word.
    pub fn stack_frame_at(&self, code_offset: usize) -> Option<StackFrame> {
        let function_index = self.function_index_at(code_offset)?;
        let function = &self.functions[function_index];
        let location_index = function
            .locations
            .partition_point(|location| location.code_offset <= code_offset)
            .checked_sub(1)?;

        let location = &function.locations[location_index];
        Some(StackFrame {
            function: function.name.clone(),
            location: SourceLocation::new(
                self.files.get(location.file_index)?.clone(),
                location.line,
                location.column,
            ),
        })
    }

    fn function_index_at(&self, code_offset: usize) -> Option<usize> {
        self.functions
            .partition_point(|function| function.code_offset <= code_offset)
            .checked_sub(1)
    }

    fn function_name(&self, function_index: usize) -> Option<&str> {
        self.functions
            .get(function_index)
            .map(|function| function.name.as_str())
    }
}

// ---------------------------------------------------------------------------
// Per-opcode profiling (enabled with the `vm-profile` feature).
//
// The counters live in `VM::opcode_profile` rather than in a global static:
// the dispatch loop holds a unique `&mut VM`, so plain `u64` adds suffice.
// Each generated handler reads the cycle counter at entry/exit and accumulates
// `(count, cycles)` into that buffer, indexed by opcode discriminant.
// ---------------------------------------------------------------------------

/// Read the architectural cycle counter. Cheap, monotonic, userspace-readable.
#[cfg(feature = "vm-profile")]
#[inline(always)]
pub fn read_cycles() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let v: u64;
        // Virtual count register; readable from EL0 on Linux/macOS.
        unsafe { core::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack)) };
        v
    }
    #[cfg(target_arch = "x86_64")]
    {
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        0
    }
}

/// Frequency of the counter read by [`read_cycles`], in Hz.
#[cfg(all(feature = "vm-profile", target_arch = "aarch64"))]
fn cycle_freq_hz() -> u64 {
    let v: u64;
    unsafe { core::arch::asm!("mrs {}, cntfrq_el0", out(reg) v, options(nomem, nostack)) };
    v
}

#[cfg(feature = "vm-profile")]
impl VM {
    /// Print this VM's per-opcode profiling report to stderr, sorted by cycles.
    pub fn report_opcode_profile(&self, label: &str) {
        let mut rows: Vec<(&str, u64, u64)> = OPCODE_NAMES
            .iter()
            .zip(self.opcode_profile.iter())
            .map(|(name, &(count, cycles))| (*name, count, cycles))
            .filter(|(_, count, _)| *count > 0)
            .collect();

        let total_count: u64 = rows.iter().map(|(_, count, _)| *count).sum();
        let total_cycles: u64 = rows.iter().map(|(_, _, cycles)| *cycles).sum();
        rows.sort_by(|a, b| b.2.cmp(&a.2));

        #[cfg(target_arch = "aarch64")]
        let freq = cycle_freq_hz();
        #[cfg(not(target_arch = "aarch64"))]
        let freq = 0u64;

        eprintln!("\n=== VM opcode profile: {label} ===");
        eprintln!(
            "total opcodes executed: {total_count}   total counter ticks: {total_cycles}{}",
            if freq > 0 {
                format!(
                    "   (~{:.3} ms @ {} Hz)",
                    (total_cycles as f64 / freq as f64) * 1e3,
                    freq
                )
            } else {
                String::new()
            }
        );
        eprintln!(
            "{:<22} {:>14} {:>7} {:>16} {:>7} {:>10}",
            "opcode", "count", "count%", "ticks", "tick%", "ticks/op"
        );
        for (name, count, cycles) in &rows {
            eprintln!(
                "{:<22} {:>14} {:>6.2}% {:>16} {:>6.2}% {:>10.1}",
                name,
                count,
                100.0 * *count as f64 / total_count.max(1) as f64,
                cycles,
                100.0 * *cycles as f64 / total_cycles.max(1) as f64,
                *cycles as f64 / (*count).max(1) as f64,
            );
        }
        eprintln!("=== end profile: {label} ===\n");
    }
}

/// Element storage kind for array lookup opcodes, encoded as `usize` for compatibility with the
/// opcode proc macro.
pub const ELEM_WORD: usize = 0;
pub const ELEM_FIELD: usize = 1;
/// A witness linear combination evaluated at w, stored as an inline field value.
/// Unlike a pure field table element, it already includes the constant-column contribution.
pub const ELEM_VERIFIER: usize = 5;
pub const ELEM_WITNESS: usize = 2;
pub const ELEM_U128: usize = 3;

/// An integer spanning the opcode's `stride` cells, read as one little-endian element.
pub const ELEM_CELLS: usize = 4;

/// One element of `cells` consecutive cells, little-endian, as an element of `F`.
#[inline(always)]
unsafe fn read_cells_as_field<F: mavros_artifacts::MavrosField>(ptr: *mut u64, cells: usize) -> F {
    assert!(
        cells <= F::CANONICAL_LIMBS,
        "an element is carried through {} limbs, so {cells} cells have nowhere to go",
        F::CANONICAL_LIMBS
    );
    let limbs = unsafe { std::slice::from_raw_parts(ptr, cells) };
    F::from_canonical_limbs(limbs)
        .expect("a width the modulus carries injectively has an element for every value")
}

/// Read an array element as a Field and bump out_db accordingly.
#[inline(always)]
unsafe fn lookup_elem_bump_db<F: mavros_artifacts::MavrosField>(
    ptr: *mut u64,
    elem_kind: usize,
    cells: usize,
    coeff: F,
    vm: &mut VM,
) {
    let out_db = unsafe { vm.data.as_ad.out_db.slot::<F>() };
    match elem_kind {
        ELEM_WORD => unsafe {
            let v = F::from(*(ptr as *const u64));
            *out_db += coeff * v;
        },
        ELEM_FIELD => unsafe {
            let v = *(ptr as *const F);
            *out_db += coeff * v;
        },
        ELEM_U128 => unsafe {
            let v = F::from((*(ptr as *const Int128)).to_u128());
            *out_db += coeff * v;
        },
        ELEM_CELLS => unsafe {
            let v = read_cells_as_field::<F>(ptr, cells);
            *out_db += coeff * v;
        },
        ELEM_WITNESS => {
            let elem = BoxedValue(unsafe { *(ptr as *const *mut u64) });
            elem.bump_db(coeff, vm);
        }
        _ => unreachable!(),
    }
}

/// Read a pure (non-WitnessOf) array element as an element of `F`.
#[inline(always)]
unsafe fn read_pure_elem_as_field<F: mavros_artifacts::MavrosField>(
    ptr: *mut u64,
    elem_kind: usize,
    cells: usize,
) -> F {
    match elem_kind {
        ELEM_WORD => F::from(unsafe { *(ptr as *const u64) }),
        ELEM_FIELD => unsafe { *(ptr as *const F) },
        ELEM_U128 => F::from(unsafe { (*(ptr as *const Int128)).to_u128() }),
        ELEM_CELLS => unsafe { read_cells_as_field::<F>(ptr, cells) },
        _ => unreachable!(),
    }
}

#[inline(always)]
fn int_mask(bits: u64) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The mask of the low `bits` bits of a `u64` frame cell.
///
/// Every integer cell is held to its width. An opcode whose result can exceed `bits` applies this
/// mask before storing, so no later read sees a bit above `bits - 1`.
///
/// `cast_field_to_int` is the exception. It has no width, so it stores the whole low limb of the
/// element, and codegen follows it with a `truncate_int` whenever the target is narrower than 64
/// bits (the `Field -> Int` cast arms in `codegen/bytecode/mod.rs`).
#[inline(always)]
fn cell_mask(bits: u64) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// The amount that a `bits`-wide shift by `b` applies, which is `b` modulo `bits`.
///
/// The LLVM backend reduces the amount the same way (`reduce_shift_count` in `llssa_to_llvm.rs`),
/// because LLVM gives poison for a shift at or past the width. The reduction also keeps the amount
/// valid for Rust's shift operators, which panic on an over-shift in debug builds and reduce modulo
/// 64 in release.
///
/// A mask agrees with the modulo only at a power-of-two width. At `bits == 7` a mask turns an
/// amount of `1` into `0`, while `hlssa_to_r1cs` shifts by `1`. The power-of-two arm is a fast
/// path, and since `bits` is an opcode immediate, each instruction always takes the same arm.
///
/// A well-formed program never relies on the reduction. An out-of-range amount is rejected before
/// the opcode runs, by `pure_guards`' shift-amount check for a pure amount and by
/// `witness_bitwise::emit_shift_amount_check` for a witness one.
///
/// A zero-width cell can only hold `0`, so at `bits == 0` the amount is `0`, which also avoids a
/// division by zero.
#[inline(always)]
fn shift_amount(b: u64, bits: u64) -> u32 {
    if bits == 0 {
        return 0;
    }
    if bits.is_power_of_two() {
        (b & (bits - 1)) as u32
    } else {
        (b % bits) as u32
    }
}

/// The amount that a two-cell shift by `b` applies, which is `b` modulo `bits`, as in
/// [`shift_amount`].
///
/// At a power-of-two width the low cell alone gives the result. At any other width the high cell
/// counts as well, since the amount of a 96-bit shift can have bits 64 to 95 set.
#[inline(always)]
fn shift_amount_128(b: Int128, bits: u64) -> u32 {
    if bits == 0 {
        return 0;
    }
    if bits.is_power_of_two() {
        return (b.lo & (bits - 1)) as u32;
    }
    (b.to_u128() % u128::from(bits)) as u32
}

/// `a + b` modulo `2^bits`. The body of `add_int128`, which wraps for the reason
/// [`cell_add`] gives.
#[inline(always)]
fn double_add(a: Int128, b: Int128, bits: u64) -> Int128 {
    a.wrapping_add(b).truncate(bits)
}

/// `a - b` modulo `2^bits`. The body of `sub_int128`, which wraps for the reason
/// [`cell_add`] gives.
#[inline(always)]
fn double_sub(a: Int128, b: Int128, bits: u64) -> Int128 {
    a.wrapping_sub(b).truncate(bits)
}

/// `a * b` modulo `2^bits`. The body of `mul_int128`, which wraps for the reason
/// [`cell_add`] gives.
#[inline(always)]
fn double_mul(a: Int128, b: Int128, bits: u64) -> Int128 {
    a.wrapping_mul(b).truncate(bits)
}

/// `a << b` modulo `2^bits`, with the amount reduced by [`shift_amount_128`].
#[inline(always)]
fn double_shl(a: Int128, b: Int128, bits: u64) -> Int128 {
    a.wrapping_shl(shift_amount_128(b, bits)).truncate(bits)
}

/// `a >> b`, zero-filling, with the amount reduced by [`shift_amount_128`]. A zero-filling shift
/// cannot set a bit above the width, so the result needs no mask.
#[inline(always)]
fn double_ushr(a: Int128, b: Int128, bits: u64) -> Int128 {
    a.wrapping_shr(shift_amount_128(b, bits))
}

/// `a >> b`, sign-filling, with the amount reduced by [`shift_amount_128`]. The body of
/// `ashr_int128`.
///
/// The fill also sets the bits above the width, so the result is masked to the width.
#[inline(always)]
fn double_ashr(a: Int128, b: Int128, bits: u64) -> Int128 {
    let shifted = a.signed(bits) >> shift_amount_128(b, bits);
    Int128::from_u128(shifted as u128).truncate(bits)
}

/// `!a`, masked to the operand width.
#[inline(always)]
fn double_complement(a: Int128, bits: u64) -> Int128 {
    (!a).truncate(bits)
}

/// The `bits`-wide cell `a`, read as a two's-complement `i64`.
///
/// It shifts the cell's sign bit up to bit 63, then shifts back arithmetically to sign-extend it.
/// Every signed `_int` opcode (`sdiv_int`, `srem_int`, `slt_int` and `ashr_int`) reads its operands
/// this way. The first shift discards any bits above `bits`, so these opcodes also give the right
/// answer for a cell that is not held to its width.
#[inline(always)]
fn signed_cell(a: u64, bits: u64) -> i64 {
    let shift = 64 - bits;
    ((a << shift) as i64) >> shift
}

/// `a + b` modulo `2^bits`. The body of `add_int`.
///
/// Noir rejects an addition that overflows its width, and the compiler emits that check as guard IR
/// ahead of the opcode (`passes/shared/overflow_guard.rs`). The opcode only needs a defined result
/// on overflow, and wrapping gives one that matches the LLVM backend.
#[inline(always)]
fn cell_add(a: u64, b: u64, bits: u64) -> u64 {
    a.wrapping_add(b) & cell_mask(bits)
}

/// `a - b` modulo `2^bits`. The body of `sub_int`, which wraps for the reason [`cell_add`] gives.
#[inline(always)]
fn cell_sub(a: u64, b: u64, bits: u64) -> u64 {
    a.wrapping_sub(b) & cell_mask(bits)
}

/// `a * b` modulo `2^bits`. The body of `mul_int`, which wraps for the reason [`cell_add`] gives.
///
/// Addition, subtraction and multiplication modulo `2^bits` give the same bit pattern under the
/// signed and unsigned readings, so each has one opcode. Division differs between the readings, so
/// it has two, [`cell_udiv`] and [`cell_sdiv`].
#[inline(always)]
fn cell_mul(a: u64, b: u64, bits: u64) -> u64 {
    a.wrapping_mul(b) & cell_mask(bits)
}

/// `!a`, masked to the operand width. The body of `not_int`.
#[inline(always)]
fn cell_complement(a: u64, bits: u64) -> u64 {
    !a & cell_mask(bits)
}

/// `a & b`. The body of `and_int`.
///
/// The three bitwise helpers take no width. None of them can set a bit that neither operand has
/// set, so operands held to their width give a result held to it.
#[inline(always)]
fn cell_and(a: u64, b: u64) -> u64 {
    a & b
}

/// `a | b`. The body of `or_int`, which needs no width for the reason [`cell_and`] gives.
#[inline(always)]
fn cell_or(a: u64, b: u64) -> u64 {
    a | b
}

/// `a ^ b`. The body of `xor_int`, which needs no width for the reason [`cell_and`] gives.
#[inline(always)]
fn cell_xor(a: u64, b: u64) -> u64 {
    a ^ b
}

/// `a << b` modulo `2^bits`, with the amount reduced by [`shift_amount`]. The body of `shl_int`.
#[inline(always)]
fn cell_shl(a: u64, b: u64, bits: u64) -> u64 {
    (a << shift_amount(b, bits)) & cell_mask(bits)
}

/// `a >> b`, zero-filling. The body of `ushr_int`.
///
/// A zero-filling shift of an operand held to its width stays within it, so the result needs no
/// mask.
#[inline(always)]
fn cell_ushr(a: u64, b: u64, bits: u64) -> u64 {
    a >> shift_amount(b, bits)
}

/// `a >> b`, sign-filling. The body of `ashr_int`.
#[inline(always)]
fn cell_ashr(a: u64, b: u64, bits: u64) -> u64 {
    (signed_cell(a, bits) >> shift_amount(b, bits)) as u64 & cell_mask(bits)
}

/// `a / b` read unsigned, or `0` for a zero divisor. The body of `udiv_int`.
///
/// The four division helpers are total. Rust's `/` and `%` panic on a zero divisor, and at
/// `bits == 64` the signed ones also panic on `i64::MIN / -1`, which would abort the host. The VM
/// reports a failed execution only through its `trap` opcode, and the compiler emits the
/// zero-divisor check as guard IR ahead of the opcode (`passes/shared/divmod_guard.rs`). The `0`
/// result follows the convention used elsewhere in Mavros.
#[inline(always)]
fn cell_udiv(a: u64, b: u64) -> u64 {
    if b == 0 { 0 } else { a / b }
}

/// `a % b` read unsigned, or `0` for a zero divisor, as [`cell_udiv`] describes.
#[inline(always)]
fn cell_urem(a: u64, b: u64) -> u64 {
    if b == 0 { 0 } else { a % b }
}

/// `a / b` read as two's complement and truncated toward zero, or `0` for a zero divisor, as
/// [`cell_udiv`] describes.
#[inline(always)]
fn cell_sdiv(a: u64, b: u64, bits: u64) -> u64 {
    let (a, b) = (signed_cell(a, bits), signed_cell(b, bits));
    if b == 0 {
        0
    } else {
        a.wrapping_div(b) as u64 & cell_mask(bits)
    }
}

/// `a % b` read as two's complement, with the sign of `a`, or `0` for a zero divisor, as
/// [`cell_udiv`] describes.
#[inline(always)]
fn cell_srem(a: u64, b: u64, bits: u64) -> u64 {
    let (a, b) = (signed_cell(a, bits), signed_cell(b, bits));
    if b == 0 {
        0
    } else {
        a.wrapping_rem(b) as u64 & cell_mask(bits)
    }
}

/// The low `bits` bits of `a`, at most 32, interleaved with zeros. The body of `spread_u32_to_u64`.
///
/// The cell can hold a value wider than `bits`, and the bits above `bits` are discarded.
#[inline(always)]
fn cell_spread(a: u64, bits: u64) -> u64 {
    mavros_limb_arith::spread_u32_to_u64((a & cell_mask(bits)) as u32)
}

/// The low `bits` bits of `a`, at most 64, split into their odd- and even-indexed bits as
/// `(odd, even)`, each at most 32 bits wide. The body of `unspread_u64_to_u32`.
#[inline(always)]
fn cell_unspread(a: u64, bits: u64) -> (u64, u64) {
    let (odd, even) = mavros_limb_arith::unspread_u64_to_u32(a & cell_mask(bits));
    (u64::from(odd), u64::from(even))
}

/// A 128-bit frame value: two `u64` cells holding a bit pattern with no signedness.
///
/// Two patterns are equal under both readings or neither, so `Eq` is derived and there is one
/// `eq_int128` opcode. The operations whose answer depends on the reading are the `unsigned_*` and
/// `signed_*` methods.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Int128 {
    pub lo: u64,
    pub hi: u64,
}

const _: () = assert!(
    std::mem::size_of::<Int128>() == 2 * std::mem::size_of::<u64>()
        && std::mem::align_of::<Int128>() == std::mem::align_of::<u64>(),
    "Int128 must have the same cell layout as two u64 words"
);

impl Int128 {
    #[inline(always)]
    pub fn from_u128(value: u128) -> Self {
        Self {
            lo: value as u64,
            hi: (value >> 64) as u64,
        }
    }

    #[inline(always)]
    pub fn to_u128(self) -> u128 {
        (self.lo as u128) | ((self.hi as u128) << 64)
    }

    #[inline(always)]
    pub fn wrapping_add(self, rhs: Self) -> Self {
        Self::from_u128(self.to_u128().wrapping_add(rhs.to_u128()))
    }

    #[inline(always)]
    pub fn wrapping_sub(self, rhs: Self) -> Self {
        Self::from_u128(self.to_u128().wrapping_sub(rhs.to_u128()))
    }

    #[inline(always)]
    pub fn wrapping_mul(self, rhs: Self) -> Self {
        Self::from_u128(self.to_u128().wrapping_mul(rhs.to_u128()))
    }

    #[inline(always)]
    pub fn wrapping_shl(self, rhs: u32) -> Self {
        Self::from_u128(self.to_u128().wrapping_shl(rhs))
    }

    #[inline(always)]
    pub fn wrapping_shr(self, rhs: u32) -> Self {
        Self::from_u128(self.to_u128().wrapping_shr(rhs))
    }

    #[inline(always)]
    pub fn truncate(self, bits: u64) -> Self {
        Self::from_u128(self.to_u128() & int_mask(bits))
    }

    /// Order the pattern as an unsigned 128-bit integer.
    ///
    /// This and the methods below are inherent, not `Ord`/`Div`/`Rem`, so each caller names the
    /// reading; an operator would let `a < b` silently mean "unsigned".
    #[inline(always)]
    pub fn unsigned_lt(self, rhs: Self) -> bool {
        self.to_u128() < rhs.to_u128()
    }

    /// Divide, reading both patterns as unsigned 128-bit integers.
    #[inline(always)]
    pub fn unsigned_div(self, rhs: Self) -> Self {
        let rhs = rhs.to_u128();
        if rhs == 0 {
            Self::default()
        } else {
            Self::from_u128(self.to_u128() / rhs)
        }
    }

    /// Remainder, reading both patterns as unsigned 128-bit integers. Total, as `unsigned_div` is.
    #[inline(always)]
    pub fn unsigned_rem(self, rhs: Self) -> Self {
        let rhs = rhs.to_u128();
        if rhs == 0 {
            Self::default()
        } else {
            Self::from_u128(self.to_u128() % rhs)
        }
    }

    /// Read a `bits`-wide pattern as two's complement, in the `i128` the host can compute with.
    #[inline(always)]
    pub fn signed(self, bits: u64) -> i128 {
        let shift = 128 - bits;
        ((self.to_u128() << shift) as i128) >> shift
    }

    /// Order the patterns as `bits`-wide two's-complement integers.
    #[inline(always)]
    pub fn signed_lt(self, rhs: Self, bits: u64) -> bool {
        self.signed(bits) < rhs.signed(bits)
    }

    /// Divide, reading both patterns as `bits`-wide two's complement and truncating toward zero.
    ///
    /// Total, as `unsigned_div` is: a zero divisor answers zero, and the one quotient that leaves
    /// the width, `MIN / -1`, wraps back into it.
    #[inline(always)]
    pub fn signed_div(self, rhs: Self, bits: u64) -> Self {
        let (a, b) = (self.signed(bits), rhs.signed(bits));
        if b == 0 {
            Self::default()
        } else {
            Self::from_u128(a.wrapping_div(b) as u128).truncate(bits)
        }
    }

    /// Remainder, reading both patterns as `bits`-wide two's complement; the sign follows the
    /// dividend. Total, as [`Int128::signed_div`] is.
    #[inline(always)]
    pub fn signed_rem(self, rhs: Self, bits: u64) -> Self {
        let (a, b) = (self.signed(bits), rhs.signed(bits));
        if b == 0 {
            Self::default()
        } else {
            Self::from_u128(a.wrapping_rem(b) as u128).truncate(bits)
        }
    }
}

impl std::ops::BitAnd for Int128 {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self {
            lo: self.lo & rhs.lo,
            hi: self.hi & rhs.hi,
        }
    }
}

impl std::ops::BitOr for Int128 {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self {
            lo: self.lo | rhs.lo,
            hi: self.hi | rhs.hi,
        }
    }
}

impl std::ops::BitXor for Int128 {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self::Output {
        Self {
            lo: self.lo ^ rhs.lo,
            hi: self.hi ^ rhs.hi,
        }
    }
}

impl std::ops::Not for Int128 {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self {
            lo: !self.lo,
            hi: !self.hi,
        }
    }
}

unsafe fn for_each_array_leaf<F: FnMut(usize, *mut u64)>(
    array: BoxedValue,
    stride: usize,
    mut f: F,
) -> usize {
    unsafe fn go<F: FnMut(usize, *mut u64)>(
        array: BoxedValue,
        stride: usize,
        f: &mut F,
        idx: &mut usize,
    ) {
        let layout = array.layout();
        if layout.is_boxed_array() {
            let size = layout.array_size();
            for i in 0..size {
                let cell_ptr = array.array_idx(i, 1);
                let inner = unsafe { *(cell_ptr as *mut BoxedValue) };
                let inner_layout = inner.layout();
                if inner_layout.is_boxed_array() || inner_layout.is_prim_array() {
                    unsafe { go(inner, stride, f, idx) };
                } else {
                    f(*idx, cell_ptr);
                    *idx += 1;
                }
            }
        } else if layout.is_prim_array() {
            let n_elems = layout.array_size() / stride;
            for i in 0..n_elems {
                f(*idx, array.array_idx(i, stride));
                *idx += 1;
            }
        } else {
            panic!(
                "Unexpected array data type in lookup-table flatten: {:?}",
                layout.data_type()
            );
        }
    }
    let mut idx = 0;
    unsafe { go(array, stride, &mut f, &mut idx) };
    idx
}

#[derive(Clone, Copy)]
pub struct FramePosition(pub usize);

impl FramePosition {
    pub fn offset(&self, offset: isize) -> FramePosition {
        FramePosition(self.0.checked_add_signed(offset).unwrap())
    }
    pub fn return_data_ptr() -> FramePosition {
        FramePosition(0)
    }
    pub fn return_address_ptr() -> FramePosition {
        FramePosition(1)
    }
}

pub struct JumpTarget(pub isize);

#[derive(Clone)]
pub enum AllocationType {
    Stack,
    Heap,
}

#[derive(Clone)]
pub enum AlocationEvent {
    Alloc(AllocationType, usize),
    Free(AllocationType, usize),
}

#[derive(Clone)]
pub struct AllocationInstrumenter {
    pub events: Vec<AlocationEvent>,
}

impl AllocationInstrumenter {
    pub fn new() -> Self {
        Self { events: vec![] }
    }

    pub fn alloc(&mut self, ty: AllocationType, size: usize) {
        self.events.push(AlocationEvent::Alloc(ty, size));
    }

    pub fn free(&mut self, ty: AllocationType, size: usize) {
        self.events.push(AlocationEvent::Free(ty, size));
    }

    /// Returns the final memory usage in bytes (0 means no leak).
    pub fn final_memory_usage(&self) -> usize {
        let mut current_stack = 0usize;
        let mut current_heap = 0usize;

        for event in &self.events {
            match event {
                AlocationEvent::Alloc(AllocationType::Stack, size) => {
                    current_stack += size * 8;
                }
                AlocationEvent::Alloc(AllocationType::Heap, size) => {
                    current_heap += size * 8;
                }
                AlocationEvent::Free(AllocationType::Stack, size) => {
                    current_stack = current_stack.saturating_sub(*size * 8);
                }
                AlocationEvent::Free(AllocationType::Heap, size) => {
                    current_heap = current_heap.saturating_sub(*size * 8);
                }
            }
        }

        current_stack + current_heap
    }
}

/// A cursor into a tape of field elements, held as the tape's `u64` storage cells so that the VM's
/// state doesn't name a field.
///
/// Every typed access uses the type the cells were allocated as, at its alignment: a run's tapes
/// are allocated as `Vec<F>`, and the program runs only `F`'s opcodes, because codegen emits one
/// field's opcodes per program (debug builds check this in every per-field handler, against
/// [`FieldVmOps`]). Bounds rest on the compiler's layout, which sizes each tape for
/// every write the program makes. A `u64` written into a slot through [`Tape::cell0`] lands in the
/// slot's first storage cell, which `MavrosField`'s safety contract makes sound to hold and later
/// read as `F`.
#[derive(Copy, Clone)]
pub struct Tape(*mut u64);

impl Tape {
    /// A tape that is never accessed.
    pub const NONE: Tape = Tape(ptr::null_mut());

    /// The tape starting at `ptr`. A `*const` tape (such as the AD coefficients) is passed cast to
    /// `*mut`, and writing through it is undefined behavior.
    #[inline(always)]
    pub fn of<F: mavros_artifacts::MavrosField>(ptr: *mut F) -> Tape {
        Tape(ptr as *mut u64)
    }

    /// The element under the cursor.
    #[inline(always)]
    pub fn slot<F: mavros_artifacts::MavrosField>(self) -> *mut F {
        self.0 as *mut F
    }

    /// The element `index` elements past the cursor.
    ///
    /// # Safety
    ///
    /// The element must lie within the tape's allocation.
    #[inline(always)]
    pub unsafe fn at<F: mavros_artifacts::MavrosField>(self, index: usize) -> *mut F {
        unsafe { self.0.add(index * F::STORAGE_CELLS) as *mut F }
    }

    /// Moves the cursor `count` elements on.
    ///
    /// # Safety
    ///
    /// The cursor must stay within, or one past the end of, the tape's allocation.
    #[inline(always)]
    pub unsafe fn advance<F: mavros_artifacts::MavrosField>(&mut self, count: usize) {
        self.0 = unsafe { self.0.add(count * F::STORAGE_CELLS) };
    }

    /// The first storage cell of the element under the cursor, where the VM keeps a `u64` (a
    /// table index, a flag, a multiplicity count) in a field slot.
    #[inline(always)]
    pub fn cell0(self) -> *mut u64 {
        self.0
    }
}

/// The run's field, as the VM's constructor installs it, for opcodes that every field shares but
/// that reach field arithmetic.
#[derive(Copy, Clone)]
pub struct FieldVmOps {
    field: TypeId,

    /// [`BoxedValue::dec_rc`] for a value's last reference, which back-propagates the derivatives
    /// of dying AD nodes in the field.
    pub free_last_ref: fn(BoxedValue, &mut VM),
}

impl FieldVmOps {
    pub fn of<F: mavros_artifacts::MavrosField>() -> FieldVmOps {
        FieldVmOps {
            field: TypeId::of::<F>(),
            free_last_ref: BoxedValue::free_last_ref::<F>,
        }
    }
}

#[derive(Clone)]
pub struct TableInfo {
    pub multiplicities_wit: Tape,
    pub kind: TableKind,
    pub length: usize,
    pub elem_inverses_witness_section_offset: usize,
    pub elem_inverses_constraint_section_offset: usize,
}

#[derive(Copy, Clone)]
pub struct FwdArrays {
    pub out_a: Tape,
    pub out_b: Tape,
    pub out_c: Tape,
    pub out_a_base: Tape,
    pub algebraic_witness: Tape,
    pub algebraic_witness_base: Tape,
    pub multiplicities_witness: Tape,
    pub lookups_a: Tape,
    pub lookups_b: Tape,
    pub lookups_c: Tape,
    pub elem_inverses_constraint_section_offset: usize,
    pub elem_inverses_witness_section_offset: usize,
}

#[derive(Copy, Clone)]
pub struct AdArrays {
    pub out_da: Tape,
    pub out_db: Tape,
    pub out_dc: Tape,
    pub ad_coeffs: Tape,
    pub current_wit_off: usize,
    /// The first repetition's `alpha`.
    pub logup_wit_challenge_off: usize,
    /// The table and lookup cursors below run over repetition 0; repetition `k` of a row sits `k`
    /// strides past it.
    pub logup: LogupStrides,
    pub current_wit_multiplicities_off: usize,
    pub current_wit_tables_off: usize,
    pub current_wit_lookups_off: usize,
    pub current_cnst_off: usize,
    pub current_cnst_tables_off: usize,
    pub current_cnst_lookups_off: usize,
}

impl AdArrays {
    /// The column of repetition `repetition`'s `alpha`.
    pub fn alpha(&self, repetition: usize) -> usize {
        self.logup_wit_challenge_off + self.logup.alpha(repetition)
    }

    /// The column of repetition `repetition`'s `beta`, which only a layout with a value-column
    /// table has.
    pub fn beta(&self, repetition: usize) -> usize {
        self.logup_wit_challenge_off + self.logup.beta(repetition)
    }
}

pub union Arrays {
    pub as_forward: FwdArrays,
    pub as_ad: AdArrays,
    pub(crate) as_verifier: crate::verifier::VerifierArrays,
}

/// Number of slots in the fixed-size table caches ([`VM::rgchk_tables`]/[`VM::spread_tables`]).
/// These are indexed by table size in bits, so this covers every width in `0..=32`.
pub const NUM_TABLE_SIZE_SLOTS: usize = 33;

struct InstructionProfile {
    profile: FlamegraphProfile,
    stack_ids: BTreeMap<Vec<usize>, FlamegraphStackId>,
    stack_scratch: Vec<usize>,
}

// Sentinel used only in cached profile stack keys. Real function indices address
// `DebugInfo::functions`, so they can never reach `usize::MAX`; callers must check
// this value before attempting a function-name lookup.
const UNKNOWN_FUNCTION_INDEX: usize = usize::MAX;

impl Default for InstructionProfile {
    fn default() -> Self {
        Self {
            profile: FlamegraphProfile::default(),
            stack_ids: BTreeMap::new(),
            stack_scratch: Vec::new(),
        }
    }
}

pub struct VM {
    pub data: Arrays,
    pub allocation_instrumenter: AllocationInstrumenter,

    /// The values a free still has to visit, kept between frees for its capacity.
    pub(crate) free_worklist: Vec<BoxedValue>,
    pub(crate) blocks: BlockPool,
    pub tables: Vec<TableInfo>,

    /// Lazily-allocated rangecheck tables, indexed by table size in bits (a `2^bits`-row table).
    pub rgchk_tables: [Option<usize>; NUM_TABLE_SIZE_SLOTS],
    pub spread_tables: [Option<usize>; NUM_TABLE_SIZE_SLOTS],

    /// Indexed by `log2` of the shifted width, so only slots 0..=7 are ever used.
    pub pow2_tables: [Option<usize>; NUM_TABLE_SIZE_SLOTS],
    pub globals: *mut u64,
    pub field_ops: FieldVmOps,

    /// Interned constant pool (flat words), read by the `mov_const_pool` opcode.
    pub constants: Vec<u64>,

    /// Set when the program executes a trap (e.g. a failed assertion). The
    /// interpreter checks this after dispatch returns to distinguish a clean
    /// halt from a trapped one.
    pub trapped: bool,
    pub(crate) trap_message: Option<String>,
    program_base: *const u64,
    program_len: usize,
    debug_info: DebugInfo,
    pub(crate) stack_trace: Vec<StackFrame>,
    instruction_profile: Option<InstructionProfile>,

    /// Per-opcode `(invocation_count, accumulated_cycles)`, indexed by opcode
    /// discriminant. Written by generated handlers when `vm-profile` is enabled.
    #[cfg(feature = "vm-profile")]
    pub opcode_profile: Vec<(u64, u64)>,
}

impl VM {
    /// A VM for a witgen run over the field `F` the tapes hold.
    pub fn new_witgen<F: mavros_artifacts::MavrosField>(
        out_a: *mut F,
        out_b: *mut F,
        out_c: *mut F,
        algebraic_witness: *mut F,
        multiplicities_witness: *mut F,
        lookups_a: *mut F,
        lookups_b: *mut F,
        lookups_c: *mut F,
        elem_inverses_constraint_section_offset: usize,
        elem_inverses_witness_section_offset: usize,
        globals: *mut u64,
        constants: Vec<u64>,
    ) -> Self {
        Self {
            data: Arrays {
                as_forward: FwdArrays {
                    out_a: Tape::of(out_a),
                    out_b: Tape::of(out_b),
                    out_c: Tape::of(out_c),
                    out_a_base: Tape::of(out_a),
                    algebraic_witness: Tape::of(algebraic_witness),
                    algebraic_witness_base: Tape::of(algebraic_witness),
                    multiplicities_witness: Tape::of(multiplicities_witness),
                    lookups_b: Tape::of(lookups_b),
                    lookups_a: Tape::of(lookups_a),
                    lookups_c: Tape::of(lookups_c),
                    elem_inverses_constraint_section_offset,
                    elem_inverses_witness_section_offset,
                },
            },
            allocation_instrumenter: AllocationInstrumenter::new(),
            free_worklist: vec![],
            blocks: BlockPool::new(),
            tables: vec![],
            rgchk_tables: [None; NUM_TABLE_SIZE_SLOTS],
            spread_tables: [None; NUM_TABLE_SIZE_SLOTS],
            pow2_tables: [None; NUM_TABLE_SIZE_SLOTS],
            globals,
            field_ops: FieldVmOps::of::<F>(),
            constants,
            trapped: false,
            trap_message: None,
            program_base: ptr::null(),
            program_len: 0,
            debug_info: DebugInfo::default(),
            stack_trace: Vec::new(),
            instruction_profile: None,
            #[cfg(feature = "vm-profile")]
            opcode_profile: vec![(0, 0); NUM_OPCODES],
        }
    }

    /// A VM for an AD run over the field `F` the tapes hold.
    pub fn new_ad<F: mavros_artifacts::MavrosField>(
        out_da: *mut F,
        out_db: *mut F,
        out_dc: *mut F,
        ad_coeffs: *const F,

        witness_layout: WitnessLayout,
        constraints_layout: ConstraintsLayout,
        globals: *mut u64,
        constants: Vec<u64>,
    ) -> Self {
        Self::new_constraint::<F>(
            Arrays {
                as_ad: AdArrays {
                    out_da: Tape::of(out_da),
                    out_db: Tape::of(out_db),
                    out_dc: Tape::of(out_dc),
                    ad_coeffs: Tape::of(ad_coeffs as *mut F),
                    current_wit_off: 0,
                    logup_wit_challenge_off: witness_layout.challenges_start(),
                    logup: LogupStrides::new(&witness_layout, &constraints_layout),
                    current_wit_multiplicities_off: witness_layout.multiplicities_start(),
                    current_wit_tables_off: witness_layout.tables_data_start(),
                    current_wit_lookups_off: witness_layout.lookups_data_start(),
                    current_cnst_off: 0,
                    current_cnst_tables_off: constraints_layout.tables_data_start(),
                    current_cnst_lookups_off: constraints_layout.lookups_data_start(),
                },
            },
            globals,
            constants,
        )
    }

    pub(crate) fn new_constraint<F: mavros_artifacts::MavrosField>(
        data: Arrays,
        globals: *mut u64,
        constants: Vec<u64>,
    ) -> Self {
        Self {
            data,
            allocation_instrumenter: AllocationInstrumenter::new(),
            free_worklist: vec![],
            blocks: BlockPool::new(),
            tables: vec![],
            rgchk_tables: [None; NUM_TABLE_SIZE_SLOTS],
            spread_tables: [None; NUM_TABLE_SIZE_SLOTS],
            pow2_tables: [None; NUM_TABLE_SIZE_SLOTS],
            globals,
            field_ops: FieldVmOps::of::<F>(),
            constants,
            trapped: false,
            trap_message: None,
            program_base: ptr::null(),
            program_len: 0,
            debug_info: DebugInfo::default(),
            stack_trace: Vec::new(),
            instruction_profile: None,
            #[cfg(feature = "vm-profile")]
            opcode_profile: vec![(0, 0); NUM_OPCODES],
        }
    }

    pub fn set_debug_context(
        &mut self,
        program_base: *const u64,
        program_len: usize,
        debug_info: DebugInfo,
    ) {
        self.program_base = program_base;
        self.program_len = program_len;
        self.debug_info = debug_info;
    }

    /// Checks, in debug builds, that a handler for `F`'s opcodes runs on a VM built for `F`.
    #[inline(always)]
    pub fn check_field<F: mavros_artifacts::MavrosField>(&self) {
        debug_assert!(
            self.field_ops.field == TypeId::of::<F>(),
            "an opcode over {} ran on a VM built for another field",
            F::ID
        );
    }

    fn program_offset(&self, pc: *const u64) -> Option<usize> {
        program_offset(self.program_base, self.program_len, pc)
    }

    pub fn enable_instruction_profile(&mut self) {
        self.instruction_profile = Some(InstructionProfile::default());
    }

    pub fn take_instruction_profile(&mut self) -> FlamegraphProfile {
        self.instruction_profile
            .take()
            .map(|profile| profile.profile)
            .unwrap_or_default()
    }

    #[inline(always)]
    pub fn instruction_profile_enabled(&self) -> bool {
        self.instruction_profile.is_some()
    }

    /// Count one simulated instruction against its root-first Noir call stack.
    #[cold]
    #[inline(never)]
    pub fn record_instruction(&mut self, pc: *const u64, frame: Frame) {
        let instruction_profile = self
            .instruction_profile
            .as_mut()
            .expect("instruction profiling is enabled before recording instructions");

        let program_base = self.program_base;
        let program_len = self.program_len;
        let debug_info = &self.debug_info;
        let stack = &mut instruction_profile.stack_scratch;
        stack.clear();

        if let Some(offset) = program_offset(program_base, program_len, pc)
            && let Some(function_index) = debug_info.function_index_at(offset)
        {
            stack.push(function_index);
        }

        let mut current = frame;
        while !current.data.is_null() {
            let parent_data = unsafe { *current.data.offset(-1) as *mut u64 };
            if parent_data.is_null() {
                break;
            }

            let return_pc = unsafe { *current.data.offset(1) as *const u64 };
            if let Some(return_offset) = program_offset(program_base, program_len, return_pc)
                && let Some(function_index) =
                    debug_info.function_index_at(return_offset.saturating_sub(1))
            {
                stack.push(function_index);
            }
            current = Frame { data: parent_data };
        }
        stack.reverse();
        if stack.is_empty() {
            stack.push(UNKNOWN_FUNCTION_INDEX);
        }

        let stack_id = if let Some(stack_id) = instruction_profile.stack_ids.get(stack.as_slice()) {
            *stack_id
        } else {
            let names = stack.iter().map(|function_index| {
                if *function_index == UNKNOWN_FUNCTION_INDEX {
                    "<unknown>".to_string()
                } else {
                    debug_info
                        .function_name(*function_index)
                        .unwrap_or("<unknown>")
                        .to_string()
                }
            });
            let stack_id = instruction_profile
                .profile
                .intern_stack(names)
                .expect("instruction profile stack is non-empty");
            instruction_profile
                .stack_ids
                .insert(stack.clone(), stack_id);
            stack_id
        };
        instruction_profile.profile.record_interned(stack_id, 1);
    }

    fn stack_frames_at(&self, pc: *const u64, frame: Frame) -> Vec<StackFrame> {
        let mut stack_trace = Vec::new();
        if let Some(offset) = self.program_offset(pc)
            && let Some(frame) = self.debug_info.stack_frame_at(offset)
        {
            stack_trace.push(frame);
        }

        let mut current = frame;
        while !current.data.is_null() {
            let parent_data = unsafe { *current.data.offset(-1) as *mut u64 };
            if parent_data.is_null() {
                break;
            }

            let return_pc = unsafe { *current.data.offset(1) as *const u64 };
            if let Some(return_offset) = self.program_offset(return_pc)
                && let Some(frame) = self
                    .debug_info
                    .stack_frame_at(return_offset.saturating_sub(1))
            {
                stack_trace.push(frame);
            }
            current = Frame { data: parent_data };
        }
        stack_trace
    }

    pub fn capture_trap(&mut self, pc: *const u64, frame: Frame) {
        self.trapped = true;
        self.stack_trace = self.stack_frames_at(pc, frame);
    }
}

fn program_offset(program_base: *const u64, program_len: usize, pc: *const u64) -> Option<usize> {
    if program_base.is_null() {
        return None;
    }
    let offset = unsafe { pc.offset_from(program_base) };
    (offset >= 0 && (offset as usize) < program_len).then_some(offset as usize)
}

/// The value column of a powers-of-two table: `2^n` as a field element, for `n` in `0..len`.
///
/// Shared by the VM's witness generation, AD, and verifier table fills. Two more fills build the
/// same column independently and must agree at every row or the backends disagree about the
/// table's contents: `hlssa_to_llssa::emit_pow2_ad_init_body` carries this same accumulator through
/// the loop it generates, and `hlssa_to_r1cs`'s `Table::Pow2` arm exponentiates instead.
pub(crate) fn pow2_rows<F: mavros_artifacts::MavrosField>(
    len: usize,
) -> impl Iterator<Item = F> + Clone {
    let mut acc = F::ONE;
    (0..len).map(move |_| {
        let row = acc;
        acc += acc;
        row
    })
}

/// Whether the little-endian integer `limbs` is below `2^max_bits`.
fn limbs_fit_bits(limbs: &[u64], max_bits: usize) -> bool {
    limbs.iter().enumerate().all(|(index, &limb)| {
        let low = index * 64;
        if max_bits >= low + 64 {
            true
        } else if max_bits <= low {
            limb == 0
        } else {
            limb >> (max_bits - low) == 0
        }
    })
}

/// The row `key` addresses in a table of `length` entries, or `None` when it
/// addresses no row at all.
///
/// A lookup argument proves membership by bumping the multiplicity of the row
/// it landed on, so a key outside `0..length` is not a wider index must have
/// the caller trap. Rejecting on the high limbs matters as much as the bound as
/// the bump is addressed by the low limb alone, so a key just under the modulus
/// would otherwise truncate to an arbitrary `u64` and land outside the
/// multiplicities buffer entirely.
#[inline(always)]
fn table_row_index<F: mavros_artifacts::MavrosField>(key: F, length: usize) -> Option<u64> {
    let limbs = key.to_canonical_limbs();
    let (low, high) = limbs.as_ref().split_first().expect("a field has limbs");
    (high.iter().all(|limb| *limb == 0) && *low < length as u64).then_some(*low)
}

/// Emit a forward key-value lookup: bump multiplicity and write 2 lookup tape entries.
///
/// Returns `false`, having written nothing, when an active lookup's `key` is not
/// a row of the table; the caller must trap. An inactive lookup (`flag_u64 == 0`)
/// bumps no multiplicity and so is always emittable — a guarded-off lookup must
/// not be able to fail.
#[must_use]
unsafe fn forward_kv_lookup_emit<F: mavros_artifacts::MavrosField>(
    table_idx: usize,
    key: F,
    result: F,
    flag_u64: u64,
    vm: &mut VM,
) -> bool {
    let table_info = &vm.tables[table_idx];

    let key_row = if flag_u64 != 0 {
        match table_row_index(key, table_info.length) {
            Some(row) => Some(row),
            None => return false,
        }
    } else {
        None
    };

    let tapes = unsafe { &mut vm.data.as_forward };

    // Entry 1 (x-constraint): table_id, result_value, 0
    unsafe {
        *tapes.lookups_a.cell0() = table_idx as u64;
        *tapes.lookups_b.slot::<F>() = result;
        *tapes.lookups_c.cell0() = 0;
        tapes.lookups_a.advance::<F>(1);
        tapes.lookups_b.advance::<F>(1);
        tapes.lookups_c.advance::<F>(1);
    }

    // Entry 2 (y-constraint): table_id, key, flag
    unsafe {
        *tapes.lookups_a.cell0() = table_idx as u64;
        if let Some(key_u64) = key_row {
            *table_info
                .multiplicities_wit
                .at::<F>(key_u64 as usize)
                .cast::<u64>() += flag_u64;
            *tapes.lookups_b.cell0() = key_u64;
        } else {
            *tapes.lookups_b.slot::<F>() = key;
        }
        *tapes.lookups_c.cell0() = flag_u64;
        tapes.lookups_a.advance::<F>(1);
        tapes.lookups_b.advance::<F>(1);
        tapes.lookups_c.advance::<F>(1);
    }

    true
}

/// Registers a rangecheck, spread or powers-of-two table for AD and emits the bumps of its rows in
/// every LogUp repetition: one folded row `y · (α - i + β·valueᵢ) = mᵢ` per entry, then the sum
/// row `Σ y · 1 = Σ lookups`. A rangecheck table has no value column, so no `β` term. Returns the
/// table's index in `vm.tables`.
unsafe fn ad_constant_table<F: mavros_artifacts::MavrosField>(
    kind: TableKind,
    length: usize,
    values: impl Iterator<Item = F> + Clone,
    vm: &mut VM,
) -> usize {
    let (constraints, witnesses, multiplicities, strides) = unsafe {
        let ad = &mut vm.data.as_ad;
        let offsets = (
            ad.current_cnst_tables_off,
            ad.current_wit_tables_off,
            ad.current_wit_multiplicities_off,
            ad.logup,
        );
        // One constraint per entry and the sum constraint; one witness per entry.
        ad.current_wit_multiplicities_off += length;
        ad.current_wit_tables_off += length;
        ad.current_cnst_tables_off += length + 1;
        offsets
    };
    let table_idx = vm.tables.len();
    vm.tables.push(TableInfo {
        multiplicities_wit: Tape::NONE,
        kind,
        length,
        elem_inverses_witness_section_offset: witnesses,
        elem_inverses_constraint_section_offset: constraints,
    });

    for repetition in 0..strides.repetitions {
        let constraints = constraints + repetition * strides.constraint_tables;
        let witnesses = witnesses + repetition * strides.witness_tables;
        unsafe {
            let ad = &mut vm.data.as_ad;
            let alpha = ad.alpha(repetition);
            let beta = (kind != TableKind::RangeCheck).then(|| ad.beta(repetition));
            let sum_coeff = *ad.ad_coeffs.at::<F>(constraints + length);
            for (i, value) in values.clone().enumerate() {
                //   A = (y), B = (α) + (w0, -i) + (β, valueᵢ), C = (m)
                let coeff = *ad.ad_coeffs.at::<F>(constraints + i);
                // y sits in A of its own row and of the sum row.
                *ad.out_da.at::<F>(witnesses + i) += coeff + sum_coeff;
                *ad.out_db.at::<F>(alpha) += coeff;
                *ad.out_db.slot::<F>() -= coeff * F::from(i as u64);
                if let Some(beta) = beta {
                    *ad.out_db.at::<F>(beta) += coeff * value;
                }
                *ad.out_dc.at::<F>(multiplicities + i) += coeff;
            }
            // The sum row's B is the constant one.
            *ad.out_db.slot::<F>() += sum_coeff;
        }
    }
    table_idx
}

/// Emit AD bumps for a key-value lookup (x-constraint + y-constraint + sum), in every LogUp
/// repetition.
unsafe fn ad_kv_lookup_emit<F: mavros_artifacts::MavrosField>(
    table_idx: usize,
    key: BoxedValue,
    result: BoxedValue,
    flag: BoxedValue,
    vm: &mut VM,
) {
    let table_info = &vm.tables[table_idx];
    let cnst_off = table_info.elem_inverses_constraint_section_offset;
    let length = table_info.length;
    // Sum constraint sits past the table's per-entry constraints: spread and powers-of-two
    // tables fold each entry into one constraint, arrays use two. Rangecheck tables
    // are key-only and never reach this key-value lookup path.
    let sum_off = match table_info.kind {
        TableKind::Spread | TableKind::Pow2 => cnst_off + length,
        TableKind::Array => cnst_off + 2 * length,
        TableKind::RangeCheck => panic!("ad_kv_lookup_emit called on a rangecheck table"),
    };

    // Repetition 0's x and y rows and columns; the cursors move past them.
    let (cnst_lookup_off, wit_lookup_off, strides) = unsafe {
        let ad = &mut vm.data.as_ad;
        let offsets = (
            ad.current_cnst_lookups_off,
            ad.current_wit_lookups_off,
            ad.logup,
        );
        ad.current_cnst_lookups_off += 2;
        ad.current_wit_lookups_off += 2;
        offsets
    };

    for repetition in 0..strides.repetitions {
        let x_cnst_off = cnst_lookup_off + repetition * strides.constraint_lookups;
        let x_wit_off = wit_lookup_off + repetition * strides.witness_lookups;
        let (y_cnst_off, y_wit_off) = (x_cnst_off + 1, x_wit_off + 1);
        let alpha = unsafe { vm.data.as_ad.alpha(repetition) };
        let beta = unsafe { vm.data.as_ad.beta(repetition) };
        let (x_coeff, y_coeff, inv_sum_coeff) = unsafe {
            let coeffs = vm.data.as_ad.ad_coeffs;
            (
                *coeffs.at::<F>(x_cnst_off),
                *coeffs.at::<F>(y_cnst_off),
                *coeffs.at::<F>(sum_off + repetition * strides.constraint_tables),
            )
        };

        // x-constraint: beta * result + x_lookup = 0
        unsafe {
            *vm.data.as_ad.out_da.at::<F>(beta) += x_coeff;
        }
        result.bump_db(x_coeff, vm);
        unsafe {
            *vm.data.as_ad.out_dc.at::<F>(x_wit_off) -= x_coeff;
        }

        // y-constraint: y * (alpha - x_lookup - key) = flag
        unsafe {
            *vm.data.as_ad.out_da.at::<F>(y_wit_off) += y_coeff;
            *vm.data.as_ad.out_db.at::<F>(alpha) += y_coeff;
            *vm.data.as_ad.out_db.at::<F>(x_wit_off) -= y_coeff;
        }
        key.bump_db(-y_coeff, vm);
        flag.bump_dc(y_coeff, vm);

        // Sum constraint
        unsafe {
            *vm.data.as_ad.out_dc.at::<F>(y_wit_off) += inv_sum_coeff;
        }
    }
}

/// The VM's opcode set.
///
/// An integer frame cell holds a value masked to its declared width, with no signedness: an
/// `i8 -1` and a `u8 255` are both the cell `0xFF`. As a result:
///
/// - **The opcode name gives the reading.** Where the signed and unsigned answers differ there are
///   two opcodes (`udiv_int`/`sdiv_int`, `urem_int`/`srem_int`, `ult_int`/`slt_int` and
///   `ushr_int`/`ashr_int`), and elsewhere there is one. HLSSA's signed and unsigned `Add`, `Sub`,
///   `Mul` and `Shl` differ only in which inputs they reject, and guard IR emitted before codegen
///   checks for those.
/// - **The suffix gives the lane.** `_int` uses one 64-bit cell (widths 1 to 64), `_int128` two
///   (65 to 128), `_intn` `ceil(bits/64)` (wider), and `_field` the field's storage cells. Each
///   field opcode has one copy per field, prefixed with the field's name (e.g. `bn254_add_field`).
/// - **`bits` is the operand width**, and never marks signedness. An opcode takes it for one of two
///   reasons:
///   - _Semantic_: to mask a result that can exceed the width (`add_int`, `sub_int`, `mul_int`,
///     `shl_int` and `not_int`), to reduce a shift amount, or to find the sign bit (`sdiv_int`,
///     `srem_int`, `slt_int` and `ashr_int`). The opcodes that are correct on operands held to
///     their width (`and_int`, `or_int`, `xor_int`, `eq_int`, `ult_int`, `udiv_int`, `urem_int` and
///     their `_int128` forms) take no width.
///   - _Structural_: a wide operand spans the number of cells its width gives, so `and_intn` takes
///     a width only to find its operands' cells.
///
///   The spread opcodes are the exception. Their `bits` is the number of bits read, which can be
///   fewer than the operand holds. The operand is one cell, or has a width given by a separate
///   immediate (`spread_intn` and `unspread_intn`).
#[interpreter(fields(bn254 = Bn254, goldilocks = Goldilocks, bls12_381 = Bls12_381))]
mod def {
    #[raw_opcode]
    fn jmp(pc: *const u64, frame: Frame, vm: &mut VM, target: JumpTarget) -> (*const u64, Frame) {
        let pc = unsafe { pc.offset(target.0) };
        (pc, frame)
    }

    #[raw_opcode]
    fn jmp_if(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] cond: u64,
        if_t: JumpTarget,
        if_f: JumpTarget,
    ) -> (*const u64, Frame) {
        let target = if cond != 0 { if_t } else { if_f };
        let pc = unsafe { pc.offset(target.0) };
        (pc, frame)
    }

    #[raw_opcode]
    fn call(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        func: JumpTarget,
        args: &[(usize, FramePosition)],
        ret: FramePosition,
    ) -> (*const u64, Frame) {
        let func_pc = unsafe { pc.offset(func.0) };
        let func_frame_size = unsafe { *func_pc.offset(-1) };
        let new_frame = Frame::push(func_frame_size, frame, vm);
        let ret_data_ptr = unsafe { frame.data.add(ret.0) };
        let ret_pc = unsafe { pc.offset(4 + 2 * args.len() as isize) };

        unsafe {
            *new_frame.data = ret_data_ptr as u64;
            *new_frame.data.offset(1) = ret_pc as u64;
        };

        let mut current_child = unsafe { new_frame.data.offset(2) };

        for (arg_size, arg_pos) in args {
            unsafe { frame.write_to(current_child, arg_pos.0 as isize, *arg_size) };
            current_child = unsafe { current_child.add(*arg_size) };
        }

        (func_pc, new_frame)
    }

    #[raw_opcode]
    fn ret(_pc: *const u64, frame: Frame, vm: &mut VM) -> (*const u64, Frame) {
        let ret_address = unsafe { *frame.data.offset(1) } as *mut u64;
        let new_frame = frame.pop(vm);
        if new_frame.data.is_null() {
            // Halt: returning a null pc tells `dispatch` to stop.
            return (std::ptr::null(), new_frame);
        }
        (ret_address, new_frame)
    }

    /// Halts execution and marks the VM as trapped. The interpreter analogue
    /// of the WASM target's `unreachable`: assertions, range checks and indexed
    /// accesses delegate here when their checks fail.
    #[raw_opcode]
    fn trap(pc: *const u64, frame: Frame, vm: &mut VM) -> (*const u64, Frame) {
        vm.capture_trap(pc, frame);
        (std::ptr::null(), frame)
    }

    /// Attach a diagnostic without adding a message operand to the serialized trap opcode.
    #[cold]
    fn trap_with_message(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        message: String,
    ) -> (*const u64, Frame) {
        vm.trap_message = Some(message);
        trap(pc, frame, vm)
    }

    /// Returns the first cell of a blob element of `width` at cell `offset`,
    /// or `None` if the element would not fit in `len`.
    fn check_element_offset(offset: u64, width: usize, len: usize) -> Option<usize> {
        let offset = usize::try_from(offset).ok()?;
        (width <= len && offset <= len - width).then_some(offset)
    }

    #[raw_opcode]
    #[field_opcode]
    fn r1c<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] a: F,
        #[frame] b: F,
        #[frame] c: F,
    ) -> (*const u64, Frame) {
        let tapes = unsafe { &mut vm.data.as_forward };
        unsafe {
            *tapes.out_a.slot::<F>() = a;
            *tapes.out_b.slot::<F>() = b;
            *tapes.out_c.slot::<F>() = c;
            tapes.out_a.advance::<F>(1);
            tapes.out_b.advance::<F>(1);
            tapes.out_c.advance::<F>(1);
        }
        let pc = unsafe { pc.offset(4) };
        (pc, frame)
    }

    #[raw_opcode]
    #[field_opcode]
    fn write_witness<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] val: F,
    ) -> (*const u64, Frame) {
        let tapes = unsafe { &mut vm.data.as_forward };
        unsafe {
            *tapes.algebraic_witness.slot::<F>() = val;
            tapes.algebraic_witness.advance::<F>(1);
        };
        let pc = unsafe { pc.offset(2) };
        (pc, frame)
    }

    /// Set aside the entry region's witness columns `0..count`.
    #[opcode]
    #[field_opcode]
    fn reserve_entry_columns<F: mavros_artifacts::MavrosField>(count: usize, vm: &mut VM) {
        let tapes = unsafe { &mut vm.data.as_forward };
        tapes.algebraic_witness = Tape::of(unsafe { tapes.algebraic_witness_base.at::<F>(count) });
    }

    /// Writes `val` to a specified `column`.
    /// Only used to write witnesses in the entry region.
    #[opcode]
    #[field_opcode]
    fn write_witness_at<F: mavros_artifacts::MavrosField>(
        #[frame] val: F,
        #[frame] column: u64,
        vm: &mut VM,
    ) {
        let tapes = unsafe { &mut vm.data.as_forward };
        unsafe {
            *tapes.algebraic_witness_base.at::<F>(column as usize) = val;
        }
    }

    #[opcode]
    fn nop() {}

    #[opcode]
    fn mov_const(#[out] res: *mut u64, val: u64) {
        unsafe {
            *res = val;
        }
    }

    #[opcode]
    fn mov_frame(frame: Frame, target: FramePosition, source: FramePosition, size: usize) {
        frame.memcpy(target.0 as isize, source.0 as isize, size);
    }

    #[opcode]
    fn write_ptr(
        frame: Frame,
        #[frame] ptr: *mut u64,
        offset: isize,
        src: FramePosition,
        size: usize,
    ) {
        let ptr = unsafe { ptr.offset(offset) };
        unsafe { frame.write_to(ptr, src.0 as isize, size) };
    }

    #[opcode]
    fn add_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_add(a, b, bits);
        }
    }

    #[opcode]
    fn sub_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_sub(a, b, bits);
        }
    }

    #[opcode]
    fn mul_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_mul(a, b, bits);
        }
    }

    #[opcode]
    fn add_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_add(a, b, bits) };
    }

    #[opcode]
    fn sub_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_sub(a, b, bits) };
    }

    #[opcode]
    fn mul_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_mul(a, b, bits) };
    }

    /// Divide, reading both cells as unsigned. Total.
    #[opcode]
    fn udiv_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = cell_udiv(a, b);
        }
    }

    /// Remainder, reading both cells as unsigned. Total.
    #[opcode]
    fn urem_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = cell_urem(a, b);
        }
    }

    /// Divide, reading both cells as two's complement.
    ///
    /// Truncates toward zero, so the quotient's sign is the operands' xor. Total.
    #[opcode]
    fn sdiv_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_sdiv(a, b, bits);
        }
    }

    /// Remainder, reading both cells as two's complement.
    ///
    /// Takes the dividend's sign, which is what truncation toward zero implies. Total.
    #[opcode]
    fn srem_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_srem(a, b, bits);
        }
    }

    #[opcode]
    fn udiv_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe { *res = a.unsigned_div(b) };
    }

    #[opcode]
    fn urem_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe { *res = a.unsigned_rem(b) };
    }

    /// Divide, reading both pairs as `bits`-wide two's complement. Total.
    #[opcode]
    fn sdiv_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = a.signed_div(b, bits) };
    }

    /// Remainder, reading both pairs as `bits`-wide two's complement. Total.
    #[opcode]
    fn srem_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = a.signed_rem(b, bits) };
    }

    #[opcode]
    fn and_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = cell_and(a, b);
        }
    }

    #[opcode]
    fn or_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = cell_or(a, b);
        }
    }

    #[opcode]
    fn xor_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = cell_xor(a, b);
        }
    }

    #[opcode]
    fn and_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe { *res = a & b };
    }

    #[opcode]
    fn or_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe { *res = a | b };
    }

    #[opcode]
    fn xor_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe { *res = a ^ b };
    }

    /// Left shift, wrapping at the operand width.
    ///
    /// Both readings shift the pattern alike, so there is no signed form; `SShl`'s extra rejection
    /// of a negative amount is guard IR (`shift_guard::emit_invalid_shift_cond`).
    #[opcode]
    fn shl_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_shl(a, b, bits);
        }
    }

    /// Logical right shift: zero-fill, the lowering for an unsigned `>>`.
    ///
    /// Takes `bits` only to mask the amount — the result of a zero-filling shift on an
    /// already-masked operand cannot exceed the width, so there is nothing to re-mask. `ashr_int`
    /// below needs `bits` for a second reason as well: to find the sign bit.
    #[opcode]
    fn ushr_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_ushr(a, b, bits);
        }
    }

    /// Arithmetic right shift: the lowering for a signed `>>`.
    ///
    /// The masked cell is sign-extended to `i64` (`signed_cell`), shifted and re-masked. The count
    /// is reduced modulo `bits`, as `llssa_to_llvm::reduce_shift_count` does, so an over-shift
    /// neither splits the backends nor panics.
    #[opcode]
    fn ashr_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = cell_ashr(a, b, bits);
        }
    }

    /// Left shift in the 128-bit lane.
    ///
    /// The amount is reduced modulo the width by [`shift_amount_128`].
    #[opcode]
    fn shl_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_shl(a, b, bits) };
    }

    /// Logical right shift in the 128-bit lane; zero-fill, its amount reduced as `shl_int128`'s is.
    #[opcode]
    fn ushr_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_ushr(a, b, bits) };
    }

    /// Arithmetic right shift in the 128-bit lane; sign-fill, its amount reduced as `shl_int128`'s
    /// is.
    #[opcode]
    fn ashr_int128(#[out] res: *mut Int128, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe { *res = double_ashr(a, b, bits) };
    }

    /// Bitwise complement, re-masked to the operand width.
    ///
    /// `!a` sets the host bits above the width, which would break the masked-cell invariant; the
    /// mask also matches `lattice::eval_not` and LLVM's exact-width `not`. Only pure complements
    /// reach this: `LowerWitnessBitwiseOps::lower_not` rewrites witnessed ones.
    #[opcode]
    fn not_int(#[out] res: *mut u64, #[frame] a: u64, bits: u64) {
        unsafe {
            *res = cell_complement(a, bits);
        }
    }

    /// Bitwise complement of a double-lane cell pair, re-masked to the operand width, as `not_int`
    /// is. At 128 bits the mask is a no-op, so `the_complement_opcode_agrees_with_the_model` sweeps
    /// narrower widths too.
    #[opcode]
    fn not_int128(#[out] res: *mut Int128, #[frame] a: Int128, bits: u64) {
        unsafe { *res = double_complement(a, bits) };
    }

    #[opcode]
    fn eq_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = (a == b) as u64;
        }
    }

    #[opcode]
    fn ult_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64) {
        unsafe {
            *res = (a < b) as u64;
        }
    }

    #[opcode]
    fn eq_int128(#[out] res: *mut u64, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe {
            *res = (a == b) as u64;
        }
    }

    #[opcode]
    #[field_opcode]
    fn eq_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut u64,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = (a == b) as u64;
        }
    }

    /// Order two field elements by their canonical integer representative.
    ///
    /// No `u`/`s` prefix, unlike `ult_int`: a field element has no two's-complement reading, so
    /// there is no second ordering for this one to be distinguished from. `hlssa_to_llssa` says
    /// the same thing by making an `SLt` over a `Field` an ICE rather than a lowering.
    #[opcode]
    #[field_opcode]
    fn lt_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut u64,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = (a.canonical_cmp(b) == std::cmp::Ordering::Less) as u64;
        }
    }

    #[opcode]
    fn ult_int128(#[out] res: *mut u64, #[frame] a: Int128, #[frame] b: Int128) {
        unsafe {
            *res = a.unsigned_lt(b) as u64;
        }
    }

    #[opcode]
    fn slt_int(#[out] res: *mut u64, #[frame] a: u64, #[frame] b: u64, bits: u64) {
        unsafe {
            *res = (signed_cell(a, bits) < signed_cell(b, bits)) as u64;
        }
    }

    #[opcode]
    fn slt_int128(#[out] res: *mut u64, #[frame] a: Int128, #[frame] b: Int128, bits: u64) {
        unsafe {
            *res = a.signed_lt(b, bits) as u64;
        }
    }

    #[opcode]
    fn truncate_int(#[out] res: *mut u64, #[frame] a: u64, to_bits: u64) {
        unsafe {
            let mask = cell_mask(to_bits);
            *res = a & mask;
        }
    }

    #[opcode]
    fn truncate_int128(#[out] res: *mut Int128, #[frame] a: Int128, to_bits: u64) {
        unsafe { *res = a.truncate(to_bits) };
    }

    // THE WIDE LANE
    // --------------------------------------------------------------------------------------
    //
    // One opcode per operation on a value of `ceil(bits/64)` frame cells, each body a call into
    // [`int_limbs`]. As in the narrow lanes, every operand is one frame position; the width
    // immediate says how many cells it covers.
    //
    // That is why nearly every opcode here takes a width that the narrow lanes' opcodes do not
    // (the _structural_ reason in the opcode set's doc), and why `and_intn` takes a width its body
    // never reads.

    #[opcode]
    fn add_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::add(res, a, b, bits);
    }

    #[opcode]
    fn sub_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::sub(res, a, b, bits);
    }

    #[opcode]
    fn mul_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::mul(res, a, b, bits);
    }

    /// Divide, reading both operands as unsigned. Total, as the narrow lane's `cell_udiv` is.
    ///
    /// The scratch buffer takes the remainder the long division produces anyway.
    #[opcode]
    fn udiv_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        let mut discarded = vec![0u64; res.len()];
        int_limbs::udivrem(res, &mut discarded, a, b, bits);
    }

    /// Remainder, reading both operands as unsigned. Total, as [`udiv_intn`] is.
    #[opcode]
    fn urem_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        let mut discarded = vec![0u64; res.len()];
        int_limbs::udivrem(&mut discarded, res, a, b, bits);
    }

    /// Divide, reading both operands as two's complement. Total, as [`udiv_intn`] is.
    #[opcode]
    fn sdiv_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        let mut discarded = vec![0u64; res.len()];
        int_limbs::sdivrem(res, &mut discarded, a, b, bits);
    }

    /// Remainder, reading both operands as two's complement. Total, as [`udiv_intn`] is.
    #[opcode]
    fn srem_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        let mut discarded = vec![0u64; res.len()];
        int_limbs::sdivrem(&mut discarded, res, a, b, bits);
    }

    #[opcode]
    fn and_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::and(res, a, b);
    }

    #[opcode]
    fn or_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::or(res, a, b);
    }

    #[opcode]
    fn xor_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::xor(res, a, b);
    }

    #[opcode]
    fn not_intn(bits: u64, #[frame_slice(bits)] res: &mut [u64], #[frame_slice(bits)] a: &[u64]) {
        int_limbs::not(res, a, bits);
    }

    /// Left shift, wrapping at the operand width, with the amount reduced modulo that width. The
    /// amount has the operand's width, as in the narrow lanes.
    #[opcode]
    fn shl_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::shl_by(res, a, int_limbs::shift_amount(b, bits), bits);
    }

    /// Logical right shift: zero-fill, the lowering for an unsigned `>>`.
    #[opcode]
    fn ushr_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::ushr_by(res, a, int_limbs::shift_amount(b, bits), bits);
    }

    /// Arithmetic right shift: sign-fill, the lowering for a signed `>>`.
    #[opcode]
    fn ashr_intn(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        int_limbs::ashr_by(res, a, int_limbs::shift_amount(b, bits), bits);
    }

    #[opcode]
    fn eq_intn(
        bits: u64,
        #[out] res: *mut u64,
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        unsafe {
            *res = u64::from(int_limbs::eq(a, b));
        }
    }

    #[opcode]
    fn ult_intn(
        bits: u64,
        #[out] res: *mut u64,
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        unsafe {
            *res = u64::from(int_limbs::ult(a, b));
        }
    }

    #[opcode]
    fn slt_intn(
        bits: u64,
        #[out] res: *mut u64,
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) {
        unsafe {
            *res = u64::from(int_limbs::slt(a, b, bits));
        }
    }

    /// Move a value between two integer widths, zero-filling above the source.
    ///
    /// One opcode for both directions: narrowing keeps the low `to_bits` bits and widening fills
    /// with the source's unsigned high bits, which are zero. There is no sign-extending form
    /// because bytecode never sees an `SExt`.
    #[opcode]
    fn cast_intn(
        from_bits: u64,
        to_bits: u64,
        #[frame_slice(to_bits)] res: &mut [u64],
        #[frame_slice(from_bits)] a: &[u64],
    ) {
        int_limbs::zero_extend(res, a, from_bits, to_bits);
    }

    #[opcode]
    #[field_opcode]
    fn add_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = a + b;
        }
    }

    #[opcode]
    #[field_opcode]
    fn sub_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = a - b;
        }
    }

    /// `a / b`, and `0` for `b = 0`.
    #[opcode]
    #[field_opcode]
    #[inline(never)]
    fn div_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = b.inverse().map_or(F::ZERO, |inverse| a * inverse);
        }
    }

    #[opcode]
    #[field_opcode]
    fn mul_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] a: F,
        #[frame] b: F,
    ) {
        unsafe {
            *res = a * b;
        }
    }

    #[opcode]
    #[field_opcode]
    fn cast_field_to_int<F: mavros_artifacts::MavrosField>(#[out] res: *mut u64, #[frame] a: F) {
        unsafe {
            *res = a.to_canonical_limbs().as_ref()[0];
        }
    }

    /// The low 128 bits of `a`'s integer; a one-limb field's high half is 0.
    #[opcode]
    #[field_opcode]
    fn cast_field_to_int128<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut Int128,
        #[frame] a: F,
    ) {
        let limbs = a.to_canonical_limbs();
        let limbs = limbs.as_ref();
        unsafe {
            *res = Int128 {
                lo: limbs[0],
                hi: limbs.get(1).copied().unwrap_or(0),
            }
        };
    }

    #[opcode]
    #[field_opcode]
    fn cast_int_to_field<F: mavros_artifacts::MavrosField>(#[out] res: *mut F, #[frame] a: u64) {
        unsafe {
            *res = F::from(a);
        }
    }

    #[opcode]
    #[field_opcode]
    fn cast_int128_to_field<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] a: Int128,
    ) {
        unsafe {
            *res = F::from(a.to_u128());
        }
    }

    /// The element's canonical limbs, read as a `bits`-wide integer.
    ///
    /// Total at every width: a wider target is zero-filled and a narrower one keeps the low `bits`,
    /// the truncating reading `docs/int-semantics.md` gives the `Field -> uN` cast. Unlike the
    /// cell-lane version it masks the result's top cell, because it is given the width.
    #[opcode]
    #[field_opcode]
    fn cast_field_to_intn<F: mavros_artifacts::MavrosField>(
        bits: u64,
        #[frame_slice(bits)] res: &mut [u64],
        #[frame] a: F,
    ) {
        let limbs = a.to_canonical_limbs();
        int_limbs::zero_extend(res, limbs.as_ref(), (F::CANONICAL_LIMBS * 64) as u64, bits);
    }

    /// A `bits`-wide integer moved into a field element: its unsigned reading reduced modulo the
    /// modulus.
    #[opcode]
    #[field_opcode]
    fn cast_intn_to_field<F: mavros_artifacts::MavrosField>(
        bits: u64,
        #[out] res: *mut F,
        #[frame_slice(bits)] a: &[u64],
    ) {
        // A value below the modulus is its element; any other reduces by Horner over the cells,
        // from the top.
        let reduced = F::try_from_canonical_limbs(a).unwrap_or_else(|| {
            let base = F::from(1u128 << 64);
            a.iter()
                .rev()
                .fold(F::ZERO, |acc, &cell| acc * base + F::from(cell))
        });
        unsafe {
            *res = reduced;
        }
    }

    #[opcode]
    fn array_alloc(
        #[out] res: *mut BoxedValue,
        stride: usize,
        meta: BoxedLayout,
        items: &[FramePosition],
        frame: Frame,
        vm: &mut VM,
    ) {
        let array = BoxedValue::alloc(meta, vm);
        // println!(
        //     "array_alloc: size={} stride={} has_ptr_elems={} @ {:?}",
        //     meta.size(),
        //     stride,
        //     meta.ptr_elems(),
        //     array.0
        // );
        for (i, item) in items.iter().enumerate() {
            let tgt = array.array_idx(i, stride);
            unsafe {
                frame.write_to(tgt, item.0 as isize, stride);
            }
        }
        // println!(
        //     "array_alloc: array={:?} stride={} size={} storage_size={}",
        //     array.0,
        //     stride,
        //     array.layout().array_size(),
        //     array.layout().underlying_array_size()
        // );
        unsafe {
            *res = array;
        }
    }

    #[opcode]
    fn array_alloc_from_frame(
        #[out] res: *mut BoxedValue,
        stride: usize,
        meta: BoxedLayout,
        count: usize,
        source: FramePosition,
        frame: Frame,
        vm: &mut VM,
    ) {
        let array = BoxedValue::alloc(meta, vm);
        unsafe {
            frame.write_to(array.data(), source.0 as isize, count * stride);
            *res = array;
        }
    }

    #[opcode]
    fn array_alloc_repeated(
        #[out] res: *mut BoxedValue,
        stride: usize,
        meta: BoxedLayout,
        count: usize,
        item: FramePosition,
        frame: Frame,
        vm: &mut VM,
    ) {
        let array = BoxedValue::alloc(meta, vm);
        for i in 0..count {
            let tgt = array.array_idx(i, stride);
            unsafe {
                frame.write_to(tgt, item.0 as isize, stride);
            }
        }
        unsafe {
            *res = array;
        }
    }

    #[opcode]
    fn ref_alloc(#[out] res: *mut BoxedValue, meta: BoxedLayout, vm: &mut VM) {
        let cell = BoxedValue::alloc(meta, vm);
        unsafe {
            ptr::write_bytes(cell.data(), 0, meta.ref_cell_elem_size());
            *res = cell;
        }
    }

    #[opcode]
    #[inline(never)]
    fn ref_store(
        #[frame] cell: BoxedValue,
        source: FramePosition,
        stride: usize,
        elem_rc: usize,
        frame: Frame,
        vm: &mut VM,
    ) {
        if elem_rc != 0 {
            let old = unsafe { *(cell.data() as *mut BoxedValue) };
            if !old.0.is_null() {
                old.dec_rc(vm);
            }
        }
        unsafe {
            frame.write_to(cell.data(), source.0 as isize, stride);
        }
    }

    #[opcode]
    fn ref_load(#[out] res: *mut u64, #[frame] cell: BoxedValue, stride: usize) {
        unsafe {
            ptr::copy_nonoverlapping(cell.data(), res, stride);
        }
    }

    /// Raw so an invalid index can halt dispatch instead of advancing to the next instruction.
    #[raw_opcode]
    fn array_get(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[out] res: *mut u64,
        #[frame] array: BoxedValue,
        #[frame] index: u64,
        stride: usize,
    ) -> (*const u64, Frame) {
        // Check the element index before multiplying by stride: a large index can wrap.
        let len = array.array_len(stride);
        if index as usize >= len {
            return trap_with_message(
                pc,
                frame,
                vm,
                format!("array_get: index {index} out of bounds for array of length {len}"),
            );
        }
        let src = array.array_idx(index as usize, stride);
        unsafe {
            ptr::copy_nonoverlapping(src, res, stride);
        }
        (unsafe { pc.offset(5) }, frame)
    }

    /// Read an element out of a blob: a raw sequence of `len` elements of
    /// `stride` cells each, stored inline in the frame starting at `source`.
    /// Raw so a failed bounds check can halt dispatch before accessing the frame.
    #[raw_opcode]
    fn blob_get(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[out] res: *mut u64,
        source: FramePosition,
        #[frame] index: u64,
        stride: usize,
        len: usize,
    ) -> (*const u64, Frame) {
        assert!(stride > 0, "blob element stride must be nonzero");
        if index as usize >= len {
            return trap_with_message(
                pc,
                frame,
                vm,
                format!("blob_get: index {index} out of bounds for blob of length {len}"),
            );
        }
        unsafe {
            frame.write_to(res, (source.0 + (index as usize) * stride) as isize, stride);
        }
        (unsafe { pc.offset(6) }, frame)
    }

    /// Decode an `int(bits)` out of a blob of `len` cells, stored inline in the frame starting
    /// at `source`, from cell `offset`.
    ///
    /// Raw so a failed check can halt dispatch before accessing the frame.
    #[raw_opcode]
    fn blob_read_int(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[out] res: *mut u64,
        source: FramePosition,
        #[frame] offset: u64,
        bits: usize,
        len: usize,
    ) -> (*const u64, Frame) {
        assert!(bits > 0, "a blob integer is at least one bit wide");
        let num_limbs = bits.div_ceil(64);
        let integer_start_idx = match check_element_offset(offset, num_limbs, len) {
            Some(start) => start,
            None => {
                return trap_with_message(
                    pc,
                    frame,
                    vm,
                    format!(
                        "blob_read: {num_limbs} cells at {offset} out of bounds for blob of {len}"
                    ),
                );
            }
        };
        let num_top_limb_bits = bits - 64 * (num_limbs - 1);
        let top_limb_value =
            unsafe { *frame.data.add(source.0 + integer_start_idx + num_limbs - 1) };
        if num_top_limb_bits < 64 && top_limb_value >> num_top_limb_bits != 0 {
            return trap_with_message(
                pc,
                frame,
                vm,
                format!("blob_read: the cells at {offset} hold no int{bits}"),
            );
        }
        unsafe {
            frame.write_to(res, (source.0 + integer_start_idx) as isize, num_limbs);
        }
        (unsafe { pc.offset(6) }, frame)
    }

    /// Decode a field element out of a blob of `len` cells, stored inline in the frame starting at
    /// `source`, from its storage cells at cell `offset`.
    #[raw_opcode]
    #[field_opcode]
    fn blob_read_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[out] res: *mut F,
        source: FramePosition,
        #[frame] offset: u64,
        len: usize,
    ) -> (*const u64, Frame) {
        let num_cells = F::STORAGE_CELLS;
        let start_idx = match check_element_offset(offset, num_cells, len) {
            Some(start) => start,
            None => {
                return trap_with_message(
                    pc,
                    frame,
                    vm,
                    format!(
                        "blob_read: {num_cells} cells at {offset} out of bounds for blob of {len}"
                    ),
                );
            }
        };
        let felt_cells =
            unsafe { std::slice::from_raw_parts(frame.data.add(source.0 + start_idx), num_cells) };
        match F::from_frame_cells_checked(felt_cells) {
            Some(element) => unsafe { *res = element },
            None => {
                return trap_with_message(
                    pc,
                    frame,
                    vm,
                    format!("blob_read: the cells at {offset} hold no field element"),
                );
            }
        }
        (unsafe { pc.offset(5) }, frame)
    }

    /// Raw so an invalid index can halt dispatch before copying or mutating the array.
    #[raw_opcode]
    #[inline(never)]
    fn array_set(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[out] res: *mut BoxedValue,
        #[frame] array: BoxedValue,
        #[frame] index: u64,
        source: FramePosition,
        stride: usize,
    ) -> (*const u64, Frame) {
        let len = array.array_len(stride);
        if index as usize >= len {
            return trap_with_message(
                pc,
                frame,
                vm,
                format!("array_set: index {index} out of bounds for array of length {len}"),
            );
        }
        let new_array = array.copy_if_reused(vm);
        let target = new_array.array_idx(index as usize, stride);
        if new_array.layout().data_type() == DataType::BoxedArray {
            if new_array.0 == array.0 {
                // if we're reusing the array, the old element needs to be garbage collected
                let old_elem = unsafe { *(target as *mut BoxedValue) };
                old_elem.dec_rc(vm);
            } else {
                // if we're not reusing the array, we need to bump RC of all _other_ elements,
                // because they're now aliased in the new array.
                for i in 0..new_array.layout().array_size() {
                    if i != index as usize {
                        let elem = unsafe { *(new_array.array_idx(i, stride) as *mut BoxedValue) };
                        elem.inc_rc(1);
                    }
                }
            }
        }
        unsafe {
            frame.write_to(target, source.0 as isize, stride);
            *res = new_array;
        }
        (unsafe { pc.offset(6) }, frame)
    }

    #[opcode]
    fn slice_len(#[out] res: *mut u64, #[frame] array: BoxedValue, stride: usize) {
        let len = array.array_len(stride);
        unsafe {
            *res = len as u64;
        }
    }

    #[opcode]
    fn slice_push(
        #[out] res: *mut BoxedValue,
        #[frame] slice: BoxedValue,
        stride: usize,
        is_push_front: usize,
        values: &[FramePosition],
        frame: Frame,
        vm: &mut VM,
    ) {
        let extra_space_needed = values.len() * stride;
        let new_array = slice.alloc_grown_slice(extra_space_needed, is_push_front, vm);
        let pushed_data_offset = if is_push_front != 0 {
            0
        } else {
            new_array.layout().array_size() - extra_space_needed
        };
        for (i, item) in values.iter().enumerate() {
            let tgt = unsafe { new_array.data().add(pushed_data_offset + i * stride) };
            unsafe {
                frame.write_to(tgt, item.0 as isize, stride);
            }
        }
        unsafe {
            *res = new_array;
        }
    }

    #[opcode]
    fn inc_rc(#[frame] array: BoxedValue, amount: u64) {
        // println!("inc_array_rc_intro");
        array.inc_rc(amount);
        // println!("inc_array_rc_outro");
    }

    #[opcode]
    #[inline(never)]
    fn dec_rc(#[frame] array: BoxedValue, vm: &mut VM) {
        // println!("dec_array_rc_intro");
        array.dec_rc(vm);
        // println!("dec_array_rc_outro");
    }

    #[opcode]
    #[field_opcode]
    fn bump_da<F: mavros_artifacts::MavrosField>(
        #[frame] v: BoxedValue,
        #[frame] coeff: F,
        vm: &mut VM,
    ) {
        v.bump_da(coeff, vm);
    }

    #[opcode]
    #[field_opcode]
    fn bump_db<F: mavros_artifacts::MavrosField>(
        #[frame] v: BoxedValue,
        #[frame] coeff: F,
        vm: &mut VM,
    ) {
        v.bump_db(coeff, vm);
    }

    #[opcode]
    #[field_opcode]
    fn bump_dc<F: mavros_artifacts::MavrosField>(
        #[frame] v: BoxedValue,
        #[frame] coeff: F,
        vm: &mut VM,
    ) {
        v.bump_dc(coeff, vm);
    }

    #[opcode]
    #[field_opcode]
    fn next_d_coeff<F: mavros_artifacts::MavrosField>(#[out] v: *mut F, vm: &mut VM) {
        unsafe {
            *v = *vm
                .data
                .as_ad
                .ad_coeffs
                .at::<F>(vm.data.as_ad.current_cnst_off);
            vm.data.as_ad.current_cnst_off += 1;
        };
    }

    #[opcode]
    fn fresh_witness(#[out] res: *mut BoxedValue, vm: &mut VM) {
        let index = unsafe { vm.data.as_ad.current_wit_off as u64 };
        unsafe { vm.data.as_ad.current_wit_off += 1 };
        ad_witness_at(res, index, vm);
    }

    /// The AD form of `reserve_entry_columns`.
    #[opcode]
    fn ad_reserve_entry_columns(count: usize, vm: &mut VM) {
        vm.data.as_ad.current_wit_off = count;
    }

    /// The AD form of `write_witness_at`.
    #[opcode]
    fn fresh_witness_at(#[out] res: *mut BoxedValue, #[frame] column: u64, vm: &mut VM) {
        ad_witness_at(res, column, vm);
    }

    fn ad_witness_at(res: *mut BoxedValue, index: u64, vm: &mut VM) {
        let val = BoxedValue::alloc(BoxedLayout::ad_witness(), vm);
        let d = val.as_ad_witness();
        unsafe {
            (*d).index = index;
            *res = val;
        }
    }

    #[opcode]
    #[field_opcode]
    fn pure_to_witness_ref<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut BoxedValue,
        #[frame] v: F,
        vm: &mut VM,
    ) {
        let val = BoxedValue::alloc(BoxedLayout::ad_const::<F>(), vm);
        let d = val.as_ad_const::<F>();
        unsafe {
            (*d).value = v;
            *res = val;
        }
    }

    #[opcode]
    #[field_opcode]
    fn mul_const<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut BoxedValue,
        #[frame] coeff: F,
        #[frame] v: BoxedValue,
        vm: &mut VM,
    ) {
        let val = BoxedValue::alloc(BoxedLayout::mul_const::<F>(), vm);
        let d = val.as_mul_const::<F>();
        unsafe {
            (*d).coeff = coeff;
            (*d).value = v;
            (*d).da = F::ZERO;
            (*d).db = F::ZERO;
            (*d).dc = F::ZERO;
            *res = val;
        }
    }

    #[opcode]
    #[field_opcode]
    fn add_boxed<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut BoxedValue,
        #[frame] a: BoxedValue,
        #[frame] b: BoxedValue,
        vm: &mut VM,
    ) {
        let val = BoxedValue::alloc(BoxedLayout::ad_sum::<F>(), vm);
        let d = val.as_ad_sum::<F>();
        unsafe {
            (*d).a = a;
            (*d).b = b;
            (*d).da = F::ZERO;
            (*d).db = F::ZERO;
            (*d).dc = F::ZERO;
            *res = val;
        }
    }

    #[raw_opcode]
    fn assert_eq_int(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] a: u64,
        #[frame] b: u64,
    ) -> (*const u64, Frame) {
        if a != b {
            return trap(pc, frame, vm);
        }
        (unsafe { pc.offset(3) }, frame)
    }

    #[raw_opcode]
    fn assert_eq_int128(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] a: Int128,
        #[frame] b: Int128,
    ) -> (*const u64, Frame) {
        if a != b {
            return trap(pc, frame, vm);
        }
        (unsafe { pc.offset(3) }, frame)
    }

    /// Assert two wide integers are equal, trapping if they are not.
    ///
    /// Raw, as the other assert-family opcodes are: a failing check has to return a null `pc` to
    /// halt dispatch rather than fall through to the next instruction.
    #[raw_opcode]
    fn assert_eq_intn(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        bits: u64,
        #[frame_slice(bits)] a: &[u64],
        #[frame_slice(bits)] b: &[u64],
    ) -> (*const u64, Frame) {
        if !int_limbs::eq(a, b) {
            return trap(pc, frame, vm);
        }
        (unsafe { pc.offset(4) }, frame)
    }

    #[raw_opcode]
    #[field_opcode]
    fn assert_eq_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] a: F,
        #[frame] b: F,
    ) -> (*const u64, Frame) {
        if a != b {
            return trap(pc, frame, vm);
        }
        (unsafe { pc.offset(3) }, frame)
    }

    /// Traps unless `val`'s integer is below `2^max_bits`.
    #[raw_opcode]
    #[field_opcode]
    #[inline(never)]
    fn rangecheck<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] val: F,
        max_bits: usize,
    ) -> (*const u64, Frame) {
        if !limbs_fit_bits(val.to_canonical_limbs().as_ref(), max_bits) {
            return trap(pc, frame, vm);
        }
        (unsafe { pc.offset(3) }, frame)
    }

    #[opcode]
    #[field_opcode]
    fn to_bytes_be<F: mavros_artifacts::MavrosField>(
        #[frame] val: F,
        count: u64,
        #[out] res: *mut BoxedValue,
        vm: &mut VM,
    ) {
        let limbs = val.to_canonical_limbs();
        let limbs = limbs.as_ref();
        let r = BoxedValue::alloc(BoxedLayout::array(count as usize, false), vm);
        unsafe {
            for i in 0..count {
                // Each limb is a u64 (8 bytes), little-endian limb order
                let byte_idx = i as usize; // byte index from LSB
                let limb_idx = byte_idx / 8;
                let byte_in_limb = byte_idx % 8;
                let byte_val = if limb_idx < limbs.len() {
                    (limbs[limb_idx] >> (byte_in_limb * 8)) & 0xFF
                } else {
                    0
                };
                *r.array_idx((count - i - 1) as usize, 1) = byte_val;
            }
            *res = r;
        }
    }

    #[opcode]
    #[field_opcode]
    fn to_bytes_le<F: mavros_artifacts::MavrosField>(
        #[frame] val: F,
        count: u64,
        #[out] res: *mut BoxedValue,
        vm: &mut VM,
    ) {
        let limbs = val.to_canonical_limbs();
        let limbs = limbs.as_ref();
        let r = BoxedValue::alloc(BoxedLayout::array(count as usize, false), vm);
        unsafe {
            for i in 0..count {
                // Each limb is a u64 (8 bytes), little-endian limb order.
                let byte_idx = i as usize;
                let limb_idx = byte_idx / 8;
                let byte_in_limb = byte_idx % 8;
                let byte_val = if limb_idx < limbs.len() {
                    (limbs[limb_idx] >> (byte_in_limb * 8)) & 0xFF
                } else {
                    0
                };
                *r.array_idx(i as usize, 1) = byte_val;
            }
            *res = r;
        }
    }

    #[opcode]
    #[field_opcode]
    fn to_bits_le<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut BoxedValue,
        #[frame] val: F,
        count: u64,
        vm: &mut VM,
    ) {
        let limbs = val.to_canonical_limbs();
        let limbs = limbs.as_ref();
        let r = BoxedValue::alloc(BoxedLayout::array(count as usize, false), vm);
        unsafe {
            for i in 0..count {
                let bit_idx = i as usize;
                let limb_idx = bit_idx / 64;
                let bit_in_limb = bit_idx % 64;
                let bit = if limb_idx < limbs.len() {
                    (limbs[limb_idx] >> bit_in_limb) & 1
                } else {
                    0
                };
                *r.array_idx(bit_idx, 1) = bit;
            }
            *res = r;
        }
    }

    #[opcode]
    #[field_opcode]
    fn to_bits_be<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut BoxedValue,
        #[frame] val: F,
        count: u64,
        vm: &mut VM,
    ) {
        let limbs = val.to_canonical_limbs();
        let limbs = limbs.as_ref();
        let r = BoxedValue::alloc(BoxedLayout::array(count as usize, false), vm);
        unsafe {
            for i in 0..count {
                let bit_idx = i as usize;
                let limb_idx = bit_idx / 64;
                let bit_in_limb = bit_idx % 64;
                let bit = if limb_idx < limbs.len() {
                    (limbs[limb_idx] >> bit_in_limb) & 1
                } else {
                    0
                };
                *r.array_idx((count - i - 1) as usize, 1) = bit;
            }
            *res = r;
        }
    }

    /// Interleave the low `bits` bits of `val` with zeros. See [`cell_spread`].
    #[opcode]
    fn spread_u32_to_u64(#[out] res: *mut u64, #[frame] val: u64, bits: u64) {
        unsafe {
            *res = cell_spread(val, bits);
        }
    }

    /// Split the low `bits` bits of `val` into their odd- and even-indexed streams. See
    /// [`cell_unspread`].
    #[opcode]
    fn unspread_u64_to_u32(
        #[out] res_odd: *mut u64,
        #[out] res_even: *mut u64,
        #[frame] val: u64,
        bits: u64,
    ) {
        let (odd, even) = cell_unspread(val, bits);
        unsafe {
            *res_odd = odd;
            *res_even = even;
        }
    }

    /// Interleave the low `bits` bits of a `from_bits`-wide value with zeros, into a value of
    /// `to_bits`, which is twice `from_bits`: the spread of a container too wide for
    /// `spread_u32_to_u64`.
    #[opcode]
    fn spread_intn(
        from_bits: u64,
        to_bits: u64,
        bits: u64,
        #[frame_slice(to_bits)] res: &mut [u64],
        #[frame_slice(from_bits)] a: &[u64],
    ) {
        debug_assert!(
            to_bits == 2 * from_bits && (1..=from_bits).contains(&bits),
            "a spread of {bits} bits of an int{from_bits} into an int{to_bits}"
        );
        mavros_limb_arith::spread(res, a, bits as usize);
    }

    /// Split the low `bits` bits of a `from_bits`-wide value into its odd- and even-indexed
    /// streams, of `odd_bits` and `even_bits`: the unspread of a container too wide for
    /// `unspread_u64_to_u32`.
    #[opcode]
    fn unspread_intn(
        from_bits: u64,
        odd_bits: u64,
        even_bits: u64,
        bits: u64,
        #[frame_slice(odd_bits)] odd: &mut [u64],
        #[frame_slice(even_bits)] even: &mut [u64],
        #[frame_slice(from_bits)] a: &[u64],
    ) {
        debug_assert!(
            odd_bits == from_bits / 2
                && even_bits == from_bits.div_ceil(2)
                && (2..=from_bits).contains(&bits),
            "an unspread of {bits} bits of an int{from_bits} into an int{odd_bits} and an \
             int{even_bits}"
        );
        mavros_limb_arith::unspread(odd, even, a, bits as usize);
    }

    #[raw_opcode]
    #[field_opcode]
    fn spread_lookup_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] val: F,
        #[frame] result: F,
        #[frame] flag: F,
        bits: usize,
    ) -> (*const u64, Frame) {
        // Initialize the spread table for this width on first call.
        //
        // Both parts of each entry are constants, so it uses the folded single-constraint form
        // (`TableKind::Spread`). Phase 2 recomputes `spread(i)`, so nothing is dumped here.
        if vm.spread_tables[bits].is_none() {
            let length = 1usize << bits;
            let table_info = TableInfo {
                multiplicities_wit: unsafe { vm.data.as_forward.multiplicities_witness },
                kind: TableKind::Spread,
                length,
                elem_inverses_constraint_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_constraint_section_offset
                },
                elem_inverses_witness_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_witness_section_offset
                },
            };
            vm.spread_tables[bits] = Some(vm.tables.len());
            vm.tables.push(table_info);

            unsafe {
                vm.data
                    .as_forward
                    .multiplicities_witness
                    .advance::<F>(length);
                // One constraint per entry + one sum constraint; one witness per entry.
                vm.data.as_forward.elem_inverses_constraint_section_offset += length + 1;
                vm.data.as_forward.elem_inverses_witness_section_offset += length;
            }
        }

        let table_idx = vm.spread_tables[bits].unwrap();
        let flag_u64 = flag.to_canonical_limbs().as_ref()[0];
        // The table's keys are `0..2^bits`, so a wider `val` has nothing to look up.
        if !unsafe { forward_kv_lookup_emit(table_idx, val, result, flag_u64, vm) } {
            return trap(pc, frame, vm);
        }

        (unsafe { pc.offset(5) }, frame)
    }

    #[opcode]
    #[field_opcode]
    fn dspread_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] val: BoxedValue,
        #[frame] result: BoxedValue,
        #[frame] flag: BoxedValue,
        bits: usize,
        vm: &mut VM,
    ) {
        if vm.spread_tables[bits].is_none() {
            let length = 1usize << bits;
            let values =
                (0..length).map(|i| F::from(mavros_limb_arith::spread_u32_to_u64(i as u32)));
            let table_idx = unsafe { ad_constant_table(TableKind::Spread, length, values, vm) };
            vm.spread_tables[bits] = Some(table_idx);
        }

        let table_idx = vm.spread_tables[bits].unwrap();
        unsafe { ad_kv_lookup_emit::<F>(table_idx, val, result, flag, vm) };
    }

    /// Prove `factor == 2^amount` with `amount` below the shifted operand's width, by bumping
    /// the matching row's multiplicity in the powers-of-two table.
    ///
    /// `size` is `log2` of that width, so the table has `1 << size == bits` rows keyed by the
    /// legal amounts. An amount at or past the width -- including a negative one, whose raw
    /// encoding is far larger -- has no row and traps, which is how a witness-amount shift gets
    /// the rejection that `shift_guard` builds out of a comparison on the pure path.
    #[raw_opcode]
    #[field_opcode]
    fn pow2_lookup_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] amount: F,
        #[frame] factor: F,
        #[frame] flag: F,
        size: usize,
    ) -> (*const u64, Frame) {
        // Initialize the powers-of-two table for this width on first call. Laid out exactly like
        // a spread table -- both operands of every entry are constants, so each entry folds to
        // one constraint/witness. Phase 2 recomputes 2^n from the row index, so nothing is
        // dumped here.
        if vm.pow2_tables[size].is_none() {
            let length = 1usize << size;
            let table_info = TableInfo {
                multiplicities_wit: unsafe { vm.data.as_forward.multiplicities_witness },
                kind: TableKind::Pow2,
                length,
                elem_inverses_constraint_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_constraint_section_offset
                },
                elem_inverses_witness_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_witness_section_offset
                },
            };
            vm.pow2_tables[size] = Some(vm.tables.len());
            vm.tables.push(table_info);

            unsafe {
                vm.data
                    .as_forward
                    .multiplicities_witness
                    .advance::<F>(length);
                vm.data.as_forward.elem_inverses_constraint_section_offset += length + 1;
                vm.data.as_forward.elem_inverses_witness_section_offset += length;
            }
        }

        let table_idx = vm.pow2_tables[size].unwrap();
        let flag_u64 = flag.to_canonical_limbs().as_ref()[0];
        // The table's keys are `0..2^size`, so an out-of-range amount has nothing to look up.
        if !unsafe { forward_kv_lookup_emit(table_idx, amount, factor, flag_u64, vm) } {
            return trap(pc, frame, vm);
        }

        (unsafe { pc.offset(5) }, frame)
    }

    /// The AD twin of [`pow2_lookup_field`].
    #[opcode]
    #[field_opcode]
    fn dpow2_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] amount: BoxedValue,
        #[frame] factor: BoxedValue,
        #[frame] flag: BoxedValue,
        size: usize,
        vm: &mut VM,
    ) {
        if vm.pow2_tables[size].is_none() {
            let length = 1usize << size;
            let values = pow2_rows::<F>(length);
            let table_idx = unsafe { ad_constant_table(TableKind::Pow2, length, values, vm) };
            vm.pow2_tables[size] = Some(table_idx);
        }

        let table_idx = vm.pow2_tables[size].unwrap();
        unsafe { ad_kv_lookup_emit::<F>(table_idx, amount, factor, flag, vm) };
    }

    /// The lookup-argument form of [`rangecheck`]: instead of decomposing
    /// `val` inline, prove `val < 2^bits` by bumping its multiplicity in the
    /// `bits`-wide rangecheck table. A value with no row in that table fails the
    /// check, so this traps for exactly the inputs `rangecheck` traps on.
    #[raw_opcode]
    #[field_opcode]
    fn rngchk_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] val: F,
        #[frame] flag: F,
        bits: usize,
    ) -> (*const u64, Frame) {
        if vm.rgchk_tables[bits].is_none() {
            let length = 1usize << bits;
            let table_info = TableInfo {
                multiplicities_wit: unsafe { vm.data.as_forward.multiplicities_witness },
                kind: TableKind::RangeCheck,
                length,
                elem_inverses_constraint_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_constraint_section_offset
                },
                elem_inverses_witness_section_offset: unsafe {
                    vm.data.as_forward.elem_inverses_witness_section_offset
                },
            };
            vm.rgchk_tables[bits] = Some(vm.tables.len());
            vm.tables.push(table_info);
            unsafe {
                vm.data
                    .as_forward
                    .multiplicities_witness
                    .advance::<F>(length);
                vm.data.as_forward.elem_inverses_constraint_section_offset += length + 1;
                vm.data.as_forward.elem_inverses_witness_section_offset += length;
            }
        }
        let flag_u64 = flag.to_canonical_limbs().as_ref()[0];
        let table_idx = vm.rgchk_tables[bits].unwrap();
        let table_info = &vm.tables[table_idx];

        // An inactive check bumps no multiplicity, so it stays emittable whatever
        // `val` is: a guarded-off rangecheck must not be able to fail.
        let val_row = if flag_u64 != 0 {
            match table_row_index(val, table_info.length) {
                Some(row) => Some(row),
                None => return trap(pc, frame, vm),
            }
        } else {
            None
        };

        let tapes = unsafe { &mut vm.data.as_forward };
        unsafe {
            *tapes.lookups_a.cell0() = table_idx as u64;
            if let Some(val_u64) = val_row {
                *table_info
                    .multiplicities_wit
                    .at::<F>(val_u64 as usize)
                    .cast::<u64>() += flag_u64;
                *tapes.lookups_b.cell0() = val_u64;
            } else {
                *tapes.lookups_b.slot::<F>() = val;
            }
            *tapes.lookups_c.cell0() = flag_u64;
            tapes.lookups_a.advance::<F>(1);
            tapes.lookups_b.advance::<F>(1);
            tapes.lookups_c.advance::<F>(1);
        }

        (unsafe { pc.offset(4) }, frame)
    }

    #[raw_opcode]
    #[field_opcode]
    fn array_lookup_field<F: mavros_artifacts::MavrosField>(
        pc: *const u64,
        frame: Frame,
        vm: &mut VM,
        #[frame] array: BoxedValue,
        #[frame] index: F,
        #[frame] result: F,
        #[frame] flag: F,
        stride: usize,
        elem_kind: usize,
    ) -> (*const u64, Frame) {
        let table_id_ptr = array.table_id();
        let table_idx = unsafe { *table_id_ptr };

        let table_idx = if table_idx == u64::MAX {
            // First lookup on this array: create a new table
            let (cnst_off, wit_off, mult_wit) = unsafe {
                (
                    vm.data.as_forward.elem_inverses_constraint_section_offset,
                    vm.data.as_forward.elem_inverses_witness_section_offset,
                    vm.data.as_forward.multiplicities_witness,
                )
            };

            // Dump array element values into the x-slots (even offsets) of the table section
            let length = unsafe {
                for_each_array_leaf(array, stride, |i, elem_ptr| {
                    let elem_field = read_pure_elem_as_field::<F>(elem_ptr, elem_kind, stride);
                    // Write it into the x-slot (even offset: 2*i) of the constraint section
                    *vm.data.as_forward.out_a_base.at::<F>(cnst_off + 2 * i) = elem_field;
                })
            };

            let table_info = TableInfo {
                multiplicities_wit: mult_wit,
                kind: TableKind::Array,
                length,
                elem_inverses_constraint_section_offset: cnst_off,
                elem_inverses_witness_section_offset: wit_off,
            };
            let new_table_idx = vm.tables.len();
            vm.tables.push(table_info);

            unsafe {
                vm.data
                    .as_forward
                    .multiplicities_witness
                    .advance::<F>(length);
                // 2 constraints per element + 1 sum constraint
                vm.data.as_forward.elem_inverses_constraint_section_offset += 2 * length + 1;
                // 2 witness slots per element
                vm.data.as_forward.elem_inverses_witness_section_offset += 2 * length;
            }

            // Store table index on the array
            unsafe { *table_id_ptr = new_table_idx as u64 };

            new_table_idx
        } else {
            table_idx as usize
        };

        let flag_u64 = flag.to_canonical_limbs().as_ref()[0];
        // The table's keys are the element indices, so an out-of-bounds `index`
        // has nothing to look up — the bounds check the compiler emits alongside
        // this read is what normally rules that out.
        if !unsafe { forward_kv_lookup_emit(table_idx, index, result, flag_u64, vm) } {
            return trap(pc, frame, vm);
        }

        (unsafe { pc.offset(7) }, frame)
    }

    #[opcode]
    #[field_opcode]
    fn drngchk_field<F: mavros_artifacts::MavrosField>(
        #[frame] val: BoxedValue,
        #[frame] flag: BoxedValue,
        bits: usize,
        vm: &mut VM,
    ) {
        let length = 1usize << bits;
        if vm.rgchk_tables[bits].is_none() {
            let values = (0..length).map(|_| F::ZERO);
            let table_idx = unsafe { ad_constant_table(TableKind::RangeCheck, length, values, vm) };
            vm.rgchk_tables[bits] = Some(table_idx);
        }
        let table_idx = vm.rgchk_tables[bits].unwrap();
        let table_cnst_off = vm.tables[table_idx].elem_inverses_constraint_section_offset;

        // Repetition 0's row and column; the cursors move past them.
        let (cnst_lookup_off, wit_lookup_off, strides) = unsafe {
            let ad = &mut vm.data.as_ad;
            let offsets = (
                ad.current_cnst_lookups_off,
                ad.current_wit_lookups_off,
                ad.logup,
            );
            ad.current_cnst_lookups_off += 1;
            ad.current_wit_lookups_off += 1;
            offsets
        };

        for repetition in 0..strides.repetitions {
            let inv_wit_off = wit_lookup_off + repetition * strides.witness_lookups;
            let alpha = unsafe { vm.data.as_ad.alpha(repetition) };
            let (inv_coeff, inv_sum_coeff) = unsafe {
                let coeffs = vm.data.as_ad.ad_coeffs;
                (
                    *coeffs.at::<F>(cnst_lookup_off + repetition * strides.constraint_lookups),
                    *coeffs
                        .at::<F>(table_cnst_off + repetition * strides.constraint_tables + length),
                )
            };

            unsafe {
                // bump for the RHS of the sum
                *vm.data.as_ad.out_dc.at::<F>(inv_wit_off) += inv_sum_coeff;

                // bumps for the inversion assert: y*(α-key) = flag
                // da[y] += inv_coeff
                *vm.data.as_ad.out_da.at::<F>(inv_wit_off) += inv_coeff;

                // db[α] += inv_coeff
                *vm.data.as_ad.out_db.at::<F>(alpha) += inv_coeff;
                // db[key] -= inv_coeff
                val.bump_db(-inv_coeff, vm);

                // dc[flag] += inv_coeff
                flag.bump_dc(inv_coeff, vm);
            }
        }
    }

    #[opcode]
    #[field_opcode]
    fn darray_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] array: BoxedValue,
        #[frame] index: BoxedValue,
        #[frame] result: BoxedValue,
        #[frame] flag: BoxedValue,
        stride: usize,
        elem_kind: usize,
        vm: &mut VM,
    ) {
        let table_id_ptr = array.table_id();
        let table_idx = unsafe { *table_id_ptr };

        let table_idx = if table_idx == u64::MAX {
            // First AD call on this array: create table and process table constraints
            let inverses_constraint_section_offset =
                unsafe { vm.data.as_ad.current_cnst_tables_off };
            let inverses_witness_section_offset = unsafe { vm.data.as_ad.current_wit_tables_off };
            let multiplicities_wit_offset = unsafe { vm.data.as_ad.current_wit_multiplicities_off };

            let strides = unsafe { vm.data.as_ad.logup };
            let length = unsafe {
                for_each_array_leaf(array, stride, |i, elem_ptr| {
                    for repetition in 0..strides.repetitions {
                        let inverses_constraint_section_offset = inverses_constraint_section_offset
                            + repetition * strides.constraint_tables;
                        let inverses_witness_section_offset =
                            inverses_witness_section_offset + repetition * strides.witness_tables;
                        let alpha = vm.data.as_ad.alpha(repetition);
                        let beta = vm.data.as_ad.beta(repetition);
                        // x-constraint at base + 2*i: A=[(beta,1)], B=v_i, C=[(x,-1)]
                        let x_coeff = *vm
                            .data
                            .as_ad
                            .ad_coeffs
                            .at::<F>(inverses_constraint_section_offset + 2 * i);
                        // da[beta] += x_coeff (A entry: (beta, 1))
                        *vm.data.as_ad.out_da.at::<F>(beta) += x_coeff;
                        // db[v_i] += x_coeff (B entry: element value)
                        lookup_elem_bump_db(elem_ptr, elem_kind, stride, x_coeff, vm);
                        // dc[x_wit] -= x_coeff (C entry: (x, -1))
                        *vm.data
                            .as_ad
                            .out_dc
                            .at::<F>(inverses_witness_section_offset + 2 * i) -= x_coeff;

                        // y-constraint at base + 2*i + 1: A=y_i, B=(alpha - i - x_i), C=mult_i
                        let y_coeff = *vm
                            .data
                            .as_ad
                            .ad_coeffs
                            .at::<F>(inverses_constraint_section_offset + 2 * i + 1);
                        // dA[y_witness] += y_coeff
                        *vm.data
                            .as_ad
                            .out_da
                            .at::<F>(inverses_witness_section_offset + 2 * i + 1) += y_coeff;
                        // dB[alpha] += y_coeff
                        *vm.data.as_ad.out_db.at::<F>(alpha) += y_coeff;
                        // dB -= y_coeff * i (constant part)
                        *vm.data.as_ad.out_db.slot::<F>() -= y_coeff * F::from(i as u64);
                        // dB[x_witness] -= y_coeff (x_i appears negated in B)
                        *vm.data
                            .as_ad
                            .out_db
                            .at::<F>(inverses_witness_section_offset + 2 * i) -= y_coeff;
                        // dC[mult_witness] += y_coeff
                        *vm.data.as_ad.out_dc.at::<F>(multiplicities_wit_offset + i) += y_coeff;
                    }
                })
            };

            for repetition in 0..strides.repetitions {
                let inverses_constraint_section_offset =
                    inverses_constraint_section_offset + repetition * strides.constraint_tables;
                let inverses_witness_section_offset =
                    inverses_witness_section_offset + repetition * strides.witness_tables;
                let sum_coeff = unsafe {
                    *vm.data
                        .as_ad
                        .ad_coeffs
                        .at::<F>(inverses_constraint_section_offset + 2 * length)
                };

                // Sum constraint: y_i goes into A position
                for i in 0..length {
                    unsafe {
                        *vm.data
                            .as_ad
                            .out_da
                            .at::<F>(inverses_witness_section_offset + 2 * i + 1) += sum_coeff;
                    }
                }

                // Sum constraint B=1: bump out_db by sum_coeff
                unsafe {
                    *vm.data.as_ad.out_db.slot::<F>() += sum_coeff;
                }
            }

            let table_info = TableInfo {
                multiplicities_wit: Tape::NONE,
                kind: TableKind::Array,
                length,
                elem_inverses_witness_section_offset: inverses_witness_section_offset,
                elem_inverses_constraint_section_offset: inverses_constraint_section_offset,
            };
            let new_table_idx = vm.tables.len();
            vm.tables.push(table_info);
            unsafe {
                vm.data.as_ad.current_wit_multiplicities_off += length;
                vm.data.as_ad.current_wit_tables_off += 2 * length;
                vm.data.as_ad.current_cnst_tables_off += 2 * length + 1;
            }

            unsafe { *table_id_ptr = new_table_idx as u64 };
            new_table_idx
        } else {
            table_idx as usize
        };

        unsafe { ad_kv_lookup_emit::<F>(table_idx, index, result, flag, vm) };
    }

    #[opcode]
    fn init_global(
        vm: &mut VM,
        frame: Frame,
        src: FramePosition,
        global_offset: usize,
        size: usize,
    ) {
        unsafe {
            std::ptr::copy_nonoverlapping(
                frame.data.add(src.0),
                vm.globals.add(global_offset),
                size,
            );
        }
    }

    #[opcode]
    fn read_global(#[out] res: *mut u64, vm: &mut VM, global_offset: usize, size: usize) {
        unsafe {
            std::ptr::copy_nonoverlapping(vm.globals.add(global_offset), res, size);
        }
    }

    #[opcode]
    #[inline(never)]
    fn drop_global(vm: &mut VM, global_offset: usize) {
        unsafe {
            let boxed = *(vm.globals.add(global_offset) as *mut BoxedValue);
            boxed.dec_rc(vm);
        }
    }

    #[opcode]
    fn mov_const_pool(#[out] res: *mut u64, vm: &mut VM, pool_offset: usize, size: usize) {
        unsafe {
            std::ptr::copy_nonoverlapping(vm.constants.as_ptr().add(pool_offset), res, size);
        }
    }
    /// The verifier's form of `reserve_entry_columns`.
    #[opcode]
    fn verifier_reserve_entry_columns(count: usize, vm: &mut VM) {
        vm.data.as_verifier.witness_cursor = count;
    }

    /// The verifier's form of `write_witness_at`.
    #[opcode]
    #[field_opcode]
    fn verifier_read_witness_at<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] column: u64,
        vm: &mut VM,
    ) {
        unsafe {
            let data = &vm.data.as_verifier;
            *res = data.w::<F>(column as usize);
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_read_witness<F: mavros_artifacts::MavrosField>(#[out] res: *mut F, vm: &mut VM) {
        unsafe {
            let data = &mut vm.data.as_verifier;
            *res = data.w::<F>(data.witness_cursor);
            data.witness_cursor += 1;
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_constant<F: mavros_artifacts::MavrosField>(
        #[out] res: *mut F,
        #[frame] v: F,
        vm: &mut VM,
    ) {
        unsafe {
            *res = v * vm.data.as_verifier.w::<F>(0);
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_next_coeff<F: mavros_artifacts::MavrosField>(#[out] v: *mut F, vm: &mut VM) {
        unsafe {
            let data = &mut vm.data.as_verifier;
            *v = *data.coeffs.at::<F>(data.constraint_cursor);
            data.constraint_cursor += 1;
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_accumulate<F: mavros_artifacts::MavrosField>(
        #[frame] v: F,
        #[frame] coeff: F,
        matrix: usize,
        vm: &mut VM,
    ) {
        unsafe {
            *vm.data.as_verifier.outputs[matrix].slot::<F>() += coeff * v;
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_rngchk_field<F: mavros_artifacts::MavrosField>(
        #[frame] val: F,
        #[frame] flag: F,
        bits: usize,
        vm: &mut VM,
    ) {
        unsafe {
            if vm.rgchk_tables[bits].is_none() {
                let length = 1usize << bits;
                let (table, mult) = vm.data.as_verifier.table(TableKind::RangeCheck, length);
                vm.data
                    .as_verifier
                    .constant_table(&table, mult, (0..length).map(|_| F::ZERO));
                vm.rgchk_tables[bits] = Some(vm.tables.len());
                vm.tables.push(table);
            }
            let table = &vm.tables[vm.rgchk_tables[bits].unwrap()];
            vm.data.as_verifier.lookup(table, val, None, flag);
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_spread_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] val: F,
        #[frame] result: F,
        #[frame] flag: F,
        bits: usize,
        vm: &mut VM,
    ) {
        unsafe {
            if vm.spread_tables[bits].is_none() {
                let length = 1usize << bits;
                let (table, mult) = vm.data.as_verifier.table(TableKind::Spread, length);
                vm.data.as_verifier.constant_table(
                    &table,
                    mult,
                    (0..length).map(|i| F::from(mavros_limb_arith::spread_u32_to_u64(i as u32))),
                );
                vm.spread_tables[bits] = Some(vm.tables.len());
                vm.tables.push(table);
            }
            let table = &vm.tables[vm.spread_tables[bits].unwrap()];
            vm.data.as_verifier.lookup(table, val, Some(result), flag);
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_pow2_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] amount: F,
        #[frame] factor: F,
        #[frame] flag: F,
        size: usize,
        vm: &mut VM,
    ) {
        unsafe {
            if vm.pow2_tables[size].is_none() {
                let length = 1usize << size;
                let (table, mult) = vm.data.as_verifier.table(TableKind::Pow2, length);
                vm.data
                    .as_verifier
                    .constant_table(&table, mult, pow2_rows::<F>(length));
                vm.pow2_tables[size] = Some(vm.tables.len());
                vm.tables.push(table);
            }
            let table = &vm.tables[vm.pow2_tables[size].unwrap()];
            vm.data
                .as_verifier
                .lookup(table, amount, Some(factor), flag);
        }
    }

    #[opcode]
    #[field_opcode]
    fn verifier_array_lookup_field<F: mavros_artifacts::MavrosField>(
        #[frame] array: BoxedValue,
        #[frame] index: F,
        #[frame] result: F,
        #[frame] flag: F,
        stride: usize,
        elem_kind: usize,
        vm: &mut VM,
    ) {
        unsafe {
            let table_id = array.table_id();
            if *table_id == u64::MAX {
                let (mut table, mult) = vm.data.as_verifier.begin_table(TableKind::Array);
                let length = for_each_array_leaf(array, stride, |i, elem| {
                    let value = if elem_kind == ELEM_VERIFIER {
                        *(elem as *const F)
                    } else {
                        read_pure_elem_as_field::<F>(elem, elem_kind, stride)
                            * vm.data.as_verifier.w::<F>(0)
                    };
                    vm.data.as_verifier.array_row(&table, mult, i, value);
                });
                table.length = length;
                vm.data.as_verifier.reserve_table(&table);
                vm.data.as_verifier.array_sum::<F>(&table);
                *table_id = vm.tables.len() as u64;
                vm.tables.push(table);
            }
            vm.data
                .as_verifier
                .lookup(&vm.tables[*table_id as usize], index, Some(result), flag);
        }
    }
}

pub struct Function {
    pub name: String,
    pub frame_size: usize,
    pub code: Vec<OpCode>,
    /// One location per opcode in `code`.
    pub source_locations: Vec<SourceLocation>,
}

impl Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "fn {} (frame_size = {}):", self.name, self.frame_size)?;
        for op in &self.code {
            writeln!(f, "  {}", op)?;
        }
        Ok(())
    }
}

pub use mavros_artifacts::program_header::{
    ConstraintLayouts, ENTRY_AD, ENTRY_VERIFIER, ENTRY_WITGEN, FUNCTION_MARKER, NO_ENTRY_POINT,
    NO_ENTRY_POINT_WORD, PROGRAM_FORMAT_VERSION, PROGRAM_MAGIC, ProgramHeader,
};

pub struct Program {
    /// Required for AD/verifier execution; absent for programs built only for inspection or witgen.
    pub constraint_layouts: Option<ConstraintLayouts>,
    pub functions: Vec<Function>,
    /// Indices into `functions` of the program's entry points, in entry-table order
    /// ([`ENTRY_WITGEN`], [`ENTRY_AD`], [`ENTRY_VERIFIER`]). Absent entries use
    /// [`NO_ENTRY_POINT`].
    pub entry_points: Vec<usize>,
    /// The field the program computes over, which every field opcode in it belongs to.
    pub field: FieldId,
    /// Number of cells in the witgen entry blob
    pub entry_blob_cell_count: usize,
    pub global_frame_size: usize,
    /// Interned constant pool: a flat word buffer holding each distinct multi-cell constant
    /// once. Referenced by `MovConstPool { pool_offset, size }` instead of being re-spilled
    /// into every function's frame.
    pub constant_pool: Vec<u64>,
}

impl Display for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let max_line_number: usize = self.functions.iter().map(|f| f.code.len()).sum::<usize>() - 1;
        let max_line_number_digits = max_line_number.to_string().len();
        let max_function_idx = self.functions.len().to_string().len() - 1;
        let max_function_idx_digits = max_function_idx.to_string().len();
        let mut line = 0;
        for (i, function) in self.functions.iter().enumerate() {
            writeln!(
                f,
                "{: >max_function_idx_digits$}: fn {} (frame_size = {})",
                i, function.name, function.frame_size
            )?;
            for op in &function.code {
                writeln!(f, "  {: >max_line_number_digits$}: {}", line, op)?;
                line += 1;
            }
        }
        Ok(())
    }
}

impl Program {
    /// Serialize executable VM bytecode. Debug information is never embedded in this output.
    pub fn to_binary(&self) -> Vec<u64> {
        self.to_binary_impl(false).0
    }

    /// Backwards-compatible alias for [`Program::to_binary`].
    pub fn to_binary_without_debug_info(&self) -> Vec<u64> {
        self.to_binary()
    }

    /// Serialize compact executable bytecode and construct its standalone source map.
    pub fn to_binary_and_debug_info(&self) -> (Vec<u64>, DebugInfo) {
        let (binary, debug_info) = self.to_binary_impl(true);
        (
            binary,
            debug_info.expect("debug info was requested while serializing VM bytecode"),
        )
    }

    fn to_binary_impl(&self, include_debug_info: bool) -> (Vec<u64>, Option<DebugInfo>) {
        let mut binary = vec![PROGRAM_MAGIC, PROGRAM_FORMAT_VERSION, self.field.code()];
        binary.push(u64::from(self.constraint_layouts.is_some()));
        if let Some(layouts) = self.constraint_layouts {
            binary.extend_from_slice(&layouts.words());
        }

        // Constant pool: [pool_len, ...words...].
        binary.push(self.constant_pool.len() as u64);
        binary.extend_from_slice(&self.constant_pool);

        binary.push(self.global_frame_size as u64);
        binary.push(self.entry_blob_cell_count as u64);

        // Entry-point table: [num_entries, marker_offset_0, ...]. The offsets are absolute word
        // indices of each entry function's `FUNCTION_MARKER`; they are patched in once function
        // positions are known.
        binary.push(self.entry_points.len() as u64);
        let entry_table_start = binary.len();
        binary.extend(std::iter::repeat(0u64).take(self.entry_points.len()));

        let mut positions = vec![];
        let mut jumps_to_fix: Vec<(usize, isize)> = vec![];
        let mut function_markers = vec![];
        let mut debug_info = include_debug_info.then(|| DebugInfo {
            functions: Vec::with_capacity(self.functions.len()),
            ..DebugInfo::default()
        });

        for function in &self.functions {
            if include_debug_info {
                assert_eq!(
                    function.code.len(),
                    function.source_locations.len(),
                    "every VM opcode must have a source location"
                );
            }
            // Function marker
            function_markers.push(binary.len());
            let function_offset = binary.len();
            binary.push(FUNCTION_MARKER);
            binary.push(function.frame_size as u64);

            let mut locations = debug_info.as_ref().map(|_| Vec::new());
            for (opcode_index, op) in function.code.iter().enumerate() {
                if let Some(locations) = &mut locations {
                    let location = &function.source_locations[opcode_index];
                    if opcode_index == 0 || function.source_locations[opcode_index - 1] != *location
                    {
                        let debug_info = debug_info.as_mut().unwrap();
                        let file_index = debug_info
                            .files
                            .iter()
                            .position(|file| file == &location.file)
                            .unwrap_or_else(|| {
                                debug_info.files.push(location.file.clone());
                                debug_info.files.len() - 1
                            });
                        locations.push(DebugLocation {
                            code_offset: binary.len(),
                            file_index,
                            line: location.line,
                            column: location.column,
                        });
                    }
                }
                positions.push(binary.len());
                op.to_binary(&mut binary, &mut jumps_to_fix);
            }
            if let Some(locations) = locations {
                debug_info.as_mut().unwrap().functions.push(DebugFunction {
                    name: function.name.clone(),
                    code_offset: function_offset,
                    locations,
                });
            }
        }

        for (slot, fn_idx) in self.entry_points.iter().enumerate() {
            binary[entry_table_start + slot] = if *fn_idx == NO_ENTRY_POINT {
                NO_ENTRY_POINT_WORD
            } else {
                function_markers[*fn_idx] as u64
            };
        }
        for (jump_position, add_offset) in jumps_to_fix {
            let target = binary[jump_position];
            let target_pos = positions[target as usize];
            binary[jump_position] =
                (target_pos as isize - (jump_position as isize + add_offset)) as u64;
        }
        (binary, debug_info)
    }
}

/// Decode a program binary's header; see [`ProgramHeader::parse`].
///
/// # Panics
///
/// If the binary does not open with [`PROGRAM_MAGIC`] followed by [`PROGRAM_FORMAT_VERSION`]: a
/// binary of any other format numbers its opcodes differently, so they would select the wrong
/// handlers. If its field word names no supported field, it ends inside the header, or an entry
/// point is not on a function marker with room for a frame size and an opcode.
pub fn parse_program_header(program: &[u64]) -> ProgramHeader {
    ProgramHeader::parse(program).unwrap_or_else(|error| panic!("{error}"))
}

/// Every width the `_int128` lane holds that is worth sweeping, narrowest first.
///
/// The interior widths are the range's corners: two non-powers of two, where masking an amount by
/// `bits - 1` and reducing it modulo `bits` stop agreeing, and one below the top.
#[cfg(test)]
fn double_lane_widths() -> Vec<u64> {
    use mavros_int_semantics::int_bits::{HOST_LIMB_BITS, HOST_WORD_BITS};

    let narrowest = HOST_LIMB_BITS as u64 + 1;
    let widest = HOST_WORD_BITS as u64;
    vec![narrowest, 96, 100, widest - 1, widest]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_field::signed;
    use ark_ff::AdditiveGroup as _;

    fn location(function: &str, line: u64) -> SourceLocation {
        SourceLocation::new(format!("src/{function}.nr"), line, 7)
    }

    /// A witgen VM over `tapes`, split into its eight tapes.
    fn witgen_vm_on<F: mavros_artifacts::MavrosField>(tapes: &mut [F]) -> VM {
        let len = tapes.len() / 8;
        let mut ptrs = tapes.chunks_mut(len).map(|chunk| chunk.as_mut_ptr());
        VM::new_witgen(
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            ptrs.next().unwrap(),
            0,
            0,
            ptr::null_mut(),
            vec![],
        )
    }

    #[test]
    #[should_panic(expected = "a freed value was released again")]
    fn releasing_a_freed_value_panics() {
        let mut tapes = vec![<Goldilocks as mavros_artifacts::MavrosField>::ZERO; 8];
        let mut vm = witgen_vm_on(&mut tapes);
        let array = BoxedValue::alloc(BoxedLayout::array(4, false), &mut vm);
        array.dec_rc(&mut vm);
        array.dec_rc(&mut vm);
    }

    /// The number of the first Goldilocks copy, `goldilocks_r1c`, which `opcode_numbers_are_pinned`
    /// checks.
    const FIRST_GOLDILOCKS_OPCODE: usize = 139;

    /// The number of the first BLS12-381 copy, `bls12_381_r1c`, which `opcode_numbers_are_pinned`
    /// checks.
    const FIRST_BLS12_381_OPCODE: usize = 186;

    /// A witgen VM over `F` without tapes.
    fn empty_witgen_vm<F: mavros_artifacts::MavrosField>() -> VM {
        VM::new_witgen(
            ptr::null_mut::<F>(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            0,
            0,
            ptr::null_mut(),
            Vec::new(),
        )
    }

    /// Run the wide lane through real dispatch.
    ///
    /// The `int_limbs` sweeps call the bodies directly, so they cannot catch an encoder and decoder
    /// that disagree on operand order, which would compute right answers on the wrong cells.
    ///
    /// The program ends in `trap`, not `ret`, because `ret` frees the base frame the results are
    /// read from.
    #[test]
    fn the_wide_lane_survives_the_round_trip_through_dispatch() {
        const BITS: u64 = 192;
        let (a, b, sum, product, less, narrowed) = (2usize, 5, 8, 11, 14, 15);

        let code = vec![
            OpCode::AddIntn {
                bits: BITS,
                res: FramePosition(sum),
                a: FramePosition(a),
                b: FramePosition(b),
            },
            OpCode::MulIntn {
                bits: BITS,
                res: FramePosition(product),
                a: FramePosition(a),
                b: FramePosition(b),
            },
            OpCode::UltIntn {
                bits: BITS,
                res: FramePosition(less),
                a: FramePosition(a),
                b: FramePosition(b),
            },
            OpCode::CastIntn {
                from_bits: BITS,
                to_bits: 64,
                res: FramePosition(narrowed),
                a: FramePosition(a),
            },
            OpCode::Trap {},
        ];
        let locations = vec![location("main", 1); code.len()];
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 20,
                code,
                source_locations: locations,
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(20, &mut vm);

        // A pushed frame is `alloc`ated, not zeroed, so every operand cell is written below. `a` is
        // one full limb, so every answer crosses a limb boundary.
        for (i, word) in [u64::MAX, 0, 0].into_iter().enumerate() {
            frame.write_u64((a + i) as isize, word);
        }
        for (i, word) in [3u64, 0, 0].into_iter().enumerate() {
            frame.write_u64((b + i) as isize, word);
        }

        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };

        let cells =
            |at: usize| -> Vec<u64> { (0..3).map(|i| frame.read_u64((at + i) as isize)).collect() };
        // (2^64 - 1) + 3 carries into the second limb.
        assert_eq!(cells(sum), vec![2, 1, 0], "add_intn");
        // 3 * (2^64 - 1) is 2*2^64 + (2^64 - 3).
        assert_eq!(cells(product), vec![u64::MAX - 2, 2, 0], "mul_intn");
        assert_eq!(
            frame.read_u64(less as isize),
            0,
            "ult_intn: 2^64 - 1 is not below 3"
        );
        assert_eq!(
            frame.read_u64(narrowed as isize),
            u64::MAX,
            "cast_intn to 64 bits"
        );

        frame.pop(&mut vm);
    }

    /// The spread opcodes through real dispatch, in a frame of garbage cells.
    ///
    /// The sweeps call the opcodes' bodies directly. This holds the encoder and the decoder to the
    /// same immediates and frame slices, at the shapes where the streams and the operand differ in
    /// cell count.
    #[test]
    fn the_spread_opcodes_survive_the_round_trip_through_dispatch() {
        use mavros_int_semantics::IntBits;

        const GARBAGE: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        const FRAME: usize = 20;
        let spread_in = IntBits::from_u128(48, 0xFFFF_FFFF_FFFF);
        let unspread_odd_in = IntBits::from_limbs(129, &[0x0123_4567_89AB_CDEF, u64::MAX, 1]);
        let unspread_short_in = IntBits::from_limbs(100, &[u64::MAX, (1 << 36) - 1]);
        let narrow_spread_in = IntBits::from_u128(32, 0xFFFF_FFFF);
        let narrow_unspread_in = IntBits::from_u128(64, u128::from(u64::MAX));

        // Positions: separate cells for every operand and result, plus one unwritten cell after
        // the wide spread's result.
        let (a1, r1, after_r1) = (0usize, 1, 3);
        let (a2, odd2, even2) = (4usize, 7, 8);
        let (a3, odd3, even3) = (10usize, 12, 13);
        let (a4, r4) = (14usize, 15);
        let (a5, odd5, even5) = (16usize, 17, 18);
        let at = FramePosition;

        let code = vec![
            OpCode::SpreadIntn {
                from_bits: 48,
                to_bits: 96,
                bits: 40,
                res: at(r1),
                a: at(a1),
            },
            OpCode::UnspreadIntn {
                from_bits: 129,
                odd_bits: 64,
                even_bits: 65,
                bits: 129,
                odd: at(odd2),
                even: at(even2),
                a: at(a2),
            },
            OpCode::UnspreadIntn {
                from_bits: 100,
                odd_bits: 50,
                even_bits: 50,
                bits: 70,
                odd: at(odd3),
                even: at(even3),
                a: at(a3),
            },
            OpCode::SpreadU32ToU64 {
                res: at(r4),
                val: at(a4),
                bits: 31,
            },
            OpCode::UnspreadU64ToU32 {
                res_odd: at(odd5),
                res_even: at(even5),
                val: at(a5),
                bits: 63,
            },
            OpCode::Trap {},
        ];
        let locations = vec![location("main", 1); code.len()];
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: FRAME,
                code,
                source_locations: locations,
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(FRAME as u64, &mut vm);
        for cell in 0..FRAME {
            frame.write_u64(cell as isize, GARBAGE);
        }
        for (position, value) in [
            (a1, &spread_in),
            (a2, &unspread_odd_in),
            (a3, &unspread_short_in),
            (a4, &narrow_spread_in),
            (a5, &narrow_unspread_in),
        ] {
            for (i, &limb) in value.limbs().iter().enumerate() {
                frame.write_u64((position + i) as isize, limb);
            }
        }

        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };

        let read = |position: usize, want: &IntBits| -> Vec<u64> {
            (0..want.limb_count())
                .map(|i| frame.read_u64((position + i) as isize))
                .collect()
        };
        let check = |what: &str, position: usize, want: &IntBits| {
            assert_eq!(read(position, want), want.limbs(), "{what}");
        };

        check("spread_intn", r1, &spread_in.spread(40));
        assert_eq!(
            frame.read_u64(after_r1 as isize),
            GARBAGE,
            "spread_intn wrote past its result"
        );
        let (odd, even) = unspread_odd_in.unspread(129);
        check("unspread_intn's odd stream at 129 bits", odd2, &odd);
        check("unspread_intn's even stream at 129 bits", even2, &even);
        let (odd, even) = unspread_short_in.unspread(70);
        check("unspread_intn's odd stream of 70 bits of 100", odd3, &odd);
        check(
            "unspread_intn's even stream of 70 bits of 100",
            even3,
            &even,
        );
        check("spread_u32_to_u64", r4, &narrow_spread_in.spread(31));
        let (odd, even) = narrow_unspread_in.unspread(63);
        check("unspread_u64_to_u32's odd stream", odd5, &odd);
        check("unspread_u64_to_u32's even stream", even5, &even);

        frame.pop(&mut vm);
    }

    /// The other half of the overlap check: a scalar result inside a wide operand.
    ///
    /// `eq_intn` has no result _slice_, so the slice-against-slice check never runs for it. What
    /// would corrupt it is a write through its `#[out]` into cells one of its operands is reading,
    /// which is undefined behavior for the shared slice however the pointer was obtained.
    #[test]
    #[should_panic(expected = "overlap")]
    fn a_scalar_result_inside_a_wide_operand_is_caught() {
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 12,
                // `res` is one cell at 1, inside `a`'s three cells at 0.
                code: vec![
                    OpCode::EqIntn {
                        bits: 192,
                        res: FramePosition(1),
                        a: FramePosition(0),
                        b: FramePosition(4),
                    },
                    OpCode::Trap {},
                ],
                source_locations: vec![location("main", 1); 2],
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };
        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);
        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(12, &mut vm);
        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };
    }

    /// The two wide shapes the round trip above does not reach: `not_intn`, the only one-operand
    /// `_intn` opcode, and `assert_eq_intn`, whose instruction length (`pc.offset(4)`) is written
    /// by hand. A wrong length resumes dispatch on an operand word, so the check is that the next
    /// instruction runs.
    #[test]
    fn the_remaining_wide_shapes_survive_dispatch() {
        const BITS: u64 = 192;
        let (a, b, complement) = (0usize, 3, 6);

        let code = vec![
            OpCode::AssertEqIntn {
                bits: BITS,
                a: FramePosition(a),
                b: FramePosition(b),
            },
            OpCode::NotIntn {
                bits: BITS,
                res: FramePosition(complement),
                a: FramePosition(a),
            },
            OpCode::Trap {},
        ];
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 12,
                source_locations: vec![location("main", 1); code.len()],
                code,
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(12, &mut vm);
        // A pushed frame is `alloc`ated and not zeroed, so every cell an operand covers is written.
        for cell in 0..12 {
            frame.write_u64(cell, 0);
        }
        for (i, word) in [7u64, 0, u64::MAX].into_iter().enumerate() {
            frame.write_u64((a + i) as isize, word);
            frame.write_u64((b + i) as isize, word);
        }

        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };

        let got: Vec<u64> = (0..3)
            .map(|i| frame.read_u64((complement + i) as isize))
            .collect();
        assert_eq!(
            got,
            vec![!7u64, u64::MAX, 0],
            "the assertion passed but did not resume on the instruction after it"
        );

        frame.pop(&mut vm);
    }

    /// Every two-operand `_intn` opcode, and the round trip through a field element, through real
    /// dispatch against the model.
    ///
    /// The sweeps in `int_limbs` call the bodies directly, and the round trips above each name a
    /// handful of opcodes; this is the one that reaches every opcode's handler from its encoding.
    /// The frame starts as garbage so a cell an opcode fails to write shows. A division by zero is
    /// skipped where the model leaves its pattern unspecified.
    #[test]
    fn every_wide_opcode_agrees_with_the_model_through_dispatch() {
        use mavros_int_semantics::{CmpOp, IntBits, IntOp, residue};

        const GARBAGE: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        type Arith = fn(u64, FramePosition, FramePosition, FramePosition) -> OpCode;
        type Compare = fn(u64, FramePosition, FramePosition, FramePosition) -> OpCode;
        let arith: [(IntOp, Arith); 13] = [
            (IntOp::UAdd, |bits, res, a, b| OpCode::AddIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::USub, |bits, res, a, b| OpCode::SubIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::UMul, |bits, res, a, b| OpCode::MulIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::UDiv, |bits, res, a, b| OpCode::UdivIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::URem, |bits, res, a, b| OpCode::UremIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::SDiv, |bits, res, a, b| OpCode::SdivIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::SRem, |bits, res, a, b| OpCode::SremIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::And, |bits, res, a, b| OpCode::AndIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::Or, |bits, res, a, b| OpCode::OrIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::Xor, |bits, res, a, b| OpCode::XorIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::Shl, |bits, res, a, b| OpCode::ShlIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::UShr, |bits, res, a, b| OpCode::UshrIntn {
                bits,
                res,
                a,
                b,
            }),
            (IntOp::SShr, |bits, res, a, b| OpCode::AshrIntn {
                bits,
                res,
                a,
                b,
            }),
        ];
        let compare: [(CmpOp, Compare); 3] = [
            (CmpOp::Eq, |bits, res, a, b| OpCode::EqIntn {
                bits,
                res,
                a,
                b,
            }),
            (CmpOp::ULt, |bits, res, a, b| OpCode::UltIntn {
                bits,
                res,
                a,
                b,
            }),
            (CmpOp::SLt, |bits, res, a, b| OpCode::SltIntn {
                bits,
                res,
                a,
                b,
            }),
        ];

        // Two widths past the double lane that are not a power of two, where a shift reduces its
        // amount modulo the width, and one that is, where it masks.
        for bits in [129usize, 192, 256] {
            let cells = IntBits::limbs_for_bits(bits);
            let values = [
                IntBits::zero(bits),
                IntBits::one(bits),
                IntBits::from_u128(bits, 7),
                IntBits::from_u128(bits, u128::from(u64::MAX)),
                IntBits::from_signed(bits, &IntBits::signed_min(bits)),
                IntBits::all_ones(bits),
            ];
            for lhs in &values {
                for rhs in &values {
                    // `a`, `b`, a result per arithmetic opcode, a cell per comparison, and the
                    // field element and the integer the round trip comes back as.
                    let (a, b) = (0, cells);
                    let arith_at = |i: usize| 2 * cells + i * cells;
                    let compare_at = |i: usize| arith_at(arith.len()) + i;
                    let field_at = compare_at(compare.len());
                    let back_at =
                        field_at + <Bn254 as mavros_artifacts::MavrosField>::STORAGE_CELLS;
                    let frame_size = back_at + cells;
                    let at = FramePosition;

                    let mut code: Vec<OpCode> = arith
                        .iter()
                        .enumerate()
                        .map(|(i, (_, op))| op(bits as u64, at(arith_at(i)), at(a), at(b)))
                        .collect();
                    code.extend(
                        compare
                            .iter()
                            .enumerate()
                            .map(|(i, (_, op))| op(bits as u64, at(compare_at(i)), at(a), at(b))),
                    );
                    // A width the field carries injectively, so the value survives the round trip.
                    let crosses = bits < 254;
                    if crosses {
                        code.push(OpCode::Bn254CastIntnToField {
                            bits: bits as u64,
                            res: at(field_at),
                            a: at(a),
                        });
                        code.push(OpCode::Bn254CastFieldToIntn {
                            bits: bits as u64,
                            res: at(back_at),
                            a: at(field_at),
                        });
                    }
                    code.push(OpCode::Trap {});

                    let program = Program {
                        field: FieldId::Bn254,
                        constraint_layouts: None,
                        functions: vec![Function {
                            name: "main".to_string(),
                            frame_size,
                            source_locations: vec![location("main", 1); code.len()],
                            code,
                        }],
                        entry_points: vec![0],
                        entry_blob_cell_count: 0,
                        global_frame_size: 0,
                        constant_pool: Vec::new(),
                    };
                    let (mut binary, debug_info) = program.to_binary_and_debug_info();
                    let header = parse_program_header(&binary);
                    crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

                    let mut vm = empty_witgen_vm::<Bn254>();
                    vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
                    let frame = Frame::base_frame(frame_size as u64, &mut vm);
                    for cell in 0..frame_size {
                        frame.write_u64(cell as isize, GARBAGE);
                    }
                    for (i, &word) in lhs.limbs().iter().enumerate() {
                        frame.write_u64((a + i) as isize, word);
                    }
                    for (i, &word) in rhs.limbs().iter().enumerate() {
                        frame.write_u64((b + i) as isize, word);
                    }

                    let entry = header.entry_points[0];
                    unsafe {
                        crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm)
                    };

                    let read = |at: usize| -> Vec<u64> {
                        (0..cells)
                            .map(|i| frame.read_u64((at + i) as isize))
                            .collect()
                    };
                    for (i, (op, _)) in arith.iter().enumerate() {
                        if let Some(want) = residue(*op, lhs, rhs) {
                            assert_eq!(
                                read(arith_at(i)),
                                want.limbs(),
                                "{op:?}({lhs:?}, {rhs:?}) at {bits} bits"
                            );
                        }
                    }
                    for (i, (op, _)) in compare.iter().enumerate() {
                        assert_eq!(
                            frame.read_u64(compare_at(i) as isize),
                            u64::from(lhs.compare(*op, rhs)),
                            "{op:?}({lhs:?}, {rhs:?}) at {bits} bits"
                        );
                    }
                    if crosses {
                        assert_eq!(
                            read(back_at),
                            lhs.limbs(),
                            "{lhs:?} at {bits} bits through a field element"
                        );
                    }

                    frame.pop(&mut vm);
                }
            }
        }
    }

    /// The double lane wraps at its operand's width, not at the width of its two cells.
    #[test]
    fn the_double_lane_wraps_at_the_operand_width() {
        const BITS: u64 = 96;
        let (a, b, sum) = (2usize, 4, 6);

        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 12,
                code: vec![
                    OpCode::AddInt128 {
                        res: FramePosition(sum),
                        a: FramePosition(a),
                        b: FramePosition(b),
                        bits: BITS,
                    },
                    OpCode::Trap {},
                ],
                source_locations: vec![location("main", 1); 2],
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(12, &mut vm);

        // A pushed frame is `alloc`ated, not zeroed, so every cell read is written here, including
        // the high cell of a small addend.
        for cell in 0..12 {
            frame.write_u64(cell, 0);
        }

        // The largest value 96 bits holds, plus one: zero at 96 bits, and `2^96` at 128.
        frame.write_u64(a as isize, u64::MAX);
        frame.write_u64(a as isize + 1, 0xFFFF_FFFF);
        frame.write_u64(b as isize, 1);

        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };

        assert_eq!(
            (
                frame.read_u64(sum as isize),
                frame.read_u64(sum as isize + 1)
            ),
            (0, 0),
            "the sum wrapped at 128 bits rather than at 96"
        );

        frame.pop(&mut vm);
    }

    /// Only SSA keeps a result off its operands, and that is a property of the frame layouter in
    /// another crate, so the opcode checks for overlap itself.
    #[test]
    #[should_panic(expected = "overlap")]
    fn a_result_sharing_cells_with_an_operand_is_caught() {
        const BITS: u64 = 192;
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 12,
                // `res` at cell 3 covers 3..6 and `b` at cell 5 covers 5..8.
                code: vec![
                    OpCode::AddIntn {
                        bits: BITS,
                        res: FramePosition(3),
                        a: FramePosition(0),
                        b: FramePosition(5),
                    },
                    OpCode::Trap {},
                ],
                source_locations: vec![location("main", 1); 2],
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (mut binary, debug_info) = program.to_binary_and_debug_info();
        let header = parse_program_header(&binary);
        crate::interpreter::prepare_dispatch(&mut binary, header.code_start);

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);
        let frame = Frame::base_frame(12, &mut vm);
        let entry = header.entry_points[0];
        unsafe { crate::interpreter::dispatch(binary.as_ptr().add(entry + 2), frame, &mut vm) };
    }

    #[test]
    fn indexed_accesses_trap_or_advance() {
        // Two four-word elements: index 1 is valid, 2 is out of bounds, and
        // 1 << 62 would wrap to zero if multiplied by the stride before checking.
        for index in [1, 2, 1 << 62] {
            for opcode in [
                OpCode::ArrayGet {
                    res: FramePosition(2),
                    array: FramePosition(6),
                    index: FramePosition(7),
                    stride: 4,
                },
                OpCode::ArraySet {
                    res: FramePosition(2),
                    array: FramePosition(6),
                    index: FramePosition(7),
                    source: FramePosition(8),
                    stride: 4,
                },
                OpCode::BlobGet {
                    res: FramePosition(2),
                    source: FramePosition(8),
                    index: FramePosition(7),
                    stride: 4,
                    len: 2,
                },
            ] {
                let mut vm = empty_witgen_vm::<Bn254>();
                let frame = Frame::base_frame(16, &mut vm);
                let array = BoxedValue::alloc(BoxedLayout::array(8, false), &mut vm);
                let initial = [10, 11, 12, 13, 14, 15, 16, 17];
                unsafe {
                    ptr::copy_nonoverlapping(initial.as_ptr(), array.data(), 8);
                    ptr::write_bytes(frame.data, 0, 16);
                    *frame.data.add(6) = array.0 as u64;
                    *frame.data.add(7) = index;
                    ptr::copy_nonoverlapping(initial.as_ptr(), frame.data.add(8), 8);
                }
                let mut binary = Vec::new();
                opcode.to_binary(&mut binary, &mut Vec::new());
                let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
                let output = unsafe { std::slice::from_raw_parts(frame.data.add(2), 4) };
                let contents = unsafe { std::slice::from_raw_parts(array.data(), 8) };
                if index == 1 {
                    assert!(!vm.trapped, "{opcode}");
                    assert_eq!(next_pc, unsafe { binary.as_ptr().add(binary.len()) });
                    match opcode {
                        OpCode::ArraySet { .. } => {
                            assert_eq!(output[0], array.0 as u64);
                            assert_eq!(contents, &[10, 11, 12, 13, 10, 11, 12, 13]);
                        }
                        _ => assert_eq!(output, &[14, 15, 16, 17]),
                    }
                } else {
                    assert!(vm.trapped, "{opcode}, index={index}");
                    assert!(next_pc.is_null());
                    let (operation, kind) = match opcode {
                        OpCode::ArrayGet { .. } => ("array_get", "array"),
                        OpCode::ArraySet { .. } => ("array_set", "array"),
                        _ => ("blob_get", "blob"),
                    };
                    assert_eq!(
                        vm.trap_message.as_deref(),
                        Some(
                            format!(
                                "{operation}: index {index} out of bounds for {kind} of length 2"
                            )
                            .as_str()
                        )
                    );
                    assert_eq!(output, &[0; 4]);
                    assert_eq!(contents, initial);
                }
                array.dec_rc(&mut vm);
                frame.pop(&mut vm);
            }
        }
    }

    /// An integer read copies its words, traps past the blob's end, and traps on a top word with a
    /// bit at or above its width.
    #[test]
    fn a_blob_read_decodes_an_integer_or_traps() {
        enum Expect {
            Words(&'static [u64]),
            PastTheEnd,
            NoInteger,
        }
        // The blob's cells are 10 to 17. Ten is `0b1010`, so it holds an `int4` but no `int3`, and
        // a top word of sixteen fits five bits but not one.
        for (offset, bits, expected) in [
            (0, 64usize, Expect::Words(&[10])),
            (4, 256, Expect::Words(&[14, 15, 16, 17])),
            (5, 192, Expect::Words(&[15, 16, 17])),
            (0, 4, Expect::Words(&[10])),
            (4, 133, Expect::Words(&[14, 15, 16])),
            (0, 3, Expect::NoInteger),
            (4, 129, Expect::NoInteger),
            (6, 192, Expect::PastTheEnd),
            (1 << 62, 64, Expect::PastTheEnd),
            (0, 576, Expect::PastTheEnd),
        ] {
            let width = bits.div_ceil(64);
            let opcode = OpCode::BlobReadInt {
                res: FramePosition(2),
                source: FramePosition(16),
                offset: FramePosition(7),
                bits,
                len: 8,
            };
            let mut vm = empty_witgen_vm::<Bn254>();
            let frame = Frame::base_frame(24, &mut vm);
            unsafe {
                ptr::write_bytes(frame.data, 0, 24);
                *frame.data.add(7) = offset;
                ptr::copy_nonoverlapping(
                    [10, 11, 12, 13, 14, 15, 16, 17].as_ptr(),
                    frame.data.add(16),
                    8,
                );
            }
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
            let output = unsafe { std::slice::from_raw_parts(frame.data.add(2), width.min(5)) };
            let message = match expected {
                Expect::Words(cells) => {
                    assert!(!vm.trapped, "{opcode}");
                    assert_eq!(next_pc, unsafe { binary.as_ptr().add(binary.len()) });
                    assert_eq!(output, cells, "{opcode}");
                    frame.pop(&mut vm);
                    continue;
                }
                Expect::PastTheEnd => {
                    format!("blob_read: {width} cells at {offset} out of bounds for blob of 8")
                }
                Expect::NoInteger => format!("blob_read: the cells at {offset} hold no int{bits}"),
            };
            assert!(vm.trapped, "{opcode}, offset={offset}");
            assert!(next_pc.is_null());
            assert_eq!(vm.trap_message.as_deref(), Some(message.as_str()));
            assert!(output.iter().all(|cell| *cell == 0), "{opcode}");
            frame.pop(&mut vm);
        }
    }

    /// A field read decodes storage cells below the modulus, and traps on any at or past it.
    #[test]
    fn a_blob_read_decodes_a_field_element_or_traps() {
        fn check<F: mavros_artifacts::MavrosField>(
            pick: fn(FieldOpCode) -> OpCode,
            cells: &[u64],
            expected: Option<F>,
        ) {
            let opcode = pick(FieldOpCode::BlobReadField {
                res: FramePosition(2),
                source: FramePosition(16),
                offset: FramePosition(7),
                len: F::STORAGE_CELLS,
            });
            let mut vm = empty_witgen_vm::<F>();
            let frame = Frame::base_frame(24, &mut vm);
            unsafe {
                ptr::write_bytes(frame.data, 0, 24);
                ptr::copy_nonoverlapping(cells.as_ptr(), frame.data.add(16), cells.len());
            }
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
            match expected {
                Some(element) => {
                    assert!(!vm.trapped, "{opcode}");
                    assert_eq!(next_pc, unsafe { binary.as_ptr().add(binary.len()) });
                    assert_eq!(frame.read_field::<F>(2), element, "{opcode}");
                }
                None => {
                    assert!(vm.trapped, "{opcode}");
                    assert!(next_pc.is_null());
                    assert_eq!(
                        vm.trap_message.as_deref(),
                        Some("blob_read: the cells at 0 hold no field element")
                    );
                }
            }
            frame.pop(&mut vm);
        }
        fn honest<F: mavros_artifacts::MavrosField>(element: F) -> Vec<u64> {
            let mut cells = vec![0; F::STORAGE_CELLS];
            element.to_frame_cells(&mut cells);
            cells
        }

        let largest = -<Bn254 as mavros_artifacts::MavrosField>::ONE;
        check(FieldOpCode::bn254, &honest(largest), Some(largest));
        let modulus = <Bn254 as ark_ff::PrimeField>::MODULUS.0;
        check::<Bn254>(FieldOpCode::bn254, &modulus, None);
        check::<Bn254>(FieldOpCode::bn254, &[u64::MAX; 4], None);

        let largest = -Goldilocks::ONE;
        check(FieldOpCode::goldilocks, &honest(largest), Some(largest));
        let modulus = mavros_artifacts::field::goldilocks::MODULUS;
        check::<Goldilocks>(FieldOpCode::goldilocks, &[modulus], None);
        check::<Goldilocks>(FieldOpCode::goldilocks, &[u64::MAX], None);
    }

    #[test]
    fn zero_stride_is_invalid_bytecode_not_a_program_trap() {
        let array = BoxedValue(ptr::null_mut());
        let frame = Frame {
            data: ptr::null_mut(),
        };
        let mut vm = empty_witgen_vm::<Bn254>();
        // The invariant must be checked before touching any of these null pointers.
        for operation in ["array_get", "array_set", "blob_get", "slice_len"] {
            let panic =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match operation {
                    "array_get" => {
                        array_get(ptr::null(), frame, &mut vm, ptr::null_mut(), array, 0, 0);
                    }
                    "array_set" => {
                        array_set(
                            ptr::null(),
                            frame,
                            &mut vm,
                            ptr::null_mut(),
                            array,
                            0,
                            FramePosition(0),
                            0,
                        );
                    }
                    "blob_get" => {
                        blob_get(
                            ptr::null(),
                            frame,
                            &mut vm,
                            ptr::null_mut(),
                            FramePosition(0),
                            0,
                            0,
                            2,
                        );
                    }
                    _ => slice_len(ptr::null_mut(), array, 0),
                }))
                .expect_err("zero stride must panic");
            let message = panic.downcast_ref::<&str>().unwrap();
            assert!(
                message.contains("stride must be nonzero"),
                "{operation}: {message}"
            );
            assert!(!vm.trapped);
        }
    }

    #[test]
    fn every_raw_opcode_uses_the_serialized_instruction_boundary() {
        use FramePosition as P;
        let mut covered = Vec::new();
        for opcode in [
            OpCode::Jmp {
                target: JumpTarget(0),
            },
            OpCode::JmpIf {
                cond: P(2),
                if_t: JumpTarget(0),
                if_f: JumpTarget(0),
            },
            OpCode::Call {
                func: JumpTarget(0),
                args: vec![],
                ret: P(10),
            },
            OpCode::Call {
                func: JumpTarget(0),
                args: vec![(1, P(2)), (4, P(6))],
                ret: P(10),
            },
            OpCode::Ret {},
            OpCode::Trap {},
            OpCode::Bn254R1C {
                a: P(2),
                b: P(2),
                c: P(2),
            },
            OpCode::GoldilocksR1C {
                a: P(2),
                b: P(2),
                c: P(2),
            },
            OpCode::Bls12381R1C {
                a: P(2),
                b: P(2),
                c: P(2),
            },
            OpCode::Bn254WriteWitness { val: P(2) },
            OpCode::GoldilocksWriteWitness { val: P(2) },
            OpCode::Bls12381WriteWitness { val: P(2) },
            OpCode::ArrayGet {
                res: P(10),
                array: P(20),
                index: P(2),
                stride: 4,
            },
            OpCode::ArraySet {
                res: P(10),
                array: P(20),
                index: P(2),
                source: P(6),
                stride: 4,
            },
            OpCode::BlobGet {
                res: P(10),
                source: P(6),
                index: P(2),
                stride: 4,
                len: 2,
            },
            OpCode::BlobReadInt {
                res: P(10),
                source: P(6),
                offset: P(2),
                bits: 256,
                len: 8,
            },
            OpCode::Bn254BlobReadField {
                res: P(10),
                source: P(6),
                offset: P(2),
                len: 8,
            },
            OpCode::GoldilocksBlobReadField {
                res: P(10),
                source: P(6),
                offset: P(2),
                len: 8,
            },
            OpCode::Bls12381BlobReadField {
                res: P(10),
                source: P(6),
                offset: P(2),
                len: 8,
            },
            OpCode::AssertEqInt { a: P(2), b: P(2) },
            OpCode::AssertEqInt128 { a: P(2), b: P(2) },
            OpCode::AssertEqIntn {
                bits: 192,
                a: P(2),
                b: P(6),
            },
            OpCode::Bn254AssertEqField { a: P(2), b: P(2) },
            OpCode::GoldilocksAssertEqField { a: P(2), b: P(2) },
            OpCode::Bls12381AssertEqField { a: P(2), b: P(2) },
            OpCode::GoldilocksRangecheck {
                val: P(2),
                max_bits: 8,
            },
            OpCode::Bls12381Rangecheck {
                val: P(2),
                max_bits: 8,
            },
            OpCode::Bn254Rangecheck {
                val: P(2),
                max_bits: 8,
            },
            OpCode::Bn254SpreadLookupField {
                val: P(2),
                result: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::GoldilocksSpreadLookupField {
                val: P(2),
                result: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::Bls12381SpreadLookupField {
                val: P(2),
                result: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::Bn254Pow2LookupField {
                amount: P(2),
                factor: P(2),
                flag: P(2),
                size: 1,
            },
            OpCode::GoldilocksPow2LookupField {
                amount: P(2),
                factor: P(2),
                flag: P(2),
                size: 1,
            },
            OpCode::Bls12381Pow2LookupField {
                amount: P(2),
                factor: P(2),
                flag: P(2),
                size: 1,
            },
            OpCode::Bn254RngchkField {
                val: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::GoldilocksRngchkField {
                val: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::Bls12381RngchkField {
                val: P(2),
                flag: P(2),
                bits: 1,
            },
            OpCode::Bn254ArrayLookupField {
                array: P(20),
                index: P(2),
                result: P(2),
                flag: P(2),
                stride: 4,
                elem_kind: ELEM_FIELD,
            },
            OpCode::GoldilocksArrayLookupField {
                array: P(20),
                index: P(2),
                result: P(2),
                flag: P(2),
                stride: 4,
                elem_kind: ELEM_FIELD,
            },
            OpCode::Bls12381ArrayLookupField {
                array: P(20),
                index: P(2),
                result: P(2),
                flag: P(2),
                stride: 4,
                elem_kind: ELEM_FIELD,
            },
        ] {
            // Separate tape regions keep every forward opcode's writes in allocated storage, and
            // each field's copies run on tapes of that field.
            let mut bn254_tapes = vec![Bn254::ZERO; 8 * 16];
            let mut goldilocks_tapes = vec![Goldilocks::ZERO; 8 * 16];
            let mut bls12_381_tapes = vec![Bls12_381::ZERO; 8 * 16];
            let name = opcode.to_string();
            let mut vm = if name.starts_with("goldilocks_") {
                witgen_vm_on(&mut goldilocks_tapes)
            } else if name.starts_with("bls12_381_") {
                witgen_vm_on(&mut bls12_381_tapes)
            } else {
                witgen_vm_on(&mut bn254_tapes)
            };
            let frame = Frame::base_frame(24, &mut vm);
            let array = BoxedValue::alloc(BoxedLayout::array(8, false), &mut vm);
            unsafe {
                ptr::write_bytes(frame.data, 0, 24);
                ptr::write_bytes(array.data(), 0, 8);
                *frame.data.add(20) = array.0 as u64;
            }
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let id = binary[0] as usize;
            covered.push(id);
            let end = OpCode::next_opcode(&binary, 0);
            // Append a callee header and instruction for Call, or a jump destination.
            binary.extend([8, 0]);
            match opcode {
                OpCode::Jmp { .. } => binary[1] = end as u64,
                OpCode::JmpIf { .. } => {
                    binary[2] = end as u64;
                    binary[3] = end as u64;
                }
                OpCode::Call { .. } => binary[1] = (end + 1) as u64,
                _ => {}
            }
            let expected = unsafe { binary.as_ptr().add(end) };
            let (next_pc, next_frame) = DISPATCH[id](binary.as_ptr(), frame, &mut vm);
            match opcode {
                OpCode::Call { .. } => {
                    assert_eq!(next_pc, unsafe { expected.add(1) });
                    let (return_pc, caller) = ret(next_pc, next_frame, &mut vm);
                    assert_eq!(return_pc, expected, "{opcode}");
                    assert_eq!(caller.data, frame.data);
                }
                OpCode::Ret { .. } | OpCode::Trap { .. } => assert!(next_pc.is_null()),
                _ => {
                    assert!(!vm.trapped, "{opcode}");
                    assert_eq!(next_pc, expected, "{opcode}");
                    assert_eq!(next_frame.data, frame.data);
                }
            }
            array.dec_rc(&mut vm);
            if !matches!(opcode, OpCode::Ret { .. }) {
                frame.pop(&mut vm);
            }
        }
        covered.sort_unstable();
        covered.dedup();
        assert_eq!(
            covered, RAW_OPCODES,
            "add a dispatch case for each new raw opcode"
        );
    }

    /// An opcode's number is its index in the generated list (the declared opcodes, a field
    /// opcode standing as its first field's copy, then each further field's copies), so
    /// inserting, removing or reordering an opcode renumbers every later one and breaks every
    /// compiled program. Byte sizes cannot see that, so this table pins the numbers, and a change
    /// to existing production numbers must bump [`PROGRAM_FORMAT_VERSION`]. Appending a declared
    /// opcode also shifts the copies of Goldilocks and BLS12-381, which are persisted in artifacts.
    #[test]
    fn opcode_numbers_are_pinned() {
        assert_eq!(
            PROGRAM_FORMAT_VERSION, 6,
            "the format version these numbers belong to"
        );
        let pinned: &[(usize, &str)] = &[
            (0, "jmp"),
            (1, "jmp_if"),
            (2, "call"),
            (3, "ret"),
            (4, "trap"),
            (5, "bn254_r1c"),
            (6, "bn254_write_witness"),
            (7, "bn254_reserve_entry_columns"),
            (8, "bn254_write_witness_at"),
            (9, "nop"),
            (10, "mov_const"),
            (11, "mov_frame"),
            (12, "write_ptr"),
            (13, "add_int"),
            (14, "sub_int"),
            (15, "mul_int"),
            (16, "add_int128"),
            (17, "sub_int128"),
            (18, "mul_int128"),
            (19, "udiv_int"),
            (20, "urem_int"),
            (21, "sdiv_int"),
            (22, "srem_int"),
            (23, "udiv_int128"),
            (24, "urem_int128"),
            (25, "sdiv_int128"),
            (26, "srem_int128"),
            (27, "and_int"),
            (28, "or_int"),
            (29, "xor_int"),
            (30, "and_int128"),
            (31, "or_int128"),
            (32, "xor_int128"),
            (33, "shl_int"),
            (34, "ushr_int"),
            (35, "ashr_int"),
            (36, "shl_int128"),
            (37, "ushr_int128"),
            (38, "ashr_int128"),
            (39, "not_int"),
            (40, "not_int128"),
            (41, "eq_int"),
            (42, "ult_int"),
            (43, "eq_int128"),
            (44, "bn254_eq_field"),
            (45, "bn254_lt_field"),
            (46, "ult_int128"),
            (47, "slt_int"),
            (48, "slt_int128"),
            (49, "truncate_int"),
            (50, "truncate_int128"),
            (51, "add_intn"),
            (52, "sub_intn"),
            (53, "mul_intn"),
            (54, "udiv_intn"),
            (55, "urem_intn"),
            (56, "sdiv_intn"),
            (57, "srem_intn"),
            (58, "and_intn"),
            (59, "or_intn"),
            (60, "xor_intn"),
            (61, "not_intn"),
            (62, "shl_intn"),
            (63, "ushr_intn"),
            (64, "ashr_intn"),
            (65, "eq_intn"),
            (66, "ult_intn"),
            (67, "slt_intn"),
            (68, "cast_intn"),
            (69, "bn254_add_field"),
            (70, "bn254_sub_field"),
            (71, "bn254_div_field"),
            (72, "bn254_mul_field"),
            (73, "bn254_cast_field_to_int"),
            (74, "bn254_cast_field_to_int128"),
            (75, "bn254_cast_int_to_field"),
            (76, "bn254_cast_int128_to_field"),
            (77, "bn254_cast_field_to_intn"),
            (78, "bn254_cast_intn_to_field"),
            (79, "array_alloc"),
            (80, "array_alloc_from_frame"),
            (81, "array_alloc_repeated"),
            (82, "ref_alloc"),
            (83, "ref_store"),
            (84, "ref_load"),
            (85, "array_get"),
            (86, "blob_get"),
            (87, "blob_read_int"),
            (88, "bn254_blob_read_field"),
            (89, "array_set"),
            (90, "slice_len"),
            (91, "slice_push"),
            (92, "inc_rc"),
            (93, "dec_rc"),
            (94, "bn254_bump_da"),
            (95, "bn254_bump_db"),
            (96, "bn254_bump_dc"),
            (97, "bn254_next_d_coeff"),
            (98, "fresh_witness"),
            (99, "ad_reserve_entry_columns"),
            (100, "fresh_witness_at"),
            (101, "bn254_pure_to_witness_ref"),
            (102, "bn254_mul_const"),
            (103, "bn254_add_boxed"),
            (104, "assert_eq_int"),
            (105, "assert_eq_int128"),
            (106, "assert_eq_intn"),
            (107, "bn254_assert_eq_field"),
            (108, "bn254_rangecheck"),
            (109, "bn254_to_bytes_be"),
            (110, "bn254_to_bytes_le"),
            (111, "bn254_to_bits_le"),
            (112, "bn254_to_bits_be"),
            (113, "spread_u32_to_u64"),
            (114, "unspread_u64_to_u32"),
            (115, "spread_intn"),
            (116, "unspread_intn"),
            (117, "bn254_spread_lookup_field"),
            (118, "bn254_dspread_lookup_field"),
            (119, "bn254_pow2_lookup_field"),
            (120, "bn254_dpow2_lookup_field"),
            (121, "bn254_rngchk_field"),
            (122, "bn254_array_lookup_field"),
            (123, "bn254_drngchk_field"),
            (124, "bn254_darray_lookup_field"),
            (125, "init_global"),
            (126, "read_global"),
            (127, "drop_global"),
            (128, "mov_const_pool"),
            (129, "verifier_reserve_entry_columns"),
            (130, "bn254_verifier_read_witness_at"),
            (131, "bn254_verifier_read_witness"),
            (132, "bn254_verifier_constant"),
            (133, "bn254_verifier_next_coeff"),
            (134, "bn254_verifier_accumulate"),
            (135, "bn254_verifier_rngchk_field"),
            (136, "bn254_verifier_spread_lookup_field"),
            (137, "bn254_verifier_pow2_lookup_field"),
            (138, "bn254_verifier_array_lookup_field"),
            // Goldilocks' copies: appended after every declared opcode, so they move whenever
            // an opcode is declared.
            (139, "goldilocks_r1c"),
            (140, "goldilocks_write_witness"),
            (141, "goldilocks_reserve_entry_columns"),
            (142, "goldilocks_write_witness_at"),
            (143, "goldilocks_eq_field"),
            (144, "goldilocks_lt_field"),
            (145, "goldilocks_add_field"),
            (146, "goldilocks_sub_field"),
            (147, "goldilocks_div_field"),
            (148, "goldilocks_mul_field"),
            (149, "goldilocks_cast_field_to_int"),
            (150, "goldilocks_cast_field_to_int128"),
            (151, "goldilocks_cast_int_to_field"),
            (152, "goldilocks_cast_int128_to_field"),
            (153, "goldilocks_cast_field_to_intn"),
            (154, "goldilocks_cast_intn_to_field"),
            (155, "goldilocks_blob_read_field"),
            (156, "goldilocks_bump_da"),
            (157, "goldilocks_bump_db"),
            (158, "goldilocks_bump_dc"),
            (159, "goldilocks_next_d_coeff"),
            (160, "goldilocks_pure_to_witness_ref"),
            (161, "goldilocks_mul_const"),
            (162, "goldilocks_add_boxed"),
            (163, "goldilocks_assert_eq_field"),
            (164, "goldilocks_rangecheck"),
            (165, "goldilocks_to_bytes_be"),
            (166, "goldilocks_to_bytes_le"),
            (167, "goldilocks_to_bits_le"),
            (168, "goldilocks_to_bits_be"),
            (169, "goldilocks_spread_lookup_field"),
            (170, "goldilocks_dspread_lookup_field"),
            (171, "goldilocks_pow2_lookup_field"),
            (172, "goldilocks_dpow2_lookup_field"),
            (173, "goldilocks_rngchk_field"),
            (174, "goldilocks_array_lookup_field"),
            (175, "goldilocks_drngchk_field"),
            (176, "goldilocks_darray_lookup_field"),
            (177, "goldilocks_verifier_read_witness_at"),
            (178, "goldilocks_verifier_read_witness"),
            (179, "goldilocks_verifier_constant"),
            (180, "goldilocks_verifier_next_coeff"),
            (181, "goldilocks_verifier_accumulate"),
            (182, "goldilocks_verifier_rngchk_field"),
            (183, "goldilocks_verifier_spread_lookup_field"),
            (184, "goldilocks_verifier_pow2_lookup_field"),
            (185, "goldilocks_verifier_array_lookup_field"),
            // The BLS12-381 copies follow the Goldilocks copies, so they move whenever an opcode is
            // declared, as the Goldilocks copies do.
            (186, "bls12_381_r1c"),
            (187, "bls12_381_write_witness"),
            (188, "bls12_381_reserve_entry_columns"),
            (189, "bls12_381_write_witness_at"),
            (190, "bls12_381_eq_field"),
            (191, "bls12_381_lt_field"),
            (192, "bls12_381_add_field"),
            (193, "bls12_381_sub_field"),
            (194, "bls12_381_div_field"),
            (195, "bls12_381_mul_field"),
            (196, "bls12_381_cast_field_to_int"),
            (197, "bls12_381_cast_field_to_int128"),
            (198, "bls12_381_cast_int_to_field"),
            (199, "bls12_381_cast_int128_to_field"),
            (200, "bls12_381_cast_field_to_intn"),
            (201, "bls12_381_cast_intn_to_field"),
            (202, "bls12_381_blob_read_field"),
            (203, "bls12_381_bump_da"),
            (204, "bls12_381_bump_db"),
            (205, "bls12_381_bump_dc"),
            (206, "bls12_381_next_d_coeff"),
            (207, "bls12_381_pure_to_witness_ref"),
            (208, "bls12_381_mul_const"),
            (209, "bls12_381_add_boxed"),
            (210, "bls12_381_assert_eq_field"),
            (211, "bls12_381_rangecheck"),
            (212, "bls12_381_to_bytes_be"),
            (213, "bls12_381_to_bytes_le"),
            (214, "bls12_381_to_bits_le"),
            (215, "bls12_381_to_bits_be"),
            (216, "bls12_381_spread_lookup_field"),
            (217, "bls12_381_dspread_lookup_field"),
            (218, "bls12_381_pow2_lookup_field"),
            (219, "bls12_381_dpow2_lookup_field"),
            (220, "bls12_381_rngchk_field"),
            (221, "bls12_381_array_lookup_field"),
            (222, "bls12_381_drngchk_field"),
            (223, "bls12_381_darray_lookup_field"),
            (224, "bls12_381_verifier_read_witness_at"),
            (225, "bls12_381_verifier_read_witness"),
            (226, "bls12_381_verifier_constant"),
            (227, "bls12_381_verifier_next_coeff"),
            (228, "bls12_381_verifier_accumulate"),
            (229, "bls12_381_verifier_rngchk_field"),
            (230, "bls12_381_verifier_spread_lookup_field"),
            (231, "bls12_381_verifier_pow2_lookup_field"),
            (232, "bls12_381_verifier_array_lookup_field"),
        ];
        let actual: Vec<(usize, &str)> = OPCODE_NAMES.iter().copied().enumerate().collect();
        let mismatches: Vec<_> = actual.iter().zip(pinned).filter(|(a, p)| a != p).collect();
        assert!(
            mismatches.is_empty(),
            "renumbered opcodes (actual, pinned): {mismatches:?}"
        );
        assert_eq!(actual.len(), pinned.len(), "opcode count changed");
        assert_eq!(pinned[FIRST_GOLDILOCKS_OPCODE], (139, "goldilocks_r1c"));
        assert!(
            !pinned[FIRST_GOLDILOCKS_OPCODE - 1]
                .1
                .starts_with("goldilocks_")
        );
        assert_eq!(pinned[FIRST_BLS12_381_OPCODE], (186, "bls12_381_r1c"));
        assert!(
            pinned[FIRST_BLS12_381_OPCODE - 1]
                .1
                .starts_with("goldilocks_")
        );
    }

    /// Goldilocks' frame-only arithmetic, comparison and cast copies, through real dispatch.
    ///
    /// Its elements are one cell wide, so operands sit in adjacent cells, where bn254's four-cell
    /// elements would overlap. Every other cell holds a sentinel and the whole frame is compared
    /// afterwards, so a copy that wrote bn254's width, or wrote an operand, fails.
    #[test]
    fn goldilocks_opcodes_run_at_one_cell_per_element() {
        use mavros_artifacts::MavrosField;

        const SENTINEL: u64 = 0xa5a5_a5a5_a5a5_a5a5;
        let top = mavros_artifacts::field::goldilocks::MODULUS - 1;
        let field = |value: u64| Goldilocks::from(value).storage_cell0();
        // `2^32` is stored as `p - 1`, above `top`'s cell, so this pair's cells order the opposite
        // way to its integers and the `lt` cases tell a canonical comparison from a cell one.
        let low = 1u64 << 32;
        assert!(field(low) > field(top) && low < top);
        let (a, b, res, wide) = (FramePosition(2), FramePosition(3), FramePosition(4), 5);
        let at = FramePosition;
        // Each opcode, its `a` and `b` cells, where its result starts, and the result's cells.
        let cases: Vec<(OpCode, [u64; 2], usize, Vec<u64>)> = vec![
            (
                OpCode::GoldilocksAddField { res, a, b },
                [field(top), field(2)],
                4,
                vec![field(1)],
            ),
            (
                OpCode::GoldilocksSubField { res, a, b },
                [field(1), field(2)],
                4,
                vec![field(top)],
            ),
            (
                OpCode::GoldilocksMulField { res, a, b },
                [field(top), field(top)],
                4,
                vec![field(1)],
            ),
            (
                OpCode::GoldilocksDivField { res, a, b },
                [field(6), field(3)],
                4,
                vec![field(2)],
            ),
            (
                OpCode::GoldilocksDivField { res, a, b },
                [field(5), field(0)],
                4,
                vec![field(0)],
            ),
            (
                OpCode::GoldilocksEqField { res, a, b },
                [field(3), field(3)],
                4,
                vec![1],
            ),
            (
                OpCode::GoldilocksEqField { res, a, b },
                [field(3), field(4)],
                4,
                vec![0],
            ),
            (
                OpCode::GoldilocksLtField { res, a, b },
                [field(low), field(top)],
                4,
                vec![1],
            ),
            (
                OpCode::GoldilocksLtField { res, a, b },
                [field(top), field(low)],
                4,
                vec![0],
            ),
            (
                OpCode::GoldilocksCastFieldToInt { res, a },
                [field(top), 0],
                4,
                vec![top],
            ),
            (
                OpCode::GoldilocksCastFieldToInt128 { res, a },
                [field(top), 0],
                4,
                vec![top, 0],
            ),
            (
                OpCode::GoldilocksCastIntToField { res, a },
                [u64::MAX, 0],
                4,
                vec![field((1 << 32) - 2)],
            ),
            (
                OpCode::GoldilocksCastInt128ToField { res, a },
                [0, 1],
                4,
                vec![field((1 << 32) - 1)],
            ),
            (
                OpCode::GoldilocksCastFieldToIntn {
                    bits: 128,
                    res: at(wide),
                    a,
                },
                [field(top), 0],
                wide,
                vec![top, 0],
            ),
            (
                OpCode::GoldilocksCastIntnToField { bits: 64, res, a },
                [5, 0],
                4,
                vec![field(5)],
            ),
        ];
        for (opcode, inputs, res_at, result) in cases {
            let mut image = [SENTINEL; 8];
            image[2..4].copy_from_slice(&inputs);
            let mut vm = empty_witgen_vm::<Goldilocks>();
            let frame = Frame::base_frame(8, &mut vm);
            unsafe { ptr::copy_nonoverlapping(image.as_ptr(), frame.data, 8) };
            image[res_at..res_at + result.len()].copy_from_slice(&result);

            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let id = binary[0] as usize;
            assert!(
                (FIRST_GOLDILOCKS_OPCODE..FIRST_BLS12_381_OPCODE).contains(&id),
                "{opcode} is a Goldilocks copy, numbered after the declared opcodes"
            );
            let end = OpCode::next_opcode(&binary, 0);
            assert_eq!(end, binary.len(), "{opcode}");
            let (next_pc, _) = DISPATCH[id](binary.as_ptr(), frame, &mut vm);
            assert_eq!(next_pc, unsafe { binary.as_ptr().add(end) }, "{opcode}");
            let cells = unsafe { std::slice::from_raw_parts(frame.data, 8) };
            assert_eq!(cells, image, "{opcode}");
            frame.pop(&mut vm);
        }
    }

    /// Each field's six cast opcodes answer the model at every corner, through real dispatch.
    ///
    /// The narrow lanes read and write host cells, so `CastIntToField` sees every corner up to 64
    /// bits zero-extended into its cell and `CastFieldToInt` answers the model's low 64 bits; the
    /// `_intn` pair runs at every width. The result is compared with a sentinel after it, so an
    /// opcode writing past its result fails.
    #[test]
    fn the_field_cast_opcodes_agree_with_the_model_on_every_field() {
        mavros_artifacts::for_each_field!(|F| check_field_cast_opcodes::<F>());

        fn check_field_cast_opcodes<F: mavros_artifacts::MavrosField>() {
            use mavros_int_semantics::{IntBits, corners, field_to_int, int_to_field};
            use num_bigint::BigUint;

            type P = FramePosition;
            let pick = |op: FieldOpCode| op.for_field(F::ID);
            let cast_int = |res: P, a: P| pick(FieldOpCode::CastIntToField { res, a });
            let cast_int128 = |res: P, a: P| pick(FieldOpCode::CastInt128ToField { res, a });
            let cast_intn =
                |bits: u64, res: P, a: P| pick(FieldOpCode::CastIntnToField { bits, res, a });
            let cast_field = |res: P, a: P| pick(FieldOpCode::CastFieldToInt { res, a });
            let cast_field128 = |res: P, a: P| pick(FieldOpCode::CastFieldToInt128 { res, a });
            let cast_fieldn =
                |bits: u64, res: P, a: P| pick(FieldOpCode::CastFieldToIntn { bits, res, a });

            const SENTINEL: u64 = 0xa5a5_a5a5_a5a5_a5a5;
            let canonical = |element: F| {
                BigUint::from(&IntBits::from_limbs(
                    F::CANONICAL_LIMBS * 64,
                    element.to_canonical_limbs().as_ref(),
                ))
            };
            let element = |canonical: &BigUint| {
                F::from_canonical_limbs(&canonical.to_u64_digits())
                    .expect("the model answers a canonical representative")
            };
            let p = canonical(F::ZERO - F::ONE) + 1u8;
            let field_bits = usize::try_from(p.bits()).expect("a modulus width fits a usize");

            // Runs `opcode` with `input` at cell 0 and returns the `cells` cells at `res`, checking
            // the sentinel after them survived.
            let run = |opcode: OpCode, input: &[u64], res: usize, cells: usize| -> Vec<u64> {
                let size = res + cells + 1;
                let mut vm = empty_witgen_vm::<F>();
                let frame = Frame::base_frame(size as u64, &mut vm);
                for cell in 0..size {
                    frame.write_u64(cell as isize, SENTINEL);
                }
                for (i, &word) in input.iter().enumerate() {
                    frame.write_u64(i as isize, word);
                }
                let mut binary = Vec::new();
                opcode.to_binary(&mut binary, &mut Vec::new());
                let _ = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
                let out: Vec<u64> = (res..res + cells)
                    .map(|cell| frame.read_u64(cell as isize))
                    .collect();
                assert_eq!(
                    frame.read_u64((res + cells) as isize),
                    SENTINEL,
                    "{opcode} wrote past its result"
                );
                frame.pop(&mut vm);
                out
            };
            let cells_of = |element: F| {
                let mut cells = vec![0u64; F::STORAGE_CELLS];
                element.to_frame_cells(&mut cells);
                cells
            };

            let at = FramePosition;
            let mut checked = 0usize;
            for bits in corners::field_cast_widths(field_bits) {
                // The input's cells, zero-filled to the two an `Int128` reads, then the result.
                let res = IntBits::limbs_for_bits(bits).max(2);
                for pattern in corners::field_cast_patterns(bits, &p) {
                    let want = cells_of(element(&int_to_field(&pattern, &p)));
                    let mut opcodes = vec![cast_intn(bits as u64, at(res), at(0))];
                    if bits <= 64 {
                        opcodes.push(cast_int(at(res), at(0)));
                    }
                    if bits <= 128 {
                        opcodes.push(cast_int128(at(res), at(0)));
                    }
                    let mut input = pattern.limbs().to_vec();
                    input.resize(res, 0);
                    for opcode in opcodes {
                        let name = opcode.to_string();
                        assert_eq!(
                            run(opcode, &input, res, F::STORAGE_CELLS),
                            want,
                            "{name}: {pattern:?} as Field"
                        );
                        checked += 1;
                    }
                }
                for value in corners::field_cast_elements(&p) {
                    let input = cells_of(element(&value));
                    let res = F::STORAGE_CELLS;
                    let mut cases = vec![(cast_fieldn(bits as u64, at(res), at(0)), bits)];
                    if bits == 64 {
                        cases.push((cast_field(at(res), at(0)), 64));
                    }
                    if bits == 128 {
                        cases.push((cast_field128(at(res), at(0)), 128));
                    }
                    for (opcode, width) in cases {
                        let want = field_to_int(&value, &p, width);
                        let name = opcode.to_string();
                        assert_eq!(
                            run(opcode, &input, res, want.limb_count()),
                            want.limbs(),
                            "{name}: {value} as u{width}"
                        );
                        checked += 1;
                    }
                }
            }
            assert!(checked > 500, "only {checked} casts on {:?}", F::ID);
        }
    }

    /// Goldilocks' assertion and decomposition copies. The decompositions and range checks run
    /// on `2^32`, stored as `p - 1`, and on the element stored as the cell `1`, whose integer is
    /// `R^-1 mod p`: a copy reading the storage cell gets each of those cases wrong.
    #[test]
    fn goldilocks_assertions_and_decompositions_read_the_integer() {
        use mavros_artifacts::MavrosField;

        let cell = |value: u64| Goldilocks::from(value).storage_cell0();
        let low = 1u64 << 32;
        let (a, b, c, res) = (
            FramePosition(2),
            FramePosition(3),
            FramePosition(4),
            FramePosition(8),
        );
        // Runs `opcode` with `cells` from position 2, and returns whether it trapped and the
        // `count` cells of the array it left at `res`, if any.
        let run = |opcode: OpCode, cells: &[u64], count: usize| -> (bool, Vec<u64>) {
            let mut vm = empty_witgen_vm::<Goldilocks>();
            let frame = Frame::base_frame(10, &mut vm);
            unsafe { ptr::write_bytes(frame.data, 0, 10) };
            for (index, value) in cells.iter().enumerate() {
                unsafe { *frame.data.add(2 + index) = *value };
            }
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            assert!(
                (FIRST_GOLDILOCKS_OPCODE..FIRST_BLS12_381_OPCODE).contains(&(binary[0] as usize)),
                "{opcode} is a Goldilocks copy"
            );
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
            let trapped = next_pc.is_null();
            let mut elements = Vec::new();
            if count > 0 {
                let array = frame.read_array(res.0 as isize);
                elements = (0..count)
                    .map(|i| unsafe { *array.array_idx(i, 1) })
                    .collect();
                array.dec_rc(&mut vm);
            }
            frame.pop(&mut vm);
            (trapped, elements)
        };

        assert!(
            !run(
                OpCode::GoldilocksAssertEqField { a, b },
                &[cell(low), cell(low)],
                0
            )
            .0
        );
        assert!(
            run(
                OpCode::GoldilocksAssertEqField { a, b },
                &[cell(low), cell(1)],
                0
            )
            .0
        );
        let check = |max_bits| OpCode::GoldilocksRangecheck { val: a, max_bits };
        assert!(!run(check(33), &[cell(low)], 0).0);
        assert!(run(check(32), &[cell(low)], 0).0);
        assert!(
            !run(
                check(64),
                &[cell(mavros_artifacts::field::goldilocks::MODULUS - 1)],
                0
            )
            .0
        );
        assert!(run(check(8), &[1], 0).0);

        let mut bits = vec![0; 40];
        bits[32] = 1;
        let to_bits = OpCode::GoldilocksToBitsLe {
            res,
            val: a,
            count: 40,
        };
        assert_eq!(run(to_bits, &[cell(low)], 40), (false, bits.clone()));
        bits.reverse();
        let to_bits = OpCode::GoldilocksToBitsBe {
            res,
            val: a,
            count: 40,
        };
        assert_eq!(run(to_bits, &[cell(low)], 40), (false, bits));
        // Bytes past the field's one limb read as zero.
        let mut bytes = vec![0; 10];
        bytes[4] = 1;
        let to_bytes = OpCode::GoldilocksToBytesLe {
            val: a,
            count: 10,
            res,
        };
        assert_eq!(run(to_bytes, &[cell(low)], 10), (false, bytes.clone()));
        bytes.reverse();
        let to_bytes = OpCode::GoldilocksToBytesBe {
            val: a,
            count: 10,
            res,
        };
        assert_eq!(run(to_bytes, &[cell(low)], 10), (false, bytes));
    }

    /// Goldilocks' tape opcodes on a witgen VM whose tapes are `Goldilocks` vectors: each slot
    /// is one cell, the `u64` table indices, flags and counts land in cell 0 of a slot, and a
    /// lookup key is read as the integer it denotes. Every key is stored far past any row (`2` is
    /// stored as `2^33 - 2`), and the element stored as the cell `1` denotes no row.
    #[test]
    fn goldilocks_tape_opcodes_fill_one_cell_slots() {
        use mavros_artifacts::MavrosField;

        let cell = |value: u64| Goldilocks::from(value).storage_cell0();
        let field = |value: u64| Goldilocks::from(value);
        let zero = <Goldilocks as mavros_artifacts::MavrosField>::ZERO;
        let zeros = |len| vec![zero; len];
        let (mut out_a, mut out_b, mut out_c) = (zeros(40), zeros(40), zeros(40));
        let (mut witness, mut mults) = (zeros(8), zeros(32));
        let (mut lookups_a, mut lookups_b, mut lookups_c) = (zeros(8), zeros(8), zeros(8));
        // The tables' constraints start after the 8 algebraic rows.
        let tables_start = 8;
        let mut vm = VM::new_witgen(
            out_a.as_mut_ptr(),
            out_b.as_mut_ptr(),
            out_c.as_mut_ptr(),
            witness.as_mut_ptr(),
            mults.as_mut_ptr(),
            lookups_a.as_mut_ptr(),
            lookups_b.as_mut_ptr(),
            lookups_c.as_mut_ptr(),
            tables_start,
            0,
            ptr::null_mut(),
            vec![],
        );
        let frame = Frame::base_frame(16, &mut vm);
        let array = BoxedValue::alloc(BoxedLayout::array(4, false), &mut vm);
        let elements = [10, 20, 30, 40];
        unsafe {
            for (index, value) in [2, 3, 6, 9, 1, 3, 5, 2, 30].into_iter().enumerate() {
                *frame.data.add(2 + index) = cell(value);
            }
            for (index, value) in elements.into_iter().enumerate() {
                *array.array_idx(index, 1) = cell(value);
            }
            *frame.data.add(11) = array.0 as u64;
        }
        let at = FramePosition;
        // Whether `opcode` ran to its end without trapping.
        let step = |vm: &mut VM, opcode: OpCode| {
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            assert!(
                (FIRST_GOLDILOCKS_OPCODE..FIRST_BLS12_381_OPCODE).contains(&(binary[0] as usize)),
                "{opcode} is a Goldilocks copy"
            );
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, vm);
            !next_pc.is_null()
        };

        let r1c = || OpCode::GoldilocksR1C {
            a: at(2),
            b: at(3),
            c: at(4),
        };
        assert!(step(&mut vm, r1c()) && step(&mut vm, r1c()));
        let write = || OpCode::GoldilocksWriteWitness { val: at(4) };
        assert!(step(&mut vm, write()) && step(&mut vm, write()));
        // A 16-row rangecheck table (table 0) and a 4-row spread table (table 1).
        let rngchk = |val| OpCode::GoldilocksRngchkField {
            val: at(val),
            flag: at(6),
            bits: 4,
        };
        assert!(step(&mut vm, rngchk(5)));
        let spread = OpCode::GoldilocksSpreadLookupField {
            val: at(7),
            result: at(8),
            flag: at(6),
            bits: 2,
        };
        assert!(step(&mut vm, spread));
        // Table 2: the array, whose elements are dumped into the x-slots of its constraints.
        let lookup = OpCode::GoldilocksArrayLookupField {
            array: at(11),
            index: at(9),
            result: at(10),
            flag: at(6),
            stride: 1,
            elem_kind: ELEM_FIELD,
        };
        assert!(step(&mut vm, lookup));
        // Table 3: a 2-row powers-of-two table, looking up `2^1 = 2`.
        unsafe {
            *frame.data.add(13) = cell(1);
            *frame.data.add(14) = cell(2);
        }
        let pow2 = OpCode::GoldilocksPow2LookupField {
            amount: at(13),
            factor: at(14),
            flag: at(6),
            size: 1,
        };
        assert!(step(&mut vm, pow2));
        // The element stored as the cell `1` denotes `R^-1 mod p`, which is no row of the 16-row
        // table; its storage cell would address row 1.
        unsafe { *frame.data.add(12) = 1 };
        assert!(!step(&mut vm, rngchk(12)));
        array.dec_rc(&mut vm);
        frame.pop(&mut vm);

        assert_eq!(out_a[..3], [field(2), field(2), zero]);
        assert_eq!(out_b[..2], [field(3), field(3)]);
        assert_eq!(out_c[..2], [field(6), field(6)]);
        assert_eq!(witness[..3], [field(6), field(6), zero]);
        // Table 0 starts at constraint 8 and takes 16 + 1, table 1 takes 4 + 1, so table 2's
        // x-slots start at 30.
        let x_slots: Vec<u64> = (0..4).map(|i| out_a[30 + 2 * i].storage_cell0()).collect();
        assert_eq!(x_slots, elements.map(cell));
        let counts =
            |slots: &[Goldilocks]| slots.iter().map(|v| v.storage_cell0()).collect::<Vec<_>>();
        // Multiplicities are plain counts: row 9 of table 0, row 3 of table 1 (at 16), row 2 of
        // table 2 (at 20), row 1 of table 3 (at 24).
        let mut expected = vec![0; 26];
        expected[9] = 1;
        expected[16 + 3] = 1;
        expected[20 + 2] = 1;
        expected[24 + 1] = 1;
        assert_eq!(counts(&mults[..26]), expected);
        // One entry for the rangecheck, two (x then y) for each key-value lookup, and none for the
        // trapped rangecheck.
        assert_eq!(counts(&lookups_a[..8]), [0, 1, 1, 2, 2, 3, 3, 0]);
        assert_eq!(
            counts(&lookups_b[..7]),
            [9, cell(5), 3, cell(30), 2, cell(2), 1]
        );
        assert_eq!(counts(&lookups_c[..7]), [1, 0, 1, 0, 1, 0, 1]);
    }

    /// Runs `F`'s copy of every AD opcode and returns the three derivative tapes, followed by the
    /// second coefficient read, as signed integers.
    fn run_ad_program<F: mavros_artifacts::MavrosField>() -> (Vec<Vec<i128>>, i128) {
        use FramePosition as P;

        let pick = |op: FieldOpCode| op.for_field(F::ID);

        let small = |value: i64| {
            let magnitude = F::from(value.unsigned_abs());
            if value < 0 { -magnitude } else { magnitude }
        };
        let witness_layout = WitnessLayout {
            algebraic_size: 8,
            multiplicities_size: 16,
            challenges_size: 2,
            logup_repetitions: 1,
            tables_data_size: 32,
            lookups_data_size: 16,
        };
        let constraints_layout = ConstraintsLayout {
            algebraic_size: 8,
            tables_data_size: 32,
            lookups_data_size: 16,
        };
        let coeffs = (0..constraints_layout.size() as i64)
            .map(|i| small(i * 7 % 23 - 11))
            .collect::<Vec<F>>();
        let mut tapes: [Vec<F>; 3] = std::array::from_fn(|_| vec![F::ZERO; witness_layout.size()]);
        let [da, db, dc] = tapes.each_mut().map(|tape| tape.as_mut_ptr());
        let mut vm = VM::new_ad(
            da,
            db,
            dc,
            coeffs.as_ptr(),
            witness_layout,
            constraints_layout,
            ptr::null_mut(),
            vec![],
        );

        // Field operands sit four cells apart, which fits bn254's elements.
        let frame = Frame::base_frame(40, &mut vm);
        for (at, value) in [(2, -3), (6, 5), (10, 7), (14, -11), (18, 13)] {
            let cells = unsafe { std::slice::from_raw_parts_mut(frame.data.add(at), 4) };
            small(value).to_frame_cells(cells);
        }
        let words = BoxedValue::alloc(BoxedLayout::array(3, false), &mut vm);
        unsafe {
            for (index, word) in [4, 9, 2].into_iter().enumerate() {
                *words.array_idx(index, 1) = word;
            }
            *frame.data.add(29) = words.0 as u64;
        }
        let (minus_3, five, seven, minus_11, thirteen) = (P(2), P(6), P(10), P(14), P(18));
        let (w0, w1, w2, k, m, s, s2, array, w3, w4) = (
            P(22),
            P(23),
            P(24),
            P(25),
            P(26),
            P(27),
            P(28),
            P(29),
            P(30),
            P(31),
        );
        let coeff = P(32);
        let program = [
            OpCode::FreshWitness { res: w0 },
            OpCode::FreshWitness { res: w1 },
            OpCode::FreshWitness { res: w2 },
            OpCode::FreshWitness { res: w3 },
            OpCode::FreshWitness { res: w4 },
            pick(FieldOpCode::PureToWitnessRef { res: k, v: five }),
            pick(FieldOpCode::MulConst {
                res: m,
                coeff: minus_3,
                v: w1,
            }),
            pick(FieldOpCode::AddBoxed { res: s, a: m, b: k }),
            pick(FieldOpCode::AddBoxed {
                res: s2,
                a: s,
                b: w2,
            }),
            pick(FieldOpCode::BumpDa {
                v: s2,
                coeff: seven,
            }),
            pick(FieldOpCode::BumpDb {
                v: s2,
                coeff: minus_11,
            }),
            pick(FieldOpCode::BumpDc {
                v: s2,
                coeff: thirteen,
            }),
            pick(FieldOpCode::NextDCoeff { v: coeff }),
            pick(FieldOpCode::NextDCoeff { v: coeff }),
            pick(FieldOpCode::DrngchkField {
                val: k,
                flag: w3,
                bits: 1,
            }),
            pick(FieldOpCode::DspreadLookupField {
                val: w3,
                result: w4,
                flag: w0,
                bits: 1,
            }),
            pick(FieldOpCode::Dpow2LookupField {
                amount: w4,
                factor: w3,
                flag: w0,
                size: 1,
            }),
            pick(FieldOpCode::DarrayLookupField {
                array,
                index: w0,
                result: w3,
                flag: w4,
                stride: 1,
                elem_kind: ELEM_WORD,
            }),
            // `s2` holds the only reference to every node built above, so freeing it
            // back-propagates through all of them.
            OpCode::DecRc { array: s2 },
            OpCode::DecRc { array: w0 },
            OpCode::DecRc { array: w3 },
            OpCode::DecRc { array: w4 },
            OpCode::DecRc { array },
        ];
        for opcode in program {
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let end = OpCode::next_opcode(&binary, 0);
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
            assert_eq!(next_pc, unsafe { binary.as_ptr().add(end) }, "{opcode}");
        }
        let read = |at: P| signed(frame.read_field::<F>(at.0 as isize));
        let coeff = read(coeff);
        frame.pop(&mut vm);
        assert_eq!(
            vm.allocation_instrumenter.final_memory_usage(),
            0,
            "every node is freed at the size it was allocated at"
        );
        let tapes = tapes
            .into_iter()
            .map(|tape| tape.into_iter().map(signed).collect())
            .collect();
        (tapes, coeff)
    }

    /// Every field's AD copies, run through real dispatch, agree with bn254's.
    ///
    /// Every value is a small integer, so every field must produce the same signed integers, and
    /// the negative ones discriminate each field's arithmetic. Goldilocks' tapes hold one cell per
    /// element, so a write at bn254's stride lands on another witness's slot.
    #[test]
    fn the_ad_opcodes_agree_on_every_field() {
        // bn254 comes first in `FieldId::ALL`.
        let [(_, bn254), others @ ..] = mavros_artifacts::for_each_field!(|F| (
            <F as mavros_artifacts::MavrosField>::ID,
            run_ad_program::<F>()
        ));
        let (tapes, coeff) = &bn254;
        assert_eq!(*coeff, -4);
        // Witness 1 reaches the tapes only through the multiply by -3, under the sum, under the
        // sum; witness 2 only through the outer sum.
        let witness = |index: usize| tapes.iter().map(|tape| tape[index]).collect::<Vec<_>>();
        assert_eq!(witness(1), [-21, 33, -39]);
        assert_eq!(witness(2), [7, -11, 13]);
        assert!(tapes.iter().flatten().filter(|&&value| value != 0).count() > 20);
        for (field, other) in others {
            assert_eq!(other, bn254, "{field}");
        }
    }

    /// The guard behind `Tape`'s one-field-per-run pairing.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "ran on a VM built for another field")]
    fn a_field_opcode_panics_on_a_vm_built_for_another_field() {
        let mut vm = empty_witgen_vm::<Goldilocks>();
        let frame = Frame::base_frame(16, &mut vm);
        let opcode = FieldOpCode::AddField {
            res: FramePosition(10),
            a: FramePosition(2),
            b: FramePosition(6),
        }
        .bn254();
        let mut binary = Vec::new();
        opcode.to_binary(&mut binary, &mut Vec::new());
        DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
    }

    #[test]
    fn limbs_fit_bits_matches_bit_decomposition() {
        use ark_ff::BigInteger as _;

        let values: [[u64; 4]; 6] = [
            [0; 4],
            [1, 0, 0, 0],
            [u64::MAX, 0, 0, 0],
            [5, 1 << 7, 0, 0],
            [0, 0, 1 << 3, 0],
            [0, 0, 0, 1 << 60],
        ];
        for limbs in values {
            for max_bits in [
                0, 1, 3, 63, 64, 65, 71, 72, 128, 131, 132, 191, 252, 253, 256, 300,
            ] {
                // The decomposition `rangecheck` used: every bit past `max_bits` is clear.
                let expected = ark_ff::BigInt(limbs)
                    .to_bits_le()
                    .iter()
                    .skip(max_bits)
                    .all(|bit| !bit);
                assert_eq!(
                    limbs_fit_bits(&limbs, max_bits),
                    expected,
                    "{limbs:?} {max_bits}"
                );
            }
        }
    }

    /// `FieldOpCode` picks the field's copy, keeping every operand.
    #[test]
    fn field_opcode_for_field_picks_the_bn254_copy() {
        let (res, a, b) = (FramePosition(10), FramePosition(2), FramePosition(6));
        let opcode =
            FieldOpCode::SubField { res, a, b }.for_field(mavros_artifacts::FieldId::Bn254);
        assert!(matches!(
            opcode,
            OpCode::Bn254SubField { res: r, a: x, b: y } if r.0 == 10 && x.0 == 2 && y.0 == 6
        ));
        let mut binary = Vec::new();
        opcode.to_binary(&mut binary, &mut Vec::new());
        assert_eq!(binary, [70, 10, 2, 6]);
    }

    #[test]
    fn source_map_drives_deep_instruction_profile_and_trap_stack_trace() {
        let caller_location = location("main", 10);
        let middle_location = location("middle", 17);
        let callee_location = location("helper", 24);
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![
                Function {
                    name: "main".to_string(),
                    frame_size: 3,
                    code: vec![OpCode::Nop {}, OpCode::Ret {}],
                    source_locations: vec![caller_location.clone(), caller_location.clone()],
                },
                Function {
                    name: "middle".to_string(),
                    frame_size: 3,
                    code: vec![OpCode::Nop {}, OpCode::Ret {}],
                    source_locations: vec![middle_location.clone(), middle_location.clone()],
                },
                Function {
                    name: "helper".to_string(),
                    frame_size: 3,
                    code: vec![OpCode::Nop {}, OpCode::Ret {}],
                    source_locations: vec![callee_location.clone(), callee_location.clone()],
                },
            ],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };
        let (binary, debug_info) = program.to_binary_and_debug_info();
        let main_opcode = debug_info.functions[0].locations[0].code_offset;
        let middle_opcode = debug_info.functions[1].locations[0].code_offset;
        let helper_opcode = debug_info.functions[2].locations[0].code_offset;

        let mut vm = empty_witgen_vm::<Bn254>();
        vm.set_debug_context(binary.as_ptr(), binary.len(), debug_info);

        let caller = Frame::base_frame(3, &mut vm);
        let middle = Frame::push(3, caller, &mut vm);
        let callee = Frame::push(3, middle, &mut vm);
        unsafe {
            *middle.data.offset(1) = binary.as_ptr().add(main_opcode + 1) as u64;
            *callee.data.offset(1) = binary.as_ptr().add(middle_opcode + 1) as u64;
        }
        vm.enable_instruction_profile();
        vm.record_instruction(unsafe { binary.as_ptr().add(helper_opcode) }, callee);
        assert_eq!(
            vm.take_instruction_profile().to_folded(),
            "main;middle;helper 1\n"
        );
        vm.capture_trap(unsafe { binary.as_ptr().add(helper_opcode) }, callee);

        assert_eq!(
            vm.stack_trace,
            vec![
                StackFrame {
                    function: "helper".to_string(),
                    location: callee_location,
                },
                StackFrame {
                    function: "middle".to_string(),
                    location: middle_location,
                },
                StackFrame {
                    function: "main".to_string(),
                    location: caller_location,
                },
            ]
        );

        let middle = callee.pop(&mut vm);
        let caller = middle.pop(&mut vm);
        let root = caller.pop(&mut vm);
        assert!(root.data.is_null());
    }

    #[test]
    fn instruction_profile_uses_unknown_without_debug_context() {
        let mut vm = empty_witgen_vm::<Bn254>();
        vm.enable_instruction_profile();
        vm.record_instruction(
            ptr::null(),
            Frame {
                data: ptr::null_mut(),
            },
        );

        assert_eq!(vm.take_instruction_profile().to_folded(), "<unknown> 1\n");
    }

    /// `BoxedLayout` words travel in bytecode as `array_alloc`'s and `ref_alloc`'s `meta`, so their
    /// encoding is part of the format [`PROGRAM_FORMAT_VERSION`] names.
    #[test]
    fn boxed_layout_encodings_are_pinned() {
        assert_eq!(
            PROGRAM_FORMAT_VERSION, 6,
            "the format version these encodings belong to"
        );
        let codes = [
            DataType::PrimArray,
            DataType::BoxedArray,
            DataType::ADConst,
            DataType::ADWitness,
            DataType::ADSum,
            DataType::ADMulConst,
            DataType::RefCell,
        ]
        .map(|data_type| data_type as u8);
        assert_eq!(codes, [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(BoxedLayout::array(5, false).0, 5 << 8);
        assert_eq!(BoxedLayout::array(5, true).0, 1 | 5 << 8);
        assert_eq!(BoxedLayout::ref_cell(2, true).0, 6 | 0b1010 << 8);
    }

    /// A ref cell is allocated with room for its element, and freeing it frees a refcounted
    /// element it holds.
    #[test]
    fn a_ref_cell_holds_and_frees_its_element() {
        use FramePosition as P;

        for elem_size in 1..8 {
            for elem_is_refcounted in [false, true] {
                let layout = BoxedLayout::ref_cell(elem_size, elem_is_refcounted);
                assert_eq!(layout.underlying_array_size(), elem_size + 3);
            }
        }

        let mut vm = empty_witgen_vm::<Bn254>();
        let frame = Frame::base_frame(8, &mut vm);
        let array = BoxedValue::alloc(BoxedLayout::array(3, false), &mut vm);
        unsafe { *frame.data.add(3) = array.0 as u64 };
        for opcode in [
            OpCode::RefAlloc {
                res: P(2),
                meta: BoxedLayout::ref_cell(1, true),
            },
            OpCode::RefStore {
                cell: P(2),
                source: P(3),
                stride: 1,
                elem_rc: 1,
            },
            OpCode::RefLoad {
                res: P(4),
                cell: P(2),
                stride: 1,
            },
            OpCode::DecRc { array: P(2) },
        ] {
            let mut binary = Vec::new();
            opcode.to_binary(&mut binary, &mut Vec::new());
            let end = OpCode::next_opcode(&binary, 0);
            let (next_pc, _) = DISPATCH[binary[0] as usize](binary.as_ptr(), frame, &mut vm);
            assert_eq!(next_pc, unsafe { binary.as_ptr().add(end) }, "{opcode}");
        }
        assert_eq!(unsafe { *frame.data.add(4) }, array.0 as u64);
        frame.pop(&mut vm);
        assert_eq!(
            vm.allocation_instrumenter.final_memory_usage(),
            0,
            "the cell's last reference frees the array it holds"
        );
    }

    #[test]
    fn compact_binary_header_parses_without_debug_metadata() {
        // Magic, version, field and absent layouts, then no constants, globals, entry blob fields
        // or entries: code starts at the marker.
        let binary = [
            PROGRAM_MAGIC,
            PROGRAM_FORMAT_VERSION,
            FieldId::Goldilocks.code(),
            0, // No constraint layouts.
            0,
            0,
            0,
            0,
            FUNCTION_MARKER,
            0,
        ];
        let header = parse_program_header(&binary);

        assert_eq!(header.field, FieldId::Goldilocks);
        assert_eq!(header.code_start, 8);
        assert!(header.constant_pool.is_empty());
    }

    #[test]
    #[should_panic(expected = "not a mavros VM program binary")]
    fn a_binary_without_the_magic_word_is_refused() {
        // An unversioned binary: its first word is the struct-layout count, always 0.
        parse_program_header(&[0, 0, 0, 0, 0, u64::MAX, 0]);
    }

    #[test]
    #[should_panic(expected = "unsupported VM program format version Some(1); expected 6")]
    fn a_binary_of_another_format_version_is_refused() {
        // A version-1 binary, which has no field word.
        parse_program_header(&[PROGRAM_MAGIC, 1, 0, 0, 0, 0, u64::MAX, 0]);
    }

    #[test]
    #[should_panic(expected = "the VM program names no supported field (word 0)")]
    fn a_binary_naming_no_field_is_refused() {
        parse_program_header(&[
            PROGRAM_MAGIC,
            PROGRAM_FORMAT_VERSION,
            0,
            0,
            0,
            0,
            0,
            FUNCTION_MARKER,
            0,
        ]);
    }

    #[test]
    #[should_panic(expected = "entry point 0 at word 5 lies outside its code")]
    fn an_entry_point_inside_the_header_is_refused() {
        parse_program_header(&[
            PROGRAM_MAGIC,
            PROGRAM_FORMAT_VERSION,
            FieldId::Goldilocks.code(),
            0,
            0,
            0,
            0,
            1,
            5,
            FUNCTION_MARKER,
            0,
            0,
        ]);
    }

    /// The header's field word round-trips each field, and its codes are pinned: they are part of
    /// the format [`PROGRAM_FORMAT_VERSION`] names.
    #[test]
    fn the_program_header_names_its_field() {
        assert_eq!(
            PROGRAM_FORMAT_VERSION, 6,
            "the format version these codes belong to"
        );
        assert_eq!(FieldId::ALL.map(FieldId::code), [1, 2, 3]);
        for field in FieldId::ALL {
            let binary = Program {
                constraint_layouts: None,
                functions: vec![Function {
                    name: "main".to_string(),
                    frame_size: 2,
                    code: vec![OpCode::Ret {}],
                    source_locations: vec![SourceLocation::new("<test>", 1, 1)],
                }],
                field,
                entry_points: vec![0],
                entry_blob_cell_count: 0,
                global_frame_size: 0,
                constant_pool: Vec::new(),
            }
            .to_binary();
            assert_eq!(binary[2], field.code());
            assert_eq!(parse_program_header(&binary).field, field);
            assert_eq!(FieldId::from_code(field.code()), Some(field));
        }
        assert_eq!(FieldId::from_code(0), None);
        assert_eq!(FieldId::from_code(4), None);
    }

    #[test]
    fn bytecode_debug_info_is_always_standalone() {
        let source_location = location("main", 10);
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 3,
                code: vec![OpCode::Nop {}, OpCode::Ret {}],
                source_locations: vec![source_location.clone(), source_location],
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (binary, debug_info) = program.to_binary_and_debug_info();

        assert_eq!(binary, program.to_binary_without_debug_info());
        assert_eq!(binary, program.to_binary());
        assert_eq!(debug_info.format_version(), DEBUG_INFO_FORMAT_VERSION);
        assert_eq!(debug_info.files, vec!["src/main.nr"]);
        assert_eq!(debug_info.functions.len(), 1);
        assert_eq!(debug_info.functions[0].name, "main");
        assert_eq!(debug_info.functions[0].locations.len(), 1);
        assert_eq!(debug_info.functions[0].locations[0].file_index, 0);
        assert_eq!(parse_program_header(&binary).entry_points.len(), 1);
    }

    #[test]
    fn debug_info_serialization_interns_files_and_validates_the_version() {
        let source_location = location("shared", 10);
        let program = Program {
            field: FieldId::Bn254,
            constraint_layouts: None,
            functions: vec![Function {
                name: "main".to_string(),
                frame_size: 3,
                code: vec![OpCode::Nop {}, OpCode::Ret {}],
                source_locations: vec![
                    source_location.clone(),
                    SourceLocation::new(source_location.file.clone(), 11, 7),
                ],
            }],
            entry_points: vec![0],
            entry_blob_cell_count: 0,
            global_frame_size: 0,
            constant_pool: Vec::new(),
        };

        let (_, debug_info) = program.to_binary_and_debug_info();
        assert_eq!(debug_info.files, vec!["src/shared.nr"]);
        assert!(
            debug_info.functions[0]
                .locations
                .iter()
                .all(|location| location.file_index == 0)
        );

        let json = serde_json::to_string(&debug_info).unwrap();
        assert_eq!(json.matches("src/shared.nr").count(), 1);
        let unsupported = json.replace(
            &format!("\"formatVersion\":{DEBUG_INFO_FORMAT_VERSION}"),
            "\"formatVersion\":2",
        );
        assert!(serde_json::from_str::<DebugInfo>(&unsupported).is_err());
        assert_eq!(
            DebugInfo::default().format_version(),
            DEBUG_INFO_FORMAT_VERSION
        );
    }

    /// A key names its own row while it is inside the table and no row at all from the end onwards.
    ///
    /// The bound is what stops [`table_row_index`]'s callers from bumping a multiplicity outside
    /// the buffer: every one of them addresses `multiplicities_wit` with the returned row through
    /// raw pointer arithmetic, which no bounds check stands behind.
    #[test]
    fn table_row_index_accepts_only_keys_inside_the_table() {
        assert_eq!(table_row_index(Bn254::from(0u64), 8), Some(0));
        assert_eq!(table_row_index(Bn254::from(7u64), 8), Some(7));
        assert_eq!(table_row_index(Bn254::from(8u64), 8), None);
        assert_eq!(table_row_index(Bn254::from(9u64), 8), None);
        // A degenerate table has no rows to land on, so nothing is a member of it.
        assert_eq!(table_row_index(Bn254::from(0u64), 0), None);
    }

    /// The row is addressed by the key's low limb, so a key with high limbs set must be rejected
    /// even when its low limb names a row: otherwise `2^64 + 3` silently matches row 3.
    #[test]
    fn table_row_index_rejects_a_key_whose_high_limbs_are_set() {
        let low_limb_in_range = Bn254::from((1u128 << 64) + 3);
        assert_eq!(
            ark_ff::PrimeField::into_bigint(low_limb_in_range).0[0],
            3,
            "the point of this case is that the low limb alone looks like a valid row"
        );
        assert_eq!(table_row_index(low_limb_in_range, 8), None);

        // The same shape at the top of the field: `-1` truncates to an arbitrary `u64`, which is
        // the case that would land outside the multiplicities buffer entirely if it were taken.
        assert_eq!(table_row_index(-Bn254::from(1u64), 8), None);
    }

    #[test]
    fn cell_mask_holds_a_value_to_its_declared_width() {
        assert_eq!(cell_mask(1), 0x1);
        assert_eq!(cell_mask(8), 0xFF);
        assert_eq!(cell_mask(32), 0xFFFF_FFFF);
        // At and past the cell width the mask is a no-op, and must not be computed as
        // `(1 << bits) - 1` -- that shift is an overflow at 64.
        assert_eq!(cell_mask(64), u64::MAX);
        assert_eq!(cell_mask(128), u64::MAX);
    }

    #[test]
    fn a_pow2_table_row_is_two_to_its_index() {
        let rows: Vec<Bn254> = pow2_rows(128).collect();
        assert_eq!(rows.len(), 128);
        assert_eq!(rows[0], Bn254::from(1u64));
        assert_eq!(rows[1], Bn254::from(2u64));

        // Every row expressible as a `u64`, pinned against the host shift.
        for n in 0..64 {
            assert_eq!(rows[n], Bn254::from(1u64 << n), "row {n}");
        }

        // Past a `u64`, which the widest table -- a 128-bit shift -- reaches. `pow2_rows` doubles
        // rather than shifting for exactly this reason. Checked against square-and-multiply rather
        // than against doubling, which would only restate the implementation: this is the row a
        // second algorithm agrees on, and `emit_pow2_ad_init_body` must produce the same one or the
        // backends disagree about the table's contents.
        for (n, row) in rows.iter().enumerate() {
            let by_exponentiation = <Bn254 as ark_ff::Field>::pow(&Bn254::from(2u64), [n as u64]);
            assert_eq!(*row, by_exponentiation, "row {n}");
        }

        // And the widest row is a genuine power of two rather than a residue: `MAX_POW2_TABLE_SIZE`
        // is set so the table clears the modulus, and a table that wrapped would still pass every
        // assertion above, since both algorithms wrap alike.
        let widest = ark_ff::PrimeField::into_bigint(rows[127]).0;
        assert_eq!(widest, [0, 1u64 << 63, 0, 0], "row 127 is not 2^127");
    }

    #[test]
    fn a_shift_amount_is_reduced_to_the_operand_width() {
        // In range: the amount passes through untouched.
        assert_eq!(shift_amount(0, 8), 0);
        assert_eq!(shift_amount(7, 8), 7);
        assert_eq!(shift_amount(63, 64), 63);

        // Out of range: reduced modulo the width, as `llssa_to_llvm::reduce_shift_count` does.
        assert_eq!(shift_amount(8, 8), 0);
        assert_eq!(shift_amount(9, 8), 1);
        assert_eq!(shift_amount(64, 64), 0);
        assert_eq!(shift_amount(65, 64), 1);

        // At a non-power-of-two width a mask and a modulo part company, and only the modulo leaves
        // an in-range amount alone. A mask by `bits - 1 == 6` would answer `0` for both of these.
        assert_eq!(shift_amount(1, 7), 1);
        assert_eq!(shift_amount(8, 7), 1);
        assert_eq!(
            shift_amount(6, 7),
            6,
            "the largest legal amount at seven bits"
        );
    }

    #[test]
    fn a_shift_amount_lands_below_the_width_at_every_width() {
        // The property the backstop rests on, and the reason it is safe to apply blanket rather
        // than only where `bits` makes the mask a modulo: `b & (bits - 1)` is a submask of
        // `bits - 1`, so it cannot exceed it. Checked at the non-powers of two too, which
        // `BitRange` can mint even though no shift reaches one today.
        for bits in [1u64, 3, 8, 17, 24, 32, 63, 64] {
            for b in [0u64, 1, 7, 23, 63, 64, 200, u64::MAX] {
                let amount = u64::from(shift_amount(b, bits));
                assert!(
                    amount < bits,
                    "amount {amount} escaped a {bits}-bit width from {b}"
                );
            }
        }
    }

    #[test]
    fn an_over_shift_reduces_rather_than_panicking() {
        // The whole point of routing the amount through `shift_amount`: a bare `a << b` panics in
        // a debug build for `b >= 64` and is silently `b & 63` in release, which is the wrong
        // answer for every width below 64. Both directions, through the opcode bodies themselves.
        let a = 0xABu64;
        assert_eq!(cell_shl(a, 8, 8), a, "an 8-bit `<<` by 8 reduces to `<< 0`");
        assert_eq!(
            cell_ushr(a, 8, 8),
            a,
            "an 8-bit `>>` by 8 reduces to `>> 0`"
        );

        // An amount past the _host_ width too, which is where a bare `a << b` panics in debug.
        assert_eq!(cell_shl(a, 200, 8), a);
        assert_eq!(cell_ushr(a, 200, 8), a);
        assert_eq!(cell_ashr(a, 200, 8), a);
        // At the host width the mask is `& 63`, so the largest amount there is a shift by 63
        // rather than a panic.
        assert_eq!(cell_shl(a, u64::MAX, 64), a << 63);
    }

    #[test]
    fn a_shift_result_stays_inside_its_declared_width() {
        // `shl_int` re-masks because bits pushed off the top are discarded rather than kept, which
        // is Noir's semantics for a `<<` that overflows -- `200u8 << 1` is 144, not 400.
        assert_eq!(cell_shl(200, 1, 8), 144);
        assert_eq!(cell_shl(1, 7, 8), 128);
        assert_eq!(cell_shl(1, 0, 8), 1);
        // Every result is inside the width, whatever the operands.
        for bits in [1u64, 8, 32, 64] {
            for a in [0u64, 1, 0x5A, u64::MAX] {
                for b in [0u64, 1, 7, 63, 200] {
                    let a = a & cell_mask(bits);
                    for out in [
                        cell_shl(a, b, bits),
                        cell_ushr(a, b, bits),
                        cell_ashr(a, b, bits),
                        cell_complement(a, bits),
                    ] {
                        assert_eq!(
                            out & !cell_mask(bits),
                            0,
                            "a {bits}-bit result escaped its width from a={a} b={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_right_shift_fills_by_its_reading() {
        // The one pair where the reading changes the answer, which is why there are two opcodes.
        // `0xF0` is `-16` at eight bits, so an arithmetic `>> 2` keeps the sign and a logical one
        // does not.
        assert_eq!(cell_ashr(0xF0, 2, 8), 0xFC, "sign-filled: -16 >> 2 == -4");
        assert_eq!(cell_ushr(0xF0, 2, 8), 0x3C, "zero-filled: 240 >> 2 == 60");
        // A non-negative operand is the case where they agree.
        assert_eq!(cell_ashr(0x70, 2, 8), 0x1C);
        assert_eq!(cell_ushr(0x70, 2, 8), 0x1C);
        // At the host width, where the sign-extend preamble is the identity.
        assert_eq!(cell_ashr(u64::MAX, 3, 64), u64::MAX);
        assert_eq!(cell_ushr(u64::MAX, 3, 64), u64::MAX >> 3);
    }

    #[test]
    fn the_double_lane_reduces_its_shift_amount_like_llvm() {
        // At a power-of-two width the mask reaches only the low limb, so discarding `b.hi` is
        // exact rather than a check going missing: LLVM masks the whole pattern with
        // `bit_width - 1`, and those bits live entirely in the low limb.
        let hi_set = Int128 { lo: 3, hi: 1 };
        assert_eq!(
            shift_amount_128(hi_set, 128),
            3,
            "a high limb cannot change the low seven bits"
        );
        assert_eq!(shift_amount_128(Int128 { lo: 1 << 32, hi: 0 }, 128), 0);
        assert_eq!(
            shift_amount_128(Int128 { lo: 128, hi: 0 }, 128),
            0,
            "128 reduces to a shift by zero"
        );

        // Spelled out independently at 128, where LLVM's reduction is a mask.
        for lo in [0u64, 1, 63, 64, 127, 128, 255, 1 << 32, u64::MAX] {
            for hi in [0u64, 1, u64::MAX] {
                let b = Int128 { lo, hi };
                let llvm = (b.to_u128() & 127) as u32;
                assert_eq!(
                    shift_amount_128(b, 128),
                    llvm,
                    "disagreed with LLVM's mask at {b:?}"
                );
            }
        }

        // Below the top width the reduction is a true modulo that reads the high limb. The top
        // width, where it is a mask, is covered above.
        let top = *double_lane_widths().last().expect("the lane holds a width");
        for bits in double_lane_widths().into_iter().filter(|bits| *bits < top) {
            for lo in [0u64, 1, 63, 64, 95, 96, 1 << 32, u64::MAX] {
                for hi in [0u64, 1, u64::MAX] {
                    let b = Int128 { lo, hi };
                    assert_eq!(
                        u128::from(shift_amount_128(b, bits)),
                        b.to_u128() % u128::from(bits),
                        "the reduction at {bits} bits is not the model's at {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_zero_width_shift_answers_rather_than_panicking() {
        // A width of zero must not reach the host shift unreduced -- and `bits - 1` would
        // underflow to `u64::MAX`. A zero-width cell holds nothing, so zero is the only answer.
        assert_eq!(shift_amount(u64::MAX, 0), 0);
        assert_eq!(cell_shl(0, u64::MAX, 0), 0);
        assert_eq!(cell_ushr(0, u64::MAX, 0), 0);
    }

    #[test]
    fn division_is_total_at_every_width() {
        // The VM reports a failed execution through `trap`; aborting the host process instead
        // turns a rejectable user program into an undiagnosable witgen crash. `divmod_guard`
        // should mean these are never reached.
        assert_eq!(cell_udiv(7, 0), 0);
        assert_eq!(cell_urem(7, 0), 0);
        assert_eq!(cell_sdiv(7, 0, 8), 0);
        assert_eq!(cell_srem(7, 0, 8), 0);
        assert_eq!(
            Int128::from_u128(7).unsigned_div(Int128::default()),
            Int128::default()
        );
        assert_eq!(
            Int128::from_u128(7).unsigned_rem(Int128::default()),
            Int128::default()
        );

        // `INT_MIN / -1` aborts the host only at 64 bits; below, the `i64` division succeeds and
        // the mask wraps it. The 64-bit case is held to the same wrap.
        assert_eq!(
            cell_sdiv(0x80, 0xFF, 8),
            0x80,
            "-128i8 / -1 wraps back to -128"
        );
        assert_eq!(cell_srem(0x80, 0xFF, 8), 0);
        let min64 = i64::MIN as u64;
        assert_eq!(
            cell_sdiv(min64, u64::MAX, 64),
            min64,
            "i64::MIN / -1 wraps rather than aborting"
        );
        assert_eq!(cell_srem(min64, u64::MAX, 64), 0);
    }

    #[test]
    fn division_rounds_toward_zero_and_the_remainder_takes_the_dividend() {
        // Noir's rule, via `expand_signed_math`: the quotient truncates toward zero, so the rem
        // carries the dividend's sign rather than the divisor's. `-7 / 2` is -3 and not -4, which
        // is what separates it from the arithmetic `>>` in `signed_shift`.
        let neg7 = 0xF9u64; // -7 at eight bits
        assert_eq!(signed_cell(cell_sdiv(neg7, 2, 8), 8), -3);
        assert_eq!(signed_cell(cell_srem(neg7, 2, 8), 8), -1);
        let neg2 = 0xFEu64; // -2 at eight bits
        assert_eq!(signed_cell(cell_sdiv(7, neg2, 8), 8), -3);
        assert_eq!(
            signed_cell(cell_srem(7, neg2, 8), 8),
            1,
            "the sign follows the dividend"
        );
        // Unsigned reads the same patterns as magnitudes, which is why there are two opcodes.
        assert_eq!(cell_udiv(neg7, 2), 0xF9 / 2);
    }

    #[test]
    fn a_signed_cell_is_read_at_its_own_width() {
        // The preamble `sdiv_int`, `srem_int`, `slt_int` and `ashr_int` share.
        assert_eq!(signed_cell(0xFF, 8), -1);
        assert_eq!(signed_cell(0x80, 8), -128);
        assert_eq!(signed_cell(0x7F, 8), 127);
        assert_eq!(signed_cell(0, 1), 0);
        assert_eq!(signed_cell(1, 1), -1, "the only negative a `u1` cell holds");
        assert_eq!(signed_cell(u64::MAX, 64), -1);
        // Dirty bits above the width are discarded by the up-shift, which is what makes the
        // signed opcodes robust to a cell the masked-cell invariant did not reach.
        assert_eq!(signed_cell(0xFFFF_FFFF_FFFF_FF7F, 8), 127);
    }

    #[test]
    fn a_double_lane_pattern_is_read_at_its_own_width() {
        // The preamble `sdiv_int128`, `srem_int128`, `slt_int128` and `ashr_int128` share.
        let pair = |value: u128| Int128::from_u128(value);
        assert_eq!(pair(1 << 64).signed(65), -(1 << 64));
        assert_eq!(pair((1 << 64) - 1).signed(65), (1 << 64) - 1);
        assert_eq!(pair(u128::MAX).signed(128), -1);
        assert_eq!(pair(1 << 127).signed(128), i128::MIN);
        assert_eq!(pair((1 << 99) | 5).signed(100), 5 - (1 << 99));
        // Dirty bits above the width are discarded by the up-shift, as `signed_cell`'s are.
        assert_eq!(pair(u128::MAX << 99 | 5).signed(99), 5);
    }

    #[test]
    fn a_complement_stays_inside_its_declared_width() {
        // An unmasked `!a` sets all 64 host bits, so an 8-bit `!0` would leave
        // `0xFFFF_FFFF_FFFF_FFFF` in a cell every later reader treats as 8 bits wide -- and, at
        // one bit, would make `!1` a _truthy_ value where the answer is `0`.
        assert_eq!(cell_complement(0x0F, 8), 0xF0);
        assert_eq!(cell_complement(0x00, 8), 0xFF);
        assert_eq!(cell_complement(0, 1), 1, "!false is true");
        assert_eq!(
            cell_complement(1, 1),
            0,
            "!true is false, not a large truthy value"
        );
        assert_eq!(cell_complement(0, 64), u64::MAX);

        // Agrees with the constant folder, `click_cooper::lattice::eval_not`, which is
        // `!x & bit_mask(bits)`. Complementing without re-masking would disagree with it at every
        // width below 64.
        for bits in [1u64, 8, 32, 64] {
            for a in [0u64, 1, 0x5A, u64::MAX] {
                let a = a & cell_mask(bits);
                assert_eq!(
                    cell_complement(a, bits),
                    !a & cell_mask(bits),
                    "complement escaped its width at {bits} bits"
                );
            }
        }
    }
}

/// The VM's conformance relation to the normative model in `mavros-int-semantics`.
///
/// The VM cannot _delegate_ to the model as it dispatches over `u64` frame cells with a separate
/// 128-bit lane, where the model is `u128` throughout and returns an [`Outcome`] the VM would
/// only compute in order to discard. The relation is thus checked instead of enforced, and it is:
///
/// 1. **Equal to [`residue`] wherever the model has an opinion.** `residue` is what a _total_
///    evaluator must produce, including on inputs Noir rejects.
/// 2. **Total.** No panic, no process abort, on any input at any width. A failed execution is
///    reported through the VM's own `trap`, never by killing the host.
/// 3. **Inside the width.** Every answer satisfies the masked-cell invariant, so the next opcode
///    to read the cell sees nothing above bit `bits - 1`.
///
/// Rule 1 is vacuous on the two inputs [`residue`] returns [`None`] for, a zero divisor and a
/// signed `INT_MIN / -1`: LLVM calls both undefined while the VM answers zero and wraps
/// respectively, so there is no agreed answer to hold either to. Rules 2 and 3 still bind there,
/// which is what makes those inputs safe rather than merely unspecified.
#[cfg(test)]
mod int_semantics_conformance {
    use mavros_int_semantics::{CmpOp, IntBits, IntOp, corners, int_bits::HOST_LIMB_BITS, residue};

    use super::*;

    /// Every width the `_int` lane can hold, including the non-powers of two: the bodies and the
    /// model take `bits` and mask by it, and `shift_amount` reduces modulo the width, so nothing
    /// ties them to Noir's five widths.
    fn lane_widths() -> Vec<u64> {
        corners::widths()
            .iter()
            .copied()
            .filter(|bits| *bits <= HOST_LIMB_BITS)
            .map(|bits| bits as u64)
            .collect()
    }

    /// Run one operation through the `_int` lane's opcode bodies.
    ///
    /// This is the dispatch `bytecode/mod.rs` performs when it picks a `BinaryArithOp`, written out
    /// so the conformance sweep exercises the same bodies the interpreter does without going
    /// through the dispatch loop.
    fn int_lane(op: IntOp, bits: u64, a: u64, b: u64) -> u64 {
        match op {
            // The signed and unsigned add, sub and mul differ only in when they fail, which guard
            // IR decides, so both map to one body; hence this lane is held to `residue`.
            IntOp::UAdd | IntOp::SAdd => cell_add(a, b, bits),
            IntOp::USub | IntOp::SSub => cell_sub(a, b, bits),
            IntOp::UMul | IntOp::SMul => cell_mul(a, b, bits),
            IntOp::UDiv => cell_udiv(a, b),
            IntOp::SDiv => cell_sdiv(a, b, bits),
            IntOp::URem => cell_urem(a, b),
            IntOp::SRem => cell_srem(a, b, bits),
            IntOp::And => cell_and(a, b),
            IntOp::Or => cell_or(a, b),
            IntOp::Xor => cell_xor(a, b),
            // Both readings shift left alike, so there is one opcode; a signed `<<`'s rejection of
            // a negative amount is guard IR. The model likewise has one `Shl`.
            IntOp::Shl => cell_shl(a, b, bits),
            IntOp::UShr => cell_ushr(a, b, bits),
            IntOp::SShr => cell_ashr(a, b, bits),
        }
    }

    /// Run one operation through the 128-bit lane's opcode bodies, as [`int_lane`] does for the
    /// `_int` lane.
    fn int128_lane(op: IntOp, bits: u64, a: Int128, b: Int128) -> Int128 {
        match op {
            // One body for each signed pair, for the reason `int_lane` gives.
            IntOp::UAdd | IntOp::SAdd => double_add(a, b, bits),
            IntOp::USub | IntOp::SSub => double_sub(a, b, bits),
            IntOp::UMul | IntOp::SMul => double_mul(a, b, bits),
            // The unsigned division and the bitwise three carry no width, and that is the
            // masked-cell invariant being used: an unsigned quotient cannot exceed its dividend,
            // and neither can a bitwise result set a bit its operands did not have. The signed
            // division reads its sign at `bits - 1`, so it does need the width.
            IntOp::UDiv => a.unsigned_div(b),
            IntOp::SDiv => a.signed_div(b, bits),
            IntOp::URem => a.unsigned_rem(b),
            IntOp::SRem => a.signed_rem(b, bits),
            IntOp::And => a & b,
            IntOp::Or => a | b,
            IntOp::Xor => a ^ b,
            IntOp::Shl => double_shl(a, b, bits),
            IntOp::UShr => double_ushr(a, b, bits),
            IntOp::SShr => double_ashr(a, b, bits),
        }
    }

    /// The operand pairs to sweep for one operation at one width.
    ///
    /// A shift takes its right operand from the amount axis rather than the value one, because the
    /// interesting amounts are the ones around `bits` and a corner _value_ never lands there.
    ///
    /// Both operands are read at the same width, which is the case that has to be right: Noir's
    /// elaborator unifies the two operands of an infix operator, shifts included, so `bits` is also
    /// the amount's width for anything the frontend produces. It is also the only case the VM can
    /// distinguish.
    fn operand_pairs(op: IntOp, bits: usize) -> Vec<(u128, u128)> {
        let rhs = if op.is_shift() {
            corners::shift_amounts(bits)
        } else {
            corners::values(bits)
        };
        corners::values(bits)
            .into_iter()
            .flat_map(|a| rhs.iter().map(move |b| (a, *b)))
            .collect()
    }

    /// The host word a model answer denotes.
    ///
    /// The VM holds integers in `u64` frame cells and this sweep compares cells, so a pattern
    /// exists only inside a call into the model.
    fn host(value: &IntBits) -> u128 {
        u128::try_from(value).expect("a pattern this sweep builds fits a host word")
    }

    /// `residue` on the host words either side of it.
    fn model(op: IntOp, bits: usize, a: u128, b: u128) -> Option<u128> {
        residue(
            op,
            &IntBits::from_u128(bits, a),
            &IntBits::from_u128(bits, b),
        )
        .map(|v| host(&v))
    }

    /// `IntBits::compare` on host words.
    fn compare(op: CmpOp, bits: usize, a: u128, b: u128) -> bool {
        IntBits::from_u128(bits, a).compare(op, &IntBits::from_u128(bits, b))
    }

    #[test]
    fn the_int_lane_agrees_with_the_model() {
        let mut checked = 0usize;

        for op in IntOp::ALL {
            // One set covers every operation, the shifts included — see `lane_widths`.
            for bits in lane_widths() {
                for (a, b) in operand_pairs(op, bits as usize) {
                    let (a, b) = (a as u64, b as u64);
                    let got = int_lane(op, bits, a, b);

                    // Rule 3, which binds on every input including the unspecified ones.
                    assert_eq!(
                        got & !cell_mask(bits),
                        0,
                        "{op:?} at {bits} bits left {a:#x} {b:#x} outside the width: {got:#x}"
                    );

                    // Rule 1, where the model has an opinion.
                    if let Some(want) = model(op, bits as usize, u128::from(a), u128::from(b)) {
                        assert_eq!(
                            u128::from(got),
                            want,
                            "{op:?} at {bits} bits: {a:#x} {b:#x} gave {got:#x}, \
                             model says {want:#x}"
                        );
                        checked += 1;
                    }
                }
            }
        }

        // A sweep that agreed with the model on nothing would satisfy every assertion above, so the
        // count is part of the test rather than a diagnostic.
        assert!(
            checked > 25_000,
            "the sweep only reached {checked} specified points"
        );
    }

    #[test]
    fn the_int128_lane_agrees_with_the_model() {
        for op in IntOp::ALL {
            let mut checked = 0usize;
            // Every width the lane holds, not only its widest — see `double_lane_widths`.
            for bits in double_lane_widths() {
                for (a, b) in operand_pairs(op, bits as usize) {
                    let got = int128_lane(op, bits, Int128::from_u128(a), Int128::from_u128(b));

                    // Rule 3: whatever the answer is, it is inside the width.
                    assert_eq!(
                        got.to_u128() & !int_mask(bits),
                        0,
                        "{op:?} at {bits} bits left {a:#x} {b:#x} outside the width"
                    );

                    if let Some(want) = model(op, bits as usize, a, b) {
                        assert_eq!(
                            got.to_u128(),
                            want,
                            "{op:?} at {bits} bits: {a:#x} {b:#x} gave {:#x}, model says {want:#x}",
                            got.to_u128()
                        );
                        checked += 1;
                    }
                }
            }

            // Per operation, so that losing one, a signed one say, cannot hide behind the others.
            assert!(
                checked > 1_000,
                "the sweep only reached {checked} specified points of {op:?}"
            );
        }
    }

    #[test]
    fn the_comparison_opcodes_agree_with_the_model() {
        // `eq_int` and `ult_int` take no width — they read the raw cell — so the model is asked at
        // the width the operands were masked to, which is the same question.
        for bits in lane_widths() {
            for a in corners::values(bits as usize) {
                for b in corners::values(bits as usize) {
                    let (au, bu) = (a as u64, b as u64);
                    let at = bits as usize;

                    assert_eq!(au == bu, compare(CmpOp::Eq, at, a, b));
                    assert_eq!(au < bu, compare(CmpOp::ULt, at, a, b));

                    assert_eq!(
                        signed_cell(au, bits) < signed_cell(bu, bits),
                        compare(CmpOp::SLt, at, a, b),
                        "slt_int disagreed at {bits} bits on {a:#x} {b:#x}"
                    );
                }
            }
        }

        // The double lane's orderings, at every width it holds, as the complement's below are.
        for bits in double_lane_widths() {
            for a in corners::values(bits as usize) {
                for b in corners::values(bits as usize) {
                    let (ad, bd) = (Int128::from_u128(a), Int128::from_u128(b));
                    let at = bits as usize;

                    assert_eq!(ad.unsigned_lt(bd), compare(CmpOp::ULt, at, a, b));
                    assert_eq!(
                        ad.signed_lt(bd, bits),
                        compare(CmpOp::SLt, at, a, b),
                        "slt_int128 disagreed at {bits} bits on {a:#x} {b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_complement_opcode_agrees_with_the_model() {
        for bits in lane_widths() {
            for a in corners::values(bits as usize) {
                assert_eq!(
                    u128::from(cell_complement(a as u64, bits)),
                    host(&IntBits::from_u128(bits as usize, a).complement()),
                    "not_int disagreed at {bits} bits on {a:#x}"
                );
            }
        }

        // The double lane's complement, which the sweep above cannot reach: `IntOp` has no
        // complement variant, so `int128_lane` never sees one and `not_int128` would otherwise
        // have no conformance test in either lane.
        for bits in double_lane_widths() {
            for a in corners::values(bits as usize) {
                assert_eq!(
                    double_complement(Int128::from_u128(a), bits).to_u128(),
                    host(&IntBits::from_u128(bits as usize, a).complement()),
                    "not_int128 disagreed at {bits} bits on {a:#x}"
                );
            }
        }
    }

    /// The cell lane's spread and unspread, over every container their opcodes take.
    #[test]
    fn the_cell_spreads_agree_with_the_model() {
        for bits in lane_widths().into_iter().map(|bits| bits as usize) {
            for a in corners::values(bits) {
                let value = IntBits::from_u128(bits, a);
                if bits <= 32 {
                    for read in corners::spread_reads(bits, 1) {
                        assert_eq!(
                            u128::from(cell_spread(a as u64, read as u64)),
                            host(&value.spread(read)),
                            "spread_u32_to_u64 of {read} bits of {a:#x} at {bits}"
                        );
                    }
                }
                if bits >= 2 {
                    for read in corners::spread_reads(bits, 2) {
                        let (odd, even) = value.unspread(read);
                        assert_eq!(
                            cell_unspread(a as u64, read as u64),
                            (host(&odd) as u64, host(&even) as u64),
                            "unspread_u64_to_u32 of {read} bits of {a:#x} at {bits}"
                        );
                    }
                }
            }
        }
    }

    /// The bodies of `spread_intn` and `unspread_intn`, over buffers of exactly the cells the frame
    /// gives each operand, which is where a stream shorter than its operand's limbs runs out.
    ///
    /// Every buffer starts as garbage, as a frame cell does, and every answer is compared limb for
    /// limb, so a cell the body failed to clear or a bit left above the result's width shows.
    #[test]
    fn the_intn_spreads_agree_with_the_model() {
        const GARBAGE: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let mut widths: Vec<usize> = (1..=200).collect();
        widths.extend(corners::WIDE_WIDTHS);
        widths.push(mavros_int_semantics::MAX_BITS / 2);
        for bits in widths {
            for value in corners::wide_values(bits) {
                if 2 * bits <= mavros_int_semantics::MAX_BITS {
                    for read in corners::spread_reads(bits, 1) {
                        let want = value.spread(read);
                        let mut res = vec![GARBAGE; want.limb_count()];
                        mavros_limb_arith::spread(&mut res, value.limbs(), read);
                        assert_eq!(
                            res,
                            want.limbs(),
                            "limb_arith::spread of {read} bits of {value:?}"
                        );
                    }
                }
                if bits >= 2 {
                    for read in corners::spread_reads(bits, 2) {
                        let (want_odd, want_even) = value.unspread(read);
                        let mut odd = vec![GARBAGE; want_odd.limb_count()];
                        let mut even = vec![GARBAGE; want_even.limb_count()];
                        mavros_limb_arith::unspread(&mut odd, &mut even, value.limbs(), read);
                        assert_eq!(
                            (odd.as_slice(), even.as_slice()),
                            (want_odd.limbs(), want_even.limbs()),
                            "limb_arith::unspread of {read} bits of {value:?}"
                        );
                    }
                }
            }
        }
    }
}
