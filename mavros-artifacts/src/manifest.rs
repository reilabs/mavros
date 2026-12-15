//! Witness metadata and the versioned `program.mavros` artifact.
//!
//! ```text
//! [ MAVR1CS\0 (8 bytes) ][ format version: u32 LE ][ compiler: u32 LE length, UTF-8 bytes ]
//! [ field: u32 LE ][ artifact digest: 32 bytes ][ bincode { manifest, r1cs, bytecode, abi } ]
//! ```
//!
//! A reader must learn a file's format before it can decode the file, and should still be able to
//! name the compiler of a file it cannot decode. So a file opens with the [`ArtifactPreamble`]: the
//! magic, the format version and the compiler version. In formats older than the compiler field,
//! the preamble ends at the version.
//!
//! The format version covers how everything after the preamble is encoded: bump
//! [`ARTIFACT_FORMAT_VERSION`] when that changes. The bytecode's words are the exception, with
//! their own [`PROGRAM_FORMAT_VERSION`]. The format version cannot cover the preamble that holds
//! it, so changing the preamble takes a new magic.
//!
//! Reading checks that a file is intact and consistent: [`Artifact::digest`] must match, the
//! manifest must agree with the R1CS and the bytecode's header with both, and no bytes may follow
//! the body.
//!
//! The manifest records only what the R1CS cannot say: each parameter's name, visibility, entry
//! blob cells and witness columns, the return's columns, and the limb width the compiler cut wide
//! integers at. Witness and constraint counts come from the R1CS layouts, and LogUp challenge `i`
//! sits at `witness_layout.challenges_start() + i`, which is offset `i` into the post-commitment
//! witness. The argument repeats `logup_repetitions` times: repetition `k` reads challenges `k·c`
//! to `k·c + c − 1`, where `c = challenges_size / logup_repetitions` is 2 when a table has a value
//! column and 1 otherwise. The prover draws every challenge independently.
//!
//! The entry blob is a buffer of `u64` cells holding the parameters only, in ABI order. Witness
//! columns follow the wrapper's write order instead: column 0 is the constant one, then the public
//! parameters in ABI order, then the private parameters in ABI order, then the computed return.
//! `main`'s internal columns follow the return.
//!
//! [`PROGRAM_FORMAT_VERSION`]: crate::program_header::PROGRAM_FORMAT_VERSION

use bincode::Options as _;
use mavros_int_semantics::IntBits;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::{
    FieldId, InputValueOrdered, LogupStrides, MavrosField, R1CS, SealedR1CS,
    field::limbs::{limb_widths, witness_limb_candidates_within},
    field_tag,
    program_header::{ENTRY_AD, ENTRY_WITGEN, NO_ENTRY_POINT, ProgramHeader},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ParamVisibility {
    Public,
    Private,
}

impl ParamVisibility {
    fn is_public(self) -> bool {
        matches!(self, ParamVisibility::Public)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestParam {
    pub name: String,
    pub visibility: ParamVisibility,
    /// The parameter's witness columns: one per scalar or string byte, and one per limb of an
    /// integer too wide for one element. Zero for an elided parameter, which has none.
    pub columns: usize,
    /// `None` for an elided private or zero-width parameter.
    pub column_start: Option<usize>,
    /// The parameter's `u64` cells in the entry blob.
    pub num_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReturnSlot {
    /// `None` for a zero-width return.
    pub column_start: Option<usize>,
    /// The return's columns: one per scalar or string byte, and one per limb of an integer too
    /// wide for one element.
    pub len: usize,
    pub visibility: ParamVisibility,
}

/// Where `main`'s parameters and return sit in the witness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WitnessManifest {
    /// In ABI order.
    pub parameters: Vec<ManifestParam>,
    /// Present exactly when the ABI declares a return.
    pub returns: Option<ReturnSlot>,
    /// Number of bits per limb. `None` if the `WideWitnessInts` pass did not run.
    pub limb_bits: Option<usize>,
}

impl WitnessManifest {
    /// The number of `u64` cells in the entry blob, or `None` on overflow.
    pub fn entry_blob_cells(&self) -> Option<usize> {
        self.parameters
            .iter()
            .try_fold(0usize, |total, param| total.checked_add(param.num_cells))
    }

    /// Checks the parameter and return columns against `r1cs`'s witness layout.
    pub fn validate<F: MavrosField>(&self, r1cs: &R1CS<F>) -> Result<(), String> {
        let layout = r1cs.witness_layout;
        if self.entry_blob_cells().is_none() {
            return Err("witness manifest entry blob cells overflow".to_string());
        }
        if let Some(b) = self.limb_bits
            && !witness_limb_candidates_within(F::CONFIG.widest_injective_int_bits())
                .any(|limb_bits| limb_bits == b)
        {
            return Err(format!(
                "witness manifest disagrees with the field: limb width {b}"
            ));
        }
        let check = |ok: bool, what: &str| {
            ok.then_some(())
                .ok_or_else(|| format!("witness manifest disagrees with the R1CS: {what}"))
        };
        let add = |start: usize, len: usize, what: &str| {
            start.checked_add(len).ok_or_else(|| {
                format!("witness manifest disagrees with the R1CS: {what} overflows")
            })
        };
        // Columns after the constant one: public parameters, then the surviving private ones.
        let mut column = 1;
        for public in [true, false] {
            for param in &self.parameters {
                if param.visibility.is_public() != public {
                    continue;
                }
                if param.columns == 0 {
                    check(param.column_start.is_none(), "zero-width parameter column")?;
                    continue;
                }
                check(param.num_cells > 0, "parameter columns without blob cells")?;
                check(param.column_start == Some(column), "parameter column")?;
                column = add(column, param.columns, "parameter columns")?;
            }
        }
        check(
            column <= layout.algebraic_size,
            "parameter columns outside the algebraic section",
        )?;
        if let Some(ret) = self.returns {
            check(
                (ret.len == 0) == ret.column_start.is_none(),
                "zero-width return column",
            )?;
            if let Some(start) = ret.column_start {
                check(start == column, "return column")?;
                check(
                    add(start, ret.len, "return columns")? <= layout.algebraic_size,
                    "return columns outside the algebraic section",
                )?;
            }
        }
        Ok(())
    }

    /// Checks that each input and any declared return witnesses are held correctly in their columns.
    pub fn check_witness<F: MavrosField>(
        &self,
        params: &[InputValueOrdered<F>],
        declared_return: Option<&InputValueOrdered<F>>,
        wit_pre_comm: &[F],
    ) -> Result<(), String> {
        if params.len() != self.parameters.len() {
            return Err(format!(
                "{} inputs supplied but the manifest has {} parameters",
                params.len(),
                self.parameters.len()
            ));
        }
        for (param, value) in self.parameters.iter().zip(params) {
            check_columns(
                &format!("parameter `{}`", param.name),
                value,
                param.columns,
                param.column_start,
                self.limb_bits,
                wit_pre_comm,
            )?;
        }
        if let Some(declared) = declared_return {
            self.check_declared_return(declared, wit_pre_comm)?;
        }
        Ok(())
    }

    /// Checks that the return columns hold `declared_return`.
    ///
    /// The manifest must already be validated against the R1CS.
    pub fn check_declared_return<F: MavrosField>(
        &self,
        declared_return: &InputValueOrdered<F>,
        wit_pre_comm: &[F],
    ) -> Result<(), String> {
        let Some(ret) = self.returns else {
            return Err(
                "declared return: the inputs declare `return` but the program has no return"
                    .to_string(),
            );
        };
        check_columns(
            "declared return",
            declared_return,
            ret.len,
            ret.column_start,
            self.limb_bits,
            wit_pre_comm,
        )
    }
}

/// The witness column values `value` is written as.
pub fn column_values<F: MavrosField>(
    value: &InputValueOrdered<F>,
    limb_bits: Option<usize>,
) -> Result<Vec<F>, String> {
    let mut columns = Vec::new();
    push_column_values(value, limb_bits, &mut columns)?;
    Ok(columns)
}

fn push_column_values<F: MavrosField>(
    value: &InputValueOrdered<F>,
    limb_bits: Option<usize>,
    columns: &mut Vec<F>,
) -> Result<(), String> {
    let to_element = |pattern: &IntBits| {
        F::try_from_canonical_limbs(pattern.limbs())
            .expect("an injective width is below the modulus")
    };
    match value {
        InputValueOrdered::Field(element) => columns.push(*element),
        InputValueOrdered::Int(pattern) if pattern.bits() > F::CONFIG.multi_cell_int_bits() => {
            let limb_bits = limb_bits.ok_or_else(|| {
                format!(
                    "an int{} is written as limbs but the manifest records no limb width",
                    pattern.bits()
                )
            })?;
            let mut low = 0;
            for limb_width in limb_widths(pattern.bits(), limb_bits) {
                columns.push(to_element(&pattern.bit_range(low, limb_width)));
                low += limb_width;
            }
        }
        InputValueOrdered::Int(pattern) => columns.push(to_element(pattern)),
        InputValueOrdered::Vec(elements) => {
            for element in elements {
                push_column_values(element, limb_bits, columns)?;
            }
        }
        InputValueOrdered::Struct(fields) => {
            for (_, value) in fields {
                push_column_values(value, limb_bits, columns)?;
            }
        }
    }
    Ok(())
}

/// Checks that `value` is written to `len` columns from `column_start`, unless it has no columns.
fn check_columns<F: MavrosField>(
    what: &str,
    value: &InputValueOrdered<F>,
    len: usize,
    column_start: Option<usize>,
    limb_bits: Option<usize>,
    wit_pre_comm: &[F],
) -> Result<(), String> {
    // An elided or zero-width value is not in the witness, so there is nothing to check.
    let Some(column_start) = column_start else {
        return match len {
            0 => Ok(()),
            _ => Err(format!("{what} has {len} columns but no column start")),
        };
    };
    let expected = column_values(value, limb_bits).map_err(|error| format!("{what}: {error}"))?;
    if expected.len() != len {
        return Err(format!(
            "{what} is written to {} columns but the manifest gives it {len}",
            expected.len()
        ));
    }
    for (j, expected) in expected.iter().enumerate() {
        let column = column_start + j;
        match wit_pre_comm.get(column) {
            Some(actual) if actual == expected => {}
            Some(actual) => {
                return Err(format!(
                    "{what}: witness[{column}] holds {actual} but the input is {expected}"
                ));
            }
            None => {
                return Err(format!(
                    "{what}: witness has no column {column} (pre-commitment witness has {} \
                     values)",
                    wit_pre_comm.len()
                ));
            }
        }
    }
    Ok(())
}

pub const ARTIFACT_MAGIC: [u8; 8] = *b"MAVR1CS\0";
/// Format version this crate writes and the only one it reads.
pub const ARTIFACT_FORMAT_VERSION: u32 = 5;
/// The first format version with a compiler field.
const COMPILER_SINCE_VERSION: u32 = 3;

/// Domain separator of [`Artifact::circuit_digest`]. Bump when its preimage encoding changes.
pub const CIRCUIT_DIGEST_DOMAIN: &[u8] = b"mavros-r1cs-artifact-v2\0";

/// Domain separator of [`Artifact::digest`]. Bump when its preimage encoding changes.
pub const ARTIFACT_DIGEST_DOMAIN: &[u8] = b"mavros-artifact-v2\0";

const VERSION_OFFSET: usize = ARTIFACT_MAGIC.len();
const COMPILER_LEN_OFFSET: usize = VERSION_OFFSET + 4;
const COMPILER_OFFSET: usize = COMPILER_LEN_OFFSET + 4;
const FIELD_LEN: usize = 4;
const DIGEST_LEN: usize = 32;

#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    #[error("the file does not start with a well-formed MAVR1CS header")]
    MissingHeader,
    #[error(
        "unsupported artifact format version {found}, written by {}; this reader expects \
         {ARTIFACT_FORMAT_VERSION}",
        writer(.compiler)
    )]
    UnsupportedVersion {
        found: u32,
        /// `None` for a format that recorded no compiler version.
        compiler: Option<String>,
    },
    #[error("the artifact names unknown field {0}")]
    UnknownField(u32),
    #[error("the artifact is over {found:?} but {expected:?} was requested")]
    WrongField { expected: FieldId, found: FieldId },
    #[error("artifact body: {0}")]
    Body(#[from] bincode::Error),
    #[error("artifact digest mismatch: the header says {expected} but the body hashes to {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("{0}")]
    Invalid(String),
    #[error("artifact bytecode: {0}")]
    Bytecode(String),
}

fn body_options() -> impl bincode::Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

/// Lowercase hex, the form digests are printed and recorded in.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn writer(compiler: &Option<String>) -> String {
    compiler.as_deref().map_or_else(
        || "an unknown compiler".to_string(),
        |compiler| format!("mavros {compiler}"),
    )
}

fn u32_at(bytes: &[u8], start: usize) -> Result<u32, ArtifactError> {
    bytes
        .get(start..start + 4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .ok_or(ArtifactError::MissingHeader)
}

/// The start of every artifact. Later format versions must keep this layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactPreamble {
    pub format_version: u32,
    /// The release version of the compiler that wrote the artifact; `None` for a format that
    /// recorded none.
    pub compiler: Option<String>,
}

impl ArtifactPreamble {
    /// Reads the preamble of any format version, including ones [`Artifact::from_bytes`] refuses.
    pub fn peek(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.get(..ARTIFACT_MAGIC.len()) != Some(&ARTIFACT_MAGIC[..]) {
            return Err(ArtifactError::MissingHeader);
        }
        let format_version = u32_at(bytes, VERSION_OFFSET)?;
        let compiler = if format_version >= COMPILER_SINCE_VERSION {
            let len = u32_at(bytes, COMPILER_LEN_OFFSET)? as usize;
            let compiler = COMPILER_OFFSET
                .checked_add(len)
                .and_then(|end| bytes.get(COMPILER_OFFSET..end))
                .and_then(|compiler| std::str::from_utf8(compiler).ok())
                .ok_or(ArtifactError::MissingHeader)?;
            Some(compiler.to_string())
        } else {
            None
        };
        Ok(Self {
            format_version,
            compiler,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(bound = "F: MavrosField")]
struct Body<F: MavrosField> {
    manifest: WitnessManifest,
    r1cs: R1CS<F>,
    bytecode: Vec<u64>,
    abi: Vec<u8>,
}

#[derive(Serialize)]
#[serde(bound = "F: MavrosField")]
struct BodyRef<'a, F: MavrosField> {
    manifest: &'a WitnessManifest,
    r1cs: &'a R1CS<F>,
    bytecode: &'a [u64],
    abi: &'a [u8],
}

#[derive(Debug)]
pub struct Artifact<F: MavrosField> {
    compiler: String,
    manifest: WitnessManifest,
    r1cs: SealedR1CS<F>,
    bytecode: Vec<u64>,
    abi: Vec<u8>,
    circuit_digest: [u8; 32],
    digest: [u8; 32],
}

/// The owned contents of an [`Artifact`]; see [`Artifact::into_parts`].
#[derive(Debug)]
pub struct ArtifactParts<F: MavrosField> {
    pub compiler: String,
    pub manifest: WitnessManifest,
    pub r1cs: SealedR1CS<F>,
    pub bytecode: Vec<u64>,
    pub abi: Vec<u8>,
}

impl<F: MavrosField> Artifact<F> {
    /// Packs the parts into an artifact, after checking them against each other.
    pub fn new(
        compiler: String,
        manifest: WitnessManifest,
        r1cs: SealedR1CS<F>,
        bytecode: Vec<u64>,
        abi: Vec<u8>,
    ) -> Result<Self, ArtifactError> {
        Self::check(&manifest, &r1cs, &bytecode)?;
        Ok(Self::assemble(compiler, manifest, r1cs, bytecode, abi))
    }

    /// Hashes the parts into an artifact without checking them against each other.
    fn assemble(
        compiler: String,
        manifest: WitnessManifest,
        r1cs: SealedR1CS<F>,
        bytecode: Vec<u64>,
        abi: Vec<u8>,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(CIRCUIT_DIGEST_DOMAIN);
        hasher.update(r1cs.digest());
        bincode::serialize_into(&mut hasher, &manifest)
            .expect("hashing cannot fail: the hasher accepts every byte");
        let circuit_digest: [u8; 32] = hasher.finalize().into();
        let mut hasher = Sha256::new();
        hasher.update(ARTIFACT_DIGEST_DOMAIN);
        hasher.update(circuit_digest);
        bincode::serialize_into(&mut hasher, &(&bytecode, &abi))
            .expect("hashing cannot fail: the hasher accepts every byte");
        Self {
            compiler,
            manifest,
            r1cs,
            bytecode,
            abi,
            circuit_digest,
            digest: hasher.finalize().into(),
        }
    }

    /// Checks the manifest, the LogUp layout and the bytecode's header against the R1CS.
    fn check(
        manifest: &WitnessManifest,
        r1cs: &R1CS<F>,
        bytecode: &[u64],
    ) -> Result<(), ArtifactError> {
        manifest.validate(r1cs).map_err(ArtifactError::Invalid)?;
        LogupStrides::try_new(&r1cs.witness_layout, &r1cs.constraints_layout)
            .map_err(ArtifactError::Invalid)?;
        check_bytecode::<F>(bytecode, r1cs, manifest).map_err(ArtifactError::Bytecode)
    }

    pub fn field(&self) -> FieldId {
        self.r1cs.field()
    }

    /// SHA-256 over [`ARTIFACT_DIGEST_DOMAIN`], [`Self::circuit_digest`], the bytecode and the ABI.
    /// The magic, format version and compiler version are not hashed, so two files that differ
    /// only in those share a digest. Reading checks it to catch corruption; a forger can recompute
    /// it.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// SHA-256 over [`CIRCUIT_DIGEST_DOMAIN`], [`R1CS::digest`] (which covers the field) and the
    /// manifest. A change to only the bytecode or the ABI does not move it.
    pub fn circuit_digest(&self) -> [u8; 32] {
        self.circuit_digest
    }

    /// [`Self::circuit_digest`] in lowercase hex, the form consumers record it in.
    pub fn circuit_digest_hex(&self) -> String {
        hex(&self.circuit_digest)
    }

    pub fn manifest(&self) -> &WitnessManifest {
        &self.manifest
    }

    pub fn r1cs(&self) -> &SealedR1CS<F> {
        &self.r1cs
    }

    pub fn bytecode(&self) -> &[u64] {
        &self.bytecode
    }

    pub fn abi(&self) -> &[u8] {
        &self.abi
    }

    pub fn compiler(&self) -> &str {
        &self.compiler
    }

    /// Moves the contents out. The digests are left behind, so read them first.
    pub fn into_parts(self) -> ArtifactParts<F> {
        ArtifactParts {
            compiler: self.compiler,
            manifest: self.manifest,
            r1cs: self.r1cs,
            bytecode: self.bytecode,
            abi: self.abi,
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ArtifactError> {
        let compiler_len = u32::try_from(self.compiler.len()).map_err(|_| {
            ArtifactError::Invalid("the compiler version does not fit in u32 bytes".to_string())
        })?;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&ARTIFACT_MAGIC);
        bytes.extend_from_slice(&ARTIFACT_FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&compiler_len.to_le_bytes());
        bytes.extend_from_slice(self.compiler.as_bytes());
        bytes.extend_from_slice(&field_tag(self.field()).to_le_bytes());
        bytes.extend_from_slice(&self.digest);
        body_options().serialize_into(
            &mut bytes,
            &BodyRef {
                manifest: &self.manifest,
                r1cs: self.r1cs.system(),
                bytecode: &self.bytecode,
                abi: &self.abi,
            },
        )?;
        Ok(bytes)
    }

    /// Reads an artifact, checking its digest, the manifest and LogUp layout against the R1CS, and
    /// the bytecode's header against both. Trailing bytes are an error.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArtifactError> {
        let compiler = match ArtifactPreamble::peek(bytes)? {
            ArtifactPreamble {
                format_version: ARTIFACT_FORMAT_VERSION,
                compiler: Some(compiler),
            } => compiler,
            ArtifactPreamble {
                format_version: found,
                compiler,
            } => return Err(ArtifactError::UnsupportedVersion { found, compiler }),
        };
        let field_offset = COMPILER_OFFSET + compiler.len();
        let digest_offset = field_offset + FIELD_LEN;
        let body_offset = digest_offset + DIGEST_LEN;
        let field_code = u32_at(bytes, field_offset)?;
        let field = FieldId::from_code(u64::from(field_code))
            .ok_or(ArtifactError::UnknownField(field_code))?;
        if field != F::ID {
            return Err(ArtifactError::WrongField {
                expected: F::ID,
                found: field,
            });
        }
        let digest: [u8; 32] = bytes
            .get(digest_offset..body_offset)
            .ok_or(ArtifactError::MissingHeader)?
            .try_into()
            .expect("32 bytes");
        let body: Body<F> = body_options().deserialize(&bytes[body_offset..])?;
        let artifact = Self::assemble(
            compiler,
            body.manifest,
            SealedR1CS::new(body.r1cs),
            body.bytecode,
            body.abi,
        );
        if artifact.digest != digest {
            return Err(ArtifactError::DigestMismatch {
                expected: hex(&digest),
                actual: hex(&artifact.digest),
            });
        }
        Self::check(&artifact.manifest, &artifact.r1cs, &artifact.bytecode)?;
        Ok(artifact)
    }
}

/// Checks the bytecode's header against the R1CS and the manifest. The opcode stream is not
/// validated.
fn check_bytecode<F: MavrosField>(
    bytecode: &[u64],
    r1cs: &R1CS<F>,
    manifest: &WitnessManifest,
) -> Result<(), String> {
    let header = ProgramHeader::parse(bytecode)?;
    if header.field != F::ID {
        return Err(format!(
            "the bytecode is over {:?} but the artifact is over {:?}",
            header.field,
            F::ID
        ));
    }
    if !header.has_layouts(r1cs.witness_layout, r1cs.constraints_layout) {
        return Err("the bytecode's constraint layouts disagree with the R1CS".to_string());
    }
    for (entry, name) in [(ENTRY_WITGEN, "witgen"), (ENTRY_AD, "AD")] {
        if header
            .entry_points
            .get(entry)
            .is_none_or(|offset| *offset == NO_ENTRY_POINT)
        {
            return Err(format!(
                "the bytecode has no {name} entry point; a verifier binary is not a prover artifact"
            ));
        }
    }
    let num_entry_cells = manifest
        .entry_blob_cells()
        .ok_or("the manifest's entry blob cells overflow")?;
    if num_entry_cells != header.entry_blob_cell_count {
        return Err(format!(
            "the bytecode's entry blob has {} cells but the manifest's parameters have {num_entry_cells}",
            header.entry_blob_cell_count
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::{
        Bn254, ConstraintsLayout, Goldilocks, MAX_LOGUP_REPETITIONS, R1C, WitnessLayout,
        program_header::{
            ConstraintLayouts, FUNCTION_MARKER, NO_ENTRY_POINT_WORD, PROGRAM_FORMAT_VERSION,
            PROGRAM_MAGIC,
        },
    };

    /// `fn main(x: Field, y: pub Field) -> pub Field { x * y }`: columns are
    /// `[1, y, x, ret, t4, t5]`, with one constraint `y * x = ret`.
    fn r1cs() -> R1CS<Bn254> {
        R1CS {
            witness_layout: WitnessLayout {
                algebraic_size: 6,
                multiplicities_size: 0,
                challenges_size: 0,
                logup_repetitions: 0,
                tables_data_size: 0,
                lookups_data_size: 0,
            },
            constraints_layout: ConstraintsLayout {
                algebraic_size: 1,
                tables_data_size: 0,
                lookups_data_size: 0,
            },
            constraints: vec![R1C {
                a: vec![(1, Bn254::from(1u64))],
                b: vec![(2, Bn254::from(1u64))],
                c: vec![(3, Bn254::from(1u64))],
            }],
        }
    }

    fn manifest() -> WitnessManifest {
        WitnessManifest {
            parameters: vec![
                ManifestParam {
                    name: "x".into(),
                    visibility: ParamVisibility::Private,
                    columns: 1,
                    column_start: Some(2),
                    num_cells: 4,
                },
                ManifestParam {
                    name: "y".into(),
                    visibility: ParamVisibility::Public,
                    columns: 1,
                    column_start: Some(1),
                    num_cells: 4,
                },
            ],
            returns: Some(ReturnSlot {
                column_start: Some(3),
                len: 1,
                visibility: ParamVisibility::Public,
            }),
            limb_bits: None,
        }
    }

    /// A header agreeing with `r1cs`: no constant pool or globals, an entry blob of the two bn254
    /// parameters' 8 cells, and witgen and AD entries at the one function that follows, which is a
    /// marker, a frame size and one opcode.
    fn bytecode(r1cs: &R1CS<Bn254>) -> Vec<u64> {
        let mut words = vec![
            PROGRAM_MAGIC,
            PROGRAM_FORMAT_VERSION,
            FieldId::Bn254.code(),
            1,
        ];
        words.extend(ConstraintLayouts::new(r1cs.witness_layout, r1cs.constraints_layout).words());
        let marker = words.len() as u64 + 6;
        words.extend([0, 0, 8, 2, marker, marker]);
        words.extend([FUNCTION_MARKER, 0, 0]);
        words
    }

    fn abi() -> Vec<u8> {
        b"{}".to_vec()
    }

    /// Unchecked, so a test can write the artifact [`Artifact::new`] refuses and read it back.
    fn build(
        manifest: WitnessManifest,
        r1cs: R1CS<Bn254>,
        bytecode: Vec<u64>,
        abi: Vec<u8>,
    ) -> Artifact<Bn254> {
        Artifact::assemble(
            "test".into(),
            manifest,
            SealedR1CS::new(r1cs),
            bytecode,
            abi,
        )
    }

    fn artifact(manifest: WitnessManifest, r1cs: R1CS<Bn254>) -> Artifact<Bn254> {
        let bytecode = bytecode(&r1cs);
        build(manifest, r1cs, bytecode, abi())
    }

    fn bytes_of(manifest: WitnessManifest, r1cs: R1CS<Bn254>) -> Vec<u8> {
        artifact(manifest, r1cs).to_bytes().unwrap()
    }

    fn read(bytes: &[u8]) -> Result<Artifact<Bn254>, ArtifactError> {
        Artifact::from_bytes(bytes)
    }

    /// Reads back the unchecked artifact's bytes, after asserting that [`Artifact::new`] accepts
    /// or refuses the same parts the same way.
    fn round_trip(
        manifest: WitnessManifest,
        r1cs: R1CS<Bn254>,
    ) -> Result<Artifact<Bn254>, ArtifactError> {
        let built = Artifact::new(
            "test".into(),
            manifest.clone(),
            SealedR1CS::new(r1cs.clone()),
            bytecode(&r1cs),
            abi(),
        );
        let decoded = read(&bytes_of(manifest, r1cs));
        let outcome = |result: &Result<Artifact<Bn254>, ArtifactError>| match result {
            Ok(artifact) => Ok(artifact.digest()),
            Err(error) => Err(error.to_string()),
        };
        assert_eq!(outcome(&built), outcome(&decoded));
        decoded
    }

    fn digest_range(bytes: &[u8]) -> Range<usize> {
        let compiler = ArtifactPreamble::peek(bytes).unwrap().compiler.unwrap();
        let start = COMPILER_OFFSET + compiler.len() + FIELD_LEN;
        start..start + DIGEST_LEN
    }

    #[test]
    fn artifact_round_trips() {
        let cases: [fn(&mut WitnessManifest, &mut R1CS<Bn254>); 4] = [
            |_, _| {},
            |m, _| m.returns = None,
            // A zero-width return has no columns.
            |m, _| {
                let ret = m.returns.as_mut().unwrap();
                ret.len = 0;
                ret.column_start = None;
            },
            // An elided or zero-width private parameter has none either, and the return moves up.
            |m, _| {
                m.parameters[0].columns = 0;
                m.parameters[0].column_start = None;
                m.returns.as_mut().unwrap().column_start = Some(2);
            },
        ];
        for mutate in cases {
            let (mut m, mut r) = (manifest(), r1cs());
            mutate(&mut m, &mut r);
            let bytes = bytes_of(m.clone(), r.clone());
            assert!(bytes.starts_with(&ARTIFACT_MAGIC));
            assert_eq!(
                bytes,
                bytes_of(m.clone(), r.clone()),
                "serialization is deterministic"
            );
            let decoded = read(&bytes).unwrap();
            assert_eq!(decoded.field(), FieldId::Bn254);
            assert_eq!(decoded.r1cs().digest(), r.digest());
            assert_eq!(&bytes[digest_range(&bytes)], &decoded.digest());
            assert_ne!(decoded.digest(), decoded.circuit_digest());
            assert_ne!(decoded.circuit_digest(), decoded.r1cs().digest());
            assert_eq!(decoded.manifest(), &m);
            assert_eq!(decoded.bytecode(), bytecode(&r));
            assert_eq!(decoded.abi(), abi());
            assert_eq!(decoded.compiler(), "test");
            assert_eq!(
                decoded.r1cs().witness_layout.size(),
                r.witness_layout.size()
            );
            assert_eq!(decoded.r1cs().constraints.len(), r.constraints.len());
            let parts = decoded.into_parts();
            assert_eq!(parts.manifest, m);
            assert_eq!(parts.compiler, "test");
        }
    }

    #[test]
    fn artifact_rejects_invalid_headers() {
        assert!(matches!(read(&[]), Err(ArtifactError::MissingHeader)));
        let mut bytes = bytes_of(manifest(), r1cs());
        assert!(matches!(
            Artifact::<Goldilocks>::from_bytes(&bytes),
            Err(ArtifactError::WrongField {
                expected: FieldId::Goldilocks,
                found: FieldId::Bn254,
            })
        ));
        let body = digest_range(&bytes).end;
        for cut in [COMPILER_OFFSET + 1, body - 1] {
            assert!(
                matches!(read(&bytes[..cut]), Err(ArtifactError::MissingHeader)),
                "cut at {cut}"
            );
        }
        for version in [0, ARTIFACT_FORMAT_VERSION - 1, ARTIFACT_FORMAT_VERSION + 1] {
            bytes[VERSION_OFFSET..COMPILER_LEN_OFFSET].copy_from_slice(&version.to_le_bytes());
            let compiler = (version >= COMPILER_SINCE_VERSION).then(|| "test".to_string());
            assert!(matches!(
                read(&bytes),
                Err(ArtifactError::UnsupportedVersion { found, compiler: found_compiler })
                    if found == version && found_compiler == compiler
            ));
            assert_eq!(
                ArtifactPreamble::peek(&bytes).unwrap(),
                ArtifactPreamble {
                    format_version: version,
                    compiler,
                }
            );
        }
        bytes[VERSION_OFFSET..COMPILER_LEN_OFFSET]
            .copy_from_slice(&ARTIFACT_FORMAT_VERSION.to_le_bytes());
        let field = digest_range(&bytes).start - FIELD_LEN;
        bytes[field..field + FIELD_LEN].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(read(&bytes), Err(ArtifactError::UnknownField(99))));
        bytes[COMPILER_OFFSET] = 0xff;
        assert!(matches!(read(&bytes), Err(ArtifactError::MissingHeader)));

        // A format-1 file: the field tag and digest follow the version, and no compiler.
        let mut format_1 = ARTIFACT_MAGIC.to_vec();
        format_1.extend_from_slice(&1u32.to_le_bytes());
        format_1.extend_from_slice(&1u32.to_le_bytes());
        format_1.extend_from_slice(&[0xff; 32]);
        assert!(matches!(
            read(&format_1),
            Err(ArtifactError::UnsupportedVersion {
                found: 1,
                compiler: None,
            })
        ));
    }

    /// A new format version must not change the preamble. This spells it in literal bytes at the
    /// highest version, so a version bump does not need to touch it.
    #[test]
    fn preamble_layout_is_stable() {
        let mut bytes = b"MAVR1CS\0".to_vec();
        bytes.extend_from_slice(&[0xff; 4]);
        bytes.extend_from_slice(&[3, 0, 0, 0]);
        bytes.extend_from_slice(b"9.9");
        bytes.extend_from_slice(b"whatever a later format puts here");
        assert_eq!(
            ArtifactPreamble::peek(&bytes).unwrap(),
            ArtifactPreamble {
                format_version: u32::MAX,
                compiler: Some("9.9".to_string()),
            }
        );
        assert!(matches!(
            read(&bytes),
            Err(ArtifactError::UnsupportedVersion { found: u32::MAX, compiler: Some(compiler) })
                if compiler == "9.9"
        ));
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut padded = bytes_of(manifest(), r1cs());
        padded.push(0);
        assert!(matches!(read(&padded), Err(ArtifactError::Body(_))));
    }

    #[test]
    fn artifact_rejects_inconsistent_entry_slots() {
        let mutations: [fn(&mut WitnessManifest, &mut R1CS<Bn254>); 12] = [
            // A public parameter should always have a column.
            |m, _| m.parameters[1].column_start = None,
            // A public parameter should come first.
            |m, _| m.parameters[1].column_start = Some(2),
            // A private parameter should not occupy the [1] position
            |m, _| m.parameters[0].column_start = Some(1),
            // Parameters must be contiguous in the entry block.
            |m, _| m.parameters[0].column_start = Some(3),
            // A private parameter with columns should have a start unless its `columns` hs been set to zero.
            |m, _| {
                m.parameters[0].column_start = None;
                m.returns.as_mut().unwrap().column_start = Some(2);
            },
            // Parameters must have blob cells to fill.
            |m, _| {
                m.parameters[0].num_cells = 0;
                m.parameters[1].num_cells = 8;
            },
            // The return should directly follow the parameters and stay inside the algebraic section.
            |m, _| m.returns.as_mut().unwrap().column_start = None,
            |m, _| m.returns.as_mut().unwrap().column_start = Some(2),
            |m, _| m.returns.as_mut().unwrap().column_start = Some(4),
            |m, _| m.returns.as_mut().unwrap().len = 4,
            // A zero-width parameter should have no starting index.
            |m, _| {
                m.parameters[0].columns = 0;
                m.returns.as_mut().unwrap().column_start = Some(2);
            },
            // Parameter columns past the algebraic section.
            |_, r| r.witness_layout.algebraic_size = 2,
        ];
        for (case, mutate) in mutations.into_iter().enumerate() {
            let (mut m, mut r) = (manifest(), r1cs());
            mutate(&mut m, &mut r);
            assert!(
                matches!(round_trip(m, r), Err(ArtifactError::Invalid(_))),
                "entry slot case {case}"
            );
        }
    }

    /// A LogUp layout is refused at load unless it is `logup_repetitions` equal copies of a
    /// repetition the compiler emits, before phase 2 would trip over it.
    #[test]
    fn artifact_rejects_logup_layouts_the_compiler_does_not_emit() {
        // Two repetitions of a two-entry range table looked up once: one challenge, two inverse
        // columns, two entry rows and the sum row, and one lookup column and row.
        let repeated = |r: &mut R1CS<Bn254>| {
            r.witness_layout.multiplicities_size = 2;
            r.witness_layout.logup_repetitions = 2;
            r.witness_layout.challenges_size = 2;
            r.witness_layout.tables_data_size = 4;
            r.witness_layout.lookups_data_size = 2;
            r.constraints_layout.tables_data_size = 6;
            r.constraints_layout.lookups_data_size = 2;
        };
        let accepted: [fn(&mut R1CS<Bn254>); 2] =
            [|_| {}, |r| r.witness_layout.challenges_size = 4];
        for (case, mutate) in accepted.into_iter().enumerate() {
            let mut r = r1cs();
            repeated(&mut r);
            mutate(&mut r);
            assert!(
                round_trip(manifest(), r).is_ok(),
                "accepted LogUp layout case {case}"
            );
        }

        let refused: [fn(&mut R1CS<Bn254>); 11] = [
            |r| r.witness_layout.logup_repetitions = 0,
            |r| r.witness_layout.logup_repetitions = 3,
            |r| r.witness_layout.multiplicities_size = 0,
            // Every section splits into 17 repetitions, one past the cap.
            |r| {
                let w = &mut r.witness_layout;
                w.logup_repetitions = MAX_LOGUP_REPETITIONS + 1;
                w.challenges_size = w.logup_repetitions;
                w.tables_data_size = 2 * w.logup_repetitions;
                w.lookups_data_size = w.logup_repetitions;
                r.constraints_layout.tables_data_size = 3 * w.logup_repetitions;
                r.constraints_layout.lookups_data_size = w.logup_repetitions;
            },
            |r| r.witness_layout.challenges_size = 3,
            |r| r.witness_layout.challenges_size = 6,
            |r| r.witness_layout.tables_data_size = 2,
            |r| r.witness_layout.lookups_data_size = 1,
            |r| r.witness_layout.lookups_data_size = 4,
            |r| r.constraints_layout.tables_data_size = 5,
            |r| r.constraints_layout.lookups_data_size = 3,
        ];
        for (case, mutate) in refused.into_iter().enumerate() {
            let mut r = r1cs();
            repeated(&mut r);
            mutate(&mut r);
            assert!(
                matches!(round_trip(manifest(), r), Err(ArtifactError::Invalid(_))),
                "refused LogUp layout case {case}"
            );
        }
    }

    #[test]
    fn artifact_rejects_overflowing_ranges_and_totals() {
        let cases: [fn(&mut WitnessManifest, &mut R1CS<Bn254>); 2] = [
            |m, _| m.parameters[1].columns = usize::MAX,
            |m, _| m.returns.as_mut().unwrap().len = usize::MAX,
        ];
        for (case, mutate) in cases.into_iter().enumerate() {
            let (mut m, mut r) = (manifest(), r1cs());
            mutate(&mut m, &mut r);
            let bytes = build(m, r, bytecode(&r1cs()), abi()).to_bytes().unwrap();
            assert!(
                matches!(read(&bytes), Err(ArtifactError::Invalid(_))),
                "overflow case {case}"
            );
        }
    }

    /// Words: 0 magic, 1 version, 2 field, 3 layout tag, 4..13 layouts, 13 pool length,
    /// 14 globals, 15 entry blob, 16 entry count, 17 witgen entry, 18 AD entry, 19 marker,
    /// 20 frame size, 21 opcode.
    #[test]
    fn artifact_rejects_bytecode_that_disagrees_with_the_circuit() {
        let cases: [(&str, fn(&mut Vec<u64>), &str); 22] = [
            ("empty", |b| b.clear(), "not a mavros VM program binary"),
            ("no magic", |b| b[0] = 0, "not a mavros VM program binary"),
            (
                "another format version",
                |b| b[1] += 1,
                "unsupported VM program format version",
            ),
            ("unknown field", |b| b[2] = 99, "names no supported field"),
            (
                "another field",
                |b| b[2] = FieldId::Goldilocks.code(),
                "the bytecode is over",
            ),
            (
                "invalid layout tag",
                |b| b[3] = 2,
                "invalid constraint layout tag",
            ),
            ("no layouts", |b| b[3] = 0, "constraint layouts disagree"),
            (
                "another algebraic size",
                |b| b[4] += 1,
                "constraint layouts disagree",
            ),
            (
                "ends inside the header",
                |b| b.truncate(3),
                "ends inside its header",
            ),
            (
                "pool past the end",
                |b| b[13] = u64::MAX,
                "ends inside its header",
            ),
            ("another entry blob", |b| b[15] += 1, "entry blob has"),
            (
                "entry table past the end",
                |b| b[16] = u64::MAX,
                "ends inside its header",
            ),
            (
                "entry past the end",
                |b| b[17] = 99,
                "lies outside its code",
            ),
            (
                "entry at the top of the address space",
                |b| b[17] = u64::MAX - 1,
                "lies outside its code",
            ),
            (
                "entry inside the header",
                |b| b[17] = 5,
                "lies outside its code",
            ),
            (
                "entry one word before the code",
                |b| b[17] = 18,
                "lies outside its code",
            ),
            (
                "no code after the header",
                |b| b.truncate(19),
                "lies outside its code",
            ),
            (
                "entry without an opcode",
                |b| b.truncate(21),
                "lies outside its code",
            ),
            (
                "entry not at a marker",
                |b| b[19] = 0,
                "is not a function marker",
            ),
            (
                "no witgen entry",
                |b| b[17] = NO_ENTRY_POINT_WORD,
                "no witgen entry point",
            ),
            (
                "no AD entry",
                |b| b[18] = NO_ENTRY_POINT_WORD,
                "no AD entry point",
            ),
            (
                "witgen entry only",
                |b| {
                    b[16] = 1;
                    b.remove(17);
                    // The marker moved down with the removed slot.
                    b[17] = 18;
                },
                "no AD entry point",
            ),
        ];
        for (case, mutate, expected) in cases {
            let mut words = bytecode(&r1cs());
            mutate(&mut words);
            let built = Artifact::new(
                "test".into(),
                manifest(),
                SealedR1CS::new(r1cs()),
                words.clone(),
                abi(),
            );
            let bytes = build(manifest(), r1cs(), words, abi()).to_bytes().unwrap();
            for (path, result) in [("new", built), ("from_bytes", read(&bytes))] {
                match result {
                    Err(ArtifactError::Bytecode(message)) if message.contains(expected) => {}
                    other => panic!(
                        "{case} ({path}): expected {expected:?}, got {:?}",
                        other.err()
                    ),
                }
            }
        }
    }

    /// Both digests are compatibility promises to consumers that record them: pin their encoding.
    #[test]
    fn digest_encoding_is_pinned() {
        assert_eq!(
            hex(&r1cs().digest()),
            "19a818fdfde1381d0a34923b663aeb61e431643eaf0cc3d8e435cd944a7289f4"
        );
        let pinned = artifact(manifest(), r1cs());
        assert_eq!(
            pinned.circuit_digest_hex(),
            "d0df127650e8d8338ed52329bb493b7c87570b385da6cf4828092e4046ba2156"
        );
        assert_eq!(
            hex(&pinned.digest()),
            "e430bb28f2cb3e8f8c558c7ed89ca0119e10e1197854a572a1a6657443102e46"
        );

        // The compiler version stays outside both digests.
        let other = Artifact::new(
            "other".into(),
            manifest(),
            SealedR1CS::new(r1cs()),
            bytecode(&r1cs()),
            abi(),
        )
        .unwrap();
        assert_eq!(other.circuit_digest(), pinned.circuit_digest());
        assert_eq!(other.digest(), pinned.digest());
        assert_eq!(
            read(&other.to_bytes().unwrap()).unwrap().compiler(),
            "other"
        );

        // Bytecode and ABI move the artifact digest only; the circuit moves both.
        let mut words = bytecode(&r1cs());
        *words.last_mut().unwrap() = 7;
        for other in [
            build(manifest(), r1cs(), words, abi()),
            build(manifest(), r1cs(), bytecode(&r1cs()), b"{ }".to_vec()),
        ] {
            assert_eq!(other.circuit_digest(), pinned.circuit_digest());
            assert_ne!(other.digest(), pinned.digest());
        }
        let mut renamed = manifest();
        renamed.parameters[0].name = "another_input".into();
        let other = artifact(renamed, r1cs());
        assert_ne!(other.circuit_digest(), pinned.circuit_digest());
        assert_ne!(other.digest(), pinned.digest());
    }

    /// A flipped header byte, another R1CS, bytecode or ABI under the honest digest, or a
    /// manifest edit that still validates: each is a digest mismatch.
    #[test]
    fn tampering_is_rejected() {
        let honest = bytes_of(manifest(), r1cs());
        let rejects = |bytes: &[u8], case: &str| {
            assert!(
                matches!(read(bytes), Err(ArtifactError::DigestMismatch { .. })),
                "{case}"
            );
        };
        let with_honest_digest = |mut forged: Vec<u8>| {
            let range = digest_range(&honest);
            forged[range.clone()].copy_from_slice(&honest[range]);
            forged
        };

        let mut flipped = honest.clone();
        flipped[digest_range(&honest).start] ^= 1;
        rejects(&flipped, "flipped digest byte");

        let mut other = r1cs();
        other.constraints[0].c[0].1 = Bn254::from(2u64);
        rejects(
            &with_honest_digest(bytes_of(manifest(), other)),
            "changed coefficient",
        );

        let with_parts = |bytecode: Vec<u64>, abi: Vec<u8>| {
            build(manifest(), r1cs(), bytecode, abi).to_bytes().unwrap()
        };
        let mut words = bytecode(&r1cs());
        *words.last_mut().unwrap() = 7;
        rejects(
            &with_honest_digest(with_parts(words, abi())),
            "changed bytecode word",
        );
        rejects(
            &with_honest_digest(with_parts(bytecode(&r1cs()), b"{ }".to_vec())),
            "changed ABI byte",
        );

        let variants: [fn(&mut WitnessManifest); 6] = [
            |m| {
                let ret = m.returns.as_mut().unwrap();
                ret.len = 0;
                ret.column_start = None;
            },
            |m| m.returns.as_mut().unwrap().visibility = ParamVisibility::Private,
            |m| m.returns = None,
            |m| {
                m.parameters[0].columns = 0;
                m.parameters[0].column_start = None;
                m.returns.as_mut().unwrap().column_start = Some(2);
            },
            |m| m.parameters[0].name = "another_input".into(),
            |m| {
                m.parameters[0].visibility = ParamVisibility::Public;
                m.parameters[0].column_start = Some(1);
                m.parameters[1].visibility = ParamVisibility::Private;
                m.parameters[1].column_start = Some(2);
            },
        ];
        for (case, mutate) in variants.into_iter().enumerate() {
            let mut changed = manifest();
            mutate(&mut changed);
            changed.validate(&r1cs()).unwrap();
            rejects(
                &with_honest_digest(bytes_of(changed, r1cs())),
                &format!("manifest change {case}"),
            );
        }
    }

    /// A coefficient outside the field is a decoding error, never a panic.
    #[test]
    fn non_canonical_coefficient_is_a_body_error() {
        let honest = bytes_of(manifest(), r1cs());
        let one = Bn254::from(1u64);
        let limbs = bincode::serialize(&(3usize, [u64::MAX; 4])).unwrap();
        let honest_limbs = bincode::serialize(&(3usize, {
            use ark_ff::PrimeField as _;
            one.into_bigint().0
        }))
        .unwrap();
        let at = honest
            .windows(honest_limbs.len())
            .position(|window| window == honest_limbs.as_slice())
            .expect("the c term is encoded in the body");
        let mut bytes = honest.clone();
        bytes[at..at + limbs.len()].copy_from_slice(&limbs);
        assert!(matches!(read(&bytes), Err(ArtifactError::Body(_))));
    }
}
