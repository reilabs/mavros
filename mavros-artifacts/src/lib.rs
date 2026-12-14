pub mod field;
pub mod manifest;
pub mod program_header;

use std::{cell::OnceCell, collections::BTreeMap, fmt::Display, ops::Deref};

use mavros_int_semantics::IntBits;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest as _, Sha256};
use tracing::error;

pub use field::{
    Bls12_381, Bn254, FieldConfig, FieldElement, FieldId, Goldilocks, IntoFieldElement, MavrosField,
};
pub use manifest::{
    ARTIFACT_DIGEST_DOMAIN, ARTIFACT_FORMAT_VERSION, ARTIFACT_MAGIC, Artifact, ArtifactError,
    ArtifactParts, ArtifactPreamble, CIRCUIT_DIGEST_DOMAIN, ManifestParam, ParamVisibility,
    ReturnSlot, WitnessManifest,
};

const MAX_TIMELINE_SAMPLES: usize = 100_000;

/// Aggregated stacks in the folded format consumed by Brendan Gregg's
/// `flamegraph.pl`, plus a bounded chronological sample stream.
///
/// Frames are stored root-first and weights are deterministic integer units
/// (for example constraints, witnesses, or simulated VM instructions).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlamegraphProfile {
    stacks: BTreeMap<Vec<String>, StackProfile>,
    sample_stacks: Vec<Vec<String>>,
    timeline_samples: Vec<TimelineSample>,
    sample_interval: u64,
    next_block_start: u64,
    next_sample_at: u64,
    sampler_state: u64,
    total_weight: u64,
}

/// An interned stack in a [`FlamegraphProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlamegraphStackId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StackProfile {
    weight: u64,
    sample_id: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TimelineSample {
    position: u64,
    stack_id: usize,
}

impl Default for FlamegraphProfile {
    fn default() -> Self {
        Self {
            stacks: BTreeMap::new(),
            sample_stacks: Vec::new(),
            timeline_samples: Vec::new(),
            sample_interval: 1,
            next_block_start: 0,
            next_sample_at: 0,
            sampler_state: 0x9e37_79b9_7f4a_7c15,
            total_weight: 0,
        }
    }
}

impl FlamegraphProfile {
    pub fn record<I, S>(&mut self, stack: I, weight: u64)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if weight == 0 {
            return;
        }
        let Some(stack_id) = self.intern_stack(stack) else {
            return;
        };
        self.record_interned(stack_id, weight);
    }

    /// Intern a root-first call stack so repeated samples can record it without
    /// cloning its frame names.
    pub fn intern_stack<I, S>(&mut self, stack: I) -> Option<FlamegraphStackId>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let stack = stack.into_iter().map(Into::into).collect::<Vec<_>>();
        if stack.is_empty() {
            return None;
        }
        let next_sample_id = self.sample_stacks.len();
        let sample_id = match self.stacks.entry(stack) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.get().sample_id,
            std::collections::btree_map::Entry::Vacant(entry) => {
                self.sample_stacks.push(entry.key().clone());
                entry.insert(StackProfile {
                    weight: 0,
                    sample_id: next_sample_id,
                });
                next_sample_id
            }
        };
        Some(FlamegraphStackId(sample_id))
    }

    /// Record weight against an already-interned stack.
    pub fn record_interned(&mut self, stack_id: FlamegraphStackId, weight: u64) {
        if weight == 0 {
            return;
        }
        let stack = self
            .sample_stacks
            .get(stack_id.0)
            .expect("FlameGraph stack id belongs to this profile");
        self.stacks
            .get_mut(stack.as_slice())
            .expect("interned FlameGraph stack is indexed")
            .weight += weight;

        let segment_end = self.total_weight + weight;
        while self.next_sample_at < segment_end {
            if self.timeline_samples.len() == MAX_TIMELINE_SAMPLES {
                self.compact_timeline(self.next_sample_at);
                continue;
            }
            let sample_position = self.next_sample_at;
            self.timeline_samples.push(TimelineSample {
                position: sample_position,
                stack_id: stack_id.0,
            });
            self.schedule_next_sample();
        }
        self.total_weight = segment_end;
    }

    pub fn total_weight(&self) -> u64 {
        self.total_weight
    }

    pub fn is_empty(&self) -> bool {
        self.total_weight == 0
    }

    pub fn stacks(&self) -> impl Iterator<Item = (&[String], u64)> {
        self.stacks
            .iter()
            .filter(|(_, profile)| profile.weight > 0)
            .map(|(stack, profile)| (stack.as_slice(), profile.weight))
    }

    /// Deterministic root-first call-stack samples in execution order.
    pub fn timeline_samples(&self) -> impl Iterator<Item = (u64, &[String])> {
        self.timeline_samples.iter().map(|sample| {
            (
                sample.position,
                self.sample_stacks[sample.stack_id].as_slice(),
            )
        })
    }

    fn compact_timeline(&mut self, cursor: u64) {
        let previous_samples = std::mem::take(&mut self.timeline_samples);
        self.timeline_samples.reserve(previous_samples.len() / 2);
        for pair in previous_samples.chunks_exact(2) {
            let selected = if self.next_random() & 1 == 0 {
                pair[0]
            } else {
                pair[1]
            };
            self.timeline_samples.push(selected);
        }
        self.sample_interval *= 2;
        self.next_block_start = cursor.div_ceil(self.sample_interval) * self.sample_interval;
        self.next_sample_at = self.next_block_start + self.random_sample_offset();
    }

    fn schedule_next_sample(&mut self) {
        self.next_block_start += self.sample_interval;
        self.next_sample_at = self.next_block_start + self.random_sample_offset();
    }

    fn random_sample_offset(&mut self) -> u64 {
        if self.sample_interval == 1 {
            0
        } else {
            self.next_random() % self.sample_interval
        }
    }

    fn next_random(&mut self) -> u64 {
        self.sampler_state ^= self.sampler_state >> 12;
        self.sampler_state ^= self.sampler_state << 25;
        self.sampler_state ^= self.sampler_state >> 27;
        self.sampler_state = self.sampler_state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        self.sampler_state
    }

    /// Render the already-collapsed input expected by `flamegraph.pl`.
    pub fn to_folded(&self) -> String {
        let mut folded = String::new();
        for (stack, profile) in &self.stacks {
            if profile.weight == 0 {
                continue;
            }
            let frames = stack
                .iter()
                .map(|frame| sanitize_flamegraph_frame(frame))
                .collect::<Vec<_>>()
                .join(";");
            folded.push_str(&frames);
            folded.push(' ');
            folded.push_str(&profile.weight.to_string());
            folded.push('\n');
        }
        folded
    }
}

fn sanitize_flamegraph_frame(frame: &str) -> String {
    frame
        .chars()
        .map(|character| match character {
            ';' => ':',
            '\n' | '\r' => ' ',
            character => character,
        })
        .collect()
}

#[cfg(test)]
mod flamegraph_profile_tests {
    use super::FlamegraphProfile;

    #[test]
    fn folded_profiles_are_aggregated_sorted_and_sanitized() {
        let mut profile = FlamegraphProfile::default();
        profile.record(["main", "z;helper"], 2);
        profile.record(["main", "z;helper"], 3);
        profile.record(["main", "a\nhelper"], 1);
        profile.record(["main", "z;helper"], 4);

        assert_eq!(profile.total_weight(), 10);
        assert_eq!(profile.to_folded(), "main;a helper 1\nmain;z:helper 9\n");
        assert_eq!(profile.sample_interval, 1);
        assert_eq!(
            profile
                .timeline_samples()
                .map(|(_, stack)| stack.last().unwrap().as_str())
                .collect::<Vec<_>>(),
            vec![
                "z;helper",
                "z;helper",
                "z;helper",
                "z;helper",
                "z;helper",
                "a\nhelper",
                "z;helper",
                "z;helper",
                "z;helper",
                "z;helper",
            ]
        );
    }

    #[test]
    fn timeline_sampling_is_bounded_and_deterministic() {
        let mut profile = FlamegraphProfile::default();
        profile.record(["main"], 250_001);
        let mut repeated_profile = FlamegraphProfile::default();
        repeated_profile.record(["main"], 250_001);

        assert_eq!(profile.total_weight(), 250_001);
        assert_eq!(profile, repeated_profile);
        assert_eq!(profile.sample_interval, 4);
        assert!((62_499..=62_501).contains(&profile.timeline_samples().count()));
        assert!(
            profile
                .timeline_samples()
                .all(|(_, stack)| stack == ["main".to_string()])
        );
        assert!(
            profile
                .timeline_samples()
                .map(|(position, _)| position)
                .is_sorted()
        );
    }

    #[test]
    fn exactly_the_sample_limit_keeps_every_instruction() {
        let mut profile = FlamegraphProfile::default();
        profile.record(["main"], super::MAX_TIMELINE_SAMPLES as u64);

        assert_eq!(
            profile.timeline_samples().count(),
            super::MAX_TIMELINE_SAMPLES
        );
        assert_eq!(profile.sample_interval, 1);

        profile.record(["main"], 1);
        assert!(profile.timeline_samples().count() < super::MAX_TIMELINE_SAMPLES);
        assert_eq!(profile.sample_interval, 2);
    }

    #[test]
    fn interned_stacks_record_without_reinterning_names() {
        let mut profile = FlamegraphProfile::default();
        let stack = profile.intern_stack(["main", "helper"]).unwrap();
        profile.record_interned(stack, 2);
        profile.record_interned(stack, 3);

        assert_eq!(profile.to_folded(), "main;helper 5\n");
    }
}

// ---------------------------------------------------------------------------
// Linear constraint helpers
// ---------------------------------------------------------------------------

pub type LC<F> = Vec<(usize, F)>;

// A coefficient is written as its `F::CANONICAL_LIMBS` canonical limbs, a fixed-size array, so the
// encoding carries no length: four limbs for bn254 and BLS12-381, and one for Goldilocks, as
// `r1cs_coefficients_serialize_as_their_canonical_limbs` pins.
mod lc_serde {
    use super::*;

    pub fn serialize<F, S>(lc: &[(usize, F)], serializer: S) -> Result<S::Ok, S::Error>
    where
        F: MavrosField,
        S: Serializer,
    {
        let converted: Vec<(usize, F::Limbs)> = lc
            .iter()
            .map(|(idx, coeff)| (*idx, coeff.to_canonical_limbs()))
            .collect();
        converted.serialize(serializer)
    }

    pub fn deserialize<'de, F, D>(deserializer: D) -> Result<Vec<(usize, F)>, D::Error>
    where
        F: MavrosField,
        D: Deserializer<'de>,
    {
        let converted: Vec<(usize, F::Limbs)> = Deserialize::deserialize(deserializer)?;
        converted
            .into_iter()
            .map(|(idx, limbs)| {
                let coeff = F::from_canonical_limbs(limbs.as_ref()).ok_or_else(|| {
                    serde::de::Error::custom("coefficient is not a canonical field element")
                })?;
                Ok((idx, coeff))
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// R1C – a single Rank-1 Constraint
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "F: MavrosField")]
pub struct R1C<F> {
    #[serde(with = "lc_serde")]
    pub a: LC<F>,
    #[serde(with = "lc_serde")]
    pub b: LC<F>,
    #[serde(with = "lc_serde")]
    pub c: LC<F>,
}

/// `c` as a signed integer: negative when it is past `(p - 1) / 2`, which is when it exceeds
/// `-c = p - c`.
fn field_to_string<F: MavrosField>(c: F) -> String {
    if c.canonical_cmp(-c) == std::cmp::Ordering::Greater {
        format!("-{}", -c)
    } else {
        c.to_string()
    }
}

impl<F: MavrosField> Display for R1C<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let a_str = self
            .a
            .iter()
            .map(|(i, c)| format!("{} * v{}", field_to_string(*c), i))
            .collect::<Vec<_>>()
            .join(" + ");
        let b_str = self
            .b
            .iter()
            .map(|(i, c)| format!("{} * v{}", field_to_string(*c), i))
            .collect::<Vec<_>>()
            .join(" + ");
        let c_str = self
            .c
            .iter()
            .map(|(i, c)| format!("{} * v{}", field_to_string(*c), i))
            .collect::<Vec<_>>()
            .join(" + ");

        write!(f, "({}) * ({}) - ({}) = 0", a_str, b_str, c_str)
    }
}

// ---------------------------------------------------------------------------
// Lookup table layout
// ---------------------------------------------------------------------------

/// How a lookup table's allocation entries are laid out in the constraint
/// system. This is the discriminant Phase 2 of witness generation branches on
/// to fill each entry's constraint(s); it is carried through the witgen VM's
/// table-info slot as the integer [`TableKind::code`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableKind {
    /// Key-only (rangecheck): one constraint per entry, `denom = α - i`.
    RangeCheck,
    /// Key-value with witness values: two constraints per entry
    /// (`β·v = -x`; `y·(α - i - x) = m`).
    Array,
    /// Key-value whose values are the compile-time constants `spread(i)`. Both
    /// operands of every entry are constant, so `β·spread(i)` folds into the
    /// denominator and each entry needs only one constraint
    /// (`y·(α - i + β·spread(i)) = m`).
    Spread,
    /// Key-value whose values are the compile-time constants `2^i`. Folded exactly like
    /// [`TableKind::Spread`] -- one constraint per entry, `y·(α - i + β·2^i) = m` -- and laid out
    /// identically; the two differ only in which constant Phase 2 recomputes per row.
    Pow2,
}

impl TableKind {
    /// Wire encoding stored in the table-info slot.
    pub fn code(self) -> u32 {
        match self {
            TableKind::RangeCheck => 0,
            TableKind::Array => 1,
            TableKind::Spread => 2,
            TableKind::Pow2 => 3,
        }
    }

    pub fn from_code(code: u32) -> Self {
        match code {
            0 => TableKind::RangeCheck,
            1 => TableKind::Array,
            2 => TableKind::Spread,
            3 => TableKind::Pow2,
            other => panic!("invalid TableKind code: {other}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Witness & constraints layout
// ---------------------------------------------------------------------------

/// Witness section sizes. [`WitnessManifest`] records parameter and return positions.
#[derive(Clone, Debug, Copy, Serialize, Deserialize)]
pub struct WitnessLayout {
    pub algebraic_size: usize,
    pub multiplicities_size: usize,

    pub challenges_size: usize,
    /// How many times the LogUp argument repeats, each repetition at independent challenges; 0
    /// when the program has no lookup table. The challenge, table-data and lookup-data sections are
    /// that many consecutive copies of one repetition's layout.
    pub logup_repetitions: usize,

    pub tables_data_size: usize,
    pub lookups_data_size: usize,
}

impl WitnessLayout {
    pub fn algebraic_start(&self) -> usize {
        0
    }

    pub fn algebraic_end(&self) -> usize {
        self.algebraic_size
    }

    pub fn multiplicities_start(&self) -> usize {
        self.algebraic_end()
    }

    pub fn multiplicities_end(&self) -> usize {
        self.multiplicities_start() + self.multiplicities_size
    }

    pub fn challenges_start(&self) -> usize {
        self.multiplicities_end()
    }

    pub fn challenges_end(&self) -> usize {
        self.challenges_start() + self.challenges_size
    }

    pub fn tables_data_start(&self) -> usize {
        self.challenges_end()
    }

    pub fn tables_data_end(&self) -> usize {
        self.tables_data_size + self.tables_data_start()
    }

    pub fn next_table_data(&mut self) -> usize {
        let table_data_id = self.tables_data_end();
        self.tables_data_size += 1;
        table_data_id
    }

    pub fn lookups_data_start(&self) -> usize {
        self.tables_data_end()
    }

    pub fn lookups_data_end(&self) -> usize {
        self.lookups_data_size + self.lookups_data_start()
    }

    pub fn next_lookups_data(&mut self) -> usize {
        let lookups_data_id = self.lookups_data_end();
        self.lookups_data_size += 1;
        lookups_data_id
    }

    pub fn size(&self) -> usize {
        self.algebraic_size
            + self.multiplicities_size
            + self.challenges_size
            + self.tables_data_size
            + self.lookups_data_size
    }

    pub fn pre_commitment_size(&self) -> usize {
        self.algebraic_size + self.multiplicities_size
    }

    pub fn post_commitment_size(&self) -> usize {
        self.challenges_size + self.tables_data_size + self.lookups_data_size
    }
}

/// The most LogUp repetitions a layout may hold. Goldilocks at 256 bits needs six to eight; the cap
/// refuses a target that would build millions of copies of the argument.
pub const MAX_LOGUP_REPETITIONS: usize = 16;

/// The LogUp repetition count and, for each section, the distance between consecutive repetitions:
/// repetition `k` of a section starts `k` strides past repetition 0's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogupStrides {
    /// [`WitnessLayout::logup_repetitions`].
    pub repetitions: usize,
    pub challenges: usize,
    pub witness_tables: usize,
    pub witness_lookups: usize,
    pub constraint_tables: usize,
    pub constraint_lookups: usize,
}

impl LogupStrides {
    /// Panics where [`Self::try_new`] fails.
    pub fn new(witness: &WitnessLayout, constraints: &ConstraintsLayout) -> Self {
        Self::try_new(witness, constraints).unwrap_or_else(|message| panic!("{message}"))
    }

    /// Fails when a LogUp section does not split into the layout's repetitions, or when a
    /// repetition is not one the compiler emits: the repetitions exist exactly when there are
    /// multiplicities, number at most [`MAX_LOGUP_REPETITIONS`], and each takes one or two
    /// challenges, an inverse column per table entry and one lookup column per lookup row.
    pub fn try_new(
        witness: &WitnessLayout,
        constraints: &ConstraintsLayout,
    ) -> Result<Self, String> {
        let repetitions = witness.logup_repetitions;
        if repetitions > MAX_LOGUP_REPETITIONS {
            return Err(format!(
                "{repetitions} LogUp repetitions exceed the {MAX_LOGUP_REPETITIONS} supported"
            ));
        }
        if (repetitions == 0) != (witness.multiplicities_size == 0) {
            return Err(format!(
                "{repetitions} LogUp repetitions over {} multiplicities",
                witness.multiplicities_size
            ));
        }
        let strides = Self {
            repetitions,
            challenges: try_per_repetition(witness.challenges_size, repetitions)?,
            witness_tables: try_per_repetition(witness.tables_data_size, repetitions)?,
            witness_lookups: try_per_repetition(witness.lookups_data_size, repetitions)?,
            constraint_tables: try_per_repetition(constraints.tables_data_size, repetitions)?,
            constraint_lookups: try_per_repetition(constraints.lookups_data_size, repetitions)?,
        };
        if repetitions > 0 && !(1..=2).contains(&strides.challenges) {
            return Err(format!(
                "a LogUp repetition takes one or two challenges, not {}",
                strides.challenges
            ));
        }
        if strides.witness_tables < witness.multiplicities_size {
            return Err(format!(
                "a LogUp repetition's {} table columns cannot invert {} table entries",
                strides.witness_tables, witness.multiplicities_size
            ));
        }
        if strides.witness_lookups != strides.constraint_lookups {
            return Err(format!(
                "a LogUp repetition's {} lookup columns do not match its {} lookup rows",
                strides.witness_lookups, strides.constraint_lookups
            ));
        }
        Ok(strides)
    }

    /// The offset of repetition `repetition`'s `α` into the challenge section.
    pub fn alpha(&self, repetition: usize) -> usize {
        repetition * self.challenges
    }

    /// The offset of repetition `repetition`'s `β` into the challenge section, right after its `α`.
    ///
    /// Panics when the repetitions have no `β`: no table has a value column.
    pub fn beta(&self, repetition: usize) -> usize {
        assert_eq!(self.challenges, 2, "a LogUp repetition without beta");
        self.alpha(repetition) + 1
    }
}

fn try_per_repetition(size: usize, repetitions: usize) -> Result<usize, String> {
    if repetitions == 0 {
        return if size == 0 {
            Ok(0)
        } else {
            Err(format!(
                "a LogUp section of {size} entries has no repetitions to split into"
            ))
        };
    }
    if size % repetitions != 0 {
        return Err(format!(
            "a LogUp section of {size} entries does not split into {repetitions} repetitions"
        ));
    }
    Ok(size / repetitions)
}

#[derive(Clone, Debug, Copy, Serialize, Deserialize)]
pub struct ConstraintsLayout {
    pub algebraic_size: usize,
    pub tables_data_size: usize,
    pub lookups_data_size: usize,
}

impl ConstraintsLayout {
    pub fn size(&self) -> usize {
        self.algebraic_size + self.tables_data_size + self.lookups_data_size
    }

    pub fn tables_data_start(&self) -> usize {
        self.algebraic_size
    }

    pub fn lookups_data_start(&self) -> usize {
        self.algebraic_size + self.tables_data_size
    }
}

// ---------------------------------------------------------------------------
// R1CS – the full constraint system
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound = "F: MavrosField")]
pub struct R1CS<F> {
    pub witness_layout: WitnessLayout,
    pub constraints_layout: ConstraintsLayout,
    pub constraints: Vec<R1C<F>>,
}

/// The value of the linear combination `terms` over `witness`.
fn evaluate<F: MavrosField>(terms: &[(usize, F)], witness: &[F]) -> F {
    terms
        .iter()
        .fold(F::ZERO, |sum, (i, coeff)| sum + *coeff * witness[*i])
}

/// Domain separator of [`R1CS::digest`]; bump it when the preimage encoding changes.
pub const R1CS_DIGEST_DOMAIN: &[u8] = b"mavros-r1cs-digest-v2\0";

/// The `u32` tag naming `field` in the artifact header and in digests.
pub fn field_tag(field: FieldId) -> u32 {
    u32::try_from(field.code()).expect("field codes fit in u32")
}

impl<F: MavrosField> R1CS<F> {
    /// SHA-256 over [`R1CS_DIGEST_DOMAIN`], the field tag (`u32` LE) and the bincode encoding of
    /// this system: every layout and every coefficient. The same system over another field hashes
    /// differently.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(R1CS_DIGEST_DOMAIN);
        hasher.update(field_tag(F::ID).to_le_bytes());
        bincode::serialize_into(&mut hasher, self)
            .expect("hashing an R1CS cannot fail: the hasher accepts every byte");
        hasher.finalize().into()
    }
}

/// An immutable constraint system; derefs to the [`R1CS`]. Its digest is computed on first use.
#[derive(Clone, Debug)]
pub struct SealedR1CS<F: MavrosField> {
    system: R1CS<F>,
    digest: OnceCell<[u8; 32]>,
}

impl<F: MavrosField> Deref for SealedR1CS<F> {
    type Target = R1CS<F>;

    fn deref(&self) -> &R1CS<F> {
        &self.system
    }
}

impl<F: MavrosField> SealedR1CS<F> {
    pub fn new(system: R1CS<F>) -> Self {
        Self {
            system,
            digest: OnceCell::new(),
        }
    }

    pub fn field(&self) -> FieldId {
        F::ID
    }

    /// Covers the R1CS only: [`Artifact::circuit_digest`] adds the manifest, and
    /// [`Artifact::digest`] the bytecode and ABI.
    pub fn digest(&self) -> [u8; 32] {
        *self.digest.get_or_init(|| self.system.digest())
    }

    pub fn system(&self) -> &R1CS<F> {
        &self.system
    }
}

impl<F: MavrosField> R1CS<F> {
    pub fn compute_derivatives(
        &self,
        coeffs: &[F],
        res_a: &mut [F],
        res_b: &mut [F],
        res_c: &mut [F],
    ) {
        for (r1c, coeff) in self.constraints.iter().zip(coeffs.iter()) {
            for (a_ix, a_coeff) in r1c.a.iter() {
                res_a[*a_ix] += *a_coeff * *coeff;
            }
            for (b_ix, b_coeff) in r1c.b.iter() {
                res_b[*b_ix] += *b_coeff * *coeff;
            }
            for (c_ix, c_coeff) in r1c.c.iter() {
                res_c[*c_ix] += *c_coeff * *coeff;
            }
        }
    }

    /// The index of the first constraint `witness` does not satisfy, or [`None`] if it satisfies
    /// them all.
    ///
    /// Unlike [`Self::check_witgen_output`] it needs no `a`/`b`/`c` vectors, so it can judge a
    /// witness no generator produced. `witness` is the pre-commitment half followed by the rest.
    ///
    /// # Panics
    ///
    /// If `witness` is shorter than the highest column index any constraint names.
    pub fn unsatisfied_constraint(&self, witness: &[F]) -> Option<usize> {
        self.constraints.iter().position(|r1c| {
            evaluate(&r1c.a, witness) * evaluate(&r1c.b, witness) != evaluate(&r1c.c, witness)
        })
    }

    pub fn check_witgen_output(
        &self,
        pre_comm_witness: &[F],
        post_comm_witness: &[F],
        a: &[F],
        b: &[F],
        c: &[F],
    ) -> bool {
        let witness = [pre_comm_witness, post_comm_witness].concat();
        if a.len() != self.constraints_layout.size() {
            error!(message = %"The a vector has the wrong length", expected = self.constraints_layout.size(), actual = a.len());
            return false;
        }
        if b.len() != self.constraints_layout.size() {
            error!(message = %"The b vector has the wrong length", expected = self.constraints_layout.size(), actual = b.len());
            return false;
        }
        if c.len() != self.constraints_layout.size() {
            error!(message = %"The c vector has the wrong length", expected = self.constraints_layout.size(), actual = c.len());
            return false;
        }
        for (i, r1c) in self.constraints.iter().enumerate() {
            let av = evaluate(&r1c.a, &witness);
            let bv = evaluate(&r1c.b, &witness);
            let cv = evaluate(&r1c.c, &witness);
            let mut fail = false;
            if av * bv != cv {
                error!(message = %"R1CS constraint failed to verify", index = i);
                fail = true;
            }
            if av != a[i] {
                error!(message = %"Wrong A value for constraint", index = i, actual = a[i].to_string(), expected = av.to_string());
                fail = true;
            }
            if bv != b[i] {
                error!(message = %"Wrong B value for constraint", index = i, actual = b[i].to_string(), expected = bv.to_string());
                fail = true;
            }
            if cv != c[i] {
                error!(message = %"Wrong C value for constraint", index = i, actual = c[i].to_string(), expected = cv.to_string());
                fail = true;
            }
            if fail {
                return false;
            }
        }
        true
    }

    pub fn check_ad_output(&self, coeffs: &[F], a: &[F], b: &[F], c: &[F]) -> bool {
        let mut a = a.to_vec();
        let mut b = b.to_vec();
        let mut c = c.to_vec();
        for (r1c, coeff) in self.constraints.iter().zip(coeffs.iter()) {
            for (a_ix, a_coeff) in r1c.a.iter() {
                a[*a_ix] -= *a_coeff * *coeff;
            }
            for (b_ix, b_coeff) in r1c.b.iter() {
                b[*b_ix] -= *b_coeff * *coeff;
            }
            for (c_ix, c_coeff) in r1c.c.iter() {
                c[*c_ix] -= *c_coeff * *coeff;
            }
        }
        let mut wrongs = 0;
        for i in 0..a.len() {
            if a[i] != F::ZERO {
                if wrongs == 0 {
                    error!(message = %"Wrong A deriv for witness", index = i);
                }
                wrongs += 1;
            }
            if b[i] != F::ZERO {
                if wrongs == 0 {
                    error!(message = %"Wrong B deriv for witness", index = i);
                }
                wrongs += 1;
            }
            if c[i] != F::ZERO {
                if wrongs == 0 {
                    error!(message = %"Wrong C deriv for witness", index = i);
                }
                wrongs += 1;
            }
        }
        if wrongs > 0 {
            error!("{} out of {} wrong derivatives", wrongs, 3 * a.len());
            return false;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// InputValueOrdered – ABI-ordered input representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputValueOrdered<F> {
    Field(F),
    Int(IntBits),
    Vec(Vec<InputValueOrdered<F>>),
    Struct(Vec<(String, InputValueOrdered<F>)>),
}

impl<F: MavrosField> InputValueOrdered<F> {
    pub fn as_cells(values: &[Self]) -> Vec<u64> {
        let mut cells = Vec::new();
        for value in values {
            value.push_cells(&mut cells);
        }
        cells
    }

    fn push_cells(&self, cells: &mut Vec<u64>) {
        match self {
            InputValueOrdered::Field(element) => {
                let start = cells.len();
                cells.resize(start + F::STORAGE_CELLS, 0);
                element.to_frame_cells(&mut cells[start..]);
            }
            InputValueOrdered::Int(pattern) => cells.extend_from_slice(pattern.limbs()),
            InputValueOrdered::Vec(elements) => {
                for element in elements {
                    element.push_cells(cells);
                }
            }
            InputValueOrdered::Struct(fields) => {
                for (_, value) in fields {
                    value.push_cells(cells);
                }
            }
        }
    }
}

#[cfg(test)]
mod r1c_tests {
    use super::*;

    /// A coefficient past `(p - 1) / 2` displays as the negative integer it stands for, with `p`
    /// the modulus of the coefficient's field.
    #[test]
    fn coefficients_display_signed_in_their_field() {
        fn shown<F: MavrosField>(coeffs: [F; 3]) -> String {
            R1C {
                a: vec![(1, coeffs[0])],
                b: vec![(2, coeffs[1])],
                c: vec![(3, coeffs[2])],
            }
            .to_string()
        }
        let expected = "(-1 * v1) * (5 * v2) - (-2 * v3) = 0";
        let bn254 = |n: i64| -> Bn254 {
            if n < 0 {
                -Bn254::from(n.unsigned_abs())
            } else {
                Bn254::from(n as u64)
            }
        };
        assert_eq!(shown([bn254(-1), bn254(5), bn254(-2)]), expected);
        assert_eq!(
            shown([
                Goldilocks::from(-1i64),
                Goldilocks::from(5u64),
                Goldilocks::from(-2i64)
            ]),
            expected
        );
        // `(p - 1) / 2` is the largest positive value, and the next one is negative.
        let half = Goldilocks::from((field::goldilocks::MODULUS - 1) / 2);
        assert_eq!(
            shown([half, half + Goldilocks::ONE, Goldilocks::ZERO]),
            format!("({half} * v1) * (-{half} * v2) - (0 * v3) = 0")
        );
    }
}
