//! An end-to-end test harness for programs built directly as SSA.
//!
//! It tests arbitrary-width integers without a Noir front-end that can write them. For **given
//! operands** at a **given width**, it checks that the model, the constraint system and the VM
//! agree.
//!
//! [`BinaryOpOracle::check`]:
//!
//! 1. asks the model what the operation means (a value or a rejection);
//! 2. compiles `main(a, b) -> c { a op b }` and declares the model's answer as the expected
//!    return value, which the harness compares with the return columns the program wrote;
//! 3. runs witness generation on the VM and checks every constraint against the witness.
//!
//! An accepted run means the VM produced a witness that satisfies the R1CS and carries the model's
//! value. A rejected run means the guard IR refused the operands.
//!
//! Each compiled program is also checked against its **AD** entry point on each lane it has, since
//! that answer depends on the circuit alone. See [`Compiled::assert_the_ad_lane_agrees`].
//!
//! [`Compiled::run_wasm`] makes the same judgement with the compiled WASM against the **same**
//! R1CS, so a disagreement between the lanes is one between two implementations of one program.
//! It answers [`None`] only when the linker produced no module; a lane that fails to compile fails
//! the test.

use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

use mavros_artifacts::{
    Bls12_381, Bn254, FieldConfig, Goldilocks, InputValueOrdered, MavrosField,
    manifest::column_values,
};

use mavros_int_semantics::{IntBits, IntOp, Outcome, residue};
use num_bigint::BigUint;
use rand::{SeedableRng as _, rngs::StdRng};
use tempfile::TempDir;

use mavros_compiler::{
    api,
    compiler::{
        analysis::{flow_analysis::FlowAnalysis, types::Types},
        codegen::{
            CodeGenOptions,
            bytecode::CodeGen,
            hlssa_to_r1cs::{R1CS, SealedR1CS},
            llssa_to_llvm::WasmCompileOpts,
        },
        passes::entry_columns::EntryColumnLayout,
        ssa::{
            SourceLocation, ValueId,
            hlssa::{
                BinaryArithOpKind, EntrySlot, HLSSA, Type, TypeExpr,
                builder::{HLBlockEmitter, HLEmitter as _, HLSSABuilder},
            },
        },
    },
    driver::{Driver, Error as DriverError},
    vm::{
        bytecode::{DebugInfo, parse_program_header},
        interpreter,
    },
    wasm_host::{self, LoadedModule},
    wasm_runtime,
};

// ---------------------------------------------------------------------------
// Fields
// ---------------------------------------------------------------------------

/// A field the harness compiles and runs programs over.
pub trait HarnessField: MavrosField {
    /// `value` as an element. bn254 reduces it modulo the modulus. Goldilocks and BLS12-381 refuse
    /// a value at or above the modulus, because no entry point takes one.
    fn of_biguint(value: &BigUint) -> Self;
}

impl HarnessField for Bn254 {
    fn of_biguint(value: &BigUint) -> Self {
        Bn254::from(value.clone())
    }
}

impl HarnessField for Goldilocks {
    fn of_biguint(value: &BigUint) -> Self {
        Goldilocks::try_from_canonical_limbs(&value.to_u64_digits()).unwrap_or_else(|| {
            panic!(
                "the input {value} is not below the Goldilocks modulus, so no entry point \
                     takes it"
            )
        })
    }
}

impl HarnessField for Bls12_381 {
    fn of_biguint(value: &BigUint) -> Self {
        Bls12_381::try_from_canonical_limbs(&value.to_u64_digits()).unwrap_or_else(|| {
            panic!(
                "the input {value} is not below the BLS12-381 modulus, so no entry point takes it"
            )
        })
    }
}

// ---------------------------------------------------------------------------
// Building programs
// ---------------------------------------------------------------------------

/// Builds `main(params...) -> returns...` over `field` with `body` as its single-block body.
///
/// Each parameter becomes a witness column, range-checked for an integer, so the body runs on the
/// witnessed lane; constants folded in it take the pure lane.
pub fn main_program(
    field: FieldConfig,
    params: &[Type],
    returns: &[Type],
    body: impl FnOnce(&mut HLBlockEmitter<'_>, &[ValueId]) -> Vec<ValueId>,
) -> HLSSA {
    let mut ssa = HLSSA::with_main(field, "main".to_string());
    let main_id = ssa.get_unique_entrypoint_id();
    let mut sb = HLSSABuilder::new(&mut ssa);
    sb.modify_function(main_id, |b| {
        for typ in returns {
            b.function.add_return_type(typ.clone());
        }
        let entry = b.function.get_entry_id();
        let mut e = b
            .block(entry)
            .with_source_location(SourceLocation::synthetic("oracle_main"));
        let param_values: Vec<ValueId> =
            params.iter().map(|t| e.add_parameter(t.clone())).collect();
        let results = body(&mut e, &param_values);
        e.terminate_return(results);
    });
    ssa
}

/// Builds `main(lhs: int(bits), rhs: int(bits)) -> int(bits) { lhs op rhs }` over `field`.
pub fn binary_op_program(field: FieldConfig, kind: BinaryArithOpKind, bits: usize) -> HLSSA {
    main_program(
        field,
        &[Type::int(bits), Type::int(bits)],
        &[Type::int(bits)],
        |e, params| vec![e.bin(kind, params[0], params[1])],
    )
}

// INPUTS
// ================================================================================================

/// The element of `F` the entry point expects for one integer input: its unsigned magnitude,
/// however the operation reads it.
#[must_use]
pub fn input_element<F: HarnessField>(value: &IntBits) -> F {
    F::of_biguint(&BigUint::from(value))
}

/// The positional input block in `F`: the entry point's parameters followed by its declared return
/// values, in declaration order, one element per leaf. An integer is stated whole, however wide:
/// how a program cuts it into columns is the program's to say.
#[must_use]
pub fn input_block<F: HarnessField>(values: &[&IntBits]) -> Vec<InputValueOrdered<F>> {
    values
        .iter()
        .map(|value| InputValueOrdered::Int((*value).clone()))
        .collect()
}

/// The leaves of a `typ` value, each one element of an input block.
fn leaf_count(typ: &Type) -> usize {
    match &typ.expr {
        TypeExpr::Field | TypeExpr::Int(_) => 1,
        TypeExpr::Array(inner, size) => leaf_count(inner) * size,
        TypeExpr::Tuple(elements) => elements.iter().map(leaf_count).sum(),
        TypeExpr::WitnessOf(inner) => leaf_count(inner),
        _ => panic!("no entry parameter or return is a {typ}"),
    }
}

/// The integer an element of an input block states.
fn block_value<F: HarnessField>(value: &InputValueOrdered<F>) -> BigUint {
    match value {
        InputValueOrdered::Field(element) => IntBits::from_field_limbs(
            element.to_canonical_limbs().as_ref(),
            F::CONFIG.field_bit_size() as usize,
        )
        .into(),
        InputValueOrdered::Int(pattern) => BigUint::from(pattern),
        other => panic!("an input block states one element per leaf: {other:?}"),
    }
}

// EXECUTION VERDICT
// ================================================================================================

/// The results of one run of a compiled program.
pub enum Verdict<F: MavrosField> {
    /// Witness generation ran, every constraint holds against the witness it produced, and the
    /// `a`/`b`/`c` evaluations the VM emitted agree with the constraint system.
    Accepted { witness: Vec<F> },

    /// The VM refused to produce a witness at all — an assertion in the guard IR, a division check,
    /// a range check. This is what the model's `Rejected` predicts.
    Trapped { message: String },

    /// A witness was produced and satisfies every constraint, but the return columns the program
    /// wrote hold `actual` where the test declared `expected`: the program computed a different
    /// answer.
    ReturnMismatch { expected: Vec<F>, actual: Vec<F> },

    /// A witness was produced but does not satisfy constraint `index`. An under-constrained circuit
    /// never lands here on an honest witness; a _wrongly_-constrained one does.
    Unsatisfied { index: usize },

    /// Every constraint holds, but the `a`/`b`/`c` vectors the VM emitted do not match the ones the
    /// constraint system computes from the witness: the witness is right and the VM's bookkeeping
    /// is wrong.
    AbcMismatch,
}

impl<F: MavrosField> std::fmt::Debug for Verdict<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Verdict::Accepted { witness } => {
                write!(f, "Accepted({} witness columns)", witness.len())
            }
            Verdict::Trapped { message } => write!(f, "Trapped: {message}"),
            Verdict::ReturnMismatch { expected, actual } => {
                write!(
                    f,
                    "ReturnMismatch: expected {expected:?}, computed {actual:?}"
                )
            }
            Verdict::Unsatisfied { index } => write!(f, "Unsatisfied at constraint {index}"),
            Verdict::AbcMismatch => write!(f, "AbcMismatch"),
        }
    }
}

impl<F: MavrosField> Verdict<F> {
    #[must_use]
    pub fn is_accepted(&self) -> bool {
        matches!(self, Verdict::Accepted { .. })
    }

    /// Whether the program refused its operands, as opposed to computing a value the declared
    /// return disagreed with. This is the verdict a model rejection predicts.
    #[must_use]
    pub fn is_refusal(&self) -> bool {
        matches!(self, Verdict::Trapped { .. })
    }

    /// Whether the run refused its operands: by trapping, or by producing a witness that a
    /// constraint refuses.
    #[must_use]
    pub fn rejects(&self) -> bool {
        matches!(self, Verdict::Trapped { .. } | Verdict::Unsatisfied { .. })
    }

    /// The witness of an accepted run, for a caller that wants to perturb it.
    #[must_use]
    pub fn witness(&self) -> Option<&[F]> {
        match self {
            Verdict::Accepted { witness } => Some(witness),
            _ => None,
        }
    }
}

/// A hand-built program compiled all the way to executable artifacts.
///
/// The R1CS and the VM binary are positionally coupled, so they are kept together.
pub struct Compiled<F: HarnessField> {
    /// The compiled constraint system: the two layouts witness generation runs against, and the
    /// constraints a witness is judged by.
    r1cs: SealedR1CS<F>,

    /// The VM bytecode, holding both the witgen and the AD entry point, cloned per run.
    binary: Vec<u64>,

    /// Source metadata for the VM's stack frames.
    debug_info: Option<DebugInfo>,

    /// Where the pipeline wrote its per-stage SSA dumps.
    debug_output_dir: PathBuf,

    /// The temporary directory holding `debug_output_dir`; dropping it deletes the dumps.
    ///
    /// [`None`] when they were directed at a caller-named directory instead.
    scratch: Option<TempDir>,

    /// Each parameter's type, in signature order.
    param_types: Vec<Type>,

    /// Each return's type, in signature order.
    return_types: Vec<Type>,

    /// The parameters' leaves: the elements of a test's input block they take.
    param_width: usize,

    /// The return's leaves, which follow the parameters' in a test's input block.
    return_width: usize,

    /// Where the parameters and the return landed in the witness, at the program's cut.
    entry_columns: EntryColumnLayout,

    /// The width the program cut wide integers' limbs at.
    limb_bits: Option<usize>,

    /// The same program compiled to WASM, when the linker produced a module.
    ///
    /// [`None`] when no module came out; a compilation that _fails_ panics. See [`compile_wasm`].
    wasm: Option<WasmArtifact>,
}

/// A linked WASM module and the directory holding it.
pub struct WasmArtifact {
    path: PathBuf,
    _scratch: TempDir,

    /// The compiled module.
    loaded: OnceLock<Result<LoadedModule, String>>,
}

impl WasmArtifact {
    fn loaded(&self) -> Result<&LoadedModule, &str> {
        self.loaded
            .get_or_init(|| {
                LoadedModule::load(&self.path).map_err(|error| with_causes(error.as_ref()))
            })
            .as_ref()
            .map_err(String::as_str)
    }
}

/// `error` and every cause beneath it, where a wasm engine puts its reason.
fn with_causes(error: &(dyn std::error::Error + 'static)) -> String {
    let mut message = error.to_string();
    let mut cause = error.source();
    while let Some(inner) = cause {
        message.push_str(&format!(": {inner}"));
        cause = inner.source();
    }
    message
}

/// Environment variable naming a directory to keep the pipeline's per-stage dumps in.
pub const KEEP_DUMPS_ENV: &str = "MAVROS_ORACLE_DUMPS";

/// Environment variable fixing the seed the AD check draws its coefficients from, to replay a
/// failure it reported.
pub const AD_SEED_ENV: &str = "MAVROS_ORACLE_AD_SEED";

impl<F: HarnessField> Compiled<F> {
    /// Whether the WASM lane was built for this program.
    #[must_use]
    pub fn wasm_is_available(&self) -> bool {
        self.wasm.is_some()
    }

    /// Generates a witness by running the compiled WASM, and judges it as [`Self::run`] does,
    /// against the same R1CS. Returns [`None`] when the module could not be built.
    ///
    /// # Panics
    ///
    /// If the module was built but no engine will load it, or the host refuses it as over another
    /// field: a broken lane, which scored as a trap would pass a test that expects a rejection.
    pub fn run_wasm(&self, inputs: &[InputValueOrdered<F>]) -> Option<Verdict<F>> {
        let (params, declared) = self.split_inputs(inputs);
        self.run_wasm_cells(&InputValueOrdered::as_cells(&params), declared)
    }

    /// Generates a witness by running the compiled WASM, and judges it as [`Self::run_cells`] does,
    /// against the same R1CS. Returns [`None`] when the module could not be built.
    ///
    /// # Panics
    ///
    /// If the module was built but no engine will load it, or the host refuses it as over another
    /// field: a broken lane, which scored as a trap would pass a test that expects a rejection.
    pub fn run_wasm_cells(
        &self,
        cells: &[u64],
        declared: &[InputValueOrdered<F>],
    ) -> Option<Verdict<F>> {
        let wasm = self.wasm.as_ref()?;
        let loaded = wasm
            .loaded()
            .unwrap_or_else(|error| panic!("the WASM module did not load: {error}"));
        let entry_blob_cells = parse_program_header(&self.binary).entry_blob_cell_count;
        let run = wasm_host::run_witgen_loaded_cells(loaded, &self.r1cs, cells, entry_blob_cells);
        let result = match run {
            Ok(result) => result,
            Err(error) if error.is::<wasm_host::ModuleFieldMismatch>() => {
                panic!("the WASM host refused the module: {error}")
            }
            Err(error) => {
                return Some(Verdict::Trapped {
                    message: with_causes(error.as_ref()),
                });
            }
        };

        let witness = [
            result.out_wit_pre_comm.as_slice(),
            result.out_wit_post_comm.as_slice(),
        ]
        .concat();
        if let Some(index) = self.first_unsatisfied_constraint(&witness) {
            return Some(Verdict::Unsatisfied { index });
        }
        if !self.r1cs.check_witgen_output(
            &result.out_wit_pre_comm,
            &result.out_wit_post_comm,
            &result.out_a,
            &result.out_b,
            &result.out_c,
        ) {
            return Some(Verdict::AbcMismatch);
        }
        Some(self.judge_return(witness, declared))
    }

    /// Runs the production pipeline over `ssa`, from `make_struct_access_static` to the VM
    /// binary. The Noir frontend is the only stage skipped, because the program did not come
    /// from Noir source.
    ///
    /// `ssa` must be a program over `F`.
    pub fn compile(ssa: HLSSA) -> Result<Self, DriverError> {
        Self::compile_lanes(ssa, true)
    }

    /// [`Self::compile`] with no WASM lane, for a program too large to be worth linking.
    /// [`Self::run_wasm`] then answers [`None`].
    pub fn compile_for_the_vm(ssa: HLSSA) -> Result<Self, DriverError> {
        Self::compile_lanes(ssa, false)
    }

    fn compile_lanes(ssa: HLSSA, wasm_lane: bool) -> Result<Self, DriverError> {
        let (debug_output_dir, scratch) = match std::env::var_os(KEEP_DUMPS_ENV) {
            Some(root) => {
                static NEXT: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (PathBuf::from(root).join(format!("program-{n}")), None)
            }
            None => {
                let dir = TempDir::new().expect("a temporary directory for the pipeline's dumps");
                (PathBuf::from(dir.path()), Some(dir))
            }
        };

        // The entry blob is the parameters; the return is computed and written after them. A
        // test's input block states both, so it is split at the parameter width.
        let entry = ssa.get_unique_entrypoint();
        let param_types = entry.get_param_types();
        let return_types = entry.get_returns().to_vec();
        let param_width = param_types.iter().map(leaf_count).sum::<usize>();
        let return_width = return_types.iter().map(leaf_count).sum::<usize>();

        let mut driver = Driver::from_ssa(ssa, debug_output_dir.clone(), false);
        driver.make_struct_access_static()?;
        driver.monomorphize()?;
        driver.spill_witness()?;

        let r1cs = driver.generate_r1cs::<F>()?;
        let entry_columns = driver
            .entry_column_layout()
            .expect("spill_witness lays out the entry columns")
            .clone();
        let limb_bits = driver.witness_limb_bits();
        let artifact = driver.compile_bytecode_artifact(CodeGenOptions {
            // The VM checks constraints as it runs, so a disagreement shows up first as a trap
            // rather than later as a wrong witness.
            check_constraints: true,
            include_debug_info: true,
        })?;

        let wasm = wasm_lane
            .then(|| compile_wasm(&mut driver, r1cs.system()))
            .flatten();

        let compiled = Self {
            r1cs,
            binary: artifact.binary,
            debug_info: artifact.debug_info,
            debug_output_dir,
            scratch,
            wasm,
            param_types,
            return_types,
            param_width,
            return_width,
            entry_columns,
            limb_bits,
        };
        compiled.assert_the_ad_lane_agrees();
        Ok(compiled)
    }

    /// Runs the AD entry point on each lane and holds it to the constraint system, panicking on a
    /// disagreement, which is a compiler bug.
    ///
    /// AD weights each constraint matrix by random coefficients, which depends on the circuit
    /// alone, so it is checked once per program. The coefficients come from a seed the panic names;
    /// setting [`AD_SEED_ENV`] to it replays the failure.
    fn assert_the_ad_lane_agrees(&self) {
        let seed = match std::env::var(AD_SEED_ENV) {
            Ok(seed) => seed
                .parse()
                .unwrap_or_else(|_| panic!("{AD_SEED_ENV} is not a u64: {seed:?}")),
            Err(_) => rand::random(),
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let coeffs: Vec<F> = api::random_ad_coeffs_with(&self.r1cs, &mut rng);
        let replay = format!("replay with {AD_SEED_ENV}={seed}");

        let mut binary = self.binary.clone();
        let (a, b, c, _) =
            api::run_ad_from_binary(&mut binary, &self.r1cs, &coeffs, self.debug_info.clone())
                .unwrap_or_else(|error| {
                    panic!("the AD entry point trapped on the VM: {error}; {replay}")
                });
        assert!(
            api::check_ad(&self.r1cs, &coeffs, &a, &b, &c),
            "the VM's AD entry point disagrees with the constraint system; {replay}"
        );

        if let Some(wasm) = &self.wasm {
            let r1cs = self.r1cs.system();
            let loaded = wasm.loaded().unwrap_or_else(|error| {
                panic!("the WASM engine refused the module: {error}; {replay}")
            });
            let result = wasm_host::run_ad_loaded(loaded, r1cs, &coeffs).unwrap_or_else(|error| {
                panic!("the AD entry point trapped on WASM: {error}; {replay}")
            });
            assert!(
                api::check_ad(
                    r1cs,
                    &coeffs,
                    &result.out_da,
                    &result.out_db,
                    &result.out_dc
                ),
                "the WASM AD entry point disagrees with the constraint system; {replay}"
            );
        }
    }

    /// Where the pipeline wrote its per-stage SSA dumps, if they will outlive this value.
    ///
    /// [`None`] in the normal case, where they are in a temporary directory that is deleted with
    /// it. Set [`KEEP_DUMPS_ENV`] to get a non-temporary directory.
    #[must_use]
    pub fn kept_debug_output_dir(&self) -> Option<&Path> {
        self.scratch
            .is_none()
            .then_some(self.debug_output_dir.as_path())
    }

    /// The witness columns a test's input block is written to, the parameters' then the return's:
    /// one per leaf while no leaf is a wide integer, which takes one per limb of the program's cut.
    #[must_use]
    pub fn input_columns(&self) -> Vec<usize> {
        self.param_columns()
            .into_iter()
            .chain(self.return_columns())
            .collect()
    }

    /// The width the program cut wide integers' limbs at.
    #[must_use]
    pub fn limb_bits(&self) -> Option<usize> {
        self.limb_bits
    }

    /// The witness columns the program's computed return was written to; empty for a program
    /// without one.
    #[must_use]
    pub fn return_columns(&self) -> std::ops::Range<usize> {
        self.entry_columns
            .columns(EntrySlot::Return)
            .unwrap_or(0..0)
    }

    /// The witness column of each parameter element, in blob order, at the program's cut.
    pub fn param_columns(&self) -> Vec<usize> {
        (0..self.param_types.len())
            .flat_map(|index| {
                // A zero-width parameter has no columns.
                self.entry_columns
                    .columns(EntrySlot::Param(index))
                    .unwrap_or(0..0)
            })
            .collect()
    }

    /// A test's input block split into the entry blob's leaves and the declared return.
    fn split_inputs<'a>(
        &self,
        inputs: &'a [InputValueOrdered<F>],
    ) -> (Vec<InputValueOrdered<F>>, &'a [InputValueOrdered<F>]) {
        assert_eq!(
            inputs.len(),
            self.param_width + self.return_width,
            "an input block states every parameter and every declared return field"
        );
        let (params, declared) = inputs.split_at(self.param_width);
        (self.blob_params(params), declared)
    }

    /// The parameters' blob leaves from a test's leaves: a field element as itself and an integer
    /// as its pattern.
    ///
    /// # Panics
    ///
    /// If an integer's value does not fit its width: the blob holds every integer at its width, so
    /// an out-of-range input has no encoding.
    fn blob_params(&self, leaves: &[InputValueOrdered<F>]) -> Vec<InputValueOrdered<F>> {
        let mut leaves = leaves.iter().map(block_value);
        self.param_types
            .iter()
            .map(|typ| Self::blob_leaf(typ, &mut leaves))
            .collect()
    }

    fn blob_leaf(typ: &Type, leaves: &mut impl Iterator<Item = BigUint>) -> InputValueOrdered<F> {
        let mut next = || leaves.next().expect("the input block states every leaf");
        match &typ.expr {
            TypeExpr::Field => InputValueOrdered::Field(F::of_biguint(&next())),
            TypeExpr::Int(bits) => {
                let value = next();
                assert!(
                    value.bits() <= *bits as u64,
                    "the input {value} does not fit an int{bits}"
                );
                InputValueOrdered::Int(IntBits::from_biguint(*bits, &value))
            }
            TypeExpr::Array(inner, size) => {
                InputValueOrdered::Vec((0..*size).map(|_| Self::blob_leaf(inner, leaves)).collect())
            }
            TypeExpr::Tuple(elements) => InputValueOrdered::Struct(
                elements
                    .iter()
                    .enumerate()
                    .map(|(index, element)| (index.to_string(), Self::blob_leaf(element, leaves)))
                    .collect(),
            ),
            TypeExpr::WitnessOf(inner) => Self::blob_leaf(inner, leaves),
            _ => panic!("no entry parameter is a {typ}"),
        }
    }

    /// Accepts `witness` unless the return columns disagree with `declared`, which are cut into
    /// columns as the host cuts them.
    fn judge_return(&self, witness: Vec<F>, declared: &[InputValueOrdered<F>]) -> Verdict<F> {
        if self.return_width == 0 {
            return Verdict::Accepted { witness };
        }
        let actual = witness[self.return_columns()].to_vec();
        let mut declared = declared.iter().map(block_value);
        let expected: Vec<F> = self
            .return_types
            .iter()
            .flat_map(|typ| {
                column_values(&Self::blob_leaf(typ, &mut declared), self.limb_bits)
                    .expect("the program records the cut of its wide return")
            })
            .collect();
        if actual == expected {
            Verdict::Accepted { witness }
        } else {
            Verdict::ReturnMismatch { expected, actual }
        }
    }

    /// Generates a witness for `inputs` by running the VM, and judges it.
    ///
    /// The counterpart of [`Self::run_wasm`], against the same R1CS.
    pub fn run(&self, inputs: &[InputValueOrdered<F>]) -> Verdict<F> {
        let (params, declared) = self.split_inputs(inputs);
        self.run_cells(&InputValueOrdered::as_cells(&params), declared)
    }

    /// Generates a witness for `inputs` by running the VM on the blob's raw cells, and judges it.
    ///
    /// The counterpart of [`Self::run_wasm_cells`], against the same R1CS.
    pub fn run_cells(&self, cells: &[u64], declared: &[InputValueOrdered<F>]) -> Verdict<F> {
        assert_eq!(
            declared.len(),
            self.return_width,
            "a declared return states every return field"
        );
        let mut binary = self.binary.clone();
        let result = match interpreter::run::<F>(
            &mut binary,
            self.r1cs.witness_layout,
            self.r1cs.constraints_layout,
            cells,
            self.debug_info.clone(),
        ) {
            Ok(result) => result,
            Err(error) => {
                return Verdict::Trapped {
                    message: error.to_string(),
                };
            }
        };

        let witness = [
            result.out_wit_pre_comm.as_slice(),
            result.out_wit_post_comm.as_slice(),
        ]
        .concat();
        if let Some(index) = self.first_unsatisfied_constraint(&witness) {
            return Verdict::Unsatisfied { index };
        }
        if !api::check_witgen(&self.r1cs, &result) {
            return Verdict::AbcMismatch;
        }
        self.judge_return(witness, declared)
    }

    /// The index of the first constraint `witness` fails, or [`None`] if it satisfies them all.
    ///
    /// Delegates to [`R1CS::unsatisfied_constraint`].
    #[must_use]
    pub fn first_unsatisfied_constraint(&self, witness: &[F]) -> Option<usize> {
        self.r1cs.unsatisfied_constraint(witness)
    }
}

// ENTRY POINT
// ================================================================================================

/// One compiled binary-operation program, held across operand pairs.
pub struct BinaryOpOracle<F: HarnessField> {
    /// The SSA operation the program computes.
    kind: BinaryArithOpKind,

    /// The model's counterpart of `kind`, derived once here: the mapping is many-to-one, so it
    /// cannot be undone. `UShl` and `SShl` both answer `IntOp::Shl`.
    op: IntOp,

    /// The width of both operands and the result, which [`Self::check`] requires its operands to
    /// have.
    bits: usize,

    /// The program itself, compiled once here and run once per operand pair.
    compiled: Compiled<F>,
}

impl<F: HarnessField> BinaryOpOracle<F> {
    /// Compiles `main(lhs, rhs) -> result { lhs op rhs }` over `F` at the given width.
    ///
    /// # Errors
    ///
    /// Propagates a pipeline refusal. A pipeline _panic_ is not caught.
    pub fn compile(kind: BinaryArithOpKind, bits: usize) -> Result<Self, DriverError> {
        Ok(Self {
            kind,
            op: IntOp::from(kind),
            bits,
            compiled: Compiled::compile(binary_op_program(F::CONFIG, kind, bits))?,
        })
    }

    /// The compiled artifacts, for a caller that wants to inspect or mutate a witness.
    #[must_use]
    pub fn compiled(&self) -> &Compiled<F> {
        &self.compiled
    }

    /// Runs one operand pair and reports whether the pipeline agreed with [`mavros_int_semantics`].
    ///
    /// The model's answer is the declared return, which the harness checks against the computed
    /// one. For a pair the model rejects, the residue is declared instead: a program that fails
    /// to refuse the pair computes exactly that residue, so a missing check shows as an
    /// acceptance rather than as a return mismatch.
    ///
    /// # Errors
    ///
    /// Returns a description of the disagreement, suitable for an assertion message.
    ///
    /// # Panics
    ///
    /// If either operand's width is not the one this oracle was compiled for: a wider operand would
    /// be refused by the entry point's range check and wrongly scored as a refusal.
    pub fn check(&self, lhs: &IntBits, rhs: &IntBits) -> Result<(), String> {
        assert_eq!(
            (lhs.bits(), rhs.bits()),
            (self.bits, self.bits),
            "operands do not match the widths this oracle was compiled for"
        );
        let expectation = eval_expectation(self.op, lhs, rhs);
        let verdict = self
            .compiled
            .run(&input_block(&[lhs, rhs, &expectation.declared_return]));

        if !expectation.accepted && self.kind.is_unchecked() {
            return match verdict {
                Verdict::AbcMismatch => {
                    Err(format!("{:?}({lhs:?}, {rhs:?}): {verdict:?}", self.kind))
                }
                _ => Ok(()),
            };
        }

        if expectation.accepted {
            if verdict.is_accepted() {
                return Ok(());
            }
            return Err(format!(
                "{:?}({lhs:?}, {rhs:?}) is {:?} in the model, but the pipeline answered \
                 {verdict:?}{}",
                self.kind,
                expectation.declared_return,
                self.where_to_look()
            ));
        }

        if verdict.is_refusal() {
            return Ok(());
        }

        Err(format!(
            "{:?}({lhs:?}, {rhs:?}) is rejected by the model, but the pipeline answered \
             {verdict:?}{}",
            self.kind,
            self.where_to_look()
        ))
    }

    /// The tail of a failure message: where the per-stage dumps are, when there are any to point
    /// at, and otherwise how to get them.
    fn where_to_look(&self) -> String {
        match self.compiled.kept_debug_output_dir() {
            Some(dir) => format!(" — SSA dumps in {}", dir.display()),
            None => format!(" — set {KEEP_DUMPS_ENV} to keep the SSA dumps"),
        }
    }

    /// Confirms that this program's return columns are constrained, by forging an answer the
    /// model did not give into an honest witness and requiring a constraint to refuse it.
    ///
    /// # Errors
    ///
    /// Returns a description if the forged witness satisfies every constraint, or if the honest
    /// run was not accepted, which leaves nothing to forge and says nothing about the return.
    ///
    /// # Panics
    ///
    /// If the model rejects these operands, since then there is no right answer to perturb.
    pub fn check_a_wrong_answer_is_refused(
        &self,
        lhs: &IntBits,
        rhs: &IntBits,
    ) -> Result<(), String> {
        let expected = mavros_int_semantics::eval(self.op, lhs, rhs)
            .value()
            .expect("operands the model rejects have no right answer to perturb");
        let honest = self.compiled.run(&input_block(&[lhs, rhs, &expected]));
        let Some(witness) = honest.witness() else {
            return Err(format!(
                "{:?}({lhs:?}, {rhs:?}): the honest run was not accepted, so there is no witness \
                 to forge: {honest:?}{}",
                self.kind,
                self.where_to_look()
            ));
        };

        // Flipping the low bit keeps the forged return a valid `bits`-wide integer, so only the
        // binding of the return can refuse it.
        let wrong = expected.xor(&IntBits::from_u128(expected.bits(), 1));
        let columns = self.compiled.return_columns();
        assert_eq!(columns.len(), 1, "a binary operation returns one field");
        let mut forged = witness.to_vec();
        forged[columns.start] = input_element(&wrong);

        if self
            .compiled
            .first_unsatisfied_constraint(&forged)
            .is_some()
        {
            return Ok(());
        }
        Err(format!(
            "{:?}({lhs:?}, {rhs:?}): the return is not constrained: a witness claiming {wrong:?} \
             instead of {expected:?} satisfies every constraint{}",
            self.kind,
            self.where_to_look()
        ))
    }
}

/// What the model says about one operand pair, in the form the oracle needs it.
struct Expectation {
    /// Whether the model gives the operation a value, as opposed to rejecting it.
    accepted: bool,

    /// The value to declare as the program's return: the model's value, or for a rejected
    /// operation the residue, so a guard that fails to fire shows as an acceptance.
    declared_return: IntBits,
}

fn eval_expectation(op: IntOp, lhs: &IntBits, rhs: &IntBits) -> Expectation {
    match mavros_int_semantics::eval(op, lhs, rhs) {
        Outcome::Value(value) => Expectation {
            accepted: true,
            declared_return: value,
        },
        Outcome::Rejected(_) => Expectation {
            accepted: false,
            // `None` means the model leaves the pattern unspecified (division, where the backends
            // disagree). Zero stands in: the run should refuse before the return is compared.
            declared_return: residue(op, lhs, rhs).unwrap_or_else(|| IntBits::zero(lhs.bits())),
        },
    }
}

// BYTECODE DISPATCH
// ================================================================================================

/// The VM bytecode `ssa` lowers to, as the disassembly the driver writes to `program_bytecode.txt`.
///
/// Code generation only, with none of the passes between, useful for debugging.
#[must_use]
pub fn bytecode_listing(ssa: &HLSSA) -> String {
    let flow_analysis = FlowAnalysis::run(ssa);
    let type_info = Types::new().run(ssa, &flow_analysis);
    let program = CodeGen::new(
        CodeGenOptions {
            check_constraints: false,
            include_debug_info: false,
        },
        mavros_compiler::compiler::codegen::bytecode::WitnessMode::Ad,
    )
    .run(ssa, &flow_analysis, &type_info);
    format!("{program}")
}

/// Compile `driver`'s program to a linked WASM module, or [`None`] if no module came out.
///
/// A failed compilation panics, as does a missing `wasm-ld` or runtime archive, so a broken lane
/// cannot pass by skipping. [`None`] means only that no scratch directory could be made, or that
/// the linker succeeded without writing a module; [`Compiled::wasm_is_available`] tells those
/// apart from a lane that ran.
fn compile_wasm<F: MavrosField>(driver: &mut Driver, r1cs: &R1CS<F>) -> Option<WasmArtifact> {
    let scratch = TempDir::new().ok()?;
    let path = scratch.path().join("program.wasm");
    let options = WasmCompileOpts::fast(
        wasm_runtime::locate_or_build().unwrap_or_else(|error| panic!("{error}")),
    );

    driver
        .compile_llvm_targets(
            false,
            r1cs,
            Some((path.clone(), options)),
            CodeGenOptions::default(),
        )
        .unwrap_or_else(|error| panic!("the WASM lane failed to compile: {error}"));

    path.exists().then_some(WasmArtifact {
        path,
        _scratch: scratch,
        loaded: OnceLock::new(),
    })
}
