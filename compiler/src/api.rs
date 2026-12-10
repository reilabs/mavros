use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::{
    Project,
    abi_helpers::{declared_return, ordered_params},
    compiler::codegen::hlssa_to_r1cs::{R1CS, SealedR1CS},
    driver::{DEFAULT_LOGUP_SOUNDNESS_BITS, Driver},
    vm::{bytecode::DebugInfo, interpreter},
};
use mavros_artifacts::{ConstraintsLayout, InputValueOrdered, MavrosField, WitnessLayout};
use noirc_abi::{bytes, input_parser::Format};

type Error = Box<dyn std::error::Error>;

/// How [`compile_to_r1cs_with`] compiles a package.
#[derive(Clone, Copy, Debug)]
pub struct R1csOptions {
    /// Write the compiler's debug graphs.
    pub draw_graphs: bool,

    /// The LogUp lookup-argument soundness target, in bits of security.
    pub logup_soundness: u32,

    /// Record per-function constraint and witness counts ([`Driver::r1cs_profile`]).
    pub profile: bool,
}

impl Default for R1csOptions {
    fn default() -> Self {
        R1csOptions {
            draw_graphs: false,
            logup_soundness: DEFAULT_LOGUP_SOUNDNESS_BITS,
            profile: false,
        }
    }
}

/// Compile the package at `root` to R1CS over `F`, running the frontend over the same field.
pub fn compile_to_r1cs<F: MavrosField>(
    root: PathBuf,
    draw_graphs: bool,
) -> Result<(Driver, SealedR1CS<F>), Error> {
    compile_to_r1cs_with(
        root,
        R1csOptions {
            draw_graphs,
            ..R1csOptions::default()
        },
    )
}

/// Compile the package at `root` to R1CS over `F` with `options`, running the frontend over the
/// same field.
pub fn compile_to_r1cs_with<F: MavrosField>(
    root: PathBuf,
    options: R1csOptions,
) -> Result<(Driver, SealedR1CS<F>), Error> {
    let project = Project::new(root)?;
    let mut driver = Driver::new(project, options.draw_graphs);
    driver.set_logup_soundness(options.logup_soundness);

    if options.profile {
        driver.enable_r1cs_profile();
    }

    driver.run_noir_compiler(F::CONFIG)?;
    let r1cs = compile_driver_to_r1cs::<F>(&mut driver)?;
    Ok((driver, r1cs))
}

/// Compile the freiwire program at `program` to R1CS over `F` with `options`, lowering it over the
/// same field.
pub fn compile_freiwire_to_r1cs_with<F: MavrosField>(
    program: &Path,
    options: R1csOptions,
) -> Result<(Driver, SealedR1CS<F>), Error> {
    let mut driver = Driver::from_freiwire(program, F::CONFIG, options.draw_graphs)?;
    driver.set_logup_soundness(options.logup_soundness);
    if options.profile {
        driver.enable_r1cs_profile();
    }
    driver.lower_freiwire()?;
    driver.spill_witness()?;
    let r1cs = driver.generate_r1cs::<F>()?;
    Ok((driver, r1cs))
}

/// Runs every stage after the Noir frontend on `driver`, which holds the frontend's SSA or a
/// hand-built one, and generates its R1CS over `F`.
pub fn compile_driver_to_r1cs<F: MavrosField>(driver: &mut Driver) -> Result<SealedR1CS<F>, Error> {
    driver.make_struct_access_static()?;
    driver.monomorphize()?;
    driver.spill_witness()?;
    Ok(driver.generate_r1cs::<F>()?)
}

/// The parameters in ABI order and the optional expected return, from the package's `Prover.toml`
/// read by the byte codec's parser (`noirc_abi::bytes::parse`), as elements of `F`.
pub fn read_prover_inputs<F: MavrosField>(
    root: &Path,
    abi: &noirc_abi::Abi,
) -> Result<(Vec<InputValueOrdered<F>>, Option<InputValueOrdered<F>>), Error> {
    let file_path = root.join("Prover.toml");

    let inputs_src = if file_path.exists() {
        fs::read_to_string(&file_path)?
    } else if abi.parameters.is_empty() {
        String::new()
    } else {
        return Err(format!(
            "the ABI declares {} parameter(s) but {} does not exist",
            abi.parameters.len(),
            file_path.display()
        )
        .into());
    };

    let inputs = bytes::parse(&Format::Toml, &inputs_src, abi)
        .map_err(|e| format!("failed to parse inputs: {e}"))?;
    let ordered_params = ordered_params(abi, &inputs.params)?;
    let declared_return = declared_return(abi, inputs.ret.as_ref())?;

    Ok((ordered_params, declared_return))
}

/// The parameters in ABI order from their byte encoding (`noirc_abi::bytes`), as elements of `F`.
pub fn decode_param_bytes<F: MavrosField>(
    abi: &noirc_abi::Abi,
    blob: &[u8],
) -> Result<Vec<InputValueOrdered<F>>, Error> {
    let params =
        bytes::decode_params(abi, blob).map_err(|e| format!("failed to decode inputs: {e}"))?;
    Ok(ordered_params(abi, &params)?)
}

/// The expected return from its byte encoding (`noirc_abi::bytes`), as elements of `F`.
pub fn decode_return_bytes<F: MavrosField>(
    abi: &noirc_abi::Abi,
    blob: &[u8],
) -> Result<InputValueOrdered<F>, Error> {
    let ret =
        bytes::decode_return(abi, blob).map_err(|e| format!("failed to decode the return: {e}"))?;
    Ok(declared_return(abi, Some(&ret))?.expect("`decode_return` refuses an ABI with no return"))
}

pub fn run_witgen_from_binary<F: MavrosField>(
    binary: &mut [u64],
    r1cs: &R1CS<F>,
    params: &[InputValueOrdered<F>],
    debug_info: Option<DebugInfo>,
) -> Result<interpreter::WitgenResult<F>, interpreter::TrapError> {
    interpreter::run::<F>(
        binary,
        r1cs.witness_layout,
        r1cs.constraints_layout,
        &InputValueOrdered::as_cells(params),
        debug_info,
    )
}

pub fn run_witgen_profiled_from_binary<F: MavrosField>(
    binary: &mut [u64],
    r1cs: &R1CS<F>,
    params: &[InputValueOrdered<F>],
    debug_info: Option<DebugInfo>,
) -> Result<
    (
        interpreter::WitgenResult<F>,
        mavros_artifacts::FlamegraphProfile,
    ),
    interpreter::TrapError,
> {
    interpreter::run_profiled::<F>(
        binary,
        r1cs.witness_layout,
        r1cs.constraints_layout,
        &InputValueOrdered::as_cells(params),
        debug_info,
    )
}

/// Phase 1: execute the VM and produce the pre-commitment witness. Returns
/// intermediate state needed by [`run_witgen_phase2`].
pub fn run_witgen_phase1<F: MavrosField>(
    binary: &mut [u64],
    r1cs: &R1CS<F>,
    params: &[InputValueOrdered<F>],
    debug_info: Option<DebugInfo>,
) -> Result<interpreter::Phase1Result<F>, interpreter::TrapError> {
    interpreter::run_phase1::<F>(
        binary,
        r1cs.witness_layout,
        r1cs.constraints_layout,
        &InputValueOrdered::as_cells(params),
        debug_info,
    )
}

/// Phase 2: given real Fiat-Shamir challenges, complete witness generation.
///
/// `challenges` are `r1cs.witness_layout.challenges_size` field elements drawn independently after
/// committing to the pre-commitment witness, in witness order: challenge `i` sits at
/// `r1cs.witness_layout.challenges_start() + i`, each LogUp repetition's `α` followed by its `β`
/// when a table has a value column. Powers of one challenge are not independent and do not suffice
/// for the security guarantees provided by the repetitions.
pub fn run_witgen_phase2<F: MavrosField>(
    phase1: interpreter::Phase1Result<F>,
    challenges: &[F],
    r1cs: &R1CS<F>,
) -> interpreter::WitgenResult<F> {
    interpreter::run_phase2(
        phase1,
        challenges,
        r1cs.witness_layout,
        r1cs.constraints_layout,
    )
}

/// Compiles witgen and AD into the prover binary. Verifier code is emitted separately.
pub fn compile_bytecode(
    driver: &mut Driver,
    options: crate::compiler::codegen::CodeGenOptions,
) -> Result<Vec<u64>, Error> {
    Ok(driver.compile_bytecode(options)?)
}

/// Compile compact VM bytecode plus optional standalone debug metadata.
pub fn compile_bytecode_artifact(
    driver: &mut Driver,
    options: crate::compiler::codegen::CodeGenOptions,
) -> Result<crate::driver::CompiledBytecode, Error> {
    Ok(driver.compile_bytecode_artifact(options)?)
}

/// Compile the forward verifier binary without witgen or AD functions.
pub fn compile_verifier_bytecode(
    driver: &mut Driver,
    options: crate::compiler::codegen::CodeGenOptions,
) -> Result<Vec<u64>, Error> {
    Ok(driver.compile_verifier_bytecode(options)?)
}

/// Compile verifier-only bytecode and optional standalone debug metadata.
pub fn compile_verifier_bytecode_artifact(
    driver: &mut Driver,
    options: crate::compiler::codegen::CodeGenOptions,
) -> Result<crate::driver::CompiledBytecode, Error> {
    Ok(driver.compile_verifier_bytecode_artifact(options)?)
}

pub fn run_ad_from_binary<F: MavrosField>(
    binary: &mut [u64],
    r1cs: &R1CS<F>,
    coeffs: &[F],
    debug_info: Option<DebugInfo>,
) -> Result<
    (
        Vec<F>,
        Vec<F>,
        Vec<F>,
        crate::vm::bytecode::AllocationInstrumenter,
    ),
    interpreter::TrapError,
> {
    interpreter::run_ad(
        binary,
        coeffs,
        r1cs.witness_layout,
        r1cs.constraints_layout,
        debug_info,
    )
}

/// Compute `(r A w, r B w, r C w)` for arbitrary field vectors, without executing
/// witness generation or checking satisfaction. `r` must have one element per
/// constraint; `w` must cover the complete witness layout, including column zero
/// and the post-commitment sections. Randomness is supplied by the caller.
///
/// `binary` must come from [`compile_verifier_bytecode`].
/// Only bytecode and layouts are required; no R1CS matrices are needed.
pub fn run_verifier_from_binary<F: MavrosField>(
    binary: &[u64],
    r: &[F],
    w: &[F],
    witness_layout: WitnessLayout,
    constraints_layout: ConstraintsLayout,
    debug_info: Option<DebugInfo>,
) -> Result<interpreter::VerifierResult<F>, interpreter::TrapError> {
    interpreter::run_verifier(binary, r, w, witness_layout, constraints_layout, debug_info)
}

pub fn run_ad_profiled_from_binary<F: MavrosField>(
    binary: &mut [u64],
    r1cs: &R1CS<F>,
    coeffs: &[F],
    debug_info: Option<DebugInfo>,
) -> Result<
    (
        Vec<F>,
        Vec<F>,
        Vec<F>,
        crate::vm::bytecode::AllocationInstrumenter,
        mavros_artifacts::FlamegraphProfile,
    ),
    interpreter::TrapError,
> {
    interpreter::run_ad_profiled(
        binary,
        coeffs,
        r1cs.witness_layout,
        r1cs.constraints_layout,
        debug_info,
    )
}

/// One uniformly random AD coefficient per constraint of `r1cs`.
pub fn random_ad_coeffs<F: MavrosField>(r1cs: &R1CS<F>) -> Vec<F> {
    random_ad_coeffs_with(r1cs, &mut rand::thread_rng())
}

/// One AD coefficient per constraint of `r1cs`, drawn from `rng`.
pub fn random_ad_coeffs_with<F: MavrosField, R: rand::Rng + ?Sized>(
    r1cs: &R1CS<F>,
    rng: &mut R,
) -> Vec<F> {
    (0..r1cs.constraints.len())
        .map(|_| F::random(rng))
        .collect()
}

pub fn check_witgen<F: MavrosField>(r1cs: &R1CS<F>, res: &interpreter::WitgenResult<F>) -> bool {
    r1cs.check_witgen_output(
        &res.out_wit_pre_comm,
        &res.out_wit_post_comm,
        &res.out_a,
        &res.out_b,
        &res.out_c,
    )
}

pub fn check_ad<F: MavrosField>(r1cs: &R1CS<F>, coeffs: &[F], a: &[F], b: &[F], c: &[F]) -> bool {
    r1cs.check_ad_output(coeffs, a, b, c)
}

pub fn debug_output_dir(driver: &Driver) -> PathBuf {
    driver.get_debug_output_dir()
}
