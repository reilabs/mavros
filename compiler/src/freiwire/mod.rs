//! The freiwire frontend: programs written and certified in Lean with Freigen's circuit DSL, read
//! from the S-expressions Freigen prints for them.
//!
//! A freiwire program says itself what is a witness: `wire` and `(wint n)` are witnesses, `field`,
//! `(int n)` and `bool` are not. The frontend keeps that split exactly. It lowers a program to HLSSA
//! with its witness types in place, the form the Noir path only reaches after witness inference and
//! untainting, and [`crate::driver::Driver::lower_freiwire`] runs it through a pipeline of its own
//! that joins the Noir path at witness spilling.
//!
//! The printed form, its parser and its syntax tree belong to Freigen (the `freiwire` crate); this
//! module never reads text itself.
//!
//! # The Entry Point
//!
//! Freiwire has no notion of visibility yet. Until it does, `main`'s single input is one private
//! parameter named `input`, and its return is public.

mod abi;
mod lower;

use std::path::{Path, PathBuf};

use mavros_artifacts::FieldConfig;

use crate::compiler::ssa::hlssa::HLSSA;

pub use abi::INPUT_PARAMETER;

/// The name of the file a freiwire test package keeps its program in.
pub const PROGRAM_FILE: &str = "program.sexp";

/// A freiwire program, read and lowered.
pub struct Lowered {
    pub ssa: HLSSA,
    /// The entry point's ABI: `input`, private, and the return, public.
    pub abi: noirc_abi::Abi,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cannot read {}: {source}", path.display())]
    Io { path: PathBuf, source: std::io::Error },

    #[error("{}:{error}", path.display())]
    Parse { path: PathBuf, error: freigen_ast::Error },

    /// A construct this frontend does not lower, at the `let` (or definition) that holds it.
    #[error("{}:{line}:{column}: in `{var}`: {message}", path.display())]
    Unsupported { path: PathBuf, line: u32, column: u32, var: String, message: String },
}

/// Reads the program at `path` and lowers it over `field`.
pub fn load(path: &Path, field: FieldConfig) -> Result<Lowered, Error> {
    let source = std::fs::read_to_string(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let program = freiwire::parse(&source).map_err(|error| Error::Parse {
        path: path.to_path_buf(),
        error,
    })?;
    lower_program(&program, path, field)
}

/// Lowers a parsed `program`, read from `path`, over `field`.
pub fn lower_program(
    program: &freiwire::Program,
    path: &Path,
    field: FieldConfig,
) -> Result<Lowered, Error> {
    let abi = abi::entry_abi(program).map_err(|message| Error::Unsupported {
        path: path.to_path_buf(),
        line: program.main.span.line,
        column: program.main.span.col,
        var: "main".to_string(),
        message,
    })?;
    let ssa = lower::lower(program, path, field)?;
    Ok(Lowered { ssa, abi })
}
