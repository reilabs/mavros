use std::{
    fmt::Debug,
    path::{Path, PathBuf},
    sync::Arc,
};

use fm::{FileId, FileManager};
use itertools::Itertools;
use nargo::{
    package::{Dependency, Package},
    workspace::Workspace,
};
use nargo_toml::PackageSelection::DefaultOrAll;
use noirc_driver::stdlib_paths_with_source;
use noirc_frontend::{
    ast::{
        BlockExpression, CallExpression, Expression, ExpressionKind, FunctionKind, Ident,
        NoirFunction, Path as AstPath, PathKind, PathSegment, Pattern, Statement, StatementKind,
    },
    hir::ParsedFiles,
    parser::{ItemKind, ParsedModule},
    token::{FieldPredicate, FunctionAttributeKind, SecondaryAttribute, SecondaryAttributeKind},
};

use crate::{collections::HashSet, error::Error};

pub struct Project {
    project_root: PathBuf,
    nargo_workspace: Workspace,
    nargo_file_manager: Arc<FileManager>,
    nargo_parsed_files: Arc<ParsedFiles>,
}

/// Mavros stdlib extensions that get injected into the `std/` namespace.
const MAVROS_STDLIB_FILES: &[(&str, &str)] = &[
    (
        "std/mavros.nr",
        include_str!("../../mavros_stdlib/mavros.nr"),
    ),
    (
        "std/mavros/replacements.nr",
        include_str!("../../mavros_stdlib/replacements.nr"),
    ),
    (
        "std/mavros/replacements/aes128_encrypt.nr",
        include_str!("../../mavros_stdlib/replacements/aes128_encrypt.nr"),
    ),
    (
        "std/mavros/replacements/blake2s.nr",
        include_str!("../../mavros_stdlib/replacements/blake2s.nr"),
    ),
    (
        "std/mavros/replacements/blake3.nr",
        include_str!("../../mavros_stdlib/replacements/blake3.nr"),
    ),
    (
        "std/mavros/replacements/blake_helper.nr",
        include_str!("../../mavros_stdlib/replacements/blake_helper.nr"),
    ),
    (
        "std/mavros/replacements/derive_pedersen_generators.nr",
        include_str!("../../mavros_stdlib/replacements/derive_pedersen_generators.nr"),
    ),
    (
        "std/mavros/replacements/ecdsa.nr",
        include_str!("../../mavros_stdlib/replacements/ecdsa.nr"),
    ),
    (
        "std/mavros/replacements/ecdsa_secp256k1.nr",
        include_str!("../../mavros_stdlib/replacements/ecdsa_secp256k1.nr"),
    ),
    (
        "std/mavros/replacements/ecdsa_secp256r1.nr",
        include_str!("../../mavros_stdlib/replacements/ecdsa_secp256r1.nr"),
    ),
    (
        "std/mavros/replacements/embedded_curve_add.nr",
        include_str!("../../mavros_stdlib/replacements/embedded_curve_add.nr"),
    ),
    (
        "std/mavros/replacements/multi_scalar_mul.nr",
        include_str!("../../mavros_stdlib/replacements/multi_scalar_mul.nr"),
    ),
    (
        "std/mavros/replacements/poseidon2_permutation.nr",
        include_str!("../../mavros_stdlib/replacements/poseidon2_permutation.nr"),
    ),
    (
        "std/mavros/replacements/sha256_compression.nr",
        include_str!("../../mavros_stdlib/replacements/sha256_compression.nr"),
    ),
    (
        "std/mavros/replacements/sha256_compression/bn254.nr",
        include_str!("../../mavros_stdlib/replacements/sha256_compression/bn254.nr"),
    ),
    (
        "std/mavros/replacements/sha256_compression/portable.nr",
        include_str!("../../mavros_stdlib/replacements/sha256_compression/portable.nr"),
    ),
    (
        "std/mavros/vendor.nr",
        include_str!("../../mavros_stdlib/vendor.nr"),
    ),
    (
        "std/mavros/vendor/bignum.nr",
        include_str!("../../mavros_stdlib/vendor/bignum.nr"),
    ),
    (
        "std/mavros/vendor/bigcurve.nr",
        include_str!("../../mavros_stdlib/vendor/bigcurve.nr"),
    ),
    (
        "std/mavros/vendor/bignum_wide.nr",
        include_str!("../../mavros_stdlib/vendor/bignum_wide.nr"),
    ),
];

/// Stdlib functions that mavros replaces with pure-Noir implementations from
/// `std::mavros::replacements`. The replacement for `#[foreign(name)]` is the function
/// `std::mavros::replacements::<name>::<name>`.
///
/// These would be impractical to implement directly in SSA; they play the role of builtins in
/// upstream Noir. After parsing, each `#[foreign(name)]` shim has its attribute dropped and its
/// empty body rewritten to call the replacement, so the rest of the frontend treats it as an
/// ordinary function: type checking, generic instantiation and the constrained/unconstrained
/// pairing all apply natively, and the mavros pipeline never sees a lowlevel call for it.
const FOREIGN_REPLACEMENTS: &[&str] = &[
    "aes128_encrypt",
    "blake2s",
    "blake3",
    "derive_pedersen_generators",
    "ecdsa_secp256k1",
    "ecdsa_secp256r1",
    "embedded_curve_add",
    "multi_scalar_mul",
    "poseidon2_permutation",
    "sha256_compression",
];

/// Rewrite all registered `#[foreign]` and `#[builtin]` shims in stdlib to call their replacements.
fn replace_foreign_functions(stdlib_files: &HashSet<FileId>, parsed_files: &mut ParsedFiles) {
    let mut replaced: HashSet<&'static str> = HashSet::default();
    for file_id in stdlib_files {
        let (module, _) = parsed_files
            .get_mut(file_id)
            .expect("every stdlib file is parsed");
        replace_foreign_functions_in_module(module, &mut replaced);
    }
    for foreign_name in FOREIGN_REPLACEMENTS {
        assert!(
            replaced.contains(foreign_name),
            "foreign function '{foreign_name}' not found in the parsed sources"
        );
    }
}

fn replace_foreign_functions_in_module(
    module: &mut ParsedModule,
    replaced: &mut HashSet<&'static str>,
) {
    for item in &mut module.items {
        match &mut item.kind {
            ItemKind::Function(function) => replace_foreign_function(function, replaced),
            ItemKind::Submodules(submodule) => {
                replace_foreign_functions_in_module(&mut submodule.contents, replaced);
            }
            _ => {}
        }
    }
}

fn replace_foreign_function(function: &mut NoirFunction, replaced: &mut HashSet<&'static str>) {
    let Some((attribute, _)) = &function.def.attributes.function else {
        return;
    };
    let attribute_name = match &attribute.kind {
        FunctionAttributeKind::Foreign(name) | FunctionAttributeKind::Builtin(name) => name,
        _ => return,
    };
    let Some(foreign_name) = FOREIGN_REPLACEMENTS
        .iter()
        .find(|name| *name == attribute_name)
    else {
        return;
    };

    let location = function.def.location;
    let variable = |path: AstPath| Expression {
        kind: ExpressionKind::Variable(path),
        location,
    };

    // The shim's parameters are passed through to the replacement verbatim.
    let arguments = function
        .def
        .parameters
        .iter()
        .map(|param| {
            let Pattern::Identifier(ident) = &param.pattern else {
                ice!("foreign function '{foreign_name}' has a non-identifier parameter pattern")
            };
            variable(AstPath::plain(
                vec![PathSegment {
                    ident: ident.clone(),
                    generics: None,
                    location,
                }],
                location,
            ))
        })
        .collect();

    let segments = ["mavros", "replacements", foreign_name, foreign_name]
        .iter()
        .map(|segment| PathSegment {
            ident: Ident::new(segment.to_string(), location),
            generics: None,
            location,
        })
        .collect();
    let func = variable(AstPath {
        segments,
        kind: PathKind::Crate,
        location,
        kind_location: location,
    });

    let call = Expression {
        kind: ExpressionKind::Call(Box::new(CallExpression {
            func: Box::new(func),
            arguments,
            is_macro_call: false,
        })),
        location,
    };
    function.def.body = BlockExpression {
        statements: vec![Statement {
            kind: StatementKind::Expression(call),
            location,
        }],
    };
    function.def.attributes.function = None;
    function.kind = FunctionKind::Normal;
    replaced.insert(foreign_name);
}

/// Upstream exposes these APIs on every field because its backend supplies the black boxes.
/// Mavros' replacements require BN254. Gate the public APIs and their shims together, so Noir
/// rejects unsupported uses before lowering, including calls from unconstrained functions.
fn gate_bn254_stdlib_apis(file_manager: &FileManager, parsed_files: &mut ParsedFiles) {
    for (path, names) in [
        ("std/lib.nr", ["ecdsa_secp256k1", "ecdsa_secp256r1"]),
        (
            "std/hash/mod.nr",
            ["poseidon2_permutation", "poseidon2_permutation_internal"],
        ),
    ] {
        let file = file_manager
            .name_to_id(PathBuf::from(path))
            .expect("stdlib file exists");
        let (module, _) = parsed_files.get_mut(&file).expect("stdlib file is parsed");
        let mut gated = 0;
        for item in &mut module.items {
            let attributes = match &mut item.kind {
                ItemKind::ModuleDecl(decl) if names.contains(&decl.ident.as_str()) => {
                    &mut decl.outer_attributes
                }
                ItemKind::Function(function) if names.contains(&function.name()) => {
                    &mut function.def.attributes.secondary
                }
                _ => continue,
            };
            attributes.push(SecondaryAttribute {
                kind: SecondaryAttributeKind::Field(FieldPredicate::new("bn254".into(), false)),
                location: item.location,
            });
            gated += 1;
        }
        assert_eq!(gated, names.len(), "BN254-only APIs changed in {path}");
    }
}

fn parse_workspace(workspace: &Workspace) -> (FileManager, ParsedFiles) {
    // Build the file manager manually so we can expose the Mavros extensions from the embedded
    // stdlib root without maintaining a copy of upstream's `std/lib.nr`.
    let mut file_manager = FileManager::new(&workspace.root_dir);
    let mut stdlib_files: HashSet<FileId> = HashSet::default();

    // 1. Add the embedded stdlib, extending its root with the Mavros module declaration.
    let stdlib_root = Path::new("std/lib.nr");
    let mut extended_stdlib_root = false;
    for (path, mut source) in stdlib_paths_with_source() {
        if Path::new(&path) == stdlib_root {
            source.push_str("\npub mod mavros;\n");
            extended_stdlib_root = true;
        }
        stdlib_files
            .extend(file_manager.add_file_with_source_canonical_path(Path::new(&path), source));
    }
    assert!(extended_stdlib_root, "embedded stdlib root was not found");

    // 2. Add the Mavros stdlib extensions.
    for (path, source) in MAVROS_STDLIB_FILES {
        stdlib_files.extend(
            file_manager.add_file_with_source_canonical_path(Path::new(path), source.to_string()),
        );
    }

    // 3. Add workspace files
    nargo::insert_all_files_for_workspace_into_file_manager(workspace, &mut file_manager);
    let mut parsed_files = nargo::parse_all(&file_manager);

    // 4. Match the upstream API's availability to the Mavros replacements.
    gate_bn254_stdlib_apis(&file_manager, &mut parsed_files);

    // 5. Rewrite replaced stdlib functions to call their pure-Noir implementations
    replace_foreign_functions(&stdlib_files, &mut parsed_files);
    (file_manager, parsed_files)
}

impl Project {
    fn resolve_workspace(root: &Path) -> Result<Workspace, Error> {
        let manifest = nargo_toml::get_package_manifest(root)?;
        Ok(nargo_toml::resolve_workspace_from_toml(
            &manifest,
            DefaultOrAll,
            None,
        )?)
    }

    /// Select the default member, or all binary members in manifest order when no default is set.
    /// Libraries remain available as dependencies but are not executable entry points.
    pub fn binary_package_roots(root: &Path) -> Result<Vec<PathBuf>, Error> {
        let workspace = Self::resolve_workspace(root)?;
        let roots: Vec<_> = (&workspace)
            .into_iter()
            .filter(|package| package.is_binary())
            .map(|package| package.root_dir.clone())
            .collect();
        if roots.is_empty() {
            return Err(Error::NoBinaryPackages(root.to_path_buf()));
        }
        Ok(roots)
    }

    pub fn new(project_root: PathBuf) -> Result<Self, Error> {
        // Workspace loading was done based on https://github.com/noir-lang/noir/blob/c3a43abf9be80c6f89560405b65f5241ed67a6b2/tooling/nargo_cli/src/cli/mod.rs#L180
        let mut nargo_workspace = Self::resolve_workspace(&project_root)?;
        let mut selected = (&nargo_workspace)
            .into_iter()
            .filter(|package| package.is_binary());
        let package = selected
            .next()
            .ok_or_else(|| Error::NoBinaryPackages(project_root.clone()))?;
        if selected.next().is_some() {
            return Err(Error::MultipleBinaryPackages(project_root));
        }
        nargo_workspace.selected_package_index = nargo_workspace
            .members
            .iter()
            .position(|member| member.root_dir == package.root_dir);

        let (nargo_file_manager, nargo_parsed_files) = parse_workspace(&nargo_workspace);

        Ok(Self {
            project_root,
            nargo_workspace,
            nargo_file_manager: Arc::new(nargo_file_manager),
            nargo_parsed_files: Arc::new(nargo_parsed_files),
        })
    }

    pub fn get_only_crate(&self) -> &Package {
        (&self.nargo_workspace)
            .into_iter()
            .next()
            .expect("Project selects one binary package")
    }

    /// Root directory of the package being compiled. For a workspace this is
    /// the member's directory, not the workspace root — `Prover.toml` and
    /// other per-package files live here (matching nargo's behaviour).
    pub fn package_root(&self) -> &Path {
        &self.get_only_crate().root_dir
    }

    pub fn file_manager(&self) -> &Arc<FileManager> {
        &self.nargo_file_manager
    }

    pub fn parsed_files(&self) -> &Arc<ParsedFiles> {
        &self.nargo_parsed_files
    }
}

impl Debug for Project {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn package_fmt(
            f: &mut std::fmt::Formatter<'_>,
            p: &Package,
            tab: &str,
        ) -> std::fmt::Result {
            writeln!(f, "{}name:       {}", tab, p.name)?;
            writeln!(f, "{}version:    {:?}", tab, p.version)?;
            writeln!(f, "{}type:       {}", tab, p.package_type)?;
            writeln!(f, "{}root_dir:   {:?}", tab, p.root_dir)?;
            writeln!(f, "{}entry_path: {:?}", tab, p.entry_path)?;
            writeln!(f, "{tab}dependencies:")?;

            for (crate_name, dep) in &p.dependencies {
                match dep {
                    Dependency::Local { package } => {
                        writeln!(f, "{tab}  (Local)  Crate: {crate_name}")?;
                        package_fmt(f, package, &format!("  {tab}"))?;
                    }
                    Dependency::Remote { package } => {
                        writeln!(f, "{tab}  (Remote) Crate: {crate_name}")?;
                        package_fmt(f, package, &format!("  {tab}"))?;
                    }
                }
            }

            Ok(())
        }

        writeln!(f, "Project(")?;
        writeln!(f, "  project_root: {:?}", self.project_root)?;
        writeln!(f, "  members:")?;
        for p in &self.nargo_workspace.members {
            package_fmt(f, p, "    ")?;
        }
        writeln!(f, "  loaded_files:")?;
        let file_map = self.nargo_file_manager.as_file_map();
        for file_id in file_map.all_file_ids().sorted() {
            writeln!(
                f,
                "    file_id: {:?}, name: {:?}",
                file_id,
                file_map.get_name(*file_id).unwrap()
            )?;
        }
        writeln!(f, ")")?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn workspace(default: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("Nargo.toml"),
            format!("[workspace]\nmembers = [\"a\", \"b\", \"lib\"]\n{default}"),
        )
        .unwrap();
        for name in ["a", "b", "lib"] {
            let root = dir.path().join(name);
            fs::create_dir_all(root.join("src")).unwrap();
            let kind = if name == "lib" { "lib" } else { "bin" };
            fs::write(
                root.join("Nargo.toml"),
                format!("[package]\nname = \"{name}\"\ntype = \"{kind}\"\nauthors = []\n"),
            )
            .unwrap();
            fs::write(
                root.join(if kind == "lib" {
                    "src/lib.nr"
                } else {
                    "src/main.nr"
                }),
                "fn main() {}\n",
            )
            .unwrap();
        }
        dir
    }

    #[test]
    fn workspace_selects_binaries_in_manifest_order_and_honors_default() {
        let dir = workspace("");
        assert_eq!(
            Project::binary_package_roots(dir.path()).unwrap(),
            vec![dir.path().join("a"), dir.path().join("b")]
        );
        assert!(matches!(
            Project::new(dir.path().to_path_buf()),
            Err(Error::MultipleBinaryPackages(_))
        ));
        let dir = workspace("default-member = \"b\"");
        assert_eq!(
            Project::binary_package_roots(dir.path()).unwrap(),
            vec![dir.path().join("b")]
        );
        let project = Project::new(dir.path().to_path_buf()).unwrap();
        assert_eq!(project.get_only_crate().name.to_string(), "b");
        assert_eq!(project.package_root(), dir.path().join("b"));
        let member = Project::new(dir.path().join("a")).unwrap();
        assert_eq!(member.get_only_crate().name.to_string(), "a");
    }

    #[test]
    fn workspace_does_not_fall_back_from_invalid_or_library_default() {
        let dir = workspace("default-member = \"missing\"");
        assert!(Project::binary_package_roots(dir.path()).is_err());
        let dir = workspace("default-member = \"lib\"");
        assert!(matches!(
            Project::binary_package_roots(dir.path()),
            Err(Error::NoBinaryPackages(_))
        ));
    }
}
