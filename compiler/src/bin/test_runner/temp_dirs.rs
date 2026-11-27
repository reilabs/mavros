//! The temporary directories nix leaves in `/tmp`, which a full run removes where no live process
//! uses them.
//!
//! Each `nix develop` creates a `nix-shell.*` directory as its shell's `TMPDIR` and a
//! `nix-develop-<pid>-*` directory to start the shell from, and removes neither. Whatever ran in
//! the shell and did not clean up after itself stays in the former, which fills the disk over many
//! runs of large programs.

use super::*;

/// Where nix creates those directories.
pub(crate) const NIX_TEMP_ROOT: &str = "/tmp";

/// Where the kernel lists the live processes.
pub(crate) const PROC_ROOT: &str = "/proc";

/// What the name of every such directory starts with.
const NIX_TEMP_PREFIX: &str = "nix-";

/// What the name of a directory `nix develop` starts its shell from begins with. The id of the
/// `nix develop` process follows.
const NIX_DEVELOP_PREFIX: &str = "nix-develop-";

/// The environment variables that name a process's temporary directory.
const TEMP_DIR_VARIABLES: &[&str] = &["TMPDIR", "TMP", "TEMP", "TEMPDIR", "NIX_BUILD_TOP"];

/// What the live processes hold of the temporary directories.
#[derive(Clone, Debug, Default)]
pub(crate) struct LiveProcesses {
    /// The ids of the processes.
    pids: HashSet<u32>,
    /// The temporary directories their environments name.
    temp_dirs: Vec<PathBuf>,
}

impl LiveProcesses {
    /// The live processes `proc_root` lists, or `None` if it lists none, as on a system without
    /// `/proc`: nothing can then be told to be unused. A process whose environment this user may
    /// not read is taken to name no directory, since its directories are not this user's to remove
    /// either.
    pub(crate) fn read(proc_root: &Path) -> Option<Self> {
        let mut live = Self::default();
        for entry in fs::read_dir(proc_root).ok()?.filter_map(Result::ok) {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse().ok())
            else {
                continue;
            };
            live.pids.insert(pid);
            let environment = fs::read(entry.path().join("environ")).unwrap_or_default();
            for variable in environment.split(|byte| *byte == 0) {
                let variable = String::from_utf8_lossy(variable);
                let Some((name, value)) = variable.split_once('=') else {
                    continue;
                };
                if TEMP_DIR_VARIABLES.contains(&name) && !value.is_empty() {
                    live.temp_dirs.push(PathBuf::from(value));
                }
            }
        }
        (!live.pids.is_empty()).then_some(live)
    }

    /// Whether a live process uses `dir`: its temporary directory is `dir` or lies in it, or `dir`
    /// is the one a live `nix develop` started from.
    pub(crate) fn uses(&self, dir: &Path) -> bool {
        let started_by_live_process = dir
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix(NIX_DEVELOP_PREFIX))
            .and_then(|rest| rest.split('-').next())
            .and_then(|pid| pid.parse().ok())
            .is_some_and(|pid: u32| self.pids.contains(&pid));
        started_by_live_process || self.temp_dirs.iter().any(|used| used.starts_with(dir))
    }
}

/// Removes the nix temporary directories in `root` that no process in `live` uses, and returns how
/// many it removed. A link is left alone, whatever it names.
pub(crate) fn remove_unused_nix_temp_dirs(root: &Path, live: &LiveProcesses) -> usize {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(NIX_TEMP_PREFIX)
        })
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .filter(|dir| !live.uses(dir))
        .filter(|dir| fs::remove_dir_all(dir).is_ok())
        .count()
}

/// Removes the nix temporary directories in `/tmp` that no live process uses. The directory of the
/// shell this run is in stays, as this process uses it.
pub(crate) fn sweep_nix_temp_dirs() {
    let Some(live) = LiveProcesses::read(Path::new(PROC_ROOT)) else {
        return;
    };
    let removed = remove_unused_nix_temp_dirs(Path::new(NIX_TEMP_ROOT), &live);
    if removed > 0 {
        eprintln!("Removed {removed} unused nix temporary directories from {NIX_TEMP_ROOT}");
    }
}
