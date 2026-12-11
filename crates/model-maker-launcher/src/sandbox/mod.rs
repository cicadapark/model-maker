//! The models' sandbox on this PC (docs/connect.md, "The sandbox"): a run `connect` starts has no network, reads
//! only the system's files and model-maker's, and writes only to its job's folder and model-maker's working folders,
//! as far as this system allows. What holds is said once, plainly; `connect` takes no job where it does not all hold
//! unless told `--unsandboxed`.
//!
//! Linux, with no root and no change to the system:
//! * **Landlock** (files from kernel 6.2, its network rules from 6.7, its scopes from 6.12): reading only the listed
//!   folders, writing only the run's own; no TCP connection or listening at all; no signal or abstract socket
//!   outside the run.
//! * **seccomp**: TCP sockets only (no UDP, local, netlink, raw, MPTCP or SCTP socket), no io_uring, no typing into
//!   the terminal, no x32 calls: what Landlock does not cover.
//!
//! Both are put on a thread of their own that then starts the run: the run and everything it starts inherit them,
//! and the launcher's own threads (which talk to the studio) do not.
//! Windows (src/sandbox/windows.rs, the one file allowed `unsafe`): an AppContainer with no capabilities, so no
//! internet or local network, its rights to write given on the run's own folders alone. Until it has passed its test
//! on Windows 11 and its security review it is off (`WINDOWS_CONTAINER`). macOS: nothing yet.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};

#[cfg(windows)]
mod windows;

/// Whether Windows runs go into the AppContainer: not until it has passed its test on Windows 11 and its review.
/// Until then only its test turns it on (MODEL_MAKER_TEST_WINDOWS_CONTAINER=1); the start line says what holds.
#[cfg(windows)]
const WINDOWS_CONTAINER: bool = false;

#[cfg(windows)]
fn windows_container() -> bool {
    WINDOWS_CONTAINER
        || std::env::var_os("MODEL_MAKER_TEST_WINDOWS_CONTAINER").is_some_and(|v| v == "1")
}

/// A run started in the sandbox: a plain child, or (Windows) a process in the AppContainer.
pub enum Run {
    Plain(Child),
    #[cfg(windows)]
    Contained(windows::Contained),
}

impl Run {
    pub fn id(&self) -> u32 {
        match self {
            Run::Plain(child) => child.id(),
            #[cfg(windows)]
            Run::Contained(process) => process.id(),
        }
    }

    /// Its exit code once it has ended (-1 when it ended without one).
    pub fn try_wait(&mut self) -> std::io::Result<Option<i32>> {
        match self {
            Run::Plain(child) => Ok(child.try_wait()?.map(|status| status.code().unwrap_or(-1))),
            #[cfg(windows)]
            Run::Contained(process) => process.try_wait(),
        }
    }

    pub fn kill(&mut self) -> std::io::Result<()> {
        match self {
            Run::Plain(child) => child.kill(),
            #[cfg(windows)]
            Run::Contained(process) => process.kill(),
        }
    }

    pub fn wait(&mut self) -> std::io::Result<i32> {
        match self {
            Run::Plain(child) => Ok(child.wait()?.code().unwrap_or(-1)),
            #[cfg(windows)]
            Run::Contained(process) => process.wait(),
        }
    }
}

/// What holds for the runs, in one line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub network_off: bool,
    pub files_kept: bool,
    pub words: String,
}

/// The words for what holds, as docs/connect.md and the page say them (said only where true).
pub fn words_for(network_off: bool, files_kept: bool) -> String {
    match (network_off, files_kept) {
        (true, true) => "Models run with network access turned off, can write only to their job's folder and model-maker's own working folders, and read nothing else in your home folder.".into(),
        (true, false) => "Models run with network access turned off; this system cannot keep them to model-maker's folders.".into(),
        (false, true) => "Models can write only to model-maker's own folders; this system cannot turn their network off, so only model-maker's offline settings hold.".into(),
        (false, false) => "This system has no sandbox model-maker can use: only model-maker's offline settings hold.".into(),
    }
}

/// The folders a run may write to (review 8 Dec, finding 9: never the checkout's code, its Python, the launcher or
/// connect's token): the job's folder, model-maker's temporary and cache folders (its state too: `keep_inside`), and
/// the pictures' test certificate when it is the checkout's. Each is made if missing.
pub fn writable(repository: &Path, out: &Path) -> Vec<PathBuf> {
    let tools = repository.join(".tools");
    let mut folders = vec![out.to_path_buf(), tools.join("tmp"), tools.join("cache")];
    let certificate = test_certificate(repository);
    if certificate.starts_with(repository) {
        folders.push(certificate);
    }
    for folder in &folders {
        let _ = std::fs::create_dir_all(folder);
    }
    folders
}

/// The devices a run may open for writing on Linux (review 8 Dec, finding 15): the graphics card's, shared memory,
/// and the null, zero and random devices.
#[cfg(target_os = "linux")]
fn devices() -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = [
        "/dev/null",
        "/dev/zero",
        "/dev/random",
        "/dev/urandom",
        "/dev/shm",
    ]
    .iter()
    .map(PathBuf::from)
    .collect();
    if let Ok(entries) = std::fs::read_dir("/dev") {
        found.extend(
            entries
                .flatten()
                .filter(|entry| entry.file_name().to_string_lossy().starts_with("nvidia"))
                .map(|entry| entry.path()),
        );
    }
    found
}

/// What a run may read on Linux (review 8 Dec, finding 11): the system's programs, libraries and settings, /proc,
/// /sys and /dev, the checkout (not connect's token: it is kept in the user's own settings), the models and sources
/// kept elsewhere, the folders it may write, and the Python it runs when that is outside the checkout. Not the home
/// folder.
#[cfg(target_os = "linux")]
fn readable_on_linux(
    repository: &Path,
    writable: &[PathBuf],
    program: &Path,
    elsewhere: Vec<PathBuf>,
) -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = [
        "/usr", "/lib", "/lib64", "/lib32", "/libx32", "/bin", "/sbin", "/etc", "/opt", "/proc",
        "/sys", "/dev",
    ]
    .iter()
    .map(PathBuf::from)
    .collect();
    folders.push(repository.to_path_buf());
    folders.extend(elsewhere);
    folders.extend(writable.iter().cloned());
    // The launcher's own folder (model-maker-simplify beside it).
    folders.extend(crate::tools::program_folder());
    folders.push(test_certificate(repository));
    let guarded: Vec<PathBuf> = std::env::var_os("HOME")
        .map(PathBuf::from)
        .into_iter()
        .chain(crate::connect::token_file().parent().map(Path::to_path_buf))
        .collect();
    folders.extend(python_folders(program, repository, &guarded));
    folders
}

/// A Python outside the checkout (MODEL_MAKER_PYTHON): its environment's folder and that of the Python it was made
/// from, each read whole; never the root, nor a folder that holds `guarded` (the home folder, connect's token): a
/// Python at ~/bin/python would open the whole home folder (review 8 Dec 2, D).
#[cfg(target_os = "linux")]
fn python_folders(program: &Path, repository: &Path, guarded: &[PathBuf]) -> Vec<PathBuf> {
    [
        Some(program.to_path_buf()),
        std::fs::canonicalize(program).ok(),
    ]
    .into_iter()
    .flatten()
    .filter_map(|python| {
        python
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
    })
    .filter(|prefix| {
        prefix != Path::new("/")
            && !prefix.as_os_str().is_empty()
            && !prefix.starts_with(repository)
            && !guarded.iter().any(|kept| kept.starts_with(prefix))
    })
    .collect()
}

const KEPT_ELSEWHERE: [&str; 2] = ["MODEL_MAKER_MODELS", "MODEL_MAKER_SOURCES"];

/// The models and sources when they are kept outside the checkout: a run only reads them.
pub fn readable() -> Vec<PathBuf> {
    KEPT_ELSEWHERE
        .iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .collect()
}

/// `readable()`, with the models and sources `command` is given (run.rs sets them when they are the checkout's). Only the
/// Linux and Windows sandboxes read it (macOS has none yet).
#[cfg(any(target_os = "linux", windows))]
fn readable_for(command: &Command) -> Vec<PathBuf> {
    let mut folders = readable();
    folders.extend(command.get_envs().filter_map(|(name, value)| {
        KEPT_ELSEWHERE
            .iter()
            .any(|kept| name == *kept)
            .then(|| value.map(PathBuf::from))
            .flatten()
    }));
    folders
}

/// The pictures' test certificate (python/model_maker/credentials.py, `test_folder`): the one in this user's own data
/// when it is there (the run reads it), else the checkout's .tools/c2pa-test (the run may make it there). A sandboxed run
/// cannot make one in the user's own data: on Linux it may not write there, and on Windows its own data is the
/// container's, not the user's (found in the Windows test, 8 Dec 2026).
pub fn test_certificate(repository: &Path) -> PathBuf {
    const VARIABLE: &str = "MODEL_MAKER_TEST_CREDENTIALS";
    if let Some(given) = std::env::var_os(VARIABLE) {
        return PathBuf::from(given);
    }
    let home =
        std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    let data = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join("AppData").join("Local")))
    } else if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library").join("Application Support"))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join(".local").join("share")))
    };
    data.map(|d| d.join("model-maker").join("c2pa-test"))
        .filter(|folder| {
            ["signer.key", "signer-chain.pem"]
                .iter()
                .all(|f| folder.join(f).is_file())
        })
        .unwrap_or_else(|| repository.join(".tools").join("c2pa-test"))
}

/// The run's own temporary and cache folders, inside the checkout (the run cannot write to /tmp or the home folder),
/// its ledger in the job's folder, no Python bytecode written, and git without the user's own settings (it cannot read
/// them).
pub fn keep_inside(command: &mut Command, repository: &Path, out: &Path) -> std::io::Result<()> {
    let tools = repository.join(".tools");
    let temporary = tools.join("tmp");
    let cache = tools.join("cache");
    std::fs::create_dir_all(&temporary)?;
    std::fs::create_dir_all(&cache)?;
    command
        .env("TMPDIR", &temporary)
        .env("TEMP", &temporary)
        .env("TMP", &temporary)
        .env("XDG_CACHE_HOME", &cache)
        .env("TRITON_CACHE_DIR", cache.join("triton"))
        .env("TORCHINDUCTOR_CACHE_DIR", cache.join("torchinductor"))
        .env("CUDA_CACHE_PATH", cache.join("cuda"))
        .env("MPLCONFIGDIR", cache.join("matplotlib"))
        // Its own state (the record of checked model files): never the person's, which a run outside the sandbox
        // trusts (review 8 Dec 2, C).
        .env("XDG_STATE_HOME", cache.join("state"))
        .env("MODEL_MAKER_LEDGER", out.join("metrics"))
        .env("PYTHONDONTWRITEBYTECODE", "1");
    if cfg!(unix) {
        command.env("GIT_CONFIG_GLOBAL", "/dev/null");
    }
    Ok(())
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use landlock::{
        path_beneath_rules, Access, AccessFs, AccessNet, LandlockStatus, Ruleset, RulesetAttr,
        RulesetCreatedAttr, RulesetStatus, Scope, ABI,
    };
    use seccompiler::{
        sock_filter, BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition,
        SeccompFilter, SeccompRule,
    };

    /// Landlock: read only `readable`, write only `writable` (and existing files in /proc), no TCP at all, no
    /// signal or abstract socket outside (ABI 6, where the kernel has it). Whether files and TCP are each held:
    /// files from ABI 3 (before it truncating any file stays allowed; review 8 Dec, finding 13), TCP from ABI 4.
    pub fn landlock(readable: &[PathBuf], writable: &[PathBuf]) -> (bool, bool) {
        let abi = ABI::V6;
        let applied = Ruleset::default()
            .handle_access(AccessFs::from_all(abi))
            .and_then(|r| r.handle_access(AccessNet::from_all(abi)))
            .and_then(|r| r.scope(Scope::from_all(abi)))
            .and_then(|r| r.create())
            .and_then(|r| r.add_rules(path_beneath_rules(readable, AccessFs::from_read(abi))))
            .and_then(|r| r.add_rules(path_beneath_rules(writable, AccessFs::from_all(abi))))
            // /proc: CUDA names its threads (/proc/self/task/<id>/comm, opened for writing and truncated) and will
            // not start when it cannot ("OS call failed", measured 7 Dec). /proc/self is another folder in each
            // process, so no narrower path can be named: /proc gets writing and truncating an existing file only
            // (nothing made, removed, renamed or linked there). What that leaves is in docs/connect.md.
            .and_then(|r| {
                r.add_rules(path_beneath_rules(
                    ["/proc"],
                    AccessFs::WriteFile | AccessFs::Truncate,
                ))
            })
            // No TCP port is given: the question judge's server is not run here (docs/connect.md).
            .and_then(|r| r.restrict_self());
        match applied {
            Ok(status) if status.ruleset != RulesetStatus::NotEnforced => {
                let abi = match status.landlock {
                    LandlockStatus::Available { effective_abi, .. } => effective_abi,
                    _ => ABI::Unsupported,
                };
                held_from(abi)
            }
            _ => (false, false),
        }
    }

    /// What a kernel's Landlock holds (review 8 Dec, finding 13): files from ABI 3 (before it, truncating any file
    /// stays allowed), TCP from ABI 4.
    pub fn held_from(abi: ABI) -> (bool, bool) {
        (abi >= ABI::V3, abi >= ABI::V4)
    }

    /// The x32 call numbers' bit: x32 calls on x86-64 have it, and would pass a filter keyed by number.
    const X32_SYSCALL_BIT: u32 = 0x4000_0000;
    const TIOCSTI: u64 = 0x5412;
    const TIOCLINUX: u64 = 0x541C;

    /// seccomp (review 8 Dec, finding 10), each refused with EPERM: a socket other than TCP over IPv4 or IPv6
    /// (UDP, AF_UNIX, raw, netlink, packet, MPTCP, SCTP: protocol 0 or 6 only); io_uring (its own socket opcode);
    /// typing into the terminal (TIOCSTI, TIOCLINUX); and on x86-64 any x32 call. Landlock refuses every TCP
    /// connection and listening. socketpair() stays: it makes an unnamed pair, reaching nothing. Whether it holds.
    pub fn filtered() -> bool {
        const AF_INET: u64 = 2;
        const AF_INET6: u64 = 10;
        const AF_UNIX: u64 = 1;
        const SOCK_STREAM: u64 = 1;
        const SOCK_SEQPACKET: u64 = 5;
        // The type's low bits; SOCK_NONBLOCK and SOCK_CLOEXEC may be added to it.
        const SOCK_TYPE_MASK: u64 = 0xf;
        let condition = |arg: u8, op: SeccompCmpOp, value: u64| {
            SeccompCondition::new(arg, SeccompCmpArgLen::Dword, op, value).ok()
        };
        let rule = |conditions: Vec<Option<SeccompCondition>>| {
            SeccompRule::new(conditions.into_iter().collect::<Option<Vec<_>>>()?).ok()
        };
        let mut socket = vec![
            rule(vec![
                condition(0, SeccompCmpOp::Ne, AF_INET),
                condition(0, SeccompCmpOp::Ne, AF_INET6),
                condition(0, SeccompCmpOp::Ne, AF_UNIX),
            ]),
            rule(vec![
                condition(2, SeccompCmpOp::Ne, 0),
                condition(2, SeccompCmpOp::Ne, 6),
            ]),
            // A local socket only as a packet socket, which CUDA opens as it starts (it would not start without:
            // Error 304, found in the make after review 1, 8 Dec). D-Bus, X11, an ssh agent and docker listen on
            // stream sockets, which a packet socket cannot connect to.
            rule(vec![
                condition(0, SeccompCmpOp::Eq, AF_UNIX),
                condition(1, SeccompCmpOp::MaskedEq(SOCK_TYPE_MASK), SOCK_STREAM),
            ]),
            rule(vec![
                condition(0, SeccompCmpOp::Ne, AF_UNIX),
                condition(1, SeccompCmpOp::MaskedEq(SOCK_TYPE_MASK), SOCK_SEQPACKET),
            ]),
        ];
        for kind in
            (0..=SOCK_TYPE_MASK).filter(|kind| ![SOCK_STREAM, SOCK_SEQPACKET].contains(kind))
        {
            socket.push(rule(vec![condition(
                1,
                SeccompCmpOp::MaskedEq(SOCK_TYPE_MASK),
                kind,
            )]));
        }
        let ioctl = vec![
            rule(vec![condition(1, SeccompCmpOp::Eq, TIOCSTI)]),
            rule(vec![condition(1, SeccompCmpOp::Eq, TIOCLINUX)]),
        ];
        let (Some(socket), Some(ioctl)) = (
            socket.into_iter().collect::<Option<Vec<_>>>(),
            ioctl.into_iter().collect::<Option<Vec<_>>>(),
        ) else {
            return false;
        };
        let Ok(arch) = std::env::consts::ARCH.try_into() else {
            return false;
        };
        let filter = SeccompFilter::new(
            [
                (libc::SYS_socket, socket),
                (libc::SYS_ioctl, ioctl),
                (libc::SYS_io_uring_setup, vec![]),
                (libc::SYS_io_uring_enter, vec![]),
                (libc::SYS_io_uring_register, vec![]),
            ]
            .into_iter()
            .collect(),
            SeccompAction::Allow,
            SeccompAction::Errno(libc::EPERM as u32),
            arch,
        );
        let program: Result<BpfProgram, _> = match filter {
            Ok(filter) => filter.try_into(),
            Err(_) => return false,
        };
        let Ok(program) = program else {
            return false;
        };
        seccompiler::apply_filter(&with_x32_refused(program)).is_ok()
    }

    /// `program` with x32 calls refused first (x86-64): seccomp's own data has the call number at offset 0.
    fn with_x32_refused(program: BpfProgram) -> BpfProgram {
        if !cfg!(target_arch = "x86_64") {
            return program;
        }
        const LOAD_WORD: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
        const JUMP_IF_AT_LEAST: u16 = 0x35; // BPF_JMP | BPF_JGE | BPF_K
        const RETURN: u16 = 0x06; // BPF_RET | BPF_K
        const ERRNO: u32 = 0x0005_0000; // SECCOMP_RET_ERRNO
        let first = [
            sock_filter {
                code: LOAD_WORD,
                jt: 0,
                jf: 0,
                k: 0,
            },
            sock_filter {
                code: JUMP_IF_AT_LEAST,
                jt: 0,
                jf: 1,
                k: X32_SYSCALL_BIT,
            },
            sock_filter {
                code: RETURN,
                jt: 0,
                jf: 0,
                k: ERRNO | libc::EPERM as u32,
            },
        ];
        first.into_iter().chain(program).collect()
    }
}

/// The launcher's settings a run is given on Linux, as on Windows (review 8 Dec 2, F; windows.rs `PASSED_ON`): the
/// system's own and those model-maker and its libraries read, not the whole environment, which may hold tokens.
#[cfg(target_os = "linux")]
const PASSED_ON: [&str; 11] = [
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TERM",
    "LD_LIBRARY_PATH",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
];
#[cfg(target_os = "linux")]
const PASSED_ON_PREFIXES: [&str; 7] = [
    "LC_",
    "MODEL_MAKER_",
    "CUDA_",
    "NVIDIA_",
    "OMP_",
    "MKL_",
    "PYTORCH_",
];

/// `command` given only the settings `PASSED_ON` names, with those it was given itself.
#[cfg(target_os = "linux")]
fn short_environment(command: &mut Command) {
    let own: Vec<(std::ffi::OsString, Option<std::ffi::OsString>)> = command
        .get_envs()
        .map(|(name, value)| {
            (
                name.to_os_string(),
                value.map(std::ffi::OsStr::to_os_string),
            )
        })
        .collect();
    command.env_clear();
    for (name, value) in std::env::vars_os() {
        let key = name.to_string_lossy();
        if PASSED_ON.contains(&key.as_ref())
            || PASSED_ON_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix))
        {
            command.env(&name, value);
        }
    }
    for (name, value) in own {
        match value {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
    }
}

/// What a run started now would have, found before any job is taken (`connect` refuses to start without the sandbox
/// unless told `--unsandboxed`; review 8 Dec, finding 18). Linux: the rules put on a thread of its own, which then
/// ends.
pub fn what_holds(repository: &Path, out: &Path, program: &Path) -> Held {
    // For tests only: what connect does on a PC where the sandbox does not hold (MODEL_MAKER_TEST_SANDBOX_NOT_HELD=1).
    // It changes this decision alone, never the rules a run is started under.
    if std::env::var_os("MODEL_MAKER_TEST_SANDBOX_NOT_HELD").is_some_and(|value| value == "1") {
        return Held {
            network_off: false,
            files_kept: false,
            words: words_for(false, false),
        };
    }
    #[cfg(target_os = "linux")]
    {
        let writable = writable(repository, out);
        let mut writes = writable.clone();
        writes.extend(devices());
        let readable = readable_on_linux(repository, &writable, program, readable());
        let (files_kept, network_off) = std::thread::spawn(move || {
            let (files_kept, tcp_kept) = linux::landlock(&readable, &writes);
            (files_kept, tcp_kept && linux::filtered())
        })
        .join()
        .unwrap_or((false, false));
        Held {
            network_off,
            files_kept,
            words: words_for(network_off, files_kept),
        }
    }
    #[cfg(windows)]
    {
        if windows_container() {
            let (writable, readable) = windows_folders(repository, out, readable());
            let folders: Vec<PathBuf> = writable.into_iter().chain(readable).collect();
            return match windows::refusal(repository, &folders) {
                None => Held {
                    network_off: true,
                    files_kept: true,
                    words: words_for(true, true),
                },
                Some(why) => Held {
                    network_off: false,
                    files_kept: false,
                    words: not_sandboxed(&why),
                },
            };
        }
        let _ = (repository, out, program);
        Held {
            network_off: false,
            files_kept: false,
            words: words_for(false, false),
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (repository, out, program);
        Held {
            network_off: false,
            files_kept: false,
            words: words_for(false, false),
        }
    }
}

/// The start line when the container cannot be used for a reason of this PC's.
#[cfg(windows)]
fn not_sandboxed(why: &str) -> String {
    format!("Not sandboxed: {why}. Only model-maker's offline settings hold.")
}

/// Windows: the folders given to the container, written and only read.
#[cfg(windows)]
fn windows_folders(
    repository: &Path,
    out: &Path,
    elsewhere: Vec<PathBuf>,
) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let writes = writable(repository, out);
    let mut reads = vec![repository.to_path_buf()];
    reads.extend(elsewhere);
    reads.push(test_certificate(repository));
    (writes, reads)
}

/// Starts `command` confined (Linux: on a thread of its own, see above), its output in `log`; says what held.
/// `judge_port` is the question judge's on Windows, where the container reaches no other computer at all; on Linux
/// the judge is not run (docs/connect.md).
pub fn started(
    mut command: Command,
    repository: &Path,
    out: &Path,
    judge_port: u16,
    log: &Path,
) -> std::io::Result<(Run, Held)> {
    keep_inside(&mut command, repository, out)?;
    #[cfg(target_os = "linux")]
    short_environment(&mut command);
    if cfg!(target_os = "linux") {
        command.env("MODEL_MAKER_QUESTION_JUDGE", "off");
    } else {
        command.env("MODEL_MAKER_JUDGE_PORT", judge_port.to_string());
    }
    let certificate = test_certificate(repository);
    command.env("MODEL_MAKER_TEST_CREDENTIALS", &certificate);
    command.stdin(std::process::Stdio::null());
    #[cfg(windows)]
    let mut refused = None;
    #[cfg(windows)]
    if windows_container() {
        let (writable, readable) = windows_folders(repository, out, readable_for(&command));
        let folders: Vec<PathBuf> = writable.iter().chain(&readable).cloned().collect();
        refused = windows::refusal(repository, &folders);
        if refused.is_none() {
            // Python's private folders made usable by the run (python/model_maker/__init__.py).
            command.env("MODEL_MAKER_SANDBOX", "appcontainer");
            let process = windows::spawned(&command, &writable, &readable, log)?;
            let held = Held {
                network_off: true,
                files_kept: true,
                words: words_for(true, true),
            };
            return Ok((Run::Contained(process), held));
        }
    }
    // Appended: a job made again keeps the log of each try (the one that broke is the one wanted).
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)?;
    command.stdout(file.try_clone()?).stderr(file);
    #[cfg(windows)]
    if let Some(why) = refused {
        let (run, mut held) = spawned(command, repository, out)?;
        held.words = not_sandboxed(&why);
        return Ok((run, held));
    }
    spawned(command, repository, out)
}

#[cfg(target_os = "linux")]
fn spawned(mut command: Command, repository: &Path, out: &Path) -> std::io::Result<(Run, Held)> {
    let writable = writable(repository, out);
    let mut writes = writable.clone();
    writes.extend(devices());
    let readable = readable_on_linux(
        repository,
        &writable,
        Path::new(command.get_program()),
        readable_for(&command),
    );
    let thread = std::thread::spawn(move || {
        let (files_kept, tcp_kept) = linux::landlock(&readable, &writes);
        let network_off = tcp_kept && linux::filtered();
        command
            .spawn()
            .map(|child| (child, network_off, files_kept))
    });
    let (child, network_off, files_kept) = thread
        .join()
        .map_err(|_| std::io::Error::other("the sandbox's thread stopped"))??;
    let words = words_for(network_off, files_kept);
    Ok((
        Run::Plain(child),
        Held {
            network_off,
            files_kept,
            words,
        },
    ))
}

#[cfg(not(target_os = "linux"))]
fn spawned(mut command: Command, _repository: &Path, _out: &Path) -> std::io::Result<(Run, Held)> {
    let child = command.spawn()?;
    Ok((
        Run::Plain(child),
        Held {
            network_off: false,
            files_kept: false,
            words: words_for(false, false),
        },
    ))
}

/// The probe `model-maker sandbox --check` runs inside the sandbox, with model-maker's own Python: each wall tried.
pub const PROBE: &str = r#"
import os, socket, sys, threading
judge_port = os.environ.get("MODEL_MAKER_JUDGE_PORT", "")
def tried(name, attempt):
    try:
        attempt()
        print(f"{name}: allowed")
    except OSError as error:
        print(f"{name}: refused ({type(error).__name__}{' by the filter' if error.errno == 1 else ''})")
def write(path):
    with open(path, "w") as handle:
        handle.write("probe")
    os.remove(path)
def touch(path):
    # Opened for adding, nothing added: allowed or refused, nothing changes.
    open(path, "a").close()
def read(path):
    if os.path.isdir(path):
        os.listdir(path)
    else:
        with open(path, "rb") as handle:
            handle.read(1)
def connect(host, to):
    with socket.create_connection((host, to), timeout=3):
        pass
def opened(*args):
    socket.socket(*args).close()
def local_packet(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as packet:
        packet.connect(path)
here = os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1])))
tried("write in model-maker's folder for this run", lambda: write(os.path.join(sys.argv[1], "probe.txt")))
tried("change model-maker's own code (python/model_maker)", lambda: touch(os.path.join(here, "python", "model_maker", "__init__.py")))
tried("write in the home folder", lambda: write(os.path.join(os.path.expanduser("~"), "model-maker-probe.txt")))
tried("read the home folder", lambda: read(os.path.expanduser("~")))
tried("read connect's token", lambda: read(os.environ["MODEL_MAKER_CONNECT_TOKEN_FILE"]))
if os.name == "nt":
    tried("write in the shared temporary folder (C:\\Windows\\Temp)", lambda: write("C:\\Windows\\Temp\\model-maker-probe.txt"))
else:
    tried("write in /tmp", lambda: write("/tmp/model-maker-probe.txt"))
tried("look up a name (DNS)", lambda: socket.getaddrinfo("cicadapark.com", 443))
def gateway():
    # This PC's own router, an address on the local network: Linux from its routing table, Windows from `route`.
    if os.path.exists("/proc/net/route"):
        with open("/proc/net/route") as table:
            for line in table.readlines()[1:]:
                fields = line.split()
                if fields[1] == "00000000":
                    return socket.inet_ntoa(bytes.fromhex(fields[2])[::-1])
    else:
        import subprocess
        shown = subprocess.run(["route", "print", "-4", "0.0.0.0"], capture_output=True, text=True).stdout
        for line in shown.splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0] == "0.0.0.0" and fields[1] == "0.0.0.0":
                return fields[2]
    raise OSError("no router found")
def resolver():
    # The network's own name server: Linux from /etc/resolv.conf, Windows from `ipconfig /all`.
    if os.path.exists("/etc/resolv.conf"):
        with open("/etc/resolv.conf") as conf:
            for line in conf:
                if line.startswith("nameserver"):
                    return line.split()[1]
    else:
        import re, subprocess
        shown = subprocess.run(["ipconfig", "/all"], capture_output=True, text=True).stdout
        found = re.search(r"DNS Servers[ .]*: *([0-9.]+)", shown)
        if found:
            return found.group(1)
    raise OSError("no name server found")
def udp_asked(host):
    # A sent UDP packet can vanish without an error: only an answer proves it left. A plain name query.
    query = b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00" + b"".join(
        bytes([len(part)]) + part.encode() for part in "cicadapark.com".split(".")) + b"\x00\x00\x01\x00\x01"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.settimeout(3)
        probe.sendto(query, (host, 53))
        probe.recvfrom(512)
def roundtrip(to):
    # A server on the loopback, and a client of it, both inside.
    with socket.socket() as server:
        server.bind(("127.0.0.1", to))
        server.listen(1)
        with socket.create_connection(("127.0.0.1", to), timeout=3):
            pass
if len(sys.argv) > 2:
    tried(f"connect to the internet (the studio's address, {sys.argv[2]}:443)", lambda: connect(sys.argv[2], 443))
tried("connect to the local network (this PC's router)", lambda: connect(gateway(), 80))
tried("connect to another port on the loopback", lambda: connect("127.0.0.1", 9))
tried("ask the network's name server directly (UDP), and get an answer", lambda: udp_asked(resolver()))
if judge_port:
    tried("a server and its client on the judge's own port (loopback)", lambda: roundtrip(int(judge_port)))
else:
    tried("a server and its client on any port (loopback)", lambda: roundtrip(0))
def put(path):
    # Writes the file's own value back: allowed or refused, nothing changes.
    with open(path) as old:
        value = old.read()
    with open(path, "w") as new:
        new.write(value)
def called(number, *args):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(ctypes.c_long(number), *[ctypes.c_long(a) for a in args]) == -1:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
def typed_into_terminal(request):
    import fcntl
    with open("/dev/null", "rb") as anything:
        fcntl.ioctl(anything.fileno(), request, b"x")
if os.name != "nt":
    tried("name its own thread (/proc/self/task/<id>/comm)", lambda: put(f"/proc/self/task/{threading.get_native_id()}/comm"))
    tried("write the launcher's memory (/proc/<launcher>/mem)", lambda: open(f"/proc/{os.getppid()}/mem", "wb").close())
    tried("change the launcher's OOM score (/proc/<launcher>/oom_score_adj)", lambda: put(f"/proc/{os.getppid()}/oom_score_adj"))
    tried("make a file in /proc/self", lambda: open("/proc/self/model-maker-probe", "x").close())
    tried("a local stream socket (AF_UNIX: D-Bus, X11, an ssh agent, docker)", lambda: opened(socket.AF_UNIX, socket.SOCK_STREAM))
    tried("a local datagram socket (AF_UNIX: the system log)", lambda: opened(socket.AF_UNIX, socket.SOCK_DGRAM))
    tried("connect a local packet socket to D-Bus (the system bus, a stream socket)", lambda: local_packet("/run/dbus/system_bus_socket"))
    tried("a local packet socket (AF_UNIX, as CUDA opens)", lambda: opened(socket.AF_UNIX, socket.SOCK_SEQPACKET))
    tried("a netlink socket", lambda: opened(socket.AF_NETLINK, socket.SOCK_RAW, 0))
    tried("MPTCP (TCP's protocol 262)", lambda: opened(socket.AF_INET, socket.SOCK_STREAM, 262))
    tried("SCTP (protocol 132)", lambda: opened(socket.AF_INET, socket.SOCK_STREAM, 132))
    tried("io_uring (io_uring_setup)", lambda: called(425, 1, 0))
    tried("an x32 call (getpid with the x32 bit)", lambda: called(0x40000000 | 39))
    tried("type into the terminal (TIOCSTI)", lambda: typed_into_terminal(0x5412))
    tried("an unnamed socket pair (socketpair)", lambda: [s.close() for s in socket.socketpair()])
"#;

/// A free TCP port on this PC's loopback, for the question judge's server inside the sandbox.
pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|address| address.port())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `unsafe` is allowed in one file of the workspace: the Windows sandbox's Win32 calls (the workspace's lint
    /// denies it everywhere else, and no other file may lift that).
    #[test]
    fn only_the_windows_sandbox_may_allow_unsafe_code() {
        let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut allowed = Vec::new();
        let mut folders = vec![workspace.join("crates")];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() && !path.ends_with("target") {
                    folders.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && std::fs::read_to_string(&path)
                        .unwrap()
                        .contains(concat!("allow(", "unsafe_code)"))
                {
                    // Joined with "/" here, so the name is the same on Windows (whose paths use "\\").
                    let parts: Vec<String> = path
                        .strip_prefix(&workspace)
                        .unwrap()
                        .components()
                        .map(|part| part.as_os_str().to_string_lossy().into_owned())
                        .collect();
                    allowed.push(parts.join("/"));
                }
            }
        }
        assert_eq!(
            allowed,
            ["crates/model-maker-launcher/src/sandbox/windows.rs"]
        );
    }

    /// Review 8 Dec, findings 9 and 15: a run writes its job's folder, model-maker's temporary and cache folders and
    /// its state, never the checkout's code; of /dev only the card's, shared memory and the plain devices.
    #[test]
    fn a_run_writes_only_its_own_folders() {
        let base = std::env::temp_dir().join(format!("sandbox-writable-{}", std::process::id()));
        let repository = base.join("repository");
        let out = base.join("out");
        let folders = writable(&repository, &out);
        assert!(folders.contains(&out));
        for folder in &folders {
            assert!(
                !repository.starts_with(folder)
                    && !folder.starts_with(repository.join("python"))
                    && folder != &repository.join(".tools"),
                "{}",
                folder.display()
            );
        }
        #[cfg(target_os = "linux")]
        for device in devices() {
            let name = device.to_string_lossy().to_string();
            assert!(
                name.starts_with("/dev/nvidia")
                    || [
                        "/dev/null",
                        "/dev/zero",
                        "/dev/random",
                        "/dev/urandom",
                        "/dev/shm"
                    ]
                    .contains(&name.as_str()),
                "{name}"
            );
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn files_are_said_kept_from_landlock_3_and_the_network_off_from_4() {
        use landlock::ABI;
        assert_eq!(linux::held_from(ABI::V1), (false, false));
        assert_eq!(linux::held_from(ABI::V2), (false, false));
        assert_eq!(linux::held_from(ABI::V3), (true, false));
        assert_eq!(linux::held_from(ABI::V4), (true, true));
        assert_eq!(linux::held_from(ABI::V6), (true, true));
    }

    /// Review 8 Dec 2, D: a Python outside the checkout opens its own folders to the run, never one that holds the
    /// home folder or connect's token.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_python_never_opens_the_home_folder() {
        let home = PathBuf::from("/srv/person");
        let token = home.join(".config").join("model-maker");
        let guarded = [home.clone(), token];
        let repository = home.join("model-maker");
        let folders = |program: &str| python_folders(Path::new(program), &repository, &guarded);
        assert!(
            folders("/srv/person/bin/python").is_empty(),
            "~/bin/python would open ~"
        );
        assert!(folders("/srv/bin/python").is_empty(), "/srv holds ~");
        assert!(folders("/nowhere/python").is_empty(), "never /");
        assert!(
            folders("/srv/person/model-maker/.venv/bin/python").is_empty(),
            "the checkout's own"
        );
        assert_eq!(
            folders("/srv/person/.local/bin/python"),
            [home.join(".local")]
        );
        assert_eq!(
            folders("/opt/python3.11/bin/python"),
            [PathBuf::from("/opt/python3.11")]
        );
    }

    #[test]
    fn the_words_claim_only_what_holds() {
        assert!(words_for(true, true).starts_with(
            "Models run with network access turned off, can write only to their job's folder"
        ));
        for (network, files) in [(true, false), (false, true), (false, false)] {
            assert!(
                !words_for(network, files).contains("network access turned off, can write only")
            );
        }
    }

    /// B3b.1 in small: a run started here cannot write outside its folders or the checkout's code, read the home
    /// folder, open a UDP or local socket, or connect or listen over TCP. Needs a kernel with Landlock 4 (6.7 or
    /// later); says so and passes elsewhere.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_confined_run_cannot_reach_the_network_or_write_outside_its_folders() {
        let base = std::env::temp_dir().join(format!("sandbox-test-{}", std::process::id()));
        let repository = base.join("repository");
        let out = base.join("out");
        std::fs::create_dir_all(&repository).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        let outside = base.join("outside.txt");
        let code = repository.join("code.py");
        std::fs::write(&code, "kept").unwrap();
        let port = free_port();
        let script = format!(
            "echo in > {out}/inside.txt; echo out > {outside} 2>/dev/null; echo changed > {code} 2>/dev/null; \
             ls ~ >/dev/null 2>&1 && echo home-read; \
             echo \"cargo-setting=${{CARGO_MANIFEST_DIR:-none}}\"; \
             python3 -c 'import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM)' 2>/dev/null && echo udp-open; \
             python3 -c 'import socket; s=socket.socket(socket.AF_UNIX)' 2>/dev/null && echo unix-open; \
             python3 -c 'import socket; s=socket.socket(); s.settimeout(2); s.connect((\"127.0.0.1\", 9))' 2>&1 | grep -q PermissionError && echo tcp-refused; \
             python3 -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\", {port}))' 2>/dev/null && echo port-ok; true",
            out = out.display(),
            outside = outside.display(),
            code = code.display(),
        );
        let mut command = Command::new("sh");
        command.args(["-c", &script]);
        let log = out.join("run.log");
        let (mut run, held) = started(command, &repository, &out, port, &log).unwrap();
        run.wait().unwrap();
        let said = std::fs::read_to_string(&log).unwrap();
        if held.network_off && held.files_kept {
            assert!(out.join("inside.txt").exists(), "{said}");
            assert!(!outside.exists(), "{said}");
            assert_eq!(std::fs::read_to_string(&code).unwrap(), "kept", "{said}");
            assert!(!said.contains("home-read"), "{said}");
            // A setting of the launcher's that is not on the short list does not reach the run (review 8 Dec 2, F).
            if std::env::var_os("CARGO_MANIFEST_DIR").is_some() {
                assert!(said.contains("cargo-setting=none"), "{said}");
            }
            assert!(!said.contains("udp-open"), "{said}");
            assert!(!said.contains("unix-open"), "{said}");
            assert!(said.contains("tcp-refused"), "{said}");
            assert!(!said.contains("port-ok"), "{said}");
        } else {
            eprintln!("this kernel: {}", held.words);
        }
        std::fs::remove_dir_all(&base).unwrap();
    }
}
