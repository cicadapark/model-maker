//! Windows: a run in an AppContainer with no capabilities (docs/connect.md, "The sandbox"). No admin is needed. With
//! no capability it has no internet and no local network; it can read what Windows lets every app container read
//! (the system's own files) and what model-maker's folders are given to its SID; it can write only there.
//! Those rights are given for one run and taken back when it ends (`Grants`), so nothing stays on the folders.
//! Where the container could not work (models on a network drive, a program the run needs where no app container
//! may read it) `refusal` says why, and the run goes without it, saying so.
//!
//! The one file of the workspace allowed `unsafe` (the lint test in src/sandbox/mod.rs holds every other file to
//! none): std cannot start a process with a security-capabilities attribute, so this calls Win32 itself through
//! windows-sys. Each `unsafe` block says why it is sound; every handle, SID, ACL and attribute list is freed on every
//! path by a guard that owns it.
#![allow(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::{null, null_mut};

use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, LocalFree, SetHandleInformation, ERROR_SUCCESS, HANDLE,
    HANDLE_FLAG_INHERIT, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::Authorization::{
    GetNamedSecurityInfoW, SetEntriesInAclW, SetNamedSecurityInfoW, ACCESS_MODE, EXPLICIT_ACCESS_W,
    GRANT_ACCESS, REVOKE_ACCESS, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_IS_WELL_KNOWN_GROUP,
    TRUSTEE_W,
};
use windows_sys::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows_sys::Win32::Security::{
    FreeSid, ACL, DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SECURITY_CAPABILITIES,
    SUB_CONTAINERS_AND_OBJECTS_INHERIT,
};
use windows_sys::Win32::Storage::FileSystem::{
    GetDriveTypeW, DELETE, FILE_GENERIC_EXECUTE, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
};
use windows_sys::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess,
    InitializeProcThreadAttributeList, TerminateProcess, UpdateProcThreadAttribute,
    WaitForSingleObject, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT, INFINITE, LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
    STARTF_USESTDHANDLES, STARTUPINFOEXW,
};

/// The container's name: one for model-maker on this PC (its profile is made once, then found).
const CONTAINER: &str = "model-maker.sandbox";
/// HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS): the profile was made before.
const ALREADY_EXISTS: i32 = 0x800700B7_u32 as i32;

/// GetDriveTypeW's answer for a network drive (DRIVE_REMOTE; named here rather than taking a whole feature for it).
const DRIVE_REMOTE: u32 = 4;

fn wide(text: &OsStr) -> Vec<u16> {
    text.encode_wide().chain(std::iter::once(0)).collect()
}

fn last_error(doing: &str) -> io::Error {
    // SAFETY: GetLastError reads this thread's last error code; it has no preconditions.
    let code = unsafe { GetLastError() };
    io::Error::new(
        io::Error::from_raw_os_error(code as i32).kind(),
        format!("{doing}: Windows error {code}"),
    )
}

/// The container's SID, freed when dropped.
struct ContainerSid(PSID);

impl ContainerSid {
    fn get() -> io::Result<ContainerSid> {
        let name = wide(OsStr::new(CONTAINER));
        let display = wide(OsStr::new("model-maker's models"));
        let mut sid: PSID = null_mut();
        // SAFETY: the strings are NUL-terminated and live past the call; no capabilities are passed (null, 0);
        // `sid` is a valid place for the out pointer, which is ours to free with FreeSid.
        let made = unsafe {
            CreateAppContainerProfile(
                name.as_ptr(),
                display.as_ptr(),
                display.as_ptr(),
                null(),
                0,
                &mut sid,
            )
        };
        if made == ALREADY_EXISTS {
            // SAFETY: as above; the name is NUL-terminated, `sid` a valid out pointer freed with FreeSid.
            let derived =
                unsafe { DeriveAppContainerSidFromAppContainerName(name.as_ptr(), &mut sid) };
            if derived < 0 {
                return Err(io::Error::other(format!(
                    "the container's SID: HRESULT {derived:#x}"
                )));
            }
        } else if made < 0 {
            return Err(io::Error::other(format!(
                "the container's profile: HRESULT {made:#x}"
            )));
        }
        Ok(ContainerSid(sid))
    }
}

impl Drop for ContainerSid {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the SID came from CreateAppContainerProfile or DeriveAppContainerSidFromAppContainerName,
            // whose documentation says to free it with FreeSid; it is freed once.
            unsafe { FreeSid(self.0) };
        }
    }
}

/// Memory Windows gave with LocalAlloc (a security descriptor, an ACL), freed when dropped.
struct Local(*mut core::ffi::c_void);

impl Drop for Local {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the pointer came from a Windows call documented to allocate with LocalAlloc; freed once.
            unsafe { LocalFree(self.0) };
        }
    }
}

/// Gives the container's SID `rights` on `folder` and everything in it (inherited), keeping every entry it had
/// (GRANT_ACCESS), or takes every right of that SID there away again (REVOKE_ACCESS). One entry is set on the folder;
/// Windows passes it on to what is inside.
fn set_rights(sid: &ContainerSid, folder: &Path, rights: u32, mode: ACCESS_MODE) -> io::Result<()> {
    let name = wide(folder.as_os_str());
    let mut old_dacl: *mut ACL = null_mut();
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    // SAFETY: `name` is NUL-terminated; the out pointers are valid. The DACL points into `descriptor`, which is
    // freed (by the guard below) only after the DACL's last use.
    let read = unsafe {
        GetNamedSecurityInfoW(
            name.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            &mut old_dacl,
            null_mut(),
            &mut descriptor,
        )
    };
    let _descriptor = Local(descriptor);
    if read != ERROR_SUCCESS {
        return Err(io::Error::other(format!(
            "{}: its rights could not be read ({read})",
            folder.display()
        )));
    }
    let entry = EXPLICIT_ACCESS_W {
        grfAccessPermissions: rights,
        grfAccessMode: mode,
        grfInheritance: SUB_CONTAINERS_AND_OBJECTS_INHERIT,
        Trustee: TRUSTEE_W {
            pMultipleTrustee: null_mut(),
            MultipleTrusteeOperation: 0,
            TrusteeForm: TRUSTEE_IS_SID,
            TrusteeType: TRUSTEE_IS_WELL_KNOWN_GROUP,
            ptstrName: sid.0.cast(),
        },
    };
    let mut new_dacl: *mut ACL = null_mut();
    // SAFETY: one entry, valid for the call; `old_dacl` is the folder's (or null), alive in `descriptor`; the new
    // ACL is allocated by Windows with LocalAlloc and freed by the guard.
    let merged = unsafe { SetEntriesInAclW(1, &entry, old_dacl, &mut new_dacl) };
    let _new = Local(new_dacl.cast());
    if merged != ERROR_SUCCESS {
        return Err(io::Error::other(format!(
            "{}: its rights could not be made ({merged})",
            folder.display()
        )));
    }
    // SAFETY: `name` is NUL-terminated; `new_dacl` is a valid ACL from SetEntriesInAclW; nothing else is changed.
    let written = unsafe {
        SetNamedSecurityInfoW(
            name.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            new_dacl,
            null(),
        )
    };
    if written != ERROR_SUCCESS {
        return Err(io::Error::other(format!(
            "{}: its rights could not be set ({written})",
            folder.display()
        )));
    }
    Ok(())
}

/// The rights given to the container for one run, taken back when dropped: when the run has ended, when starting it
/// failed, and on a panic. (A launcher killed outright leaves them; the next run on the same folders takes them back.)
struct Grants {
    sid: ContainerSid,
    folders: Vec<PathBuf>,
}

impl Grants {
    fn give(&mut self, folder: &Path, rights: u32) -> io::Result<()> {
        // Listed first: a grant that failed halfway is taken back too.
        self.folders.push(folder.to_path_buf());
        set_rights(&self.sid, folder, rights, GRANT_ACCESS)
    }
}

impl Drop for Grants {
    fn drop(&mut self) {
        for folder in self.folders.iter().rev() {
            if let Err(error) = set_rights(&self.sid, folder, 0, REVOKE_ACCESS) {
                eprintln!("model-maker: the sandbox's rights could not be taken back: {error}");
            }
        }
    }
}

/// Whether `path` is on a network drive (a share, or a drive letter mapped to one).
fn on_network(path: &Path) -> bool {
    use std::path::{Component, Prefix};
    match path.components().next() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::UNC(..) | Prefix::VerbatimUNC(..) => true,
            Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => {
                let root = wide(OsStr::new(&format!("{}:\\", letter as char)));
                // SAFETY: `root` is a NUL-terminated path; the call only reads it.
                unsafe { GetDriveTypeW(root.as_ptr()) == DRIVE_REMOTE }
            }
            _ => false,
        },
        _ => false,
    }
}

/// The first `program` on the PATH, as Python's shutil.which finds it.
fn on_path(program: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|folder| folder.join(program))
        .find(|candidate| candidate.is_file())
}

/// `path` as Windows compares paths: made whole where it exists, without the `\\?\` lead, `\` between parts,
/// lower case, no trailing `\`.
fn compared(path: &Path) -> String {
    let whole = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = whole.to_string_lossy().replace('/', "\\");
    let text = text.strip_prefix(r"\\?\").unwrap_or(&text);
    text.trim_end_matches('\\').to_lowercase()
}

/// Whether `path` is `folder` or inside it, compared as Windows does: without case (review 8 Dec, finding 17).
fn under(path: &Path, folder: &Path) -> bool {
    let (path, folder) = (compared(path), compared(folder));
    path == folder || path.starts_with(&format!("{folder}\\"))
}

/// Folders every app container may read: Windows' own and the program folders (their rights say so).
fn readable_by_containers(path: &Path) -> bool {
    [
        "SystemRoot",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
    ]
    .iter()
    .filter_map(std::env::var_os)
    .any(|folder| under(path, Path::new(&folder)))
}

/// Why the container cannot be used for this run, in words for the start line; None when it can.
pub fn refusal(repository: &Path, folders: &[PathBuf]) -> Option<String> {
    if let Some(folder) = std::iter::once(repository)
        .chain(folders.iter().map(PathBuf::as_path))
        .find(|f| on_network(f))
    {
        return Some(format!(
            "model-maker's files are on a network drive ({}), which a sandboxed run cannot reach",
            folder.display()
        ));
    }
    for (program, name) in [("git.exe", "git"), ("tesseract.exe", "tesseract")] {
        if let Some(found) = on_path(program) {
            if !under(&found, repository) && !readable_by_containers(&found) {
                return Some(format!(
                    "{name} is installed where a sandboxed run cannot read it ({}; installed for all users under \
                     Program Files it can)",
                    found.display()
                ));
            }
        }
    }
    None
}

/// An attribute list for CreateProcessW, deleted when dropped.
struct Attributes {
    /// In machine words, so the list Windows writes into it is aligned (review 8 Dec, finding 20).
    buffer: Vec<usize>,
}

impl Attributes {
    fn new(count: u32) -> io::Result<Attributes> {
        let mut size = 0usize;
        // SAFETY: the documented size query: a null list and a valid place for the size; it fails by design.
        unsafe { InitializeProcThreadAttributeList(null_mut(), count, 0, &mut size) };
        let mut buffer = vec![0usize; size.div_ceil(std::mem::size_of::<usize>())];
        // SAFETY: `buffer` is at least `size` bytes, as Windows asked for, aligned to a machine word, and lives as
        // long as the list (it is the list).
        if unsafe {
            InitializeProcThreadAttributeList(buffer.as_mut_ptr().cast(), count, 0, &mut size)
        } == 0
        {
            return Err(last_error("the start's attribute list"));
        }
        Ok(Attributes { buffer })
    }

    fn list(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.buffer.as_mut_ptr().cast()
    }

    /// Adds one attribute; `value` must live until the process is started.
    fn set<T>(&mut self, attribute: usize, value: *const T, size: usize) -> io::Result<()> {
        // SAFETY: the list was initialized for this count; `value` points to `size` bytes that the caller keeps
        // alive until CreateProcessW has returned.
        let done = unsafe {
            UpdateProcThreadAttribute(
                self.list(),
                0,
                attribute,
                value.cast(),
                size,
                null_mut(),
                null(),
            )
        };
        if done == 0 {
            return Err(last_error("the start's attribute"));
        }
        Ok(())
    }
}

impl Drop for Attributes {
    fn drop(&mut self) {
        // SAFETY: the list was initialized by InitializeProcThreadAttributeList; deleted once, before its buffer.
        unsafe { DeleteProcThreadAttributeList(self.list()) };
    }
}

/// A process running in the container.
pub struct Contained {
    process: HANDLE,
    id: u32,
    /// Dropped after the handle is closed (fields drop in order): the rights go when the run is let go of.
    _grants: Grants,
}

// SAFETY: a process handle may be used from any thread; it is only waited on, read and closed. The container's SID
// in `_grants` is only read (to take the rights back) and freed once, on whichever thread drops this.
unsafe impl Send for Contained {}

impl Contained {
    pub fn id(&self) -> u32 {
        self.id
    }

    fn exit_code(&self) -> io::Result<i32> {
        let mut code = 0u32;
        // SAFETY: `process` is our open handle; `code` a valid out place.
        if unsafe { GetExitCodeProcess(self.process, &mut code) } == 0 {
            return Err(last_error("its exit code"));
        }
        Ok(code as i32)
    }

    pub fn try_wait(&mut self) -> io::Result<Option<i32>> {
        // SAFETY: `process` is our open handle; waiting 0 ms only asks whether it has ended.
        match unsafe { WaitForSingleObject(self.process, 0) } {
            WAIT_OBJECT_0 => self.exit_code().map(Some),
            WAIT_TIMEOUT => Ok(None),
            _ => Err(last_error("its state")),
        }
    }

    pub fn wait(&mut self) -> io::Result<i32> {
        // SAFETY: `process` is our open handle.
        if unsafe { WaitForSingleObject(self.process, INFINITE) } != WAIT_OBJECT_0 {
            return Err(last_error("waiting for it"));
        }
        self.exit_code()
    }

    pub fn kill(&mut self) -> io::Result<()> {
        // SAFETY: `process` is our open handle, opened with every right by CreateProcessW.
        if unsafe { TerminateProcess(self.process, 1) } == 0 {
            return Err(last_error("stopping it"));
        }
        Ok(())
    }
}

impl Drop for Contained {
    fn drop(&mut self) {
        // SAFETY: our own handle from CreateProcessW, closed once.
        unsafe { CloseHandle(self.process) };
    }
}

/// One argument as the C runtime reads it back (backslashes before a quote doubled, the whole quoted when needed).
fn quoted(argument: &OsStr) -> Vec<u16> {
    let text: Vec<u16> = argument.encode_wide().collect();
    let needs = text.is_empty()
        || text
            .iter()
            .any(|&c| c == b' ' as u16 || c == b'\t' as u16 || c == b'"' as u16);
    if !needs {
        return text;
    }
    let mut out = vec![b'"' as u16];
    let mut backslashes = 0;
    for &c in &text {
        if c == b'\\' as u16 {
            backslashes += 1;
            continue;
        }
        let doubled = if c == b'"' as u16 {
            2 * backslashes + 1
        } else {
            backslashes
        };
        out.extend(std::iter::repeat_n(b'\\' as u16, doubled));
        out.push(c);
        backslashes = 0;
    }
    out.extend(std::iter::repeat_n(b'\\' as u16, 2 * backslashes));
    out.push(b'"' as u16);
    out
}

/// The command line: the program, then each argument, quoted.
fn command_line(command: &Command) -> Vec<u16> {
    let mut line = quoted(command.get_program());
    for argument in command.get_args() {
        line.push(b' ' as u16);
        line.extend(quoted(argument));
    }
    line.push(0);
    line
}

/// The environment block: this process's, with the command's own settings and removals, sorted as Windows wants.
/// The launcher's settings a run in the container is given (review 8 Dec, finding 21: not the whole environment, which
/// may hold tokens): Windows' own, and those model-maker and its libraries read.
const PASSED_ON: [&str; 22] = [
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "OS",
    "USERNAME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "TESSDATA_PREFIX",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_OFFLINE",
];
const PASSED_ON_PREFIXES: [&str; 6] = [
    "MODEL_MAKER_",
    "CUDA_",
    "NVIDIA_",
    "OMP_",
    "MKL_",
    "PYTORCH_",
];

fn environment(command: &Command) -> Vec<u16> {
    let mut variables: std::collections::BTreeMap<String, (OsString, OsString)> =
        std::env::vars_os()
            .map(|(name, value)| (name.to_string_lossy().to_uppercase(), (name, value)))
            .filter(|(key, _)| {
                PASSED_ON.contains(&key.as_str())
                    || PASSED_ON_PREFIXES
                        .iter()
                        .any(|prefix| key.starts_with(prefix))
            })
            .collect();
    for (name, value) in command.get_envs() {
        let key = name.to_string_lossy().to_uppercase();
        match value {
            Some(value) => variables.insert(key, (name.to_os_string(), value.to_os_string())),
            None => variables.remove(&key),
        };
    }
    let mut block = Vec::new();
    for (name, value) in variables.values() {
        block.extend(name.encode_wide());
        block.push(b'=' as u16);
        block.extend(value.encode_wide());
        block.push(0);
    }
    block.push(0);
    block
}

/// Starts `command` in the container: `writable` (model-maker's folders and the job's) and `readable` (the models
/// and sources set elsewhere) given to it for this run, its output in `log`.
pub fn spawned(
    command: &Command,
    writable: &[PathBuf],
    readable: &[PathBuf],
    log: &Path,
) -> io::Result<Contained> {
    let mut grants = Grants {
        sid: ContainerSid::get()?,
        folders: Vec::new(),
    };
    // Read only: the checkout, the models and sources set elsewhere, and Python from wherever MODEL_MAKER_PYTHON
    // points; not where every container reads already (a grant there fails: review 8 Dec, finding 19).
    let program_folder = Path::new(command.get_program())
        .parent()
        .map(Path::to_path_buf);
    let mut given: Vec<PathBuf> = Vec::new();
    for folder in readable.iter().chain(program_folder.iter()) {
        if folder.is_dir()
            && !readable_by_containers(folder)
            && !given.iter().any(|g| under(folder, g))
        {
            grants.give(folder, FILE_GENERIC_READ | FILE_GENERIC_EXECUTE)?;
            given.push(folder.clone());
        }
    }
    // Written: no right to change the folders' rights or owner (review 8 Dec, finding 16).
    for folder in writable {
        std::fs::create_dir_all(folder)?;
        grants.give(
            folder,
            FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE | DELETE,
        )?;
    }
    let output = std::fs::File::create(log)?;
    let handle = output.as_raw_handle() as HANDLE;
    // SAFETY: `handle` is the open log file's; marking it inheritable lets the attribute list name it.
    if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) } == 0 {
        return Err(last_error("the log's handle"));
    }
    let capabilities = SECURITY_CAPABILITIES {
        AppContainerSid: grants.sid.0,
        Capabilities: null_mut(),
        CapabilityCount: 0,
        Reserved: 0,
    };
    let handles = [handle];
    let mut attributes = Attributes::new(2)?;
    attributes.set(
        PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES as usize,
        &capabilities,
        std::mem::size_of::<SECURITY_CAPABILITIES>(),
    )?;
    // Only the log is inherited, never another handle of the launcher's.
    attributes.set(
        PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
        handles.as_ptr(),
        std::mem::size_of_val(&handles),
    )?;
    // SAFETY: STARTUPINFOEXW is plain data; all zero is its documented empty state before the fields below.
    let mut start: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
    start.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    start.StartupInfo.hStdOutput = handle;
    start.StartupInfo.hStdError = handle;
    start.StartupInfo.hStdInput = null_mut();
    start.lpAttributeList = attributes.list();
    let program = wide(command.get_program());
    let mut line = command_line(command);
    let mut block = environment(command);
    let folder = command.get_current_dir().map(|d| wide(d.as_os_str()));
    // SAFETY: PROCESS_INFORMATION is plain data, filled by CreateProcessW.
    let mut started: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: every string is NUL-terminated and lives past the call (the command line is writable, as CreateProcessW
    // requires); the environment block is double-NUL-terminated UTF-16 (CREATE_UNICODE_ENVIRONMENT); the attribute
    // list, the capabilities and the handle list it points to are alive until the call returns.
    let created = unsafe {
        CreateProcessW(
            program.as_ptr(),
            line.as_mut_ptr(),
            null(),
            null(),
            1,
            EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
            block.as_mut_ptr().cast(),
            folder.as_ref().map_or(null(), |f| f.as_ptr()),
            &start.StartupInfo,
            &mut started,
        )
    };
    if created == 0 {
        return Err(last_error("starting model-maker in its container"));
    }
    // SAFETY: the thread's handle is ours and not needed; closed once. The process's is kept in `Contained`.
    unsafe { CloseHandle(started.hThread) };
    Ok(Contained {
        process: started.hProcess,
        id: started.dwProcessId,
        _grants: grants,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_quoted_as_the_c_runtime_reads_them() {
        let text = |a: &str| String::from_utf16(&quoted(OsStr::new(a))).unwrap();
        assert_eq!(text("plain"), "plain");
        assert_eq!(text("a chair"), "\"a chair\"");
        assert_eq!(text(""), "\"\"");
        assert_eq!(text(r#"say "hi""#), r#""say \"hi\"""#);
        assert_eq!(text(r"C:\a b\"), r#""C:\a b\\""#);
    }
}
