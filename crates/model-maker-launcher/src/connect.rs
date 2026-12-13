//! `model-maker connect` (docs/connect.md): this PC makes the models its owner asks for on the studio page.
//!
//! It opens no port: it asks the studio for work, over HTTPS, and nothing can reach it. Pairing: the page gives a
//! code, its owner types it here (never on the command line, so it is in no shell history or process list), and the
//! studio answers with this PC's token, kept in the user's own settings (readable by its owner only). The studio sends
//! a job as an order of fixed fields; each is checked here before anything runs, and the prompt goes to model-maker
//! after `--`, so no prompt is read as an option. No code, path or address ever comes from the studio.

use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::platform::{System, Target};
use crate::sandbox::Run;

/// The studio. Another address is taken only on this PC's own loopback, for tests (`--studio`).
pub const STUDIO: &str = "https://cicadapark.com";
const WORK_PATH: &str = "/studio/v1/work";
const FORMAT: u32 = 1;
const LEASE_HEADER: &str = "X-Lease";
/// How long it waits between asks while there is nothing to make, and after the studio cannot be reached.
const IDLE: Duration = Duration::from_secs(5);
const UNREACHABLE_WAIT: Duration = Duration::from_secs(30);
/// The most of an answer it reads (an order is about 1 KB).
const MOST_ANSWER_BYTES: u64 = 64 * 1024;
const MOST_PROMPT_CHARACTERS: usize = 300;
const SIZE_M: std::ops::RangeInclusive<f64> = 0.02..=5.0;
const BEAT_SECONDS: std::ops::RangeInclusive<u64> = 1..=300;
/// The longest a run may take here before it is stopped and given back.
const MOST_RUN: Duration = Duration::from_secs(60 * 60);

/// What a model-maker job folder sends, and the name the studio knows it by. `{slug}` is the job's own name.
const SENT: [(&str, &str); 4] = [
    ("{slug}.glb", "model.glb"),
    ("{slug}.provenance.json", "provenance.json"),
    ("picture.png", "picture.png"),
    ("mask.png", "mask.png"),
];
const PASSES: &str = "passes every check";
/// A run stopped here (Ctrl+C, or the PC disconnected on the page): the studio does not count it as a broken try
/// (its returned.rs, `STOPPED_ON_PC`).
const STOPPED_HERE: &str = "stopped on this PC";

/// The studio's address: ours, or one on this PC's loopback (`http://127.0.0.1:<port>` or `http://localhost:<port>`).
pub fn studio_address(given: Option<&str>) -> Result<String, String> {
    let Some(given) = given else {
        return Ok(STUDIO.to_string());
    };
    let rest = given
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| given.strip_prefix("http://localhost:"));
    match rest {
        Some(port) if !port.is_empty() && port.len() <= 5 && port.bytes().all(|b| b.is_ascii_digit()) => {
            Ok(given.to_string())
        }
        _ => Err(format!(
            "--studio {given}: only this PC's own loopback (http://127.0.0.1:<port>) may stand in for {STUDIO}"
        )),
    }
}

/// Where this PC's token is kept: the user's own settings, outside model-maker's folder, so a sandboxed run (which
/// reads the checkout) cannot read it (review 8 Dec, finding 11). Unix: $XDG_CONFIG_HOME (else ~/.config)/
/// model-maker/connect-token; Windows: %APPDATA%\\model-maker\\connect-token.
pub fn token_file() -> PathBuf {
    let settings = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
    };
    settings
        .unwrap_or_else(|| PathBuf::from("."))
        .join("model-maker")
        .join("connect-token")
}

/// Keeps the token where only this PC's user can read it (Unix: 0600; Windows: the user's own folder's rights).
fn keep_token(file: &Path, token: &str) -> std::io::Result<()> {
    if let Some(folder) = file.parent() {
        fs::create_dir_all(folder)?;
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut out = options.open(file)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        out.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    out.write_all(token.as_bytes())
}

/// A token kept by an earlier version in `.tools/connect/token`, inside the folder a sandboxed run reads: moved to
/// `file`, and the old one removed.
fn moved_out_of(repository: &Path, file: &Path) {
    let old = repository.join(".tools").join("connect").join("token");
    if let Some(token) = kept_token(&old) {
        if kept_token(file).is_none() && keep_token(file, &token).is_err() {
            return;
        }
    }
    let _ = fs::remove_file(&old);
    let _ = fs::remove_dir(old.parent().unwrap_or(&old));
}

fn kept_token(file: &Path) -> Option<String> {
    let token = fs::read_to_string(file).ok()?.trim().to_string();
    (token.starts_with("mmpc-")
        && token.len() <= 128
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-'))
    .then_some(token)
}

/// Whether connect may take jobs with what the sandbox holds here (review 8 Dec, finding 18): where it holds fully,
/// yes; where it does not, only when told `--unsandboxed` (the line to say then), else the refusal to say.
fn takes_jobs(held: &crate::sandbox::Held, unsandboxed: bool) -> Result<Option<String>, String> {
    if held.network_off && held.files_kept {
        Ok(None)
    } else if unsandboxed {
        Ok(Some(format!(
            "model-maker connect: --unsandboxed: {}",
            held.words
        )))
    } else {
        Err(format!(
            "model-maker connect: {} So no model is made here. To make them without the sandbox, run \
             model-maker connect --unsandboxed (docs/connect.md, \"The sandbox\").",
            held.words
        ))
    }
}

/// One job, as the studio sends it.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Order {
    pub format: u32,
    pub job: String,
    pub lease: String,
    pub prompt: String,
    #[serde(default)]
    pub settings: Settings,
    pub beat_seconds: u64,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub size_m: Option<f64>,
    #[serde(default)]
    pub stands: Option<bool>,
    #[serde(default)]
    pub symmetric: Option<bool>,
}

fn is_id(text: &str) -> bool {
    text.len() == 32
        && text
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// An order read and checked: every field within its range, before anything runs.
pub fn order_of(body: &[u8]) -> Result<Order, String> {
    let order: Order = serde_json::from_slice(body).map_err(|e| format!("not an order: {e}"))?;
    let prompt_ok = !order.prompt.trim().is_empty()
        && order.prompt.chars().count() <= MOST_PROMPT_CHARACTERS
        && !order.prompt.chars().any(char::is_control);
    let size_ok = order
        .settings
        .size_m
        .is_none_or(|size| SIZE_M.contains(&size));
    if order.format != FORMAT
        || !is_id(&order.job)
        || !is_id(&order.lease)
        || !prompt_ok
        || !size_ok
        || !BEAT_SECONDS.contains(&order.beat_seconds)
    {
        return Err("an order out of range".into());
    }
    Ok(order)
}

/// model-maker's words for the order: `make`, the job's folder, `--as-typed`, the checked settings, and the prompt
/// after `--`. The studio corrects a rough line before it sends the order, so the line is made as sent, never
/// corrected a second time.
pub fn words_for(order: &Order, out: &Path) -> Vec<OsString> {
    let yes_no = |b: bool| if b { "yes" } else { "no" }.to_string();
    let mut words: Vec<String> = vec![
        "make".into(),
        "--out".into(),
        out.display().to_string(),
        "--as-typed".into(),
    ];
    if let Some(size) = order.settings.size_m {
        words.extend(["--size".into(), size.to_string()]);
    }
    if let Some(stands) = order.settings.stands {
        words.extend(["--stands".into(), yes_no(stands)]);
    }
    if let Some(symmetric) = order.settings.symmetric {
        words.extend(["--symmetric".into(), yes_no(symmetric)]);
    }
    words.extend(["--".into(), order.prompt.clone()]);
    words.into_iter().map(OsString::from).collect()
}

/// One sent file: its size and SHA-256.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Sent {
    pub bytes: u64,
    pub sha256: String,
}

/// What it reports at the end of a job.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Report {
    pub format: u32,
    pub outcome: &'static str,
    pub status: String,
    pub passed: bool,
    pub failed: Vec<String>,
    pub seconds: serde_json::Map<String, Value>,
    pub wall_seconds: f64,
    pub card: String,
    pub version: String,
    pub files: std::collections::BTreeMap<String, Sent>,
}

/// The job folder model-maker made in `out` (the one holding a job.json), and its record.
/// The most read of one file the run wrote, by its name's end: as the studio takes them (its job.rs `largest`).
fn largest(name: &str) -> u64 {
    const MIB: u64 = 1024 * 1024;
    if name.ends_with(".glb") {
        64 * MIB
    } else if name.ends_with(".png") {
        8 * MIB
    } else {
        MIB
    }
}

/// A file the run wrote, read only when it is a plain file (not a link: a link named provenance.json would send
/// any file of the user's) within its size (review 8 Dec, finding 12).
/// Linux opens it with O_NOFOLLOW, so a link put in its place after the look is not followed either (review 8 Dec 2,
/// F); the size is held to while reading.
fn read_plain(path: &Path) -> Option<Vec<u8>> {
    let meta = fs::symlink_metadata(path).ok()?;
    let name = path.file_name()?.to_string_lossy().to_string();
    let most = largest(&name);
    if !meta.file_type().is_file() || meta.len() > most {
        return None;
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(most + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 <= most).then_some(bytes)
}

/// A slug as model-maker makes them (words.slug_of): lower-case letters, digits and dashes, at most 60.
fn is_slug(slug: &str) -> bool {
    (1..=60).contains(&slug.len())
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn job_record(out: &Path) -> Option<(PathBuf, Value)> {
    fs::read_dir(out).ok()?.flatten().find_map(|entry| {
        let folder = entry.path();
        if !fs::symlink_metadata(&folder).ok()?.file_type().is_dir() {
            return None;
        }
        let record = read_plain(&folder.join("job.json"))?;
        Some((folder, serde_json::from_slice(&record).ok()?))
    })
}

/// The files to send from a finished run, and its report. `completed`: the run ended by itself (not stopped here).
pub fn finished(
    out: &Path,
    completed: bool,
    wall_seconds: f64,
    card: &str,
    version: &str,
) -> (Vec<(String, Vec<u8>)>, Report) {
    let (folder, record) = job_record(out).map_or((None, Value::Null), |(folder, record)| {
        (Some(folder), record)
    });
    let status: String = if completed {
        record["status"]
            .as_str()
            .unwrap_or("stopped before its record was written")
            .chars()
            .take(400)
            .collect()
    } else {
        STOPPED_HERE.to_string()
    };
    let slug = record["slug"]
        .as_str()
        .filter(|slug| is_slug(slug))
        .unwrap_or("");
    let mut files = Vec::new();
    if let Some(folder) = &folder {
        for (from, name) in SENT {
            if from.contains("{slug}") && slug.is_empty() {
                continue;
            }
            if let Some(bytes) = read_plain(&folder.join(from.replace("{slug}", slug))) {
                files.push((name.to_string(), bytes));
            }
        }
    }
    let has_model = files.iter().any(|(name, _)| name == "model.glb");
    // model-maker ends with 1 for a model that fails a check: made all the same, its status says which.
    let ended = status == PASSES || status.starts_with("fails:");
    let outcome = if status.starts_with("not made") {
        "not_made"
    } else if completed && has_model && ended {
        "made"
    } else if status.starts_with("fails:") && record["shape"].is_null() {
        // None of its pictures passed: model-maker ended it there, and made again it would end the same.
        "not_made"
    } else {
        "broke"
    };
    if outcome != "made" {
        files.clear();
    }
    let failed = status
        .strip_prefix("fails:")
        .map(|names| {
            names
                .split(';')
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let seconds = ["pictures", "shape", "paint", "finish"]
        .into_iter()
        .filter_map(|stage| Some((stage.to_string(), json!(record["seconds"][stage].as_f64()?))))
        .collect();
    let report = Report {
        format: FORMAT,
        outcome,
        passed: outcome == "made" && status == PASSES,
        status,
        failed,
        seconds,
        wall_seconds,
        card: card.chars().take(100).collect(),
        version: version.chars().take(100).collect(),
        files: files
            .iter()
            .map(|(name, bytes)| {
                let sha256 = crate::download::hex(&Sha256::digest(bytes));
                (
                    name.clone(),
                    Sent {
                        bytes: bytes.len() as u64,
                        sha256,
                    },
                )
            })
            .collect(),
    };
    (files, report)
}

/// The studio, as this PC talks to it.
struct Studio {
    address: String,
    agent: ureq::Agent,
}

struct Answer {
    status: u16,
    body: Vec<u8>,
}

impl Studio {
    fn new(address: &str) -> Studio {
        let tls = ureq::tls::TlsConfig::builder()
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .build();
        let agent = ureq::Agent::config_builder()
            .tls_config(tls)
            // Plain HTTP only on this PC's own loopback (`studio_address`).
            .https_only(address.starts_with("https://"))
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_global(Some(Duration::from_secs(600)))
            .build()
            .new_agent();
        Studio {
            address: address.to_string(),
            agent,
        }
    }

    fn send(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        lease: Option<&str>,
        body: &[u8],
    ) -> Result<Answer, String> {
        let url = format!("{}{WORK_PATH}/{path}", self.address);
        let mut request = ureq::http::Request::builder().method(method).uri(&url);
        if let Some(token) = token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        if let Some(lease) = lease {
            request = request.header(LEASE_HEADER, lease);
        }
        let request = request
            .header(
                "Content-Type",
                if path.contains("/files/") {
                    "application/octet-stream"
                } else {
                    "application/json"
                },
            )
            .body(body.to_vec())
            .map_err(|e| e.to_string())?;
        let mut answer = self
            .agent
            .run(request)
            .map_err(|e| format!("the studio cannot be reached ({e})"))?;
        let status = answer.status().as_u16();
        let mut bytes = Vec::new();
        answer
            .body_mut()
            .as_reader()
            .take(MOST_ANSWER_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("the studio's answer could not be read ({e})"))?;
        Ok(Answer {
            status,
            body: bytes,
        })
    }
}

/// The studio's words for a refusal, as this terminal may show them: no control or direction characters, at most
/// 200 characters (review 8 Dec, finding 14).
fn why_of(answer: &Answer) -> String {
    serde_json::from_slice::<Value>(&answer.body)
        .ok()
        .and_then(|v| v["why"].as_str().map(printable))
        .filter(|why| !why.is_empty())
        .unwrap_or_else(|| format!("the studio answered {}", answer.status))
}

fn printable(text: &str) -> String {
    text.chars()
        .filter(|c| {
            !c.is_control()
                && !matches!(u32::from(*c), 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069)
        })
        .take(200)
        .collect()
}

/// This PC's name, as the page lists it.
fn pc_name() -> String {
    let name = gethostname::gethostname()
        .to_string_lossy()
        .trim()
        .to_string();
    let name: String = name.chars().filter(|c| !c.is_control()).take(64).collect();
    if name.is_empty() {
        "my PC".into()
    } else {
        name
    }
}

/// The graphics card's name, as nvidia-smi gives it.
fn card_name() -> String {
    crate::platform::quiet(
        Command::new("nvidia-smi").args(["--query-gpu=name", "--format=csv,noheader"]),
    )
    .output()
    .ok()
    .and_then(|out| String::from_utf8(out.stdout).ok())
    .and_then(|text| text.lines().next().map(|line| line.trim().to_string()))
    .filter(|name| !name.is_empty())
    .unwrap_or_else(|| "unknown card".into())
}

/// Pairs this PC: the code typed by its owner, sent once; the token kept.
fn pair(studio: &Studio, file: &Path, input: &mut dyn BufRead) -> Result<String, String> {
    println!("To connect this PC to your account, sign in on the studio page, open \"Make models on your own PC\"");
    println!("and press \"Get a code\".");
    print!("Type the code here: ");
    let _ = std::io::stdout().flush();
    let mut code = String::new();
    input.read_line(&mut code).map_err(|e| e.to_string())?;
    let body = json!({"format": FORMAT, "code": code.trim(), "name": pc_name()}).to_string();
    let answer = studio.send("POST", "pair", None, None, body.as_bytes())?;
    if answer.status != 200 {
        return Err(why_of(&answer));
    }
    let token = serde_json::from_slice::<Value>(&answer.body)
        .ok()
        .and_then(|v| v["token"].as_str().map(str::to_string))
        .ok_or("the studio's answer had no token")?;
    keep_token(file, &token).map_err(|e| format!("{}: {e}", file.display()))?;
    println!("Connected: this PC now makes the models you ask for on the studio page with \"on my PC\" ticked.");
    Ok(token)
}

pub struct Options {
    pub studio: String,
    pub forget: bool,
    pub status: bool,
    pub out: PathBuf,
    /// Take jobs even where the sandbox does not hold (`--unsandboxed`).
    pub unsandboxed: bool,
}

/// `model-maker connect`: pairs if needed, then makes each job the studio gives it, until Ctrl+C.
pub fn connect(repository: &Path, system: System, target: &Target, options: &Options) -> i32 {
    let file = token_file();
    moved_out_of(repository, &file);
    let studio = Studio::new(&options.studio);
    if options.status {
        match kept_token(&file) {
            Some(_) => println!(
                "model-maker connect: paired with {} (its token is in {})",
                options.studio,
                file.display()
            ),
            None => {
                println!("model-maker connect: not paired; run model-maker connect to pair this PC")
            }
        }
        return 0;
    }
    if options.forget {
        if let Some(token) = kept_token(&file) {
            match studio.send("POST", "forget", Some(&token), None, b"") {
                Ok(answer) if answer.status == 200 || answer.status == 401 => {}
                Ok(answer) => {
                    eprintln!("model-maker connect: the studio said: {}", why_of(&answer))
                }
                Err(why) => eprintln!("model-maker connect: {why}; disconnect it on the page too"),
            }
        }
        let _ = fs::remove_file(&file);
        println!("model-maker connect: this PC is no longer connected");
        return 0;
    }
    // Decided once, before pairing or taking a job (review 8 Dec, finding 18): without the sandbox, only when asked.
    let python = crate::run::python(repository, target, &std::env::vars_os().collect::<Vec<_>>());
    match takes_jobs(
        &crate::sandbox::what_holds(repository, &options.out, &python),
        options.unsandboxed,
    ) {
        Ok(None) => {}
        Ok(Some(said)) => println!("{said}"),
        Err(refused) => {
            eprintln!("{refused}");
            return 2;
        }
    }
    let token = match kept_token(&file) {
        Some(token) => token,
        None => match pair(&studio, &file, &mut std::io::stdin().lock()) {
            Ok(token) => token,
            Err(why) => {
                eprintln!("model-maker connect: not connected: {why}");
                return 1;
            }
        },
    };
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        let _ = ctrlc::set_handler(move || stop.store(true, Ordering::SeqCst));
    }
    let worker = Worker {
        studio,
        token,
        repository: repository.to_path_buf(),
        system,
        target,
        out: options.out.clone(),
        card: card_name(),
        version: crate::repository::version(repository),
        stop,
        said_sandbox: AtomicBool::new(false),
        unsandboxed: options.unsandboxed,
    };
    worker.run(&file)
}

struct Worker<'a> {
    studio: Studio,
    token: String,
    repository: PathBuf,
    system: System,
    target: &'a Target,
    out: PathBuf,
    card: String,
    version: String,
    stop: Arc<AtomicBool>,
    said_sandbox: AtomicBool,
    /// `--unsandboxed`: a run whose sandbox did not fully hold may go on.
    unsandboxed: bool,
}

impl Worker<'_> {
    fn hello(&self) -> Vec<u8> {
        json!({"format": FORMAT, "card": self.card, "version": self.version})
            .to_string()
            .into_bytes()
    }

    fn run(&self, file: &Path) -> i32 {
        println!("model-maker connect: waiting for the models you ask for on the studio page (Ctrl+C to stop)");
        let mut said_unreachable = false;
        while !self.stop.load(Ordering::SeqCst) {
            let answer =
                match self
                    .studio
                    .send("POST", "take", Some(&self.token), None, &self.hello())
                {
                    Ok(answer) => answer,
                    Err(why) => {
                        if !said_unreachable {
                            eprintln!(
                                "model-maker connect: {why}; trying again every {} s",
                                UNREACHABLE_WAIT.as_secs()
                            );
                            said_unreachable = true;
                        }
                        self.wait(UNREACHABLE_WAIT);
                        continue;
                    }
                };
            said_unreachable = false;
            match answer.status {
                200 => match order_of(&answer.body) {
                    Ok(order) => self.make(&order),
                    Err(why) => {
                        eprintln!("model-maker connect: refused an order: {why}");
                        self.give_back_refused(&answer.body, &why);
                        self.wait(IDLE);
                    }
                },
                204 => self.wait(IDLE),
                401 => {
                    eprintln!("model-maker connect: this PC was disconnected on the page; run model-maker connect to pair it again");
                    let _ = fs::remove_file(file);
                    return 1;
                }
                _ => {
                    eprintln!("model-maker connect: {}", why_of(&answer));
                    self.wait(UNREACHABLE_WAIT);
                }
            }
        }
        println!("model-maker connect: stopped");
        0
    }

    /// An order refused here is reported broken at once (when its job and lease can be read), so the studio does not
    /// wait for its lease to run out; it offers it again, up to its limit.
    fn give_back_refused(&self, body: &[u8], why: &str) {
        let order: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let (Some(job), Some(lease)) = (order["job"].as_str(), order["lease"].as_str()) else {
            return;
        };
        if !is_id(job) || !is_id(lease) {
            return;
        }
        self.report_broken(job, lease, format!("refused by this PC: {why}"));
    }

    /// A job reported broken, with no files: the studio counts it as a broken try (review 8 Dec 2, B).
    fn report_broken(&self, job: &str, lease: &str, status: String) {
        let report = Report {
            format: FORMAT,
            outcome: "broke",
            status,
            passed: false,
            failed: Vec::new(),
            seconds: serde_json::Map::new(),
            wall_seconds: 0.0,
            card: self.card.clone(),
            version: self.version.clone(),
            files: std::collections::BTreeMap::new(),
        };
        let body = serde_json::to_vec(&report).expect("a report is JSON");
        let _ = self.studio.send(
            "POST",
            &format!("{job}/done"),
            Some(&self.token),
            Some(lease),
            &body,
        );
    }

    fn wait(&self, how_long: Duration) {
        let until = Instant::now() + how_long;
        while Instant::now() < until && !self.stop.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(200));
        }
    }

    /// Runs one job: model-maker in its own process group, beats while it runs, then its files and report.
    fn make(&self, order: &Order) {
        println!("model-maker connect: making \"{}\"", order.prompt);
        let out = self.out.join(&order.job);
        let _ = fs::create_dir_all(&out);
        let started = Instant::now();
        let child = match self.started(order, &out) {
            Ok(child) => Arc::new(Mutex::new(child)),
            Err(why) => {
                eprintln!("model-maker connect: {why}");
                self.report_broken(
                    &order.job,
                    &order.lease,
                    format!("could not run on this PC: {why}"),
                );
                return;
            }
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let beats_done = Arc::new(AtomicBool::new(false));
        let beats = self.beats(order, Arc::clone(&cancelled), Arc::clone(&beats_done));
        let completed = loop {
            if let Ok(Some(_)) = child.lock().map(|mut c| c.try_wait().ok().flatten()) {
                break true;
            }
            if self.stop.load(Ordering::SeqCst)
                || cancelled.load(Ordering::SeqCst)
                || started.elapsed() > MOST_RUN
            {
                stop_run(&child);
                break false;
            }
            thread::sleep(Duration::from_millis(500));
        };
        let wall = started.elapsed().as_secs_f64();
        if cancelled.load(Ordering::SeqCst) {
            beats_done.store(true, Ordering::SeqCst);
            let _ = beats.join();
            println!("model-maker connect: stopped: cancelled or disconnected on the page");
            return;
        }
        // Stopped here (Ctrl+C or too long): given back, so the studio offers it again.
        self.report(order, &out, completed, wall);
        beats_done.store(true, Ordering::SeqCst);
        let _ = beats.join();
    }

    fn started(&self, order: &Order, out: &Path) -> Result<Run, String> {
        let command = crate::run::command(
            &self.repository,
            self.system,
            self.target,
            &words_for(order, out),
        )?;
        // Its own group: Ctrl+C in this terminal reaches the launcher, which stops the run and gives it back.
        #[cfg(unix)]
        let command = {
            use std::os::unix::process::CommandExt;
            let mut command = command;
            command.process_group(0);
            command
        };
        // In the sandbox (src/sandbox/): what holds is said with the first run; its output in run.log.
        let port = crate::sandbox::free_port();
        let log = out.join("run.log");
        let (child, held) = crate::sandbox::started(command, &self.repository, out, port, &log)
            .map_err(|e| format!("could not start model-maker: {e}"))?;
        if !self.said_sandbox.swap(true, Ordering::SeqCst) {
            println!("model-maker connect: {}", held.words);
        }
        allowed_run(child, &held, self.unsandboxed)
    }

    /// Beats every `beat_seconds` on its own thread until told it is done; a 409 says the job was cancelled.
    fn beats(
        &self,
        order: &Order,
        cancelled: Arc<AtomicBool>,
        done: Arc<AtomicBool>,
    ) -> thread::JoinHandle<()> {
        let studio = Studio::new(&self.studio.address);
        let (token, job, lease) = (self.token.clone(), order.job.clone(), order.lease.clone());
        let every = Duration::from_secs(order.beat_seconds);
        thread::spawn(move || {
            let mut last = Instant::now();
            while !done.load(Ordering::SeqCst) {
                if last.elapsed() >= every {
                    last = Instant::now();
                    if let Ok(answer) = studio.send(
                        "POST",
                        &format!("{job}/beat"),
                        Some(&token),
                        Some(&lease),
                        b"",
                    ) {
                        // 409: cancelled on the page; 401: this PC was disconnected there. Either way the run stops
                        // now, and the next ask says which.
                        if answer.status == 409 || answer.status == 401 {
                            cancelled.store(true, Ordering::SeqCst);
                        }
                    }
                }
                thread::sleep(Duration::from_millis(200));
            }
        })
    }

    fn report(&self, order: &Order, out: &Path, completed: bool, wall: f64) {
        let (files, report) = finished(out, completed, wall, &self.card, &self.version);
        for (name, bytes) in &files {
            let path = format!("{}/files/{name}", order.job);
            match self
                .studio
                .send("PUT", &path, Some(&self.token), Some(&order.lease), bytes)
            {
                Ok(answer) if answer.status == 200 => {}
                Ok(answer) => {
                    eprintln!("model-maker connect: {name} not taken: {}", why_of(&answer));
                    return;
                }
                Err(why) => {
                    eprintln!("model-maker connect: {name} not sent: {why}");
                    return;
                }
            }
        }
        let body = serde_json::to_vec(&report).expect("a report is JSON");
        match self.studio.send(
            "POST",
            &format!("{}/done", order.job),
            Some(&self.token),
            Some(&order.lease),
            &body,
        ) {
            Ok(answer) if answer.status == 200 => {
                println!("model-maker connect: sent: {}", report.status)
            }
            Ok(answer) => eprintln!(
                "model-maker connect: the report was refused: {}",
                why_of(&answer)
            ),
            Err(why) => eprintln!("model-maker connect: the report was not sent: {why}"),
        }
    }
}

/// A run started for a job, checked against what its own sandbox held (review 8 Dec 2, B: what held at connect's
/// start may not hold for each run): where the rules did not fully apply and `--unsandboxed` was not given, it is
/// stopped at once and the job is broken.
fn allowed_run(run: Run, held: &crate::sandbox::Held, unsandboxed: bool) -> Result<Run, String> {
    if takes_jobs(held, unsandboxed).is_ok() {
        return Ok(run);
    }
    stop_run(&Mutex::new(run));
    Err(format!(
        "the sandbox did not hold for this run ({}); it was stopped",
        held.words
    ))
}

/// Stops a run and whatever it started (its process group on Unix, its tree on Windows).
fn stop_run(child: &Mutex<Run>) {
    let Ok(mut child) = child.lock() else { return };
    let id = child.id().to_string();
    #[cfg(unix)]
    let _ = Command::new("kill")
        .args(["-TERM", "--", &format!("-{id}")])
        .status();
    #[cfg(windows)]
    let _ =
        crate::platform::quiet(Command::new("taskkill").args(["/T", "/F", "/PID", &id])).status();
    for _ in 0..50 {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order_json(prompt: &str, extra: &str) -> Vec<u8> {
        format!(
            r#"{{"format": 1, "job": "{0}", "lease": "{0}", "prompt": {1}, "settings": {{"size_m": 0.5{2}}}, "beat_seconds": 20}}"#,
            "a".repeat(32),
            serde_json::to_string(prompt).unwrap(),
            extra
        )
        .into_bytes()
    }

    #[test]
    fn only_this_pcs_loopback_may_stand_in_for_the_studio() {
        assert_eq!(studio_address(None).unwrap(), STUDIO);
        assert!(studio_address(Some("http://127.0.0.1:18451")).is_ok());
        assert!(studio_address(Some("http://localhost:8080")).is_ok());
        for bad in [
            "https://example.org",
            "http://example.org",
            "http://127.0.0.1:80/x",
            "http://127.0.0.1.evil:1",
            "http://127.0.0.1:",
        ] {
            assert!(studio_address(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn an_order_out_of_range_or_with_an_unknown_field_is_refused_before_anything_runs() {
        assert!(order_of(&order_json("a chair", "")).is_ok());
        assert!(
            order_of(&order_json("a chair", r#", "command": "rm""#)).is_err(),
            "an unknown field"
        );
        assert!(order_of(&order_json("", "")).is_err());
        assert!(order_of(&order_json(&"a".repeat(301), "")).is_err());
        assert!(order_of(&order_json("a chair\nrm -rf", "")).is_err());
        let bad_job = String::from_utf8(order_json("a chair", ""))
            .unwrap()
            .replacen(&"a".repeat(32), "../../x", 1);
        assert!(order_of(bad_job.as_bytes()).is_err());
    }

    #[test]
    fn a_prompt_that_looks_like_an_option_is_made_as_text() {
        let order = order_of(&order_json("--out /etc", r#", "stands": false"#)).unwrap();
        let words: Vec<String> = words_for(&order, Path::new("/w/j"))
            .into_iter()
            .map(|w| w.into_string().unwrap())
            .collect();
        let dashes = words.iter().position(|w| w == "--").unwrap();
        assert_eq!(&words[dashes + 1..], ["--out /etc"]);
        assert_eq!(&words[..3], ["make", "--out", "/w/j"]);
        assert!(words.windows(2).any(|pair| pair == ["--stands", "no"]));
    }

    #[test]
    fn a_studio_line_is_made_as_sent_never_corrected_again() {
        let order = order_of(&order_json("a sowrd", "")).unwrap();
        let words: Vec<String> = words_for(&order, Path::new("/w/j"))
            .into_iter()
            .map(|w| w.into_string().unwrap())
            .collect();
        let dashes = words.iter().position(|w| w == "--").unwrap();
        assert!(words[..dashes].contains(&"--as-typed".to_string()));
        assert_eq!(&words[dashes + 1..], ["a sowrd"]);
    }

    #[test]
    fn the_token_file_is_its_owners_alone() {
        let folder = std::env::temp_dir().join(format!("connect-token-{}", std::process::id()));
        let file = folder.join("token");
        keep_token(&file, "mmpc-abc").unwrap();
        assert_eq!(kept_token(&file).as_deref(), Some("mmpc-abc"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&file).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        fs::write(&file, "not a token").unwrap();
        assert_eq!(kept_token(&file), None);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_finished_run_sends_its_files_under_the_studios_names_and_says_how_it_ended() {
        let out = std::env::temp_dir().join(format!("connect-finished-{}", std::process::id()));
        let job = out.join("chair-1234");
        fs::create_dir_all(&job).unwrap();
        fs::write(job.join("job.json"), r#"{"status": "fails: one piece; stands", "slug": "chair", "shape": {}, "seconds": {"pictures": 30.5}}"#).unwrap();
        for name in [
            "chair.glb",
            "chair.provenance.json",
            "picture.png",
            "mask.png",
        ] {
            fs::write(job.join(name), name).unwrap();
        }
        let (files, report) = finished(&out, true, 99.0, "card", "v");
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            ["model.glb", "provenance.json", "picture.png", "mask.png"]
        );
        assert_eq!((report.outcome, report.passed), ("made", false));
        assert_eq!(report.failed, ["one piece", "stands"]);
        assert_eq!(report.files["model.glb"].bytes, 9);
        assert_eq!(report.seconds["pictures"], json!(30.5));
        let (files, report) = finished(&out, false, 1.0, "card", "v");
        assert!(files.is_empty());
        assert_eq!(
            (report.outcome, report.status.as_str()),
            ("broke", STOPPED_HERE)
        );
        fs::remove_dir_all(&out).unwrap();
    }

    /// Review 8 Dec, finding 12: a run's files are sent only as plain files within their size, under a slug of its
    /// own shape; a link or a slug that walks out of the job's folder sends nothing of the user's.
    #[cfg(unix)]
    #[test]
    fn a_run_cannot_send_a_file_through_a_link_or_its_slug() {
        let out = std::env::temp_dir().join(format!("connect-links-{}", std::process::id()));
        let job = out.join("chair-1234");
        fs::create_dir_all(&job).unwrap();
        let secret = out.join("secret.json");
        fs::write(&secret, "{}").unwrap();
        fs::write(
            job.join("job.json"),
            r#"{"status": "passes every check", "slug": "chair", "shape": {}}"#,
        )
        .unwrap();
        fs::write(job.join("chair.glb"), "glTF").unwrap();
        std::os::unix::fs::symlink(&secret, job.join("chair.provenance.json")).unwrap();
        fs::write(job.join("picture.png"), vec![0u8; 8 * 1024 * 1024 + 1]).unwrap();
        let (files, _) = finished(&out, true, 1.0, "card", "v");
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["model.glb"]);
        fs::write(
            job.join("job.json"),
            r#"{"status": "passes every check", "slug": "../secret", "shape": {}}"#,
        )
        .unwrap();
        let (files, report) = finished(&out, true, 1.0, "card", "v");
        assert!(files.is_empty());
        assert_eq!(report.outcome, "broke");
        assert!(is_slug("a-chair-2") && !is_slug("A") && !is_slug("") && !is_slug(&"a".repeat(61)));
        fs::remove_dir_all(&out).unwrap();
    }

    /// Review 8 Dec, finding 18: where the sandbox does not hold fully, no job is taken unless `--unsandboxed` is
    /// given, and then the start line says what does not hold; where it holds, jobs are taken either way.
    #[test]
    fn without_the_full_sandbox_jobs_are_taken_only_when_told_unsandboxed() {
        use crate::sandbox::{words_for, Held};
        let held = |network_off, files_kept| Held {
            network_off,
            files_kept,
            words: words_for(network_off, files_kept),
        };
        for (network_off, files_kept) in [(false, false), (true, false), (false, true)] {
            let partly = held(network_off, files_kept);
            let refused = takes_jobs(&partly, false).unwrap_err();
            assert!(refused.contains("no model is made here"), "{refused}");
            assert!(refused.contains("--unsandboxed"), "{refused}");
            let said = takes_jobs(&partly, true).unwrap().unwrap();
            assert!(said.contains(&partly.words), "{said}");
        }
        assert_eq!(takes_jobs(&held(true, true), false), Ok(None));
        assert_eq!(takes_jobs(&held(true, true), true), Ok(None));
    }

    /// Review 8 Dec 2, B: a run whose own sandbox did not fully hold is stopped at once unless `--unsandboxed`.
    #[cfg(unix)]
    #[test]
    fn a_run_whose_sandbox_did_not_hold_is_stopped() {
        use crate::sandbox::{words_for, Held};
        use std::os::unix::process::CommandExt;
        let started = || {
            let mut command = Command::new("sleep");
            command.arg("30").process_group(0);
            Run::Plain(command.spawn().unwrap())
        };
        let partly = Held {
            network_off: true,
            files_kept: false,
            words: words_for(true, false),
        };
        let pid = started();
        let id = pid.id();
        let Err(why) = allowed_run(pid, &partly, false) else {
            panic!("a run whose sandbox did not hold went on");
        };
        assert!(why.contains("did not hold"), "{why}");
        let alive = Command::new("kill")
            .args(["-0", &id.to_string()])
            .status()
            .unwrap()
            .success();
        assert!(!alive, "the run was not stopped");
        let Ok(mut kept) = allowed_run(started(), &partly, true) else {
            panic!("--unsandboxed: the run should go on");
        };
        assert!(matches!(kept.try_wait(), Ok(None)));
        let _ = kept.kill();
        let _ = kept.wait();
        let full = Held {
            network_off: true,
            files_kept: true,
            words: words_for(true, true),
        };
        let Ok(mut kept) = allowed_run(started(), &full, false) else {
            panic!("the sandbox held: the run should go on");
        };
        assert!(matches!(kept.try_wait(), Ok(None)));
        let _ = kept.kill();
        let _ = kept.wait();
    }

    /// Review 8 Dec, finding 14: the studio's words reach the terminal without control or direction characters, at
    /// most 200 characters.
    #[test]
    fn the_studios_words_are_shown_without_terminal_controls() {
        let answer = Answer {
            status: 409,
            body: format!(
                r#"{{"why": "busy\u001b[2J\u202eevil\r\n{}"}}"#,
                "x".repeat(300)
            )
            .into_bytes(),
        };
        let why = why_of(&answer);
        assert!(why.starts_with("busy[2Jevil"), "{why}");
        assert_eq!(why.chars().count(), 200);
        assert!(why.chars().all(|c| !c.is_control() && c != '\u{202e}'));
        let empty = Answer {
            status: 500,
            body: br#"{"why": "\u0007"}"#.to_vec(),
        };
        assert_eq!(why_of(&empty), "the studio answered 500");
    }
}
