//! `model-maker`: the launcher's own commands (check, setup); every other word goes to the Python side (src/run.rs).

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use model_maker_launcher::{check, connect, platform, repository, run, sandbox, setup};

#[derive(Parser)]
#[command(
    name = "model-maker",
    about = "Make a checked 3-D object from a prompt: set this PC up, check it, run it.",
    after_help = "Every other command (make, batch, finish, repair-texture, inspect, words, ...) is model-maker's \
                  own: `model-maker make --help` shows its options.",
    disable_version_flag = true,
    allow_external_subcommands = true
)]
struct Arguments {
    /// The launcher's version, the repository's version and the lock it installs here.
    #[arg(long)]
    version: bool,
    #[command(subcommand)]
    command: Option<Step>,
}

#[derive(Args)]
struct Where {
    /// Another of this system's locks (e.g. linux-x86_64-cpu for a PC without a card).
    #[arg(long)]
    lock: Option<String>,
    /// The models' folder (default MODEL_MAKER_MODELS, else models/ in the repository).
    #[arg(long)]
    models: Option<PathBuf>,
    /// The view painter's code (default MODEL_MAKER_SOURCES, else sources/ in the repository).
    #[arg(long)]
    sources: Option<PathBuf>,
    /// For tests on a PC without a card: do not require one.
    #[arg(long)]
    processor_only: bool,
}

#[derive(Subcommand)]
enum Step {
    /// Check this PC against what model-maker needs (nothing is changed).
    Check {
        #[command(flatten)]
        place: Where,
    },
    /// Set this PC up: uv, Python, the locked environment, the certificate, the models (each licence first).
    Setup {
        #[command(flatten)]
        place: Where,
        /// Only check this PC (as `model-maker check`).
        #[arg(long)]
        check_only: bool,
        /// Accept every model's licence without asking (each is still shown).
        #[arg(long, alias = "accept-licences")]
        yes: bool,
        /// A Hugging Face access token's file, for FLUX.1 [schnell] (docs/setup.md); sent to the hub only.
        #[arg(long)]
        hf_token_file: Option<PathBuf>,
        /// Everything but the models.
        #[arg(long)]
        skip_models: bool,
        /// Not the self-test at the end.
        #[arg(long)]
        skip_tests: bool,
        /// Not the optional question judge (llama.cpp's server and its 7 GB model).
        #[arg(long)]
        without_question_judge: bool,
        /// Windows: fetch and start Microsoft's Visual C++ runtime if it is missing, without asking.
        #[arg(long)]
        install_cxx_runtime: bool,
        /// The question judge too (the default).
        #[arg(long, conflicts_with = "without_question_judge")]
        with_question_judge: bool,
        /// Animals too (off by default): the animal painter (a 23 GB download) and its own environment
        /// (.venv-animals, 8 GB); it needs the question judge, which chooses each animal's picture (docs/animals.md).
        #[arg(long, conflicts_with = "without_question_judge")]
        with_animals: bool,
        /// What `make --two-pictures` needs too (off by default): the picture editor (a 16 GB download); implies
        /// --with-animals, whose environment it runs in.
        #[arg(long, conflicts_with = "without_question_judge")]
        with_two_pictures: bool,
        /// For a PC without internet: the lock's wheels from this folder or http(s) address only, never the package
        /// index (`tools/ci/locks.py wheels` makes one). Without it, MODEL_MAKER_WHEELS is used when set.
        #[arg(long, value_name = "FOLDER_OR_URL")]
        wheels: Option<String>,
    },
    /// Every other command goes to the Python side unchanged.
    /// Connect this PC to your account on the studio page: it then makes the models you ask for there
    /// (docs/connect.md). It asks for the page's code once, and opens no port.
    Connect {
        /// End this PC's connection (here and on the page).
        #[arg(long)]
        forget: bool,
        /// Say whether this PC is connected.
        #[arg(long)]
        status: bool,
        /// Where the models it makes are kept (default: out/studio in this folder).
        #[arg(long)]
        out: Option<PathBuf>,
        /// For tests only: a studio on this PC's own loopback (http://127.0.0.1:<port>).
        #[arg(long, hide = true)]
        studio: Option<String>,
        /// Make models even where the sandbox does not hold here (docs/connect.md, "The sandbox"); without it
        /// connect takes no job on such a PC.
        #[arg(long)]
        unsandboxed: bool,
    },
    /// What the models' sandbox holds on this PC (docs/connect.md, "The sandbox").
    Sandbox {
        /// Try each wall from inside it and say which held.
        #[arg(long)]
        check: bool,
        /// For tests: run model-maker's own words inside it, as `connect` runs a job.
        #[arg(long, hide = true, num_args = 1.., allow_hyphen_values = true)]
        run: Vec<OsString>,
    },
    #[command(external_subcommand)]
    Python(Vec<OsString>),
}

/// `--wheels`' stand-in for a caller that passes no options, such as a window's Set up on a PC without internet (the
/// Windows card test's phase 2, 28 Nov 2026: the companion's setup stopped at `uv pip sync` on a PC without internet).
const WHEELS_VARIABLE: &str = "MODEL_MAKER_WHEELS";

/// `--wheels` as given, else the variable's value when it is set and not empty.
fn wheels_chosen(given: Option<String>, variable: Option<OsString>) -> Option<String> {
    given.or_else(|| {
        variable
            .and_then(|value| value.into_string().ok())
            .filter(|value| !value.trim().is_empty())
    })
}

fn version_words(repository: &std::path::Path) -> String {
    let (system, processor) = platform::here();
    let lock = platform::target(system, processor)
        .and_then(|t| platform::chosen_lock(t, None).ok())
        .map_or("none for this PC", |l| l.name);
    format!(
        "model-maker {} (repository {}; lock {lock}; unsigned build)",
        env!("CARGO_PKG_VERSION"),
        repository::version(repository)
    )
}

fn checked(repository: &std::path::Path, place: &Where) -> ExitCode {
    let models = place
        .models
        .clone()
        .or_else(|| std::env::var_os("MODEL_MAKER_MODELS").map(PathBuf::from))
        .unwrap_or_else(|| repository.join("models"));
    let (system, processor) = platform::here();
    let target = platform::target(system, processor);
    let chosen = match target.map(|t| platform::chosen_lock(t, place.lock.as_deref())) {
        Some(Err(refusal)) if place.lock.is_some() => {
            eprintln!("model-maker check: {refusal}");
            return ExitCode::from(2);
        }
        Some(Ok(chosen)) => Some(chosen),
        _ => None,
    };
    let needs_card = !(place.processor_only || chosen.is_some_and(|l| l.name.ends_with("-cpu")));
    println!("model-maker: checking this PC (nothing is changed)");
    let rows = check::rows(
        &check::gather(repository, &models),
        target,
        chosen,
        needs_card,
    );
    print!("{}", check::table(&rows));
    match check::missing_count(&rows) {
        0 => {
            println!("Everything needed is here, or `model-maker setup` installs it.");
            ExitCode::SUCCESS
        }
        n => {
            println!("{n} thing(s) missing; see MISSING above.");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    if let Err(why) = run::own_children() {
        eprintln!("model-maker: programs it starts may outlive it if it is stopped ({why})");
    }
    let arguments = Arguments::parse();
    let repository = match repository::of_this_program() {
        Ok(found) => found,
        Err(not_beside) => {
            eprintln!("model-maker: {not_beside}");
            return ExitCode::from(2);
        }
    };
    if arguments.version {
        println!("{}", version_words(&repository));
        return ExitCode::SUCCESS;
    }
    match arguments.command {
        Some(Step::Check { place }) => checked(&repository, &place),
        Some(Step::Setup {
            place,
            check_only: true,
            ..
        }) => checked(&repository, &place),
        Some(Step::Setup {
            place,
            yes,
            hf_token_file,
            skip_models,
            skip_tests,
            without_question_judge,
            with_animals,
            with_two_pictures,
            wheels,
            install_cxx_runtime,
            ..
        }) => {
            let options = setup::Options {
                yes,
                hf_token_file,
                skip_models,
                skip_tests,
                without_question_judge,
                with_animals: with_animals || with_two_pictures,
                with_two_pictures,
                lock: place.lock,
                models: place.models,
                sources: place.sources,
                processor_only: place.processor_only,
                wheels: wheels_chosen(wheels, std::env::var_os(WHEELS_VARIABLE)),
                install_runtime: install_cxx_runtime,
            };
            match setup::run(&repository, &options) {
                Ok(()) => ExitCode::SUCCESS,
                Err(stopped) => {
                    eprintln!("setup: {stopped}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Step::Connect {
            forget,
            status,
            out,
            studio,
            unsandboxed,
        }) => {
            let (system, processor) = platform::here();
            let Some(target) = platform::target(system, processor) else {
                eprintln!("model-maker: no pins for this system");
                return ExitCode::from(2);
            };
            let studio = match connect::studio_address(studio.as_deref()) {
                Ok(address) => address,
                Err(why) => {
                    eprintln!("model-maker connect: {why}");
                    return ExitCode::from(2);
                }
            };
            let options = connect::Options {
                studio,
                forget,
                status,
                out: out.unwrap_or_else(|| repository.join("out").join("studio")),
                unsandboxed,
            };
            let code = connect::connect(&repository, system, target, &options);
            ExitCode::from(u8::try_from(code).unwrap_or(1))
        }
        Some(Step::Sandbox { check, run: words }) => {
            let (system, processor) = platform::here();
            let Some(target) = platform::target(system, processor) else {
                eprintln!("model-maker: no pins for this system");
                return ExitCode::from(2);
            };
            let (words, folder) = if check || words.is_empty() {
                let folder = repository.join(".tools").join("sandbox-check");
                let _ = std::fs::create_dir_all(&folder);
                // The studio's address, looked up here (outside the sandbox), for the probe to try to reach.
                let studio = std::net::ToSocketAddrs::to_socket_addrs(&("cicadapark.com", 443))
                    .ok()
                    .and_then(|mut found| found.next())
                    .map(|address| address.ip().to_string());
                let mut probe: Vec<OsString> =
                    vec!["-c".into(), sandbox::PROBE.into(), folder.clone().into()];

                probe.extend(studio.map(OsString::from));
                (probe, folder)
            } else {
                (words, repository.join("out"))
            };
            let command = if check || words.first().is_some_and(|w| w == "-c") {
                let python = run::python(
                    &repository,
                    target,
                    &std::env::vars_os().collect::<Vec<_>>(),
                );
                let mut command = std::process::Command::new(python);
                command.args(&words);
                command
            } else {
                match run::command(&repository, system, target, &words) {
                    Ok(command) => command,
                    Err(why) => {
                        eprintln!("model-maker: {why}");
                        return ExitCode::from(1);
                    }
                }
            };
            let mut command = command;
            // connect's token, or its folder when this PC is not paired, for the probe to try to read.
            let token = connect::token_file();
            let tried = match token.parent() {
                Some(settings) if !token.is_file() => {
                    let _ = std::fs::create_dir_all(settings);
                    settings.to_path_buf()
                }
                _ => token,
            };
            command.env("MODEL_MAKER_CONNECT_TOKEN_FILE", tried);
            let port = sandbox::free_port();
            let log = folder.join("sandbox.log");
            // Run logs are appended (each try kept); this one shows only this run.
            let _ = std::fs::remove_file(&log);
            match sandbox::started(command, &repository, &folder, port, &log) {
                Ok((mut run, held)) => {
                    println!("model-maker sandbox: {}", held.words);
                    let code = run.wait().unwrap_or(1);
                    print!("{}", std::fs::read_to_string(&log).unwrap_or_default());
                    ExitCode::from(u8::try_from(code).unwrap_or(1))
                }
                Err(error) => {
                    eprintln!("model-maker sandbox: could not start: {error}");
                    ExitCode::from(1)
                }
            }
        }
        Some(Step::Python(words)) => {
            let (system, processor) = platform::here();
            let Some(target) = platform::target(system, processor) else {
                eprintln!("model-maker: no pins for this system");
                return ExitCode::from(2);
            };
            std::process::exit(run::passed_on(&repository, system, target, &words));
        }
        None => {
            eprintln!("model-maker: name a command (model-maker --help)");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_takes_a_wheel_folder_or_address() {
        let parsed = Arguments::try_parse_from([
            "model-maker",
            "setup",
            "--skip-tests",
            "--wheels",
            "http://127.0.0.1:8765/wheels/",
        ])
        .unwrap();
        match parsed.command {
            Some(Step::Setup { wheels, .. }) => {
                assert_eq!(wheels.as_deref(), Some("http://127.0.0.1:8765/wheels/"))
            }
            _ => panic!("not setup"),
        }
        let plain = Arguments::try_parse_from(["model-maker", "setup"]).unwrap();
        assert!(matches!(
            plain.command,
            Some(Step::Setup { wheels: None, .. })
        ));
    }

    #[test]
    fn without_the_option_the_wheels_variable_is_used() {
        let given = Some("C:\\wheels".to_string());
        let variable = Some(OsString::from("http://127.0.0.1:8765/wheels/"));
        assert_eq!(wheels_chosen(given.clone(), variable.clone()), given);
        assert_eq!(
            wheels_chosen(None, variable).as_deref(),
            Some("http://127.0.0.1:8765/wheels/")
        );
        assert_eq!(wheels_chosen(None, Some(OsString::from(" "))), None);
        assert_eq!(wheels_chosen(None, None), None);
    }
}
