use std::env;
use std::path::PathBuf;
use std::process;

use droska_agent::openai::{OpenAiCliFlags, OpenAiConfig};

const DEFAULT_PORT: u16 = 3000;
const USAGE: &str = "\
usage: droska-server [options]

Options:
  --no-loop        Serve UI and API only without starting the background event loop
  --api-base URL   OpenAI-compatible API base URL (or OPENAI_BASE_URL)
  --model NAME     Model name for the OpenAI endpoint (or OPENAI_MODEL)
  --api-key KEY    Optional Bearer API key (or OPENAI_API_KEY)
  -h, --help       Show this help message";

#[derive(Debug, Clone, PartialEq, Eq)]
enum ServerCommand {
    Help,
    Serve {
        openai: Option<OpenAiConfig>,
        no_loop: bool,
    },
}

fn parse_server_args(mut args: impl Iterator<Item = String>) -> Result<ServerCommand, String> {
    let mut openai_flags = OpenAiCliFlags::default();
    let mut no_loop = false;
    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(ServerCommand::Help);
        }
        if arg == "--no-loop" {
            no_loop = true;
            continue;
        }
        if openai_flags.try_consume(&arg, &mut args)? {
            continue;
        }
        return Err(format!("unexpected argument '{arg}'\n\n{USAGE}"));
    }

    let openai = openai_flags.resolve().map_err(|err| err.to_string())?;
    Ok(ServerCommand::Serve { openai, no_loop })
}

#[tokio::main]
async fn main() {
    let cmd = match parse_server_args(env::args().skip(1)) {
        Ok(cmd) => cmd,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let (openai, no_loop) = match cmd {
        ServerCommand::Help => {
            println!("{USAGE}");
            return;
        }
        ServerCommand::Serve { openai, no_loop } => (openai, no_loop),
    };

    let dist_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../droska-web/dist");
    let initial_dir = env::current_dir().expect("failed to get current directory");
    let home_dir = env::var("HOME").ok().map(PathBuf::from);

    let (app, loop_handle, backend_desc) = if no_loop {
        (
            droska_server::router(dist_dir, initial_dir, home_dir),
            None,
            "dashboard-only; event loop disabled".to_owned(),
        )
    } else {
        let desc = match &openai {
            Some(cfg) => format!("OpenAI endpoint {} (model: {})", cfg.api_base, cfg.model),
            None => "local Qwen4".to_owned(),
        };
        let runtime = droska_server::build_agent_runtime(initial_dir.clone(), openai);
        let (router, handle) = droska_server::router_with_event_loop_and_chat(
            dist_dir,
            initial_dir,
            home_dir,
            runtime.registry,
            Some(runtime.verifier),
            Some(runtime.requester),
            Some(runtime.provider),
        );
        (router, Some(handle), desc)
    };
    let (listener, addr) = droska_server::bind_loopback_from(DEFAULT_PORT)
        .await
        .expect("failed to bind TCP listener");

    println!("droska listening on http://{addr} ({backend_desc})");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("HTTP server error");
    if let Some(handle) = loop_handle {
        handle.abort();
    }
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_server_args_supports_help_openai_and_rejects_bad_flags() {
        assert_eq!(
            parse_server_args(["--help".to_owned()].into_iter()).unwrap(),
            ServerCommand::Help
        );
        assert_eq!(
            parse_server_args(["--no-loop".to_owned()].into_iter()).unwrap(),
            ServerCommand::Serve {
                openai: None,
                no_loop: true,
            }
        );
        assert_eq!(
            parse_server_args(
                [
                    "--api-base",
                    "http://127.0.0.1:8080/v1",
                    "--model",
                    "qwen3",
                    "--api-key",
                    "tok",
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .unwrap(),
            ServerCommand::Serve {
                openai: Some(OpenAiConfig {
                    api_base: "http://127.0.0.1:8080/v1".to_owned(),
                    model: "qwen3".to_owned(),
                    api_key: Some("tok".to_owned()),
                }),
                no_loop: false,
            }
        );
        assert!(parse_server_args(["--bogus".to_owned()].into_iter()).is_err());
        assert!(parse_server_args(["--api-base".to_owned()].into_iter()).is_err());
    }
}
