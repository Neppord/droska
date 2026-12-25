use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use droska_infer::error::InferError;
use droska_infer::generate::{SamplingConfig, generate};
use droska_infer::model::Qwen4Model;
use droska_infer::serve::run_server;
use droska_infer::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
use droska_infer::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};

const DEFAULT_MAX_TOKENS: usize = 64;
const DEFAULT_LISTEN_ADDR: &str = "127.0.0.1:8090";
const DEFAULT_MAX_SLOTS: usize = 4;

enum Command {
    Generate(CliArgs),
    Serve {
        model_dir: Option<PathBuf>,
        listen: String,
        max_slots: usize,
    },
}

struct CliArgs {
    model_dir: Option<PathBuf>,
    raw: bool,
    reasoning_effort: ReasoningEffort,
    max_tokens: usize,
    temperature: Option<f32>,
    prompt: String,
}

fn parse_args() -> Result<Command, InferError> {
    let mut args = env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("serve") {
        let _ = args.next();
        let mut model_dir = None;
        let mut listen = DEFAULT_LISTEN_ADDR.to_owned();
        let mut max_slots = DEFAULT_MAX_SLOTS;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model-dir" => {
                    let val = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--model-dir requires a path".into())
                    })?;
                    model_dir = Some(PathBuf::from(val));
                }
                "--listen" => {
                    listen = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--listen requires HOST:PORT|unix:PATH".into())
                    })?;
                }
                "--max-slots" => {
                    let val = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--max-slots requires an integer".into())
                    })?;
                    max_slots = val.parse().map_err(|_| {
                        InferError::InvalidConfig(format!("invalid --max-slots '{val}'"))
                    })?;
                    if max_slots == 0 {
                        return Err(InferError::InvalidConfig(
                            "--max-slots must be >= 1".into(),
                        ));
                    }
                }
                other => {
                    return Err(InferError::InvalidConfig(format!(
                        "unexpected serve argument '{other}'"
                    )));
                }
            }
        }
        return Ok(Command::Serve {
            model_dir,
            listen,
            max_slots,
        });
    }

    let mut model_dir = None;
    let mut raw = false;
    let mut reasoning_effort = ReasoningEffort::High;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut temperature = None;
    let mut prompt = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--model-dir requires a path".into())
                })?;
                model_dir = Some(PathBuf::from(val));
            }
            "--raw" => {
                raw = true;
            }
            "--reasoning-effort" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig(
                        "--reasoning-effort requires off|low|high|xhigh".into(),
                    )
                })?;
                reasoning_effort = ReasoningEffort::parse(&val)?;
            }
            "--max-tokens" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--max-tokens requires an integer".into())
                })?;
                max_tokens = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --max-tokens '{val}'"))
                })?;
                if max_tokens == 0 {
                    return Err(InferError::InvalidConfig(
                        "--max-tokens must be greater than zero".into(),
                    ));
                }
            }
            "--temperature" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--temperature requires a float".into())
                })?;
                let parsed: f32 = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --temperature '{val}'"))
                })?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--temperature must be finite and >= 0.0".into(),
                    ));
                }
                temperature = Some(parsed);
            }
            other if !other.starts_with("--") && prompt.is_none() => {
                prompt = Some(other.to_string());
            }
            other => {
                return Err(InferError::InvalidConfig(format!(
                    "unexpected argument '{other}'"
                )));
            }
        }
    }

    let prompt = prompt.ok_or_else(|| {
        InferError::InvalidConfig(
            "usage:\n  droska-infer serve [--model-dir PATH] [--listen HOST:PORT|unix:PATH] [--max-slots N]\n  droska-infer [--model-dir PATH] [--raw] [--reasoning-effort off|low|high|xhigh] [--max-tokens N] [--temperature F] <PROMPT>"
                .into(),
        )
    })?;

    Ok(Command::Generate(CliArgs {
        model_dir,
        raw,
        reasoning_effort,
        max_tokens,
        temperature,
        prompt,
    }))
}

fn run() -> Result<(), InferError> {
    let cmd = parse_args()?;
    let cli = match cmd {
        Command::Serve {
            model_dir,
            listen,
            max_slots,
        } => {
            let model_dir = match model_dir {
                Some(dir) => dir,
                None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
            };
            return run_server(&model_dir, &listen, max_slots);
        }
        Command::Generate(cli) => cli,
    };
    let model_dir = match cli.model_dir {
        Some(dir) => dir,
        None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
    };

    droska_infer::pool::pin_current_to_core0();
    let load_start = Instant::now();
    let tokenizer = Qwen4Tokenizer::load(&model_dir)?;
    let model = Qwen4Model::load(&model_dir)?;
    let load_s = load_start.elapsed().as_secs_f64();

    let prompt_tokens = if cli.raw {
        tokenizer.tokenize_segment(&cli.prompt, false)?
    } else {
        let msgs = [ChatMessage::user(cli.prompt)];
        tokenizer.encode_chat(&msgs, &[], true, cli.reasoning_effort, true)?
    };

    let sampling = SamplingConfig::qwen4_with_temperature(cli.reasoning_effort, cli.temperature);

    let mut cache = model.new_cache();
    let mut stdout = io::stdout().lock();
    let stats = generate(
        &model,
        &tokenizer,
        &mut cache,
        &prompt_tokens,
        cli.max_tokens,
        &sampling,
        |chunk| {
            let _ = stdout.write_all(chunk.as_bytes());
            let _ = stdout.flush();
        },
    )?;
    println!();

    let prefill_tps = (stats.prompt_tokens as f64) / (stats.prefill_ms / 1000.0).max(1e-9);
    let decode_tps = if stats.generated_tokens > 0 {
        (stats.generated_tokens as f64) / (stats.decode_ms / 1000.0).max(1e-9)
    } else {
        0.0
    };
    eprintln!(
        "load={load_s:.2}s | prefill={} tok ({:.2} tok/s) | decode={} tok ({:.2} tok/s)",
        stats.prompt_tokens, prefill_tps, stats.generated_tokens, decode_tps
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
