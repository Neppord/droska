use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use droska_infer::error::InferError;
use droska_infer::generate::{SamplingConfig, generate};
use droska_infer::model::Qwen4Model;
use droska_infer::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
use droska_infer::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};

const DEFAULT_MAX_TOKENS: usize = 64;
const DEFAULT_TOP_K: usize = 20;
const DEFAULT_TOP_P: f32 = 0.95;

struct CliArgs {
    model_dir: Option<PathBuf>,
    raw: bool,
    reasoning_effort: ReasoningEffort,
    max_tokens: usize,
    temperature: f32,
    prompt: String,
}

fn parse_args() -> Result<CliArgs, InferError> {
    let mut args = env::args().skip(1);
    let mut model_dir = None;
    let mut raw = false;
    let mut reasoning_effort = ReasoningEffort::High;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut temperature = 0.0_f32;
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
                temperature = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --temperature '{val}'"))
                })?;
                if !temperature.is_finite() || temperature < 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--temperature must be finite and >= 0.0".into(),
                    ));
                }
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
            "usage: droska-infer [--model-dir PATH] [--raw] [--reasoning-effort off|low|high|xhigh] [--max-tokens N] [--temperature F] <PROMPT>"
                .into(),
        )
    })?;

    Ok(CliArgs {
        model_dir,
        raw,
        reasoning_effort,
        max_tokens,
        temperature,
        prompt,
    })
}

fn run() -> Result<(), InferError> {
    let cli = parse_args()?;
    let model_dir = match cli.model_dir {
        Some(dir) => dir,
        None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
    };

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

    let sampling = if cli.temperature <= 0.0 {
        SamplingConfig::greedy()
    } else {
        SamplingConfig {
            temperature: cli.temperature,
            top_k: DEFAULT_TOP_K,
            top_p: DEFAULT_TOP_P,
            seed: None,
            compute_logprobs: false,
        }
    };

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
