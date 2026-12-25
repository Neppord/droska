use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process;

use droska_agent::error::AgentError;
use droska_agent::openai::{OpenAiCliFlags, OpenAiConfig};
use droska_agent::verifier::{VerifierConfig, VerificationOutcome, run_verifier};
use droska_agent::executor::{ExecutorConfig, ExecutionOutcome, run_executor};
use droska_infer_proto::tokenizer::ReasoningEffort;

const DEFAULT_MAX_TOKENS: usize = 16384;

struct CliArgs {
    root: PathBuf,
    ticket_id: Option<String>,
    model_dir: Option<PathBuf>,
    openai: Option<OpenAiConfig>,
    reasoning_effort: ReasoningEffort,
    max_tokens: usize,
    temperature: Option<f32>,
}

fn parse_cli_args(mut args: impl Iterator<Item = String>) -> Result<CliArgs, AgentError> {
    let mut root = PathBuf::from(".");
    let mut ticket_id = None;
    let mut model_dir = None;
    let mut openai_flags = OpenAiCliFlags::default();
    let mut reasoning_effort = ReasoningEffort::High;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut temperature = None;

    while let Some(arg) = args.next() {
        if openai_flags
            .try_consume(&arg, &mut args)
            .map_err(AgentError::InvalidArgs)?
        {
            continue;
        }
        match arg.as_str() {
            "--root" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--root requires a path".into())
                })?;
                root = PathBuf::from(val);
            }
            "--ticket" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--ticket requires an ID".into())
                })?;
                ticket_id = Some(val);
            }
            "--model-dir" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--model-dir requires a path".into())
                })?;
                model_dir = Some(PathBuf::from(val));
            }
            "--reasoning-effort" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--reasoning-effort requires off|low|high|xhigh".into())
                })?;
                reasoning_effort = ReasoningEffort::parse(&val)?;
            }
            "--max-tokens" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--max-tokens requires an integer".into())
                })?;
                max_tokens = val.parse().map_err(|_| {
                    AgentError::InvalidArgs(format!("invalid --max-tokens '{val}'"))
                })?;
                if max_tokens == 0 {
                    return Err(AgentError::InvalidArgs(
                        "--max-tokens must be greater than zero".into(),
                    ));
                }
            }
            "--temperature" => {
                let val = args.next().ok_or_else(|| {
                    AgentError::InvalidArgs("--temperature requires a float".into())
                })?;
                let parsed: f32 = val.parse().map_err(|_| {
                    AgentError::InvalidArgs(format!("invalid --temperature '{val}'"))
                })?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(AgentError::InvalidArgs(
                        "--temperature must be finite and >= 0.0".into(),
                    ));
                }
                temperature = Some(parsed);
            }
            other => {
                return Err(AgentError::InvalidArgs(format!(
                    "unexpected argument '{other}'"
                )));
            }
        }
    }

    let openai = openai_flags.resolve()?;

    Ok(CliArgs {
        root,
        ticket_id,
        model_dir,
        openai,
        reasoning_effort,
        max_tokens,
        temperature,
    })
}

fn run() -> Result<(), AgentError> {
    let mut args = env::args().skip(1);
    let Some(subcmd) = args.next() else {
        return Err(AgentError::InvalidArgs(
            "usage: droska-agent <execute|verify> [--root PATH] [--ticket ID] [--model-dir PATH] [--api-base URL --model NAME [--api-key KEY]] [--reasoning-effort off|low|high|xhigh] [--max-tokens N] [--temperature F]"
                .into(),
        ));
    };

    let parsed = parse_cli_args(args)?;
    let mut stderr = io::stderr().lock();

    match subcmd.as_str() {
        "execute" => {
            let cfg = ExecutorConfig {
                root: parsed.root,
                ticket_id: parsed.ticket_id,
                model_dir: parsed.model_dir,
                openai: parsed.openai,
                reasoning_effort: parsed.reasoning_effort,
                max_tokens: parsed.max_tokens,
                temperature: parsed.temperature,
            };
            let outcome = run_executor(&cfg, &mut |chunk| {
                let _ = stderr.write_all(chunk.as_bytes());
                let _ = stderr.flush();
            })?;
            eprintln!();

            match outcome {
                ExecutionOutcome::Executed { ticket, .. } => {
                    println!("status=awaiting_verification ticket={}", ticket.id);
                    if let Some(summary) = ticket.execution_summary {
                        println!("{summary}");
                    }
                }
                ExecutionOutcome::Reverted {
                    ticket,
                    revert_summary,
                } => {
                    println!("status=reverted ticket={}", ticket.id);
                    println!("revert_summary:\n{revert_summary}");
                }
            }
        }
        "verify" => {
            let cfg = VerifierConfig {
                root: parsed.root,
                ticket_id: parsed.ticket_id,
                model_dir: parsed.model_dir,
                openai: parsed.openai,
                reasoning_effort: parsed.reasoning_effort,
                max_tokens: parsed.max_tokens,
                temperature: parsed.temperature,
            };
            let outcome = run_verifier(&cfg, &mut |chunk| {
                let _ = stderr.write_all(chunk.as_bytes());
                let _ = stderr.flush();
            })?;
            eprintln!();

            match outcome {
                VerificationOutcome::Kept { ticket, turns } => {
                    println!("status=kept ticket={} turns={turns}", ticket.id);
                    if let Some(observed) = ticket.observed_outcome {
                        println!("observed_outcome:\n{observed}");
                    }
                }
                VerificationOutcome::RevertRequested { ticket, turns } => {
                    println!("status=revert_requested ticket={} turns={turns}", ticket.id);
                }
                VerificationOutcome::InvalidatedAndRevertRequested {
                    ticket,
                    dirty_status,
                    turns,
                } => {
                    println!(
                        "status=invalidated_and_revert_requested ticket={} turns={turns}",
                        ticket.id
                    );
                    println!("dirty_status:\n{dirty_status}");
                }
                VerificationOutcome::Reverted {
                    ticket,
                    revert_summary,
                    turns,
                } => {
                    println!("status=reverted ticket={} turns={turns}", ticket.id);
                    println!("revert_summary:\n{revert_summary}");
                }
                VerificationOutcome::InvalidatedAndReverted {
                    ticket,
                    dirty_status,
                    revert_summary,
                    turns,
                } => {
                    println!(
                        "status=invalidated_and_reverted ticket={} turns={turns}",
                        ticket.id
                    );
                    println!("dirty_status:\n{dirty_status}");
                    println!("revert_summary:\n{revert_summary}");
                }
            }
        }
        other => {
            return Err(AgentError::InvalidArgs(format!(
                "unknown subcommand '{other}', expected 'execute' or 'verify'"
            )));
        }
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
