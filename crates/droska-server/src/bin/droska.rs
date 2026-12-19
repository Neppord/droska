use std::env;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use droska_agent::openai::{OpenAiCliFlags, OpenAiConfig};
use droska_protocol::{
    MikadoAction, MikadoCreateGoalArgs, MikadoGoalGraph, MikadoListArgs, MikadoLoopState,
    MikadoOutput, Role, SimAction, SimListArgs, SimOutput,
};
use droska_server::event_loop::SimEventLoop;
use droska_tools::{mikado, sim, transcript};

const USAGE: &str = "\
usage: droska <command> [options]

Commands:
  goal [--root PATH] [--] <DESCRIPTION...>                               Add a Mikado goal
  run  [--root PATH] [--api-base URL --model NAME [--api-key KEY]]       Run the headless loop until Ctrl-C
  log  [--root PATH] [--oneline] [-n N] [--only mikado|sim|transcript] [--goal ID]
                                                                         Show unified Mikado, SIM, and trajectory log

Environment fallbacks for `droska run`:
  OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogKindFilter {
    All,
    Mikado,
    Sim,
    Transcript,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DroskaCommand {
    Help,
    Goal {
        root: Option<PathBuf>,
        description: String,
    },
    Run {
        root: Option<PathBuf>,
        openai_flags: OpenAiCliFlags,
    },
    Log {
        root: Option<PathBuf>,
        oneline: bool,
        limit: Option<usize>,
        only: LogKindFilter,
        goal_id: Option<String>,
    },
}

fn parse_root_flag(
    flag_arg: Option<String>,
    root: &mut Option<PathBuf>,
) -> Result<(), String> {
    let val = flag_arg.ok_or_else(|| format!("--root requires a path\n\n{USAGE}"))?;
    if root.is_some() {
        return Err(format!("duplicate --root flag\n\n{USAGE}"));
    }
    *root = Some(PathBuf::from(val));
    Ok(())
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<DroskaCommand, String> {
    let Some(subcmd) = args.next() else {
        return Err(USAGE.to_owned());
    };

    match subcmd.as_str() {
        "-h" | "--help" | "help" => {
            if let Some(extra) = args.next() {
                return Err(format!("unexpected argument '{extra}'\n\n{USAGE}"));
            }
            Ok(DroskaCommand::Help)
        }
        "goal" => {
            let mut root = None;
            let mut words = Vec::new();
            let mut after_double_dash = false;

            while let Some(arg) = args.next() {
                if after_double_dash {
                    words.push(arg);
                    continue;
                }
                match arg.as_str() {
                    "-h" | "--help" => return Ok(DroskaCommand::Help),
                    "--" => after_double_dash = true,
                    "--root" => parse_root_flag(args.next(), &mut root)?,
                    _ if arg.starts_with('-') => {
                        return Err(format!("unknown option '{arg}'\n\n{USAGE}"));
                    }
                    _ => words.push(arg),
                }
            }

            let description = words.join(" ");
            if description.trim().is_empty() {
                return Err(format!(
                    "droska goal requires a non-empty goal description\n\n{USAGE}"
                ));
            }

            Ok(DroskaCommand::Goal { root, description })
        }
        "run" => {
            let mut root = None;
            let mut openai_flags = OpenAiCliFlags::default();
            while let Some(arg) = args.next() {
                if arg == "-h" || arg == "--help" {
                    return Ok(DroskaCommand::Help);
                }
                if openai_flags.try_consume(&arg, &mut args)? {
                    continue;
                }
                if arg == "--root" {
                    parse_root_flag(args.next(), &mut root)?;
                } else {
                    return Err(format!(
                        "unexpected argument '{arg}' for droska run\n\n{USAGE}"
                    ));
                }
            }
            Ok(DroskaCommand::Run { root, openai_flags })
        }
        "log" => {
            let mut root = None;
            let mut oneline = false;
            let mut limit = None;
            let mut only = LogKindFilter::All;
            let mut goal_id = None;

            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "-h" | "--help" => return Ok(DroskaCommand::Help),
                    "--root" => parse_root_flag(args.next(), &mut root)?,
                    "--oneline" => oneline = true,
                    "-n" | "--limit" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("{arg} requires an integer\n\n{USAGE}"))?;
                        let n = val
                            .parse::<usize>()
                            .map_err(|_| format!("invalid limit '{val}'\n\n{USAGE}"))?;
                        limit = Some(n);
                    }
                    "--only" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("--only requires mikado|sim|transcript\n\n{USAGE}"))?;
                        only = match val.as_str() {
                            "mikado" => LogKindFilter::Mikado,
                            "sim" => LogKindFilter::Sim,
                            "transcript" | "trajectory" => LogKindFilter::Transcript,
                            other => {
                                return Err(format!("unknown --only value '{other}'\n\n{USAGE}"));
                            }
                        };
                    }
                    "--goal" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("--goal requires a goal ID\n\n{USAGE}"))?;
                        goal_id = Some(val);
                    }
                    _ => return Err(format!("unknown option '{arg}'\n\n{USAGE}")),
                }
            }

            Ok(DroskaCommand::Log {
                root,
                oneline,
                limit,
                only,
                goal_id,
            })
        }
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    }
}

fn resolve_root_arg(root: Option<PathBuf>) -> Result<PathBuf, String> {
    match root {
        Some(path) => Ok(path),
        None => env::current_dir().map_err(|err| format!("failed to get current directory: {err}")),
    }
}

#[derive(Debug, Clone)]
struct UnifiedLogEntry {
    timestamp: String,
    kind: &'static str,
    id: String,
    status: String,
    summary: String,
    detail: Option<String>,
}

fn mikado_state_label(state: &MikadoLoopState) -> &'static str {
    match state {
        MikadoLoopState::Idle => "idle",
        MikadoLoopState::Planning { .. } => "planning",
        MikadoLoopState::Experimenting { .. } => "experimenting",
        MikadoLoopState::DiscoveringPrerequisites { .. } => "discovering",
        MikadoLoopState::Completed { .. } => "completed",
    }
}

fn collect_log_entries(
    root_path: &std::path::Path,
    only: LogKindFilter,
    goal_filter: Option<&str>,
) -> Result<Vec<UnifiedLogEntry>, String> {
    let root_str = root_path.to_string_lossy().into_owned();
    let mut entries = Vec::new();

    if matches!(only, LogKindFilter::All | LogKindFilter::Mikado)
        && let Ok(MikadoOutput::List(list)) = mikado::dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs {
                root: root_str.clone(),
            }),
        )
    {
        for g in list.goals {
            if let Some(gf) = goal_filter
                && g.goal_id != gf
            {
                continue;
            }
            let first_line = g
                .description
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("(no description)");
            entries.push(UnifiedLogEntry {
                timestamp: g.updated_at.clone(),
                kind: "mikado",
                id: g.goal_id,
                status: mikado_state_label(&g.loop_state).to_owned(),
                summary: format!("{first_line} ({}/{} nodes done)", g.done_nodes, g.total_nodes),
                detail: None,
            });
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Sim)
        && let Ok(SimOutput::List(list)) = sim::dispatch(
            Role::Human,
            &SimAction::List(SimListArgs {
                root: root_str,
                status: None,
                actor: None,
                subject: None,
                query: None,
            }),
        )
    {
        for t in list.tickets {
            if goal_filter.is_some() {
                continue;
            }
            let tool_note = t
                .tool_call
                .as_ref()
                .map(|tc| format!(" (tool: {})", tc.tool))
                .unwrap_or_default();
            entries.push(UnifiedLogEntry {
                timestamp: t.created_at.clone(),
                kind: "sim",
                id: t.id,
                status: format!("{:?}", t.status).to_lowercase(),
                summary: format!("{}{tool_note}", t.subject),
                detail: t.observed_outcome,
            });
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Transcript)
        && let Ok(list) = transcript::list_transcripts(root_path)
    {
        for t in list {
            if let Some(gf) = goal_filter
                && t.mikado_goal_id.as_deref() != Some(gf)
            {
                continue;
            }
            let mut tags = vec![format!("{} msgs", t.messages.len())];
            if let Some(ref gid) = t.mikado_goal_id {
                tags.push(format!("goal={gid}"));
            }
            if let Some(ref sid) = t.sim_ticket_id {
                tags.push(format!("sim={sid}"));
            }
            entries.push(UnifiedLogEntry {
                timestamp: t.started_at,
                kind: "transcript",
                id: t.id,
                status: format!("{:?}", t.outcome).to_lowercase(),
                summary: format!("{:?}/{} ({})", t.role, t.phase, tags.join(", ")),
                detail: t.error,
            });
        }
    }

    // Reverse chronological (newest first), matching `git log`.
    entries.sort_by(|a, b| b.timestamp.cmp(&a.timestamp).then_with(|| b.id.cmp(&a.id)));
    Ok(entries)
}

fn format_log_entries(entries: &[UnifiedLogEntry], oneline: bool) -> String {
    let mut out = String::new();
    for e in entries {
        if oneline {
            out.push_str(&format!(
                "{} [{:<10}] {} {:<12} {}\n",
                e.timestamp, e.kind, e.id, e.status, e.summary
            ));
        } else {
            out.push_str(&format!(
                "{:<10} {}  [{}]  {}\n    {}\n",
                e.kind, e.id, e.status, e.timestamp, e.summary
            ));
            if let Some(ref d) = e.detail {
                let first = d.lines().next().unwrap_or("");
                if !first.is_empty() {
                    out.push_str(&format!("    > {first}\n"));
                }
            }
            out.push('\n');
        }
    }
    out
}

fn run_log(
    root: Option<PathBuf>,
    oneline: bool,
    limit: Option<usize>,
    only: LogKindFilter,
    goal_id: Option<&str>,
) -> Result<(), String> {
    let root_path = resolve_root_arg(root)?;
    let mut entries = collect_log_entries(&root_path, only, goal_id)?;
    if let Some(n) = limit {
        entries.truncate(n);
    }
    if entries.is_empty() {
        println!("(no mikado goals, sim tickets, or transcripts found)");
    } else {
        print!("{}", format_log_entries(&entries, oneline));
    }
    Ok(())
}

fn run_goal(root: Option<PathBuf>, description: String) -> Result<MikadoGoalGraph, String> {
    let root_path = resolve_root_arg(root)?;
    let graph = match mikado::dispatch(
        Role::Human,
        &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
            root: root_path.to_string_lossy().into_owned(),
            description,
        }),
    )
    .map_err(|err| err.message)?
    {
        MikadoOutput::CreateGoal(g) => g,
        other => unreachable!("unexpected CreateGoal output: {other:?}"),
    };

    let root_node = graph
        .nodes
        .iter()
        .find(|n| n.id == graph.goal_id)
        .ok_or_else(|| format!("missing created root node for goal {}", graph.goal_id))?;
    println!("goal_id={}", graph.goal_id);
    println!("state=planning");
    println!("file={}", root_node.file_path);
    Ok(graph)
}

async fn run_headless(root: Option<PathBuf>, openai: Option<OpenAiConfig>) -> Result<(), String> {
    let root_path = resolve_root_arg(root)?;
    let repo_root = sim::resolve_git_root(&root_path).map_err(|err| err.message)?;
    let backend_desc = match &openai {
        Some(cfg) => format!(
            "using OpenAI endpoint {} (model: {})",
            cfg.api_base, cfg.model
        ),
        None => "using local Qwen4".to_owned(),
    };
    let runtime = droska_server::build_agent_runtime(repo_root.clone(), openai);
    let sim_loop = Arc::new(SimEventLoop::new(
        repo_root.clone(),
        runtime.registry,
        Some(runtime.reviewer),
        Some(runtime.requester),
    ));

    println!(
        "droska headless loop running on {} ({backend_desc}; press Ctrl-C to stop)",
        repo_root.display()
    );
    sim_loop
        .run_until_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("\n[droska] shutting down...");
        })
        .await;
    Ok(())
}

#[tokio::main]
async fn main() {
    let cmd = match parse_args(env::args().skip(1)) {
        Ok(cmd) => cmd,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let outcome = match cmd {
        DroskaCommand::Help => {
            println!("{USAGE}");
            Ok(())
        }
        DroskaCommand::Goal { root, description } => run_goal(root, description).map(|_| ()),
        DroskaCommand::Run { root, openai_flags } => match openai_flags.resolve() {
            Ok(openai) => run_headless(root, openai).await,
            Err(err) => Err(err.to_string()),
        },
        DroskaCommand::Log {
            root,
            oneline,
            limit,
            only,
            goal_id,
        } => run_log(root, oneline, limit, only, goal_id.as_deref()),
    };

    if let Err(err) = outcome {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    fn parse_vec(args: &[&str]) -> Result<DroskaCommand, String> {
        parse_args(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn parse_args_covers_goal_run_help_and_errors() {
        assert_eq!(parse_vec(&["--help"]).unwrap(), DroskaCommand::Help);
        assert_eq!(parse_vec(&["goal", "--help"]).unwrap(), DroskaCommand::Help);
        assert_eq!(parse_vec(&["run", "-h"]).unwrap(), DroskaCommand::Help);

        assert_eq!(
            parse_vec(&["goal", "Add AGENTS.md cleanly"]).unwrap(),
            DroskaCommand::Goal {
                root: None,
                description: "Add AGENTS.md cleanly".to_owned(),
            }
        );

        assert_eq!(
            parse_vec(&["goal", "--root", "/repo", "Create", "prereq", "first"]).unwrap(),
            DroskaCommand::Goal {
                root: Some(PathBuf::from("/repo")),
                description: "Create prereq first".to_owned(),
            }
        );

        assert_eq!(
            parse_vec(&["goal", "--", "--flag-like-text", "and", "more"]).unwrap(),
            DroskaCommand::Goal {
                root: None,
                description: "--flag-like-text and more".to_owned(),
            }
        );

        assert_eq!(
            parse_vec(&["goal", "Add feature", "--root", "/repo"]).unwrap(),
            DroskaCommand::Goal {
                root: Some(PathBuf::from("/repo")),
                description: "Add feature".to_owned(),
            }
        );

        assert!(parse_vec(&["goal"]).is_err());
        assert!(parse_vec(&["goal", "   "]).is_err());
        assert!(parse_vec(&["goal", "--unknown", "x"]).is_err());

        assert_eq!(
            parse_vec(&["run"]).unwrap(),
            DroskaCommand::Run {
                root: None,
                openai_flags: OpenAiCliFlags::default(),
            }
        );
        assert_eq!(
            parse_vec(&["run", "--root", "/repo"]).unwrap(),
            DroskaCommand::Run {
                root: Some(PathBuf::from("/repo")),
                openai_flags: OpenAiCliFlags::default(),
            }
        );
        assert_eq!(
            parse_vec(&[
                "run",
                "--root",
                "/repo",
                "--api-base",
                "http://localhost:8080/v1",
                "--model",
                "qwen3",
                "--api-key",
                "sk-test",
            ])
            .unwrap(),
            DroskaCommand::Run {
                root: Some(PathBuf::from("/repo")),
                openai_flags: OpenAiCliFlags {
                    api_base: Some("http://localhost:8080/v1".to_owned()),
                    model: Some("qwen3".to_owned()),
                    api_key: Some("sk-test".to_owned()),
                },
            }
        );
        assert!(parse_vec(&["run", "--root"]).is_err());
        assert!(parse_vec(&["run", "--api-base"]).is_err());
        assert!(parse_vec(&["run", "--model"]).is_err());
        assert!(parse_vec(&["run", "--api-key"]).is_err());
        assert!(parse_vec(&["run", "extra"]).is_err());
        assert!(parse_vec(&[]).is_err());
        assert!(parse_vec(&["bogus"]).is_err());
    }

    #[test]
    fn goal_command_creates_and_commits_mikado_goal_in_repo() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("droska-cli-goal-{}-{id}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska CLI Test"],
            vec!["config", "user.email", "cli@droska.local"],
            vec!["commit", "-q", "--allow-empty", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }

        let graph = run_goal(Some(dir.clone()), "Add AGENTS.md to repo root".to_owned()).unwrap();
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.nodes[0].description, "Add AGENTS.md to repo root");

        let goal_file = dir.join(format!(".mikado/{}.md", graph.goal_id));
        let markdown = fs::read_to_string(&goal_file).unwrap();
        assert!(markdown.contains("## Description\n\nAdd AGENTS.md to repo root\n"));
        assert!(!markdown.contains("Acceptance Criteria"));
        assert_eq!(sim::worktree_status(&dir).unwrap(), "");

        let _ = fs::remove_dir_all(&dir);
    }
}
