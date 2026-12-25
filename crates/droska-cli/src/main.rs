use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

use droska_agent::pi_backend::PiConfig;
use droska_agent::proxy::{ProxyBackend, run_backend_proxy};
use droska_loop::DroskaEventLoop;
use droska_openai::{OpenAiCliFlags, OpenAiClient, OpenAiConfig};
use droska_protocol::{
    MikadoAction, MikadoCreateGoalArgs, MikadoGetArgs, MikadoGoalGraph, MikadoListArgs,
    MikadoLoopState, MikadoOutput, Role, TicketAction, TicketListArgs, TicketOutput,
};
use droska_store::{mikado, ticket, transcript};

const DEFAULT_PROXY_LISTEN_ADDR: &str = "127.0.0.1:8090";
const DEFAULT_PROXY_MAX_SLOTS: usize = 4;

const DEFAULT_WEB_PORT: u16 = 3000;
const USAGE: &str = "\
usage: droska [command] [options]

Running `droska` with no command runs `droska serve` in the current directory.

Commands:
  serve [--no-loop] [--api-base URL --model NAME [--api-key KEY]]
                                                                          Start the web server and API (with optional dashboard-only or OpenAI mode)
  goal  [--root PATH] [--] <DESCRIPTION...>                               Add a Mikado goal
  run   [--root PATH] [--until-done] [--max-ticks N] [--model-dir PATH | --infer-addr HOST:PORT|unix:PATH | --pi [--pi-model MODEL] | --api-base URL --model NAME [--api-key KEY]]
                                                                          Run the headless loop (until Ctrl-C, or until done)
  proxy [--listen HOST:PORT|unix:PATH] [--max-slots N] [--pi [--pi-model MODEL] | --api-base URL --model NAME [--api-key KEY]]
                                                                          Serve an external backend over the droska-infer NDJSON protocol
  log   [--root PATH] [--graph] [--oneline] [-n N] [-w|--width COLS] [--ids] [--only mikado|ticket|transcript] [--goal ID]
                                                                          Show unified Mikado, ticket, and trajectory log

Environment fallbacks for `droska serve` / `droska run` / `droska proxy`:
  OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogKindFilter {
    All,
    Mikado,
    Ticket,
    Transcript,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LogOptions {
    root: Option<PathBuf>,
    graph: bool,
    oneline: bool,
    limit: Option<usize>,
    width: Option<usize>,
    show_ids: bool,
    only: LogKindFilter,
    goal_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DroskaCommand {
    Help,
    Serve {
        no_loop: bool,
        openai_flags: OpenAiCliFlags,
    },
    Goal {
        root: Option<PathBuf>,
        description: String,
    },
    Run {
        root: Option<PathBuf>,
        model_dir: Option<PathBuf>,
        infer_addr: Option<String>,
        openai_flags: OpenAiCliFlags,
        use_pi: bool,
        pi_model: Option<String>,
        until_done: bool,
        max_ticks: Option<usize>,
    },
    Proxy {
        listen: String,
        max_slots: usize,
        openai_flags: OpenAiCliFlags,
        use_pi: bool,
        pi_model: Option<String>,
    },
    Log(LogOptions),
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
        return Ok(DroskaCommand::Serve {
            no_loop: false,
            openai_flags: OpenAiCliFlags::default(),
        });
    };

    match subcmd.as_str() {
        "-h" | "--help" | "help" => {
            if let Some(extra) = args.next() {
                return Err(format!("unexpected argument '{extra}'\n\n{USAGE}"));
            }
            Ok(DroskaCommand::Help)
        }
        "serve" => {
            let mut no_loop = false;
            let mut openai_flags = OpenAiCliFlags::default();
            while let Some(arg) = args.next() {
                if arg == "-h" || arg == "--help" {
                    return Ok(DroskaCommand::Help);
                }
                if arg == "--no-loop" {
                    no_loop = true;
                    continue;
                }
                if openai_flags.try_consume(&arg, &mut args)? {
                    continue;
                }
                return Err(format!(
                    "unexpected argument '{arg}' for droska serve\n\n{USAGE}"
                ));
            }
            let has_openai = openai_flags.api_base.is_some()
                || openai_flags.model.is_some()
                || openai_flags.api_key.is_some();
            if no_loop && has_openai {
                return Err(format!(
                    "--no-loop cannot be combined with --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            Ok(DroskaCommand::Serve {
                no_loop,
                openai_flags,
            })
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
            let mut model_dir = None;
            let mut infer_addr = None;
            let mut openai_flags = OpenAiCliFlags::default();
            let mut use_pi = false;
            let mut pi_model = None;
            let mut until_done = false;
            let mut max_ticks = None;
            while let Some(arg) = args.next() {
                if arg == "-h" || arg == "--help" {
                    return Ok(DroskaCommand::Help);
                }
                if arg == "--until-done" {
                    until_done = true;
                    continue;
                }
                if arg == "--max-ticks" {
                    let val = args
                        .next()
                        .ok_or_else(|| format!("--max-ticks requires an integer >= 1\n\n{USAGE}"))?;
                    let n = val
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n >= 1)
                        .ok_or_else(|| {
                            format!("invalid --max-ticks '{val}' (expected integer >= 1)\n\n{USAGE}")
                        })?;
                    max_ticks = Some(n);
                    until_done = true;
                    continue;
                }
                if arg == "--model-dir" {
                    let val = args
                        .next()
                        .ok_or_else(|| format!("--model-dir requires a path\n\n{USAGE}"))?;
                    if model_dir.is_some() {
                        return Err(format!("duplicate --model-dir flag\n\n{USAGE}"));
                    }
                    model_dir = Some(PathBuf::from(val));
                    continue;
                }
                if arg == "--infer-addr" {
                    let val = args
                        .next()
                        .ok_or_else(|| format!("--infer-addr requires HOST:PORT|unix:PATH\n\n{USAGE}"))?;
                    if infer_addr.is_some() {
                        return Err(format!("duplicate --infer-addr flag\n\n{USAGE}"));
                    }
                    infer_addr = Some(val);
                    continue;
                }
                if arg == "--pi" {
                    use_pi = true;
                    continue;
                }
                if arg == "--pi-model" {
                    let val = args
                        .next()
                        .ok_or_else(|| format!("--pi-model requires a model\n\n{USAGE}"))?;
                    use_pi = true;
                    pi_model = Some(val);
                    continue;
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
            let has_openai = openai_flags.api_base.is_some()
                || openai_flags.model.is_some()
                || openai_flags.api_key.is_some();
            if (use_pi || pi_model.is_some()) && has_openai {
                return Err(format!(
                    "--pi/--pi-model cannot be combined with --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            if model_dir.is_some() && (infer_addr.is_some() || use_pi || pi_model.is_some() || has_openai) {
                return Err(format!(
                    "--model-dir cannot be combined with --infer-addr, --pi/--pi-model, or --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            if infer_addr.is_some() && (use_pi || pi_model.is_some() || has_openai) {
                return Err(format!(
                    "--infer-addr cannot be combined with --pi/--pi-model or --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            Ok(DroskaCommand::Run {
                root,
                model_dir,
                infer_addr,
                openai_flags,
                use_pi,
                pi_model,
                until_done,
                max_ticks,
            })
        }
        "proxy" => {
            let mut listen = DEFAULT_PROXY_LISTEN_ADDR.to_owned();
            let mut max_slots = DEFAULT_PROXY_MAX_SLOTS;
            let mut openai_flags = OpenAiCliFlags::default();
            let mut use_pi = false;
            let mut pi_model = None;
            while let Some(arg) = args.next() {
                if arg == "-h" || arg == "--help" {
                    return Ok(DroskaCommand::Help);
                }
                if arg == "--listen" {
                    listen = args.next().ok_or_else(|| {
                        format!("--listen requires HOST:PORT|unix:PATH\n\n{USAGE}")
                    })?;
                    continue;
                }
                if arg == "--max-slots" {
                    let val = args.next().ok_or_else(|| {
                        format!("--max-slots requires an integer >= 1\n\n{USAGE}")
                    })?;
                    max_slots = val
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n >= 1)
                        .ok_or_else(|| {
                            format!("invalid --max-slots '{val}' (expected integer >= 1)\n\n{USAGE}")
                        })?;
                    continue;
                }
                if arg == "--pi" {
                    use_pi = true;
                    continue;
                }
                if arg == "--pi-model" {
                    let val = args
                        .next()
                        .ok_or_else(|| format!("--pi-model requires a model\n\n{USAGE}"))?;
                    use_pi = true;
                    pi_model = Some(val);
                    continue;
                }
                if openai_flags.try_consume(&arg, &mut args)? {
                    continue;
                }
                return Err(format!(
                    "unexpected argument '{arg}' for droska proxy\n\n{USAGE}"
                ));
            }
            let has_openai = openai_flags.api_base.is_some()
                || openai_flags.model.is_some()
                || openai_flags.api_key.is_some();
            if (use_pi || pi_model.is_some()) && has_openai {
                return Err(format!(
                    "--pi/--pi-model cannot be combined with --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            Ok(DroskaCommand::Proxy {
                listen,
                max_slots,
                openai_flags,
                use_pi,
                pi_model,
            })
        }
        "log" => {
            let mut root = None;
            let mut graph = false;
            let mut oneline = false;
            let mut limit = None;
            let mut width = None;
            let mut show_ids = false;
            let mut only = LogKindFilter::All;
            let mut goal_id = None;

            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "-h" | "--help" => return Ok(DroskaCommand::Help),
                    "--root" => parse_root_flag(args.next(), &mut root)?,
                    "--graph" => graph = true,
                    "--oneline" => oneline = true,
                    "--ids" => show_ids = true,
                    "-n" | "--limit" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("{arg} requires an integer\n\n{USAGE}"))?;
                        let n = val
                            .parse::<usize>()
                            .map_err(|_| format!("invalid limit '{val}'\n\n{USAGE}"))?;
                        limit = Some(n);
                    }
                    "-w" | "--width" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("{arg} requires an integer >= 1\n\n{USAGE}"))?;
                        let cols = val
                            .parse::<usize>()
                            .ok()
                            .filter(|&c| c >= 1)
                            .ok_or_else(|| {
                                format!("invalid width '{val}' (expected integer >= 1)\n\n{USAGE}")
                            })?;
                        width = Some(cols);
                    }
                    "--only" => {
                        let val = args
                            .next()
                            .ok_or_else(|| format!("--only requires mikado|ticket|transcript\n\n{USAGE}"))?;
                        only = match val.as_str() {
                            "mikado" => LogKindFilter::Mikado,
                            "ticket" => LogKindFilter::Ticket,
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

            Ok(DroskaCommand::Log(LogOptions {
                root,
                graph,
                oneline,
                limit,
                width,
                show_ids,
                only,
                goal_id,
            }))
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
    droska_graph::mikado_state_label(state)
}

fn id_segment(id: &str, show_ids: bool) -> String {
    if show_ids {
        format!(" {id}")
    } else {
        String::new()
    }
}

fn collect_log_entries(
    root_path: &std::path::Path,
    only: LogKindFilter,
    goal_filter: Option<&str>,
    show_ids: bool,
) -> Result<Vec<UnifiedLogEntry>, String> {
    let root_str = root_path.to_string_lossy().into_owned();
    let mut entries = Vec::new();
    let mut linked_ticket_ids = std::collections::HashSet::new();

    if let Some(gf) = goal_filter {
        let graph = match mikado::dispatch(
            Role::Human,
            &MikadoAction::Get(MikadoGetArgs {
                root: root_str.clone(),
                goal_id: gf.to_owned(),
            }),
        )
        .map_err(|err| err.message)?
        {
            MikadoOutput::Get(g) => g,
            other => unreachable!("unexpected Mikado Get output: {other:?}"),
        };
        for node in &graph.nodes {
            for tid in &node.tickets {
                linked_ticket_ids.insert(tid.clone());
            }
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Mikado) {
        let list = match mikado::dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs {
                root: root_str.clone(),
            }),
        )
        .map_err(|err| err.message)?
        {
            MikadoOutput::List(l) => l,
            other => unreachable!("unexpected Mikado List output: {other:?}"),
        };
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

    if matches!(only, LogKindFilter::All | LogKindFilter::Ticket) {
        let list = match ticket::dispatch(
            Role::Human,
            &TicketAction::List(TicketListArgs {
                root: root_str,
                status: None,
                actor: None,
                subject: None,
                query: None,
            }),
        )
        .map_err(|err| err.message)?
        {
            TicketOutput::List(l) => l,
            other => unreachable!("unexpected ticket List output: {other:?}"),
        };
        for t in list.tickets {
            if goal_filter.is_some() && !linked_ticket_ids.contains(&t.id) {
                continue;
            }
            let tool_note = t
                .tool_call
                .as_ref()
                .map(|tc| format!(" (tool: {})", tc.tool))
                .unwrap_or_default();
            entries.push(UnifiedLogEntry {
                timestamp: t.created_at.clone(),
                kind: "ticket",
                id: t.id,
                status: format!("{:?}", t.status).to_lowercase(),
                summary: format!("{}{tool_note}", t.subject),
                detail: t.observed_outcome,
            });
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Transcript) {
        let list = transcript::list_transcripts(root_path).map_err(|err| err.message)?;
        for t in list {
            if let Some(gf) = goal_filter
                && t.mikado_goal_id.as_deref() != Some(gf)
            {
                continue;
            }
            let mut tags = vec![format!("{} msgs", t.messages.len())];
            if show_ids {
                if let Some(ref gid) = t.mikado_goal_id {
                    tags.push(format!("goal={gid}"));
                }
                if let Some(ref sid) = t.ticket_id {
                    tags.push(format!("ticket={sid}"));
                }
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

fn char_display_width(c: char) -> usize {
    match c {
        '✅' | '❌' | '↩' | '📝' => 2,
        '\u{FE0F}' => 0,
        _ => 1,
    }
}

fn display_width(s: &str) -> usize {
    s.chars().map(char_display_width).sum()
}

fn push_wrapped_line(
    out: &mut String,
    first_prefix: &str,
    cont_prefix: &str,
    body: &str,
    width: Option<usize>,
) {
    let Some(max_width) = width else {
        out.push_str(first_prefix);
        out.push_str(body);
        out.push('\n');
        return;
    };

    let words: Vec<&str> = body.split_whitespace().collect();
    if words.is_empty() {
        out.push_str(first_prefix);
        out.push('\n');
        return;
    }

    let mut current_prefix = first_prefix;
    let mut line = String::new();
    let mut line_len = 0usize;

    for word in words {
        let avail = max_width
            .saturating_sub(display_width(current_prefix))
            .max(1);
        let word_len = display_width(word);

        if line_len > 0 && line_len + 1 + word_len <= avail {
            line.push(' ');
            line.push_str(word);
            line_len += 1 + word_len;
            continue;
        }

        if line_len > 0 {
            out.push_str(current_prefix);
            out.push_str(&line);
            out.push('\n');
            line.clear();
            current_prefix = cont_prefix;
        }

        let mut remaining = word;
        loop {
            let chunk_avail = max_width
                .saturating_sub(display_width(current_prefix))
                .max(1);
            let rem_len = display_width(remaining);
            if rem_len <= chunk_avail {
                line.push_str(remaining);
                line_len = rem_len;
                break;
            }
            let mut acc = 0usize;
            let mut split_byte = remaining.len();
            for (idx, ch) in remaining.char_indices() {
                let w = char_display_width(ch);
                if w > 0 && acc > 0 && acc + w > chunk_avail {
                    split_byte = idx;
                    break;
                }
                acc += w;
            }
            out.push_str(current_prefix);
            out.push_str(&remaining[..split_byte]);
            out.push('\n');
            current_prefix = cont_prefix;
            remaining = &remaining[split_byte..];
        }
    }

    if line_len > 0 {
        out.push_str(current_prefix);
        out.push_str(&line);
        out.push('\n');
    }
}

fn format_log_entries(
    entries: &[UnifiedLogEntry],
    oneline: bool,
    width: Option<usize>,
    show_ids: bool,
) -> String {
    let mut out = String::new();
    for e in entries {
        if oneline {
            let line = format!(
                "{} [{:<10}]{} {:<12} {}",
                e.timestamp,
                e.kind,
                id_segment(&e.id, show_ids),
                e.status,
                e.summary
            );
            push_wrapped_line(&mut out, "", "  ", &line, width);
        } else {
            let id_part = if show_ids {
                format!(" {} ", e.id)
            } else {
                String::new()
            };
            let header = format!(
                "{:<10}{id_part} [{}]  {}",
                e.kind, e.status, e.timestamp
            );
            push_wrapped_line(&mut out, "", "  ", &header, width);
            push_wrapped_line(&mut out, "    ", "    ", &e.summary, width);
            if let Some(ref d) = e.detail {
                let first = d.lines().next().unwrap_or("");
                if !first.is_empty() {
                    push_wrapped_line(&mut out, "    > ", "      ", first, width);
                }
            }
            out.push('\n');
        }
    }
    out
}

fn step_status_icon(status: droska_ui_proto::ActivityStepStatus) -> &'static str {
    match status {
        droska_ui_proto::ActivityStepStatus::Succeeded => "✅",
        droska_ui_proto::ActivityStepStatus::Reverted => "↩️",
        droska_ui_proto::ActivityStepStatus::Failed => "❌",
    }
}

fn format_transcript_step(
    step: &droska_ui_proto::ActivityTranscriptStep,
    show_ids: bool,
) -> String {
    format!(
        "{}{} {}",
        step_status_icon(step.status),
        id_segment(&step.id, show_ids),
        step.label
    )
}

#[cfg(test)]
fn format_transcript_body(
    tr: &droska_protocol::ConversationTranscript,
    linked_ticket: Option<&droska_protocol::Ticket>,
    tool_registry: Option<&droska_tools::ToolRegistry>,
    show_ids: bool,
) -> String {
    let step = droska_graph::build_transcript_step(tr, linked_ticket, tool_registry);
    format_transcript_step(&step, show_ids)
}

#[cfg(test)]
fn format_mikado_state(state: &MikadoLoopState) -> String {
    match state {
        MikadoLoopState::Completed { .. } => "✅".to_owned(),
        other => format!("({})", mikado_state_label(other)),
    }
}

fn format_node_status(status: droska_protocol::MikadoNodeStatus) -> String {
    match status {
        droska_protocol::MikadoNodeStatus::Done => "✅".to_owned(),
        other => format!("({other:?})"),
    }
}

fn format_ticket_status(status: droska_protocol::TicketStatus) -> String {
    match status {
        droska_protocol::TicketStatus::Open => "📝".to_owned(),
        droska_protocol::TicketStatus::GateFailed => "🔧".to_owned(),
        droska_protocol::TicketStatus::Kept => "✅".to_owned(),
        droska_protocol::TicketStatus::Reverted => "↩️".to_owned(),
        other => format!("({other:?})"),
    }
}

fn format_ticket_edge_body(edge: &droska_ui_proto::ActivityTicketEdge, show_ids: bool) -> String {
    format!(
        "[ticket]{} {} {}",
        id_segment(&edge.id, show_ids),
        format_ticket_status(edge.status),
        edge.subject
    )
}

fn node_has_branch_children(node: &droska_ui_proto::ActivityMikadoNode) -> bool {
    node.items.iter().any(|it| {
        matches!(
            it,
            droska_ui_proto::ActivityNodeItem::Ticket(_)
                | droska_ui_proto::ActivityNodeItem::ChildNode(_)
        )
    })
}

fn render_mikado_child_node(
    out: &mut String,
    node: &droska_ui_proto::ActivityMikadoNode,
    parent_prefix: &str,
    is_last: bool,
    width: Option<usize>,
    show_ids: bool,
) {
    let branch = if is_last { "└─● " } else { "├─● " };
    let child_prefix = format!("{parent_prefix}{}", if is_last { "  " } else { "│ " });
    let cont_prefix = if node_has_branch_children(node) {
        format!("{child_prefix}│ ")
    } else {
        format!("{child_prefix}  ")
    };
    let body = format!(
        "[node]{} {} {}",
        id_segment(&node.id, show_ids),
        format_node_status(node.status),
        node.description
    );
    push_wrapped_line(out, &format!("{parent_prefix}{branch}"), &cont_prefix, &body, width);
    render_mikado_node_items(out, &node.items, &child_prefix, width, show_ids);
}

fn render_mikado_node_items(
    out: &mut String,
    items: &[droska_ui_proto::ActivityNodeItem],
    prefix: &str,
    width: Option<usize>,
    show_ids: bool,
) {
    use droska_ui_proto::ActivityNodeItem;

    for (idx, item) in items.iter().enumerate() {
        let has_later_branch = items[idx + 1..]
            .iter()
            .any(|it| matches!(it, ActivityNodeItem::Ticket(_) | ActivityNodeItem::ChildNode(_)));
        let is_last_branch = !has_later_branch;
        match item {
            ActivityNodeItem::Ticket(edge) => {
                let branch = if is_last_branch { "└─● " } else { "├─● " };
                let ticket_child_prefix =
                    format!("{prefix}{}", if is_last_branch { "  " } else { "│ " });
                let has_discovered = !edge.discovered_nodes.is_empty();
                let body_prefix = if has_discovered {
                    format!("{ticket_child_prefix}│ ")
                } else {
                    format!("{ticket_child_prefix}  ")
                };
                let tr_cont = format!("{body_prefix}   ");
                let body = format_ticket_edge_body(edge, show_ids);
                push_wrapped_line(out, &format!("{prefix}{branch}"), &body_prefix, &body, width);
                for tr in &edge.transcripts {
                    let body = format_transcript_step(tr, show_ids);
                    push_wrapped_line(out, &body_prefix, &tr_cont, &body, width);
                }
                for (child_i, child) in edge.discovered_nodes.iter().enumerate() {
                    render_mikado_child_node(
                        out,
                        child,
                        &ticket_child_prefix,
                        child_i + 1 == edge.discovered_nodes.len(),
                        width,
                        show_ids,
                    );
                }
            }
            ActivityNodeItem::Transcript(tr) => {
                let tr_prefix =
                    format!("{prefix}{}", if has_later_branch { "│ " } else { "  " });
                let body = format_transcript_step(tr, show_ids);
                push_wrapped_line(out, &tr_prefix, &format!("{tr_prefix}   "), &body, width);
            }
            ActivityNodeItem::ChildNode(child) => {
                render_mikado_child_node(out, child, prefix, is_last_branch, width, show_ids);
            }
        }
    }
}

fn format_graph_log(
    root_path: &std::path::Path,
    only: LogKindFilter,
    goal_filter: Option<&str>,
    limit: Option<usize>,
    width: Option<usize>,
    show_ids: bool,
) -> String {
    let filter = match only {
        LogKindFilter::All => droska_graph::ActivityGraphFilter::All,
        LogKindFilter::Mikado => droska_graph::ActivityGraphFilter::Mikado,
        LogKindFilter::Ticket => droska_graph::ActivityGraphFilter::Ticket,
        LogKindFilter::Transcript => droska_graph::ActivityGraphFilter::Transcript,
    };
    let graph = droska_graph::build_activity_graph(root_path, filter, goal_filter, limit);
    let mut out = String::new();

    for goal in &graph.goals {
        if !out.is_empty() {
            out.push('\n');
        }
        let state_badge = if goal.completed {
            "✅".to_owned()
        } else {
            format!("({})", goal.loop_state_label.as_deref().unwrap_or("idle"))
        };
        let root_body = format!(
            "[mikado]{} {state_badge} {}",
            id_segment(&goal.id, show_ids),
            goal.description
        );
        let root_cont = if node_has_branch_children(goal) {
            "│ "
        } else {
            "  "
        };
        push_wrapped_line(&mut out, "● ", root_cont, &root_body, width);
        render_mikado_node_items(&mut out, &goal.items, "", width, show_ids);
    }

    for edge in &graph.orphan_tickets {
        if !out.is_empty() {
            out.push('\n');
        }
        let body = format_ticket_edge_body(edge, show_ids);
        push_wrapped_line(&mut out, "● ", "  ", &body, width);
        for tr in &edge.transcripts {
            let body = format_transcript_step(tr, show_ids);
            push_wrapped_line(&mut out, "  ", "     ", &body, width);
        }
    }

    for tr in &graph.orphan_transcripts {
        let body = format_transcript_step(tr, show_ids);
        push_wrapped_line(&mut out, "", "   ", &body, width);
    }

    out
}

fn run_log(opts: &LogOptions) -> Result<(), String> {
    let root_path = resolve_root_arg(opts.root.clone())?;
    let repo_root = ticket::resolve_git_root(&root_path).map_err(|err| err.message)?;
    if opts.graph && !opts.oneline {
        let rendered = format_graph_log(
            &repo_root,
            opts.only,
            opts.goal_id.as_deref(),
            opts.limit,
            opts.width,
            opts.show_ids,
        );
        if rendered.is_empty() {
            println!("(no mikado goals, tickets, or transcripts found)");
        } else {
            print!("{rendered}");
        }
        return Ok(());
    }
    let mut entries =
        collect_log_entries(&repo_root, opts.only, opts.goal_id.as_deref(), opts.show_ids)?;
    if let Some(n) = opts.limit {
        entries.truncate(n);
    }
    if entries.is_empty() {
        println!("(no mikado goals, tickets, or transcripts found)");
    } else {
        print!("{}", format_log_entries(&entries, opts.oneline, opts.width, opts.show_ids));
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
    println!("state={}", mikado_state_label(&graph.loop_state));
    println!("file={}", root_node.file_path);
    Ok(graph)
}

fn list_model_dirs(models_root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(models_root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    dirs
}

fn find_model_candidates(cwd: &Path, home_dir: Option<&Path>) -> Vec<PathBuf> {
    let local = list_model_dirs(&cwd.join(".droska").join("models"));
    if !local.is_empty() {
        return local;
    }
    if let Some(home) = home_dir {
        return list_model_dirs(&home.join(".droska").join("models"));
    }
    Vec::new()
}

fn select_model_from_candidates(
    candidates: &[PathBuf],
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> Result<PathBuf, String> {
    match candidates {
        [] => Err(
            "no model directories found in .droska/models or ~/.droska/models; \
             place (or symlink) a model directory there or pass --model-dir PATH"
                .to_owned(),
        ),
        [only] => Ok(only.clone()),
        many => {
            writeln!(output, "Multiple models found. Select one:")
                .map_err(|err| format!("failed to write model menu: {err}"))?;
            for (idx, path) in many.iter().enumerate() {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("<unknown>");
                writeln!(output, "  {}) {name}", idx + 1)
                    .map_err(|err| format!("failed to write model menu: {err}"))?;
            }
            loop {
                write!(output, "Enter number [1-{}]: ", many.len())
                    .map_err(|err| format!("failed to write prompt: {err}"))?;
                output
                    .flush()
                    .map_err(|err| format!("failed to flush prompt: {err}"))?;
                let mut line = String::new();
                let bytes = input
                    .read_line(&mut line)
                    .map_err(|err| format!("failed to read selection: {err}"))?;
                if bytes == 0 {
                    return Err("aborted model selection (EOF)".to_owned());
                }
                if let Ok(choice) = line.trim().parse::<usize>()
                    && (1..=many.len()).contains(&choice)
                {
                    return Ok(many[choice - 1].clone());
                }
                writeln!(output, "Invalid selection '{}'.", line.trim())
                    .map_err(|err| format!("failed to write prompt: {err}"))?;
            }
        }
    }
}

fn resolve_default_model_dir(cwd: &Path, home_dir: Option<&Path>) -> Result<PathBuf, String> {
    let candidates = find_model_candidates(cwd, home_dir);
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stderr = io::stderr();
    select_model_from_candidates(&candidates, &mut reader, &mut stderr)
}

async fn run_web_server(no_loop: bool, openai: Option<OpenAiConfig>) -> Result<(), String> {
    let initial_dir =
        env::current_dir().map_err(|err| format!("failed to get current directory: {err}"))?;
    let home_dir = env::var_os("HOME").map(PathBuf::from);
    let dist_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../droska-web/dist");

    let (app, loop_handle, backend_desc) = if no_loop {
        (
            droska_server::router(dist_dir, initial_dir, home_dir),
            None,
            "dashboard-only; event loop disabled".to_owned(),
        )
    } else if let Some(cfg) = openai {
        let desc = format!("OpenAI endpoint {} (model: {})", cfg.api_base, cfg.model);
        let runtime = droska_loop::build_agent_runtime(initial_dir.clone(), Some(cfg));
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
    } else {
        let candidates = find_model_candidates(&initial_dir, home_dir.as_deref());
        let (model_dir, desc) = if candidates.is_empty() {
            (None, "local Qwen4".to_owned())
        } else {
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            let mut stderr = io::stderr();
            let dir = select_model_from_candidates(&candidates, &mut reader, &mut stderr)?;
            let desc = format!("model: {}", dir.display());
            (Some(dir), desc)
        };
        let runtime = droska_loop::build_local_qwen4_runtime(initial_dir.clone(), model_dir);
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
    let (listener, addr) = droska_server::bind_loopback_from(DEFAULT_WEB_PORT)
        .await
        .map_err(|err| format!("failed to bind loopback port: {err}"))?;

    println!("droska listening on http://{addr} ({backend_desc})");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|err| format!("HTTP server error: {err}"))?;
    if let Some(handle) = loop_handle {
        handle.abort();
    }
    Ok(())
}

async fn run_headless(
    root: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    infer_addr: Option<String>,
    openai: Option<OpenAiConfig>,
    pi_cfg: Option<droska_agent::pi_backend::PiConfig>,
    until_done: bool,
    max_ticks: Option<usize>,
) -> Result<(), String> {
    let root_path = resolve_root_arg(root)?;
    let repo_root = ticket::resolve_git_root(&root_path).map_err(|err| err.message)?;
    let (backend_desc, runtime) = if let Some(pi) = pi_cfg {
        let desc = format!(
            "using pi CLI (model: {})",
            pi.model.as_deref().unwrap_or("default")
        );
        (
            desc,
            droska_loop::build_pi_agent_runtime(repo_root.clone(), pi),
        )
    } else if let Some(cfg) = openai {
        let desc = format!(
            "using OpenAI endpoint {} (model: {})",
            cfg.api_base, cfg.model
        );
        (
            desc,
            droska_loop::build_agent_runtime(repo_root.clone(), Some(cfg)),
        )
    } else if let Some(addr) = infer_addr {
        let desc = format!("using remote inference server ({addr})");
        (
            desc,
            droska_loop::build_remote_qwen4_runtime(repo_root.clone(), addr),
        )
    } else {
        let resolved_model_dir = match model_dir {
            Some(dir) => dir,
            None => {
                let home_dir = env::var_os("HOME").map(PathBuf::from);
                resolve_default_model_dir(&repo_root, home_dir.as_deref())?
            }
        };
        let desc = format!("using local Qwen4 ({})", resolved_model_dir.display());
        (
            desc,
            droska_loop::build_local_qwen4_runtime(repo_root.clone(), Some(resolved_model_dir)),
        )
    };
    let event_loop = Arc::new(DroskaEventLoop::new(
        repo_root.clone(),
        runtime.registry,
        Some(runtime.verifier),
        Some(runtime.requester),
    ));

    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("\n[droska] shutting down...");
    };
    if until_done {
        println!(
            "droska headless loop running on {} ({backend_desc}; exiting when done)",
            repo_root.display()
        );
        let ticks = event_loop.run_until_done(max_ticks, shutdown).await?;
        println!("[droska] completed in {ticks} tick(s)");
    } else {
        println!(
            "droska headless loop running on {} ({backend_desc}; press Ctrl-C to stop)",
            repo_root.display()
        );
        event_loop.run_until_shutdown(shutdown).await;
    }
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
        DroskaCommand::Serve {
            no_loop,
            openai_flags,
        } => {
            if no_loop {
                run_web_server(true, None).await
            } else {
                match openai_flags.resolve() {
                    Ok(openai) => run_web_server(false, openai).await,
                    Err(err) => Err(err.to_string()),
                }
            }
        }
        DroskaCommand::Goal { root, description } => run_goal(root, description).map(|_| ()),
        DroskaCommand::Run {
            root,
            model_dir,
            infer_addr,
            openai_flags,
            use_pi,
            pi_model,
            until_done,
            max_ticks,
        } => {
            if use_pi {
                let pi_cfg = droska_agent::pi_backend::PiConfig {
                    pi_bin: "pi".to_owned(),
                    model: pi_model,
                    provider: None,
                };
                run_headless(root, None, None, None, Some(pi_cfg), until_done, max_ticks).await
            } else {
                match openai_flags.resolve() {
                    Ok(openai) => {
                        run_headless(root, model_dir, infer_addr, openai, None, until_done, max_ticks)
                            .await
                    }
                    Err(err) => Err(err.to_string()),
                }
            }
        }
        DroskaCommand::Proxy {
            listen,
            max_slots,
            openai_flags,
            use_pi,
            pi_model,
        } => {
            if use_pi {
                let backend = ProxyBackend::Pi(PiConfig {
                    pi_bin: "pi".to_owned(),
                    model: pi_model,
                    provider: None,
                });
                run_backend_proxy(backend, &listen, max_slots).map_err(|err| err.to_string())
            } else {
                match openai_flags.resolve() {
                    Ok(Some(cfg)) => {
                        let backend = ProxyBackend::OpenAi {
                            client: Arc::new(OpenAiClient::new(cfg)),
                            max_tokens: None,
                            temperature: None,
                        };
                        run_backend_proxy(backend, &listen, max_slots)
                            .map_err(|err| err.to_string())
                    }
                    Ok(None) => Err(
                        "droska proxy requires --pi/--pi-model or --api-base/--model (or OPENAI_BASE_URL/OPENAI_MODEL)"
                            .to_owned(),
                    ),
                    Err(err) => Err(err.to_string()),
                }
            }
        }
        DroskaCommand::Log(ref opts) => run_log(opts),
    };

    if let Err(err) = outcome {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

#[allow(dead_code)]
fn format_mikado_goal_list(goals: &[droska_protocol::MikadoGoalSummary]) -> String {
    if goals.is_empty() {
        return "No Mikado goals found.".to_owned();
    }

    goals
        .iter()
        .map(|goal| {
            let marker = if matches!(goal.loop_state, MikadoLoopState::Completed { .. }) {
                "[x]"
            } else {
                "[ ]"
            };
            format!(
                "{marker} {} ({}/{}) {}",
                goal.goal_id, goal.done_nodes, goal.total_nodes, goal.description
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn format_mikado_goal_list_handles_empty_fulfilled_and_open_goals() {
        assert_eq!(format_mikado_goal_list(&[]), "No Mikado goals found.");

        let goals = vec![
            droska_protocol::MikadoGoalSummary {
                goal_id: "goal-1".to_owned(),
                description: "Ship list command".to_owned(),
                loop_state: MikadoLoopState::Completed {
                    goal_id: "goal-1".to_owned(),
                },
                total_nodes: 3,
                done_nodes: 3,
                created_at: "2026-01-01T00:00:00Z".to_owned(),
                updated_at: "2026-01-01T01:00:00Z".to_owned(),
            },
            droska_protocol::MikadoGoalSummary {
                goal_id: "goal-2".to_owned(),
                description: "Add log filtering".to_owned(),
                loop_state: MikadoLoopState::Planning {
                    goal_id: "goal-2".to_owned(),
                    node_id: "node-2".to_owned(),
                },
                total_nodes: 4,
                done_nodes: 1,
                created_at: "2026-01-02T00:00:00Z".to_owned(),
                updated_at: "2026-01-02T01:00:00Z".to_owned(),
            },
        ];

        assert_eq!(
            format_mikado_goal_list(&goals),
            "[x] goal-1 (3/3) Ship list command\n[ ] goal-2 (1/4) Add log filtering"
        );
    }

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
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: false,
                max_ticks: None,
            }
        );
        assert_eq!(
            parse_vec(&["run", "--root", "/repo"]).unwrap(),
            DroskaCommand::Run {
                root: Some(PathBuf::from("/repo")),
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: false,
                max_ticks: None,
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
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags {
                    api_base: Some("http://localhost:8080/v1".to_owned()),
                    model: Some("qwen3".to_owned()),
                    api_key: Some("sk-test".to_owned()),
                },
                use_pi: false,
                pi_model: None,
                until_done: false,
                max_ticks: None,
            }
        );
        assert_eq!(
            parse_vec(&["run", "--until-done"]).unwrap(),
            DroskaCommand::Run {
                root: None,
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: true,
                max_ticks: None,
            }
        );
        assert_eq!(
            parse_vec(&["run", "--max-ticks", "25"]).unwrap(),
            DroskaCommand::Run {
                root: None,
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: true,
                max_ticks: Some(25),
            }
        );
        assert_eq!(
            parse_vec(&[
                "run",
                "--pi",
                "--pi-model",
                "google-ai-ultra/gemini-helium",
                "--until-done",
            ])
            .unwrap(),
            DroskaCommand::Run {
                root: None,
                model_dir: None,
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: true,
                pi_model: Some("google-ai-ultra/gemini-helium".to_owned()),
                until_done: true,
                max_ticks: None,
            }
        );
        assert_eq!(
            parse_vec(&["run", "--model-dir", "/models/qwen4", "--until-done"]).unwrap(),
            DroskaCommand::Run {
                root: None,
                model_dir: Some(PathBuf::from("/models/qwen4")),
                infer_addr: None,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: true,
                max_ticks: None,
            }
        );
        assert_eq!(
            parse_vec(&["run", "--infer-addr", "127.0.0.1:8090", "--until-done"]).unwrap(),
            DroskaCommand::Run {
                root: None,
                model_dir: None,
                infer_addr: Some("127.0.0.1:8090".to_owned()),
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: true,
                max_ticks: None,
            }
        );
        assert!(parse_vec(&["run", "--infer-addr"]).is_err());
        assert!(parse_vec(&["run", "--infer-addr", "127.0.0.1:1", "--infer-addr", "127.0.0.1:2"]).is_err());
        assert!(parse_vec(&["run", "--infer-addr", "127.0.0.1:1", "--model-dir", "/a"]).is_err());
        assert!(parse_vec(&["run", "--infer-addr", "127.0.0.1:1", "--pi"]).is_err());
        assert!(parse_vec(&["run", "--infer-addr", "127.0.0.1:1", "--api-base", "http://x"]).is_err());
        assert!(parse_vec(&["run", "--model-dir"]).is_err());
        assert!(parse_vec(&["run", "--model-dir", "/a", "--model-dir", "/b"]).is_err());
        assert!(parse_vec(&["run", "--model-dir", "/a", "--pi"]).is_err());
        assert!(parse_vec(&["run", "--model-dir", "/a", "--api-base", "http://x"]).is_err());
        assert!(parse_vec(&["run", "--max-ticks", "0"]).is_err());
        assert!(parse_vec(&["run", "--max-ticks"]).is_err());
        assert!(parse_vec(&["run", "--root"]).is_err());
        assert!(parse_vec(&["run", "--api-base"]).is_err());
        assert!(parse_vec(&["run", "--model"]).is_err());
        assert!(parse_vec(&["run", "--api-key"]).is_err());
        assert!(parse_vec(&["run", "extra"]).is_err());
        assert_eq!(
            parse_vec(&[]).unwrap(),
            DroskaCommand::Serve {
                no_loop: false,
                openai_flags: OpenAiCliFlags::default(),
            }
        );
        assert_eq!(
            parse_vec(&["serve"]).unwrap(),
            DroskaCommand::Serve {
                no_loop: false,
                openai_flags: OpenAiCliFlags::default(),
            }
        );
        assert_eq!(parse_vec(&["serve", "--help"]).unwrap(), DroskaCommand::Help);
        assert_eq!(parse_vec(&["serve", "-h"]).unwrap(), DroskaCommand::Help);
        assert_eq!(
            parse_vec(&["serve", "--no-loop"]).unwrap(),
            DroskaCommand::Serve {
                no_loop: true,
                openai_flags: OpenAiCliFlags::default(),
            }
        );
        assert_eq!(
            parse_vec(&[
                "serve",
                "--api-base",
                "http://127.0.0.1:8080/v1",
                "--model",
                "qwen3",
                "--api-key",
                "tok",
            ])
            .unwrap(),
            DroskaCommand::Serve {
                no_loop: false,
                openai_flags: OpenAiCliFlags {
                    api_base: Some("http://127.0.0.1:8080/v1".to_owned()),
                    model: Some("qwen3".to_owned()),
                    api_key: Some("tok".to_owned()),
                },
            }
        );
        assert!(parse_vec(&["serve", "--no-loop", "--api-base", "http://127.0.0.1:8080/v1"]).is_err());
        assert!(parse_vec(&["serve", "--bogus"]).is_err());
        assert!(parse_vec(&["serve", "--api-base"]).is_err());
        assert!(parse_vec(&["bogus"]).is_err());

        assert_eq!(
            parse_vec(&[
                "proxy",
                "--listen",
                "unix:/tmp/a.sock",
                "--max-slots",
                "8",
                "--pi",
                "--pi-model",
                "google-ai-ultra/gemini-helium",
            ])
            .unwrap(),
            DroskaCommand::Proxy {
                listen: "unix:/tmp/a.sock".to_owned(),
                max_slots: 8,
                openai_flags: OpenAiCliFlags::default(),
                use_pi: true,
                pi_model: Some("google-ai-ultra/gemini-helium".to_owned()),
            }
        );
        assert_eq!(
            parse_vec(&[
                "proxy",
                "--api-base",
                "http://localhost:8080/v1",
                "--model",
                "qwen3",
            ])
            .unwrap(),
            DroskaCommand::Proxy {
                listen: DEFAULT_PROXY_LISTEN_ADDR.to_owned(),
                max_slots: DEFAULT_PROXY_MAX_SLOTS,
                openai_flags: OpenAiCliFlags {
                    api_base: Some("http://localhost:8080/v1".to_owned()),
                    model: Some("qwen3".to_owned()),
                    api_key: None,
                },
                use_pi: false,
                pi_model: None,
            }
        );
        assert!(parse_vec(&["proxy", "--pi", "--api-base", "http://x"]).is_err());
        assert!(parse_vec(&["proxy", "--max-slots", "0"]).is_err());
        assert!(parse_vec(&["proxy", "--listen"]).is_err());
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

        let goal_file = dir.join(format!(".droska/mikado/{}.md", graph.goal_id));
        let markdown = fs::read_to_string(&goal_file).unwrap();
        assert!(markdown.contains("## Description\n\nAdd AGENTS.md to repo root\n"));
        assert!(!markdown.contains("Acceptance Criteria"));
        assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn graph_log_renders_nested_mikado_prerequisites_recursively() {
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoPrerequisiteSpec, MikadoStartExperimentArgs,
        };

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("droska-cli-graph-{}-{id}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Graph Test"],
            vec!["config", "user.email", "graph@droska.local"],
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

        let root = dir.to_string_lossy().into_owned();
        let goal = run_goal(Some(dir.clone()), "Root goal".to_owned()).unwrap();
        let after_children = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                parent_node_id: goal.goal_id.clone(),
                prerequisites: vec![
                    MikadoPrerequisiteSpec {
                        description: "Child A".to_owned(),
                    },
                    MikadoPrerequisiteSpec {
                        description: "Child B".to_owned(),
                    },
                ],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let root_node = after_children
            .nodes
            .iter()
            .find(|n| n.id == goal.goal_id)
            .unwrap();
        let child_a_id = root_node.children[0].clone();
        let child_b_id = root_node.children[1].clone();

        let after_grandchild = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                parent_node_id: child_a_id.clone(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: "Grandchild A1".to_owned(),
                }],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        let grandchild_id = after_grandchild
            .nodes
            .iter()
            .find(|n| n.id == child_a_id)
            .unwrap()
            .children[0]
            .clone();

        mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root,
                goal_id: goal.goal_id.clone(),
                node_id: grandchild_id.clone(),
                subject: "Try grandchild".to_owned(),
                rationale: "Graph nesting test.".to_owned(),
                tool_call: None,
                predicted_outcome: "Nested cleanly.".to_owned(),
                model: None,
            }),
        )
        .unwrap();

        let rendered = format_graph_log(&dir, LogKindFilter::All, None, None, None, false);
        assert!(!rendered.contains(&goal.goal_id));
        assert!(!rendered.contains(&child_a_id));
        assert!(!rendered.contains(&grandchild_id));
        assert!(!rendered.contains(&child_b_id));
        let lines: Vec<&str> = rendered.lines().collect();
        let expected = [
            "● [mikado] (experimenting) Root goal",
            "├─● [node] (Pending) Child A",
            "│ └─● [node] (Experimenting) Grandchild A1",
            "│   └─● [ticket] 📝 Try grandchild",
            "└─● [node] (Pending) Child B",
        ];
        assert_eq!(lines, expected);

        let wrapped = format_graph_log(&dir, LogKindFilter::All, None, None, Some(40), false);
        assert!(wrapped.lines().all(|l| display_width(l) <= 40));
        assert!(wrapped.contains("├─● [node]"));
        assert!(wrapped.contains("│ └─● [node]"));
        assert!(wrapped.contains("│   └─● [ticket]"));

        let with_ids = format_graph_log(&dir, LogKindFilter::All, None, None, None, true);
        assert!(with_ids.contains(&goal.goal_id));
        assert!(with_ids.contains(&child_a_id));
        assert!(with_ids.contains(&grandchild_id));
        assert!(with_ids.contains(&child_b_id));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_width_flag_parsing_and_wrapping() {
        let parse_vec = |items: &[&str]| {
            parse_args(items.iter().map(|s| (*s).to_owned()))
        };
        assert_eq!(
            parse_vec(&["log", "--graph", "--width", "40"]).unwrap(),
            DroskaCommand::Log(LogOptions {
                root: None,
                graph: true,
                oneline: false,
                limit: None,
                width: Some(40),
                show_ids: false,
                only: LogKindFilter::All,
                goal_id: None,
            })
        );
        assert_eq!(
            parse_vec(&["log", "-w", "40", "--ids"]).unwrap(),
            DroskaCommand::Log(LogOptions {
                root: None,
                graph: false,
                oneline: false,
                limit: None,
                width: Some(40),
                show_ids: true,
                only: LogKindFilter::All,
                goal_id: None,
            })
        );
        assert!(parse_vec(&["log", "--width", "0"]).is_err());
        assert!(parse_vec(&["log", "--width", "abc"]).is_err());
        assert!(parse_vec(&["log", "--width"]).is_err());

        let mut unwrapped = String::new();
        push_wrapped_line(
            &mut unwrapped,
            "* ",
            "| ",
            "a very long line that should remain untouched without width",
            None,
        );
        assert_eq!(
            unwrapped,
            "* a very long line that should remain untouched without width\n"
        );

        let mut wrapped = String::new();
        push_wrapped_line(
            &mut wrapped,
            "* ",
            "| ",
            "Consolidate formatting into src/format.rs and remove obsolete files cleanly",
            Some(40),
        );
        let wlines: Vec<&str> = wrapped.lines().collect();
        assert!(wlines.len() >= 2);
        assert!(wlines[0].starts_with("* "));
        assert!(wlines[1..].iter().all(|l| l.starts_with("| ")));
        assert!(wlines.iter().all(|l| l.chars().count() <= 40));

        let mut split_long = String::new();
        let long_tok = format!("{} end", "x".repeat(55));
        push_wrapped_line(&mut split_long, "* ", "| ", &long_tok, Some(40));
        let slines: Vec<&str> = split_long.lines().collect();
        assert!(slines.len() == 2);
        assert!(slines[0].starts_with("* "));
        assert!(slines[1].starts_with("| "));
        assert!(slines[1].ends_with(" end"));
        assert!(slines.iter().all(|l| l.chars().count() <= 40));
    }

    #[test]
    fn graph_status_icons_and_display_width_wrapping() {
        let make_tr = |id: &str, role: Role, phase: &str, outcome| {
            droska_protocol::ConversationTranscript {
                id: id.to_owned(),
                role,
                phase: phase.to_owned(),
                mikado_goal_id: None,
                mikado_node_id: None,
                ticket_id: None,
                model: None,
                temperature: None,
                max_tokens: None,
                seed: None,
                started_at: "2026-01-01T00:00:00Z".to_owned(),
                finished_at: "2026-01-01T00:00:01Z".to_owned(),
                outcome,
                error: None,
                tools: Vec::new(),
                messages: Vec::new(),
                token_trace: None,
            }
        };

        let ok = make_tr(
            "tr-ok",
            Role::Requester,
            "plan_experiment",
            droska_protocol::TranscriptOutcome::Succeeded,
        );
        let fail = make_tr(
            "tr-fail",
            Role::ToolExecutor,
            "execute_ticket_tool",
            droska_protocol::TranscriptOutcome::Failed,
        );

        assert_eq!(
            format_transcript_body(&ok, None, None, false),
            "✅ Requester/plan_experiment (0 msgs)"
        );
        assert_eq!(
            format_transcript_body(&fail, None, None, false),
            "❌ Tool/execute_ticket_tool"
        );
        assert_eq!(
            format_transcript_body(&ok, None, None, true),
            "✅ tr-ok Requester/plan_experiment (0 msgs)"
        );
        let exec_rust = make_tr(
            "tr-rust",
            Role::ToolExecutor,
            "tool:edit_file",
            droska_protocol::TranscriptOutcome::Succeeded,
        );
        let exec_rust_fail = make_tr(
            "tr-rust-fail",
            Role::ToolExecutor,
            "tool:rust__rename_symbol",
            droska_protocol::TranscriptOutcome::Failed,
        );
        let exec_wizard = make_tr(
            "tr-wiz",
            Role::ToolExecutor,
            "single_shot_wizard:remove_file",
            droska_protocol::TranscriptOutcome::Succeeded,
        );
        assert_eq!(
            format_transcript_body(&exec_rust, None, None, false),
            "✅ Tool/edit_file"
        );
        assert_eq!(
            format_transcript_body(&exec_rust_fail, None, None, false),
            "❌ Tool/rust__rename_symbol"
        );
        assert_eq!(
            format_transcript_body(&exec_wizard, None, None, false),
            "✅ Wizard/remove_file"
        );

        let make_verdict_tr = |id: &str, outcome, tool_name: Option<&str>| {
            let mut tr = make_tr(id, Role::Verifier, "verify", outcome);
            if let Some(name) = tool_name {
                tr.messages.push(droska_protocol::TranscriptMessage {
                    role: droska_protocol::TranscriptMessageRole::Assistant,
                    content: None,
                    reasoning: None,
                    tool_calls: vec![droska_protocol::TranscriptToolCall {
                        call_id: None,
                        name: name.to_owned(),
                        arguments: serde_json::json!({}),
                    }],
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: None,
                    generated_tokens: None,
                });
            }
            tr
        };
        let make_ticket = |status| droska_protocol::Ticket {
            id: "ticket-1".to_owned(),
            file_path: ".droska/tickets/ticket-1.md".to_owned(),
            parents: Vec::new(),
            children: Vec::new(),
            is_tip: true,
            status,
            subject: "s".to_owned(),
            actor: droska_protocol::Actor::Agent,
            model: None,
            executed_by: None,
            verified_by: None,
            reverted_by: None,
            created_at: "2026-01-01T00:00:00Z".to_owned(),
            executed_at: None,
            revert_requested_at: None,
            closed_at: None,
            rationale: "r".to_owned(),
            tool_call: None,
            review_gate: None,
            gate_revisions: 0,
            max_gate_revisions: 0,
            last_gate_failure: None,
            predicted_outcome: "p".to_owned(),
            execution_summary: None,
            observed_outcome: None,
            failure_hypothesis: None,
            revert_summary: None,
        };
        let ver_revert = make_verdict_tr(
            "tr-v-rev",
            droska_protocol::TranscriptOutcome::Succeeded,
            Some("revert"),
        );
        let ver_keep = make_verdict_tr(
            "tr-v-keep",
            droska_protocol::TranscriptOutcome::Succeeded,
            Some("keep"),
        );
        let ver_fail = make_verdict_tr(
            "tr-v-fail",
            droska_protocol::TranscriptOutcome::Failed,
            None,
        );
        let mut ticket_edit = make_ticket(droska_protocol::TicketStatus::Kept);
        ticket_edit.tool_call = Some(droska_protocol::TicketToolCall {
            tool: "edit_file".to_owned(),
            args: serde_json::json!({}),
        });
        let legacy_exec = make_tr(
            "tr-legacy-exec",
            Role::ToolExecutor,
            "execute_ticket_tool",
            droska_protocol::TranscriptOutcome::Succeeded,
        );
        assert_eq!(
            format_transcript_body(&legacy_exec, Some(&ticket_edit), None, false),
            "✅ Tool/edit_file"
        );
        let ticket_rev = make_ticket(droska_protocol::TicketStatus::Reverted);
        assert_eq!(
            format_transcript_body(&ver_revert, None, None, false),
            "↩️ Verifier/verify (1 msgs)"
        );
        assert_eq!(
            format_transcript_body(&ver_keep, None, None, false),
            "✅ Verifier/verify (1 msgs)"
        );
        assert_eq!(
            format_transcript_body(&ver_keep, Some(&ticket_rev), None, false),
            "↩️ Verifier/verify (1 msgs)"
        );
        assert_eq!(
            format_transcript_body(&ver_fail, None, None, false),
            "❌ Verifier/verify (0 msgs)"
        );

        let mut boundary_word = String::new();
        let word_input = format!("{} ✅", "a".repeat(36));
        push_wrapped_line(&mut boundary_word, "* ", "| ", &word_input, Some(40));
        let blines: Vec<&str> = boundary_word.lines().collect();
        assert_eq!(blines.len(), 2);
        assert_eq!(blines[1], "| ✅");
        assert!(blines.iter().all(|l| display_width(l) <= 40));

        let mut boundary_split = String::new();
        let split_input = format!("{}❌b", "a".repeat(37));
        push_wrapped_line(&mut boundary_split, "* ", "| ", &split_input, Some(40));
        let slines: Vec<&str> = boundary_split.lines().collect();
        assert_eq!(slines.len(), 2);
        assert_eq!(slines[1], "| ❌b");
        assert!(slines.iter().all(|l| display_width(l) <= 40));

        assert_eq!(
            format_mikado_state(&MikadoLoopState::Completed {
                goal_id: "g".to_owned()
            }),
            "✅"
        );
        assert_eq!(format_mikado_state(&MikadoLoopState::Idle), "(idle)");
        assert_eq!(
            format_node_status(droska_protocol::MikadoNodeStatus::Done),
            "✅"
        );
        assert_eq!(
            format_node_status(droska_protocol::MikadoNodeStatus::Pending),
            "(Pending)"
        );
        assert_eq!(
            format_ticket_status(droska_protocol::TicketStatus::Reverted),
            "↩️"
        );
        assert_eq!(
            format_ticket_status(droska_protocol::TicketStatus::Kept),
            "✅"
        );
        assert_eq!(
            format_ticket_status(droska_protocol::TicketStatus::Open),
            "📝"
        );
        assert_eq!(
            format_ticket_status(droska_protocol::TicketStatus::AwaitingVerification),
            "(AwaitingVerification)"
        );
        assert_eq!(display_width("📝"), 2);

        assert_eq!(display_width("↩️"), 2);
        let mut uturn_split = String::new();
        let uturn_input = format!("{}↩️b", "a".repeat(37));
        push_wrapped_line(&mut uturn_split, "* ", "| ", &uturn_input, Some(40));
        let ulines: Vec<&str> = uturn_split.lines().collect();
        assert_eq!(ulines.len(), 2);
        assert_eq!(ulines[1], "| ↩️b");
        assert!(ulines.iter().all(|l| display_width(l) <= 40));

        let mut uturn_tight = String::new();
        push_wrapped_line(&mut uturn_tight, "* ", "| ", "↩️x", Some(3));
        let tlines: Vec<&str> = uturn_tight.lines().collect();
        assert_eq!(tlines[0], "* ↩️");
        assert_eq!(tlines[1], "| x");
    }

    #[test]
    fn graph_log_nests_discovered_prerequisites_under_triggering_ticket_edge() {
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoPrerequisiteSpec, MikadoStartExperimentArgs,
            TicketKeepArgs, TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketRequestRevertArgs,
        };

        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-cli-edge-graph-{}-{id}",
            process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Edge Graph Test"],
            vec!["config", "user.email", "edge@droska.local"],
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

        let root = dir.to_string_lossy().into_owned();
        let goal = run_goal(Some(dir.clone()), "Root goal".to_owned()).unwrap();
        let sim1 = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Attempt 1".to_owned(),
                rationale: "Initial attempt.".to_owned(),
                tool_call: None,
                predicted_outcome: "Goal works.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out.ticket.id,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: sim1.clone(),
                execution_summary: "Attempt 1 ran.".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root.clone(),
                id: sim1.clone(),
                observed_outcome: "Missing prerequisites.".to_owned(),
                failure_hypothesis: "Need Child A and Child B.".to_owned(),
            }),
        )
        .unwrap();
        mikado::sync_active_experiment(&dir).unwrap().unwrap();

        let after_prereqs = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                parent_node_id: goal.goal_id.clone(),
                prerequisites: vec![
                    MikadoPrerequisiteSpec {
                        description: "Child A".to_owned(),
                    },
                    MikadoPrerequisiteSpec {
                        description: "Child B".to_owned(),
                    },
                ],
            }),
        )
        .unwrap()
        {
            MikadoOutput::AddPrerequisites(g) => g,
            other => panic!("expected AddPrerequisites, got {other:?}"),
        };
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkReverted(TicketMarkRevertedArgs {
                root: root.clone(),
                id: sim1.clone(),
                revert_summary: "Reverted Attempt 1.".to_owned(),
            }),
        )
        .unwrap();
        let make_plan_tr = |id: &str, ticket_id: &str, ts: &str| {
            droska_protocol::ConversationTranscript {
                id: id.to_owned(),
                role: Role::Requester,
                phase: "plan_experiment".to_owned(),
                mikado_goal_id: None,
                mikado_node_id: None,
                ticket_id: Some(ticket_id.to_owned()),
                model: None,
                temperature: None,
                max_tokens: None,
                seed: None,
                started_at: ts.to_owned(),
                finished_at: ts.to_owned(),
                outcome: droska_protocol::TranscriptOutcome::Succeeded,
                error: None,
                tools: Vec::new(),
                messages: Vec::new(),
                token_trace: None,
            }
        };
        transcript::record_transcript(
            &dir,
            &make_plan_tr("20261221T000001Z-aaaaaa", &sim1, "2026-12-21T00:00:01Z"),
        )
        .unwrap();

        let root_node = after_prereqs
            .nodes
            .iter()
            .find(|n| n.id == goal.goal_id)
            .unwrap();
        let child_a_id = root_node.children[0].clone();
        let child_b_id = root_node.children[1].clone();

        for (child_id, subject) in [(&child_a_id, "Solve A"), (&child_b_id, "Solve B")] {
            let sid = match mikado::dispatch(
                Role::Requester,
                &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                    root: root.clone(),
                    goal_id: goal.goal_id.clone(),
                    node_id: child_id.clone(),
                    subject: subject.to_owned(),
                    rationale: "Solve prereq.".to_owned(),
                    tool_call: None,
                    predicted_outcome: "Prereq done.".to_owned(),
                    model: None,
                }),
            )
            .unwrap()
            {
                MikadoOutput::StartExperiment(out) => out.ticket.id,
                other => panic!("expected StartExperiment, got {other:?}"),
            };
            ticket::dispatch(
                Role::ToolExecutor,
                &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                    root: root.clone(),
                    id: sid.clone(),
                    execution_summary: "Done.".to_owned(),
                }),
            )
            .unwrap();
            ticket::dispatch(
                Role::Verifier,
                &TicketAction::Keep(TicketKeepArgs {
                    root: root.clone(),
                    id: sid,
                    observed_outcome: "Verified.".to_owned(),
                }),
            )
            .unwrap();
            mikado::sync_active_experiment(&dir).unwrap().unwrap();
        }

        let sim2 = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Attempt 2".to_owned(),
                rationale: "Retry after prereqs.".to_owned(),
                tool_call: None,
                predicted_outcome: "Goal works.".to_owned(),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(out) => out.ticket.id,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root.clone(),
                id: sim2.clone(),
                execution_summary: "Attempt 2 ran.".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::Keep(TicketKeepArgs {
                root,
                id: sim2.clone(),
                observed_outcome: "Verified.".to_owned(),
            }),
        )
        .unwrap();
        transcript::record_transcript(
            &dir,
            &make_plan_tr("20261221T000002Z-bbbbbb", &sim2, "2026-12-21T00:00:02Z"),
        )
        .unwrap();
        mikado::sync_active_experiment(&dir).unwrap().unwrap();

        let rendered = format_graph_log(&dir, LogKindFilter::All, None, None, None, false);
        let expected = [
            "● [mikado] ✅ Root goal",
            "├─● [ticket] ↩️ Attempt 1",
            "│ │ ✅ Requester/plan_experiment (0 msgs)",
            "│ ├─● [node] ✅ Child A",
            "│ │ └─● [ticket] ✅ Solve A",
            "│ └─● [node] ✅ Child B",
            "│   └─● [ticket] ✅ Solve B",
            "└─● [ticket] ✅ Attempt 2",
            "    ✅ Requester/plan_experiment (0 msgs)",
        ];
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines, expected);

        let wrapped = format_graph_log(&dir, LogKindFilter::All, None, None, Some(40), false);
        assert!(wrapped.lines().all(|l| display_width(l) <= 40));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_discovery_prefers_project_then_home_and_prompts_when_multiple() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("droska-model-discovery-{}-{id}", process::id()));
        let project = root.join("proj");
        let home = root.join("home");
        fs::create_dir_all(project.join(".droska/models")).unwrap();
        fs::create_dir_all(home.join(".droska/models/home-a")).unwrap();

        // Empty project .droska/models falls back to home.
        let candidates = find_model_candidates(&project, Some(&home));
        assert_eq!(candidates, vec![home.join(".droska/models/home-a")]);

        // Project models override home.
        let proj_a = project.join(".droska/models/proj-a");
        let proj_b = project.join(".droska/models/proj-b");
        fs::create_dir_all(&proj_a).unwrap();
        fs::create_dir_all(&proj_b).unwrap();
        let candidates = find_model_candidates(&project, Some(&home));
        assert_eq!(candidates, vec![proj_a.clone(), proj_b.clone()]);

        // Single candidate auto-selects without reading stdin.
        let mut empty_in = io::Cursor::new(b"");
        let mut out = Vec::new();
        let picked = select_model_from_candidates(&[proj_a.clone()], &mut empty_in, &mut out).unwrap();
        assert_eq!(picked, proj_a);
        assert!(out.is_empty());

        // Multiple candidates retry invalid input and return chosen entry.
        let mut input = io::Cursor::new(b"nope\n2\n");
        let mut out = Vec::new();
        let picked = select_model_from_candidates(&candidates, &mut input, &mut out).unwrap();
        assert_eq!(picked, proj_b);

        // No candidates errors clearly.
        let mut empty_in = io::Cursor::new(b"");
        let mut out = Vec::new();
        assert!(select_model_from_candidates(&[], &mut empty_in, &mut out).is_err());

        let _ = fs::remove_dir_all(&root);
    }
}
