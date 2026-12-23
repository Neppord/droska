use std::env;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use droska_agent::openai::{OpenAiCliFlags, OpenAiConfig};
use droska_protocol::{
    MikadoAction, MikadoCreateGoalArgs, MikadoGetArgs, MikadoGoalGraph, MikadoListArgs,
    MikadoLoopState, MikadoOutput, Role, SimAction, SimListArgs, SimOutput,
};
use droska_server::event_loop::DroskaEventLoop;
use droska_tools::{mikado, sim, transcript};

const USAGE: &str = "\
usage: droska <command> [options]

Commands:
  goal [--root PATH] [--] <DESCRIPTION...>                               Add a Mikado goal
  run  [--root PATH] [--until-done] [--max-ticks N] [--model-dir PATH | --pi [--pi-model MODEL] | --api-base URL --model NAME [--api-key KEY]]
                                                                         Run the headless loop (until Ctrl-C, or until done)
  log  [--root PATH] [--graph] [--oneline] [-n N] [-w|--width COLS] [--ids] [--only mikado|sim|transcript] [--goal ID]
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
    Goal {
        root: Option<PathBuf>,
        description: String,
    },
    Run {
        root: Option<PathBuf>,
        model_dir: Option<PathBuf>,
        openai_flags: OpenAiCliFlags,
        use_pi: bool,
        pi_model: Option<String>,
        until_done: bool,
        max_ticks: Option<usize>,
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
            let mut model_dir = None;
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
            if model_dir.is_some() && (use_pi || pi_model.is_some() || has_openai) {
                return Err(format!(
                    "--model-dir cannot be combined with --pi/--pi-model or --api-base/--model/--api-key\n\n{USAGE}"
                ));
            }
            Ok(DroskaCommand::Run {
                root,
                model_dir,
                openai_flags,
                use_pi,
                pi_model,
                until_done,
                max_ticks,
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
    match state {
        MikadoLoopState::Idle => "idle",
        MikadoLoopState::Planning { .. } => "planning",
        MikadoLoopState::Experimenting { .. } => "experimenting",
        MikadoLoopState::DiscoveringPrerequisites { .. } => "discovering",
        MikadoLoopState::Completed { .. } => "completed",
    }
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
    let mut linked_sim_ids = std::collections::HashSet::new();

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
            for tid in &node.sim_tickets {
                linked_sim_ids.insert(tid.clone());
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

    if matches!(only, LogKindFilter::All | LogKindFilter::Sim) {
        let list = match sim::dispatch(
            Role::Human,
            &SimAction::List(SimListArgs {
                root: root_str,
                status: None,
                actor: None,
                subject: None,
                query: None,
            }),
        )
        .map_err(|err| err.message)?
        {
            SimOutput::List(l) => l,
            other => unreachable!("unexpected SIM List output: {other:?}"),
        };
        for t in list.tickets {
            if goal_filter.is_some() && !linked_sim_ids.contains(&t.id) {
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
                if let Some(ref sid) = t.sim_ticket_id {
                    tags.push(format!("sim={sid}"));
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

struct GraphRenderCtx<'a> {
    goal_id: &'a str,
    node_by_id: &'a std::collections::HashMap<&'a str, &'a droska_protocol::MikadoNode>,
    sim_by_id: &'a std::collections::HashMap<&'a str, &'a droska_protocol::SimTicket>,
    tool_registry: Option<&'a droska_tools::ToolRegistry>,
    all_transcripts: &'a [droska_protocol::ConversationTranscript],
    seen_sims: &'a mut std::collections::HashSet<String>,
    seen_transcripts: &'a mut std::collections::HashSet<String>,
    width: Option<usize>,
    show_ids: bool,
    out: &'a mut String,
}

fn transcript_icon(
    tr: &droska_protocol::ConversationTranscript,
    linked_sim: Option<&droska_protocol::SimTicket>,
) -> &'static str {
    if tr.outcome == droska_protocol::TranscriptOutcome::Failed {
        return "❌";
    }
    if tr.role == Role::Verifier && tr.phase == "verify" {
        let called_revert = tr.messages.iter().rev().find_map(|m| {
            m.tool_calls.iter().rev().find_map(|tc| match tc.name.as_str() {
                "revert" => Some(true),
                "keep" => Some(false),
                _ => None,
            })
        });
        let sim_reverted = linked_sim.is_some_and(|t| {
            matches!(
                t.status,
                droska_protocol::SimStatus::RevertRequested
                    | droska_protocol::SimStatus::Reverted
            )
        });
        if called_revert == Some(true) || sim_reverted {
            return "↩️";
        }
    }
    "✅"
}

fn format_transcript_body(
    tr: &droska_protocol::ConversationTranscript,
    linked_sim: Option<&droska_protocol::SimTicket>,
    tool_registry: Option<&droska_tools::ToolRegistry>,
    show_ids: bool,
) -> String {
    let icon = transcript_icon(tr, linked_sim);
    let id_seg = id_segment(&tr.id, show_ids);
    if tr.role == Role::ToolExecutor {
        if let Some(name) = tr.phase.strip_prefix("tool:") {
            return format!("{icon}{id_seg} Tool/{name}");
        }
        if let Some(name) = tr
            .phase
            .strip_prefix("single_shot_wizard:")
            .or_else(|| tr.phase.strip_prefix("multi_shot_wizard:"))
        {
            return format!("{icon}{id_seg} Wizard/{name}");
        }
        if tr.phase == "execute_sim_tool" {
            let tool_name = linked_sim
                .and_then(|t| t.tool_call.as_ref())
                .map(|tc| tc.tool.as_str())
                .or_else(|| tr.messages.iter().rev().find_map(|m| m.tool_name.as_deref()));
            if let Some(name) = tool_name {
                let prefix = match tool_registry
                    .and_then(|r| r.descriptor(name))
                    .map(|d| d.backend)
                {
                    Some(
                        droska_protocol::ToolBackendKind::SingleShotWizard
                        | droska_protocol::ToolBackendKind::MultiShotWizard,
                    ) => "Wizard",
                    _ => "Tool",
                };
                return format!("{icon}{id_seg} {prefix}/{name}");
            }
            return format!("{icon}{id_seg} Tool/{}", tr.phase);
        }
    }
    format!(
        "{icon}{id_seg} {:?}/{} ({} msgs)",
        tr.role,
        tr.phase,
        tr.messages.len()
    )
}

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

fn format_sim_status(status: droska_protocol::SimStatus) -> String {
    match status {
        droska_protocol::SimStatus::Open => "📝".to_owned(),
        droska_protocol::SimStatus::Kept => "✅".to_owned(),
        droska_protocol::SimStatus::Reverted => "↩️".to_owned(),
        other => format!("({other:?})"),
    }
}

fn format_sim_body(t: &droska_protocol::SimTicket, show_ids: bool) -> String {
    format!(
        "[sim]{} {} {}",
        id_segment(&t.id, show_ids),
        format_sim_status(t.status),
        t.subject
    )
}

fn timestamp_sort_key(ts: &str) -> (&str, &str) {
    let trimmed = ts.strip_suffix('Z').unwrap_or(ts);
    match trimmed.split_once('.') {
        Some((sec, frac)) => (sec, frac),
        None => (trimmed, ""),
    }
}

fn node_has_tree_children(node: &droska_protocol::MikadoNode) -> bool {
    !node.sim_tickets.is_empty() || !node.children.is_empty()
}

fn render_mikado_child_node(
    ctx: &mut GraphRenderCtx<'_>,
    node_id: &str,
    parent_prefix: &str,
    is_last: bool,
) {
    let node = ctx.node_by_id[node_id];
    let node_first = node
        .description
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("(no description)");
    let branch = if is_last { "└─● " } else { "├─● " };
    let child_prefix = format!("{parent_prefix}{}", if is_last { "  " } else { "│ " });
    let cont_prefix = if node_has_tree_children(node) {
        format!("{child_prefix}│ ")
    } else {
        format!("{child_prefix}  ")
    };
    let body = format!(
        "[node]{} {} {node_first}",
        id_segment(&node.id, ctx.show_ids),
        format_node_status(node.status)
    );
    push_wrapped_line(ctx.out, &format!("{parent_prefix}{branch}"), &cont_prefix, &body, ctx.width);
    render_mikado_node_children(ctx, node_id, &child_prefix);
}

fn render_mikado_node_children(ctx: &mut GraphRenderCtx<'_>, node_id: &str, prefix: &str) {
    use std::collections::HashMap;

    let node = ctx.node_by_id[node_id];
    let mut children_by_sim: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut direct_children: Vec<&str> = Vec::new();
    for child_id in &node.children {
        let child = ctx.node_by_id[child_id.as_str()];
        if let Some(sid) = child.discovered_by_sim_ticket.as_deref()
            && node.sim_tickets.iter().any(|s| s == sid)
        {
            children_by_sim.entry(sid).or_default().push(child_id.as_str());
        } else {
            direct_children.push(child_id.as_str());
        }
    }

    enum NodeItem<'a> {
        Sim(&'a str),
        NodeTranscript(&'a droska_protocol::ConversationTranscript),
        DirectChild(&'a str),
    }

    type NodeSortKey<'a> = ((&'a str, &'a str), usize, usize);
    let mut items: Vec<(NodeSortKey<'_>, NodeItem<'_>)> = Vec::new();
    for (idx, sid) in node.sim_tickets.iter().enumerate() {
        let ts = ctx
            .sim_by_id
            .get(sid.as_str())
            .map(|t| timestamp_sort_key(&t.created_at))
            .unwrap_or(("", ""));
        items.push(((ts, 0, idx), NodeItem::Sim(sid.as_str())));
    }
    for (idx, tr) in ctx.all_transcripts.iter().enumerate() {
        if tr.sim_ticket_id.is_none()
            && !ctx.seen_transcripts.contains(&tr.id)
            && tr.mikado_goal_id.as_deref() == Some(ctx.goal_id)
            && tr.mikado_node_id.as_deref() == Some(node.id.as_str())
        {
            items.push((
                (timestamp_sort_key(&tr.started_at), 1, idx),
                NodeItem::NodeTranscript(tr),
            ));
        }
    }
    for (idx, child_id) in direct_children.into_iter().enumerate() {
        let child = ctx.node_by_id[child_id];
        items.push((
            (timestamp_sort_key(&child.created_at), 2, idx),
            NodeItem::DirectChild(child_id),
        ));
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));

    for (idx, (_, item)) in items.iter().enumerate() {
        let has_later_branch = items[idx + 1..]
            .iter()
            .any(|(_, it)| matches!(it, NodeItem::Sim(_) | NodeItem::DirectChild(_)));
        let is_last_branch = !has_later_branch;
        match item {
            NodeItem::Sim(sid) => {
                ctx.seen_sims.insert((*sid).to_owned());
                let branch = if is_last_branch { "└─● " } else { "├─● " };
                let sim_child_prefix =
                    format!("{prefix}{}", if is_last_branch { "  " } else { "│ " });
                let sim_transcripts: Vec<&droska_protocol::ConversationTranscript> = ctx
                    .all_transcripts
                    .iter()
                    .filter(|tr| tr.sim_ticket_id.as_deref() == Some(*sid))
                    .collect();
                let discovered: &[&str] = children_by_sim
                    .get(*sid)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let has_discovered = !discovered.is_empty();
                let body_prefix = if has_discovered {
                    format!("{sim_child_prefix}│ ")
                } else {
                    format!("{sim_child_prefix}  ")
                };
                let tr_cont = format!("{body_prefix}   ");
                if let Some(t) = ctx.sim_by_id.get(*sid) {
                    let body = format_sim_body(t, ctx.show_ids);
                    push_wrapped_line(
                        ctx.out,
                        &format!("{prefix}{branch}"),
                        &body_prefix,
                        &body,
                        ctx.width,
                    );
                }
                let linked_sim = ctx.sim_by_id.get(*sid).copied();
                for tr in sim_transcripts {
                    ctx.seen_transcripts.insert(tr.id.clone());
                    let body =
                        format_transcript_body(tr, linked_sim, ctx.tool_registry, ctx.show_ids);
                    push_wrapped_line(ctx.out, &body_prefix, &tr_cont, &body, ctx.width);
                }
                for (child_i, child_id) in discovered.iter().enumerate() {
                    render_mikado_child_node(
                        ctx,
                        child_id,
                        &sim_child_prefix,
                        child_i + 1 == discovered.len(),
                    );
                }
            }
            NodeItem::NodeTranscript(tr) => {
                ctx.seen_transcripts.insert(tr.id.clone());
                let tr_prefix =
                    format!("{prefix}{}", if has_later_branch { "│ " } else { "  " });
                let body = format_transcript_body(tr, None, ctx.tool_registry, ctx.show_ids);
                push_wrapped_line(
                    ctx.out,
                    &tr_prefix,
                    &format!("{tr_prefix}   "),
                    &body,
                    ctx.width,
                );
            }
            NodeItem::DirectChild(child_id) => {
                render_mikado_child_node(ctx, child_id, prefix, is_last_branch);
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
    use std::collections::{HashMap, HashSet};

    let root_str = root_path.to_string_lossy().into_owned();
    let mut out = String::new();
    let mut emitted = 0usize;
    let mut seen_sims = HashSet::new();
    let mut seen_transcripts = HashSet::new();

    let all_sims = sim::dispatch(
        Role::Human,
        &SimAction::List(SimListArgs {
            root: root_str.clone(),
            status: None,
            actor: None,
            subject: None,
            query: None,
        }),
    )
    .ok()
    .and_then(|o| match o {
        SimOutput::List(l) => Some(l.tickets),
        _ => None,
    })
    .unwrap_or_default();
    let sim_by_id: HashMap<&str, _> = all_sims.iter().map(|t| (t.id.as_str(), t)).collect();
    let tool_registry = droska_tools::ToolRegistry::with_builtin_tools_for_repo(root_path, None).ok();

    let mut all_transcripts = transcript::list_transcripts(root_path).unwrap_or_default();
    all_transcripts.sort_by(|a, b| {
        (timestamp_sort_key(&a.started_at), a.id.as_str())
            .cmp(&(timestamp_sort_key(&b.started_at), b.id.as_str()))
    });

    if matches!(only, LogKindFilter::All | LogKindFilter::Mikado)
        && let Ok(MikadoOutput::List(list)) = mikado::dispatch(
            Role::Human,
            &MikadoAction::List(MikadoListArgs {
                root: root_str.clone(),
            }),
        )
    {
        for g_sum in list.goals {
            if let Some(gf) = goal_filter
                && g_sum.goal_id != gf
            {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return out;
            }
            let Ok(MikadoOutput::Get(graph)) = mikado::dispatch(
                Role::Human,
                &MikadoAction::Get(MikadoGetArgs {
                    root: root_str.clone(),
                    goal_id: g_sum.goal_id.clone(),
                }),
            ) else {
                continue;
            };
            let first = g_sum
                .description
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("(no description)");
            let root_body = format!(
                "[mikado]{} {} {first}",
                id_segment(&graph.goal_id, show_ids),
                format_mikado_state(&graph.loop_state)
            );
            let node_by_id: HashMap<&str, &droska_protocol::MikadoNode> =
                graph.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
            let mut ctx = GraphRenderCtx {
                goal_id: &graph.goal_id,
                node_by_id: &node_by_id,
                sim_by_id: &sim_by_id,
                tool_registry: tool_registry.as_ref(),
                all_transcripts: &all_transcripts,
                seen_sims: &mut seen_sims,
                seen_transcripts: &mut seen_transcripts,
                width,
                show_ids,
                out: &mut out,
            };
            if !ctx.out.is_empty() {
                ctx.out.push('\n');
            }
            let root_cont =
                if node_has_tree_children(ctx.node_by_id[graph.goal_id.as_str()]) {
                    "│ "
                } else {
                    "  "
                };
            push_wrapped_line(ctx.out, "● ", root_cont, &root_body, width);
            emitted += 1;
            render_mikado_node_children(&mut ctx, &graph.goal_id, "");
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Sim) && goal_filter.is_none() {
        let mut sims_sorted = all_sims.clone();
        sims_sorted.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        for t in sims_sorted {
            if seen_sims.contains(&t.id) {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return out;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            let sim_trs: Vec<&droska_protocol::ConversationTranscript> = all_transcripts
                .iter()
                .filter(|tr| {
                    !seen_transcripts.contains(&tr.id)
                        && tr.sim_ticket_id.as_deref() == Some(t.id.as_str())
                })
                .collect();
            let body = format_sim_body(&t, show_ids);
            push_wrapped_line(&mut out, "● ", "  ", &body, width);
            emitted += 1;
            for tr in sim_trs {
                seen_transcripts.insert(tr.id.clone());
                let body = format_transcript_body(tr, Some(&t), tool_registry.as_ref(), show_ids);
                push_wrapped_line(&mut out, "  ", "     ", &body, width);
            }
        }
    }

    if matches!(only, LogKindFilter::All | LogKindFilter::Transcript) {
        for tr in &all_transcripts {
            if seen_transcripts.contains(&tr.id) {
                continue;
            }
            if let Some(gf) = goal_filter
                && tr.mikado_goal_id.as_deref() != Some(gf)
            {
                continue;
            }
            if let Some(max) = limit
                && emitted >= max
            {
                return out;
            }
            let linked_sim = tr
                .sim_ticket_id
                .as_deref()
                .and_then(|sid| sim_by_id.get(sid).copied());
            let body = format_transcript_body(tr, linked_sim, tool_registry.as_ref(), show_ids);
            push_wrapped_line(&mut out, "", "   ", &body, width);
            emitted += 1;
        }
    }

    out
}

fn run_log(opts: &LogOptions) -> Result<(), String> {
    let root_path = resolve_root_arg(opts.root.clone())?;
    let repo_root = sim::resolve_git_root(&root_path).map_err(|err| err.message)?;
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
            println!("(no mikado goals, sim tickets, or transcripts found)");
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
        println!("(no mikado goals, sim tickets, or transcripts found)");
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

async fn run_headless(
    root: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    openai: Option<OpenAiConfig>,
    pi_cfg: Option<droska_agent::pi_backend::PiConfig>,
    until_done: bool,
    max_ticks: Option<usize>,
) -> Result<(), String> {
    let root_path = resolve_root_arg(root)?;
    let repo_root = sim::resolve_git_root(&root_path).map_err(|err| err.message)?;
    let (backend_desc, runtime) = if let Some(pi) = pi_cfg {
        let desc = format!(
            "using pi CLI (model: {})",
            pi.model.as_deref().unwrap_or("default")
        );
        (
            desc,
            droska_server::build_pi_agent_runtime(repo_root.clone(), pi),
        )
    } else if let Some(cfg) = openai {
        let desc = format!(
            "using OpenAI endpoint {} (model: {})",
            cfg.api_base, cfg.model
        );
        (
            desc,
            droska_server::build_agent_runtime(repo_root.clone(), Some(cfg)),
        )
    } else {
        let desc = match &model_dir {
            Some(dir) => format!("using local Qwen4 ({})", dir.display()),
            None => "using local Qwen4".to_owned(),
        };
        (
            desc,
            droska_server::build_local_qwen4_runtime(repo_root.clone(), model_dir),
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
        DroskaCommand::Goal { root, description } => run_goal(root, description).map(|_| ()),
        DroskaCommand::Run {
            root,
            model_dir,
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
                run_headless(root, None, None, Some(pi_cfg), until_done, max_ticks).await
            } else {
                match openai_flags.resolve() {
                    Ok(openai) => {
                        run_headless(root, model_dir, openai, None, until_done, max_ticks).await
                    }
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
                openai_flags: OpenAiCliFlags::default(),
                use_pi: false,
                pi_model: None,
                until_done: true,
                max_ticks: None,
            }
        );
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
            "│   └─● [sim] 📝 Try grandchild",
            "└─● [node] (Pending) Child B",
        ];
        assert_eq!(lines, expected);

        let wrapped = format_graph_log(&dir, LogKindFilter::All, None, None, Some(40), false);
        assert!(wrapped.lines().all(|l| display_width(l) <= 40));
        assert!(wrapped.contains("├─● [node]"));
        assert!(wrapped.contains("│ └─● [node]"));
        assert!(wrapped.contains("│   └─● [sim]"));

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
                sim_ticket_id: None,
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
            "execute_sim_tool",
            droska_protocol::TranscriptOutcome::Failed,
        );

        assert_eq!(
            format_transcript_body(&ok, None, None, false),
            "✅ Requester/plan_experiment (0 msgs)"
        );
        assert_eq!(
            format_transcript_body(&fail, None, None, false),
            "❌ Tool/execute_sim_tool"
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
        let make_sim = |status| droska_protocol::SimTicket {
            id: "sim-1".to_owned(),
            file_path: ".sim/sim-1.md".to_owned(),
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
        let mut sim_edit = make_sim(droska_protocol::SimStatus::Kept);
        sim_edit.tool_call = Some(droska_protocol::SimToolCall {
            tool: "edit_file".to_owned(),
            args: serde_json::json!({}),
        });
        let legacy_exec = make_tr(
            "tr-legacy-exec",
            Role::ToolExecutor,
            "execute_sim_tool",
            droska_protocol::TranscriptOutcome::Succeeded,
        );
        assert_eq!(
            format_transcript_body(&legacy_exec, Some(&sim_edit), None, false),
            "✅ Tool/edit_file"
        );
        let sim_rev = make_sim(droska_protocol::SimStatus::Reverted);
        assert_eq!(
            format_transcript_body(&ver_revert, None, None, false),
            "↩️ Verifier/verify (1 msgs)"
        );
        assert_eq!(
            format_transcript_body(&ver_keep, None, None, false),
            "✅ Verifier/verify (1 msgs)"
        );
        assert_eq!(
            format_transcript_body(&ver_keep, Some(&sim_rev), None, false),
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
            format_sim_status(droska_protocol::SimStatus::Reverted),
            "↩️"
        );
        assert_eq!(
            format_sim_status(droska_protocol::SimStatus::Kept),
            "✅"
        );
        assert_eq!(
            format_sim_status(droska_protocol::SimStatus::Open),
            "📝"
        );
        assert_eq!(
            format_sim_status(droska_protocol::SimStatus::AwaitingVerification),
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
    fn graph_log_nests_discovered_prerequisites_under_triggering_sim_edge() {
        use droska_protocol::{
            MikadoAddPrerequisitesArgs, MikadoPrerequisiteSpec, MikadoStartExperimentArgs,
            SimKeepArgs, SimMarkExecutedArgs, SimMarkRevertedArgs, SimRequestRevertArgs,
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
        sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: root.clone(),
                id: sim1.clone(),
                execution_summary: "Attempt 1 ran.".to_owned(),
            }),
        )
        .unwrap();
        sim::dispatch(
            Role::Verifier,
            &SimAction::RequestRevert(SimRequestRevertArgs {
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
        sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkReverted(SimMarkRevertedArgs {
                root: root.clone(),
                id: sim1.clone(),
                revert_summary: "Reverted Attempt 1.".to_owned(),
            }),
        )
        .unwrap();
        let make_plan_tr = |id: &str, sim_id: &str, ts: &str| {
            droska_protocol::ConversationTranscript {
                id: id.to_owned(),
                role: Role::Requester,
                phase: "plan_experiment".to_owned(),
                mikado_goal_id: None,
                mikado_node_id: None,
                sim_ticket_id: Some(sim_id.to_owned()),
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
            sim::dispatch(
                Role::ToolExecutor,
                &SimAction::MarkExecuted(SimMarkExecutedArgs {
                    root: root.clone(),
                    id: sid.clone(),
                    execution_summary: "Done.".to_owned(),
                }),
            )
            .unwrap();
            sim::dispatch(
                Role::Verifier,
                &SimAction::Keep(SimKeepArgs {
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
        sim::dispatch(
            Role::ToolExecutor,
            &SimAction::MarkExecuted(SimMarkExecutedArgs {
                root: root.clone(),
                id: sim2.clone(),
                execution_summary: "Attempt 2 ran.".to_owned(),
            }),
        )
        .unwrap();
        sim::dispatch(
            Role::Verifier,
            &SimAction::Keep(SimKeepArgs {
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
            "├─● [sim] ↩️ Attempt 1",
            "│ │ ✅ Requester/plan_experiment (0 msgs)",
            "│ ├─● [node] ✅ Child A",
            "│ │ └─● [sim] ✅ Solve A",
            "│ └─● [node] ✅ Child B",
            "│   └─● [sim] ✅ Solve B",
            "└─● [sim] ✅ Attempt 2",
            "    ✅ Requester/plan_experiment (0 msgs)",
        ];
        let lines: Vec<&str> = rendered.lines().collect();
        assert_eq!(lines, expected);

        let wrapped = format_graph_log(&dir, LogKindFilter::All, None, None, Some(40), false);
        assert!(wrapped.lines().all(|l| display_width(l) <= 40));

        let _ = fs::remove_dir_all(&dir);
    }
}
