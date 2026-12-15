use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use droska_protocol::{
    Actor, SimGetArgs, SimKeepArgs, SimListArgs, SimListOutput, SimMarkExecutedArgs,
    SimMarkRevertedArgs, SimOpenArgs, SimRequestRevertArgs, SimRootCauseSummary, SimStatus,
    SimTicket, ToolError, ToolErrorCode,
};
use serde::{Deserialize, Serialize};

use crate::{map_io_error, resolve_non_empty_path};

const SIM_DIR_NAME: &str = ".sim";
const HEADING_PLANNED: &str = "## Planned Edit & Rationale";
const HEADING_PREDICTED: &str = "## Predicted Outcome";
const HEADING_EXECUTION: &str = "## Execution Summary";
const HEADING_OBSERVED: &str = "## Observed Outcome";
const HEADING_FAILURE_HYPOTHESIS: &str = "## Failure Hypothesis";
const HEADING_REVERT: &str = "## Revert Summary";
const MAX_ID_ATTEMPTS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SimFrontmatter {
    id: String,
    #[serde(default)]
    parents: Vec<String>,
    status: SimStatus,
    root_cause: String,
    actor: Actor,
    #[serde(default)]
    model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_by: Option<Actor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    verified_by: Option<Actor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reverted_by: Option<Actor>,
    created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    executed_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revert_requested_at: Option<String>,
    #[serde(default)]
    closed_at: Option<String>,
}

#[derive(Debug, Clone)]
struct StoredTicket {
    file_path: PathBuf,
    frontmatter: SimFrontmatter,
    planned_edit: String,
    predicted_outcome: String,
    execution_summary: Option<String>,
    observed_outcome: Option<String>,
    failure_hypothesis: Option<String>,
    revert_summary: Option<String>,
}

impl StoredTicket {
    fn to_sim_ticket(&self, children_map: &HashMap<String, Vec<String>>) -> SimTicket {
        let children = children_map
            .get(&self.frontmatter.id)
            .cloned()
            .unwrap_or_default();
        let is_tip = children.is_empty();
        SimTicket {
            id: self.frontmatter.id.clone(),
            file_path: self.file_path.to_string_lossy().into_owned(),
            parents: self.frontmatter.parents.clone(),
            children,
            is_tip,
            status: self.frontmatter.status,
            root_cause: self.frontmatter.root_cause.clone(),
            actor: self.frontmatter.actor,
            model: self.frontmatter.model.clone(),
            executed_by: self.frontmatter.executed_by,
            verified_by: self.frontmatter.verified_by,
            reverted_by: self.frontmatter.reverted_by,
            created_at: self.frontmatter.created_at.clone(),
            executed_at: self.frontmatter.executed_at.clone(),
            revert_requested_at: self.frontmatter.revert_requested_at.clone(),
            closed_at: self.frontmatter.closed_at.clone(),
            planned_edit: self.planned_edit.clone(),
            predicted_outcome: self.predicted_outcome.clone(),
            execution_summary: self.execution_summary.clone(),
            observed_outcome: self.observed_outcome.clone(),
            failure_hypothesis: self.failure_hypothesis.clone(),
            revert_summary: self.revert_summary.clone(),
        }
    }
}

pub fn sim_open(actor: Actor, args: &SimOpenArgs) -> Result<SimTicket, ToolError> {
    let root_cause = require_non_blank("root_cause", &args.root_cause)?;
    let planned_edit = require_non_blank("planned_edit", &args.planned_edit)?;
    let predicted_outcome = require_non_blank("predicted_outcome", &args.predicted_outcome)?;
    let model = args
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let repo_root = resolve_repo_root(&args.root)?;
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let existing = load_all_tickets(&sim_dir)?;
    let (_, tips) = build_dag(&existing);

    let parents = match &args.parents {
        None => tips,
        Some(explicit) => {
            let known: HashSet<&str> = existing
                .iter()
                .map(|t| t.frontmatter.id.as_str())
                .collect();
            let mut seen = HashSet::new();
            let mut resolved = Vec::with_capacity(explicit.len());
            for raw_id in explicit {
                let id = raw_id.trim();
                validate_ticket_id(id)?;
                if !seen.insert(id.to_owned()) {
                    return Err(ToolError {
                        code: ToolErrorCode::InvalidInput,
                        message: format!("duplicate parent ticket id: {id}"),
                    });
                }
                if !known.contains(id) {
                    return Err(ToolError {
                        code: ToolErrorCode::NotFound,
                        message: format!("parent SIM ticket not found: {id}"),
                    });
                }
                resolved.push(id.to_owned());
            }
            resolved
        }
    };

    fs::create_dir_all(&sim_dir).map_err(|err| map_io_error(err, &sim_dir))?;

    let now = jiff::Timestamp::now();
    let id_ts = now.strftime("%Y%m%dT%H%M%SZ").to_string();
    let created_at = now.strftime("%Y-%m-%dT%H:%M:%SZ").to_string();

    for _ in 0..MAX_ID_ATTEMPTS {
        let mut rnd = [0u8; 3];
        getrandom::fill(&mut rnd).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to generate random ticket suffix: {err}"),
        })?;
        let id = format!("{id_ts}-{:02x}{:02x}{:02x}", rnd[0], rnd[1], rnd[2]);
        let file_path = sim_dir.join(format!("{id}.md"));

        let stored = StoredTicket {
            file_path: file_path.clone(),
            frontmatter: SimFrontmatter {
                id: id.clone(),
                parents: parents.clone(),
                status: SimStatus::Open,
                root_cause: root_cause.clone(),
                actor,
                model: model.clone(),
                executed_by: None,
                verified_by: None,
                reverted_by: None,
                created_at: created_at.clone(),
                executed_at: None,
                revert_requested_at: None,
                closed_at: None,
            },
            planned_edit: planned_edit.clone(),
            predicted_outcome: predicted_outcome.clone(),
            execution_summary: None,
            observed_outcome: None,
            failure_hypothesis: None,
            revert_summary: None,
        };

        let rendered = render_ticket_markdown(&stored)?;
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&file_path)
        {
            Ok(mut file) => {
                file.write_all(rendered.as_bytes())
                    .and_then(|()| file.sync_all())
                    .map_err(|err| map_io_error(err, &file_path))?;
                return Ok(SimTicket {
                    id,
                    file_path: file_path.to_string_lossy().into_owned(),
                    parents,
                    children: Vec::new(),
                    is_tip: true,
                    status: SimStatus::Open,
                    root_cause,
                    actor,
                    model,
                    executed_by: None,
                    verified_by: None,
                    reverted_by: None,
                    created_at,
                    executed_at: None,
                    revert_requested_at: None,
                    closed_at: None,
                    planned_edit,
                    predicted_outcome,
                    execution_summary: None,
                    observed_outcome: None,
                    failure_hypothesis: None,
                    revert_summary: None,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(map_io_error(err, &file_path)),
        }
    }

    Err(ToolError {
        code: ToolErrorCode::IoError,
        message: "failed to allocate a unique SIM ticket id".to_owned(),
    })
}

struct LoadedTicket {
    sim_dir: PathBuf,
    children_map: HashMap<String, Vec<String>>,
    ticket: StoredTicket,
}

fn load_ticket_for_transition(root: &str, raw_id: &str) -> Result<LoadedTicket, ToolError> {
    let id = raw_id.trim();
    validate_ticket_id(id)?;

    let repo_root = resolve_repo_root(root)?;
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let tickets = load_all_tickets(&sim_dir)?;
    let (children_map, _) = build_dag(&tickets);

    let ticket = tickets
        .into_iter()
        .find(|t| t.frontmatter.id == id)
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("SIM ticket not found: {id}"),
        })?;

    Ok(LoadedTicket {
        sim_dir,
        children_map,
        ticket,
    })
}

fn expect_status(ticket: &StoredTicket, expected: SimStatus, action: &str) -> Result<(), ToolError> {
    if ticket.frontmatter.status != expected {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "SIM ticket {} cannot {action} from status {:?} (expected {:?})",
                ticket.frontmatter.id, ticket.frontmatter.status, expected
            ),
        });
    }
    Ok(())
}

fn now_utc() -> String {
    jiff::Timestamp::now()
        .strftime("%Y-%m-%dT%H:%M:%SZ")
        .to_string()
}

fn write_ticket_atomic(sim_dir: &Path, ticket: &StoredTicket) -> Result<(), ToolError> {
    let rendered = render_ticket_markdown(ticket)?;
    let id = &ticket.frontmatter.id;
    let tmp_path = sim_dir.join(format!(".{id}.tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)?;
        tmp_file.write_all(rendered.as_bytes())?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, &ticket.file_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(map_io_error(err, &ticket.file_path));
    }
    Ok(())
}

pub fn sim_mark_executed(actor: Actor, args: &SimMarkExecutedArgs) -> Result<SimTicket, ToolError> {
    let summary = require_non_blank("execution_summary", &args.execution_summary)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(&loaded.ticket, SimStatus::Open, "sim_mark_executed")?;

    loaded.ticket.frontmatter.status = SimStatus::AwaitingVerification;
    loaded.ticket.frontmatter.executed_by = Some(actor);
    loaded.ticket.frontmatter.executed_at = Some(now_utc());
    loaded.ticket.execution_summary = Some(summary);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_keep(actor: Actor, args: &SimKeepArgs) -> Result<SimTicket, ToolError> {
    let observed_outcome = require_non_blank("observed_outcome", &args.observed_outcome)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::AwaitingVerification,
        "sim_keep",
    )?;

    loaded.ticket.frontmatter.status = SimStatus::Kept;
    loaded.ticket.frontmatter.verified_by = Some(actor);
    loaded.ticket.frontmatter.closed_at = Some(now_utc());
    loaded.ticket.observed_outcome = Some(observed_outcome);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_request_revert(
    actor: Actor,
    args: &SimRequestRevertArgs,
) -> Result<SimTicket, ToolError> {
    let observed_outcome = require_non_blank("observed_outcome", &args.observed_outcome)?;
    let failure_hypothesis = require_non_blank("failure_hypothesis", &args.failure_hypothesis)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::AwaitingVerification,
        "sim_request_revert",
    )?;

    loaded.ticket.frontmatter.status = SimStatus::RevertRequested;
    loaded.ticket.frontmatter.verified_by = Some(actor);
    loaded.ticket.frontmatter.revert_requested_at = Some(now_utc());
    loaded.ticket.observed_outcome = Some(observed_outcome);
    loaded.ticket.failure_hypothesis = Some(failure_hypothesis);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_mark_reverted(actor: Actor, args: &SimMarkRevertedArgs) -> Result<SimTicket, ToolError> {
    let revert_summary = require_non_blank("revert_summary", &args.revert_summary)?;
    let mut loaded = load_ticket_for_transition(&args.root, &args.id)?;
    expect_status(
        &loaded.ticket,
        SimStatus::RevertRequested,
        "sim_mark_reverted",
    )?;

    loaded.ticket.frontmatter.status = SimStatus::Reverted;
    loaded.ticket.frontmatter.reverted_by = Some(actor);
    loaded.ticket.frontmatter.closed_at = Some(now_utc());
    loaded.ticket.revert_summary = Some(revert_summary);

    write_ticket_atomic(&loaded.sim_dir, &loaded.ticket)?;
    Ok(loaded.ticket.to_sim_ticket(&loaded.children_map))
}

pub fn sim_get(args: &SimGetArgs) -> Result<SimTicket, ToolError> {
    let id = args.id.trim();
    validate_ticket_id(id)?;

    let repo_root = resolve_repo_root(&args.root)?;
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let tickets = load_all_tickets(&sim_dir)?;
    let (children_map, _) = build_dag(&tickets);

    tickets
        .iter()
        .find(|t| t.frontmatter.id == id)
        .map(|t| t.to_sim_ticket(&children_map))
        .ok_or_else(|| ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("SIM ticket not found: {id}"),
        })
}

pub fn sim_list(args: &SimListArgs) -> Result<SimListOutput, ToolError> {
    let repo_root = resolve_repo_root(&args.root)?;
    let sim_dir = repo_root.join(SIM_DIR_NAME);
    let all_tickets = load_all_tickets(&sim_dir)?;
    let total_tickets = all_tickets.len();
    let (children_map, tips) = build_dag(&all_tickets);

    let mut cause_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ticket in &all_tickets {
        *cause_counts
            .entry(ticket.frontmatter.root_cause.clone())
            .or_insert(0) += 1;
    }
    let mut root_causes: Vec<SimRootCauseSummary> = cause_counts
        .into_iter()
        .map(|(root_cause, count)| SimRootCauseSummary { root_cause, count })
        .collect();
    root_causes.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.root_cause.to_lowercase().cmp(&b.root_cause.to_lowercase()))
            .then_with(|| a.root_cause.cmp(&b.root_cause))
    });

    let root_cause_filter = args
        .root_cause
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);
    let query_filter = args
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let mut tickets: Vec<SimTicket> = all_tickets
        .iter()
        .filter(|ticket| {
            if let Some(status) = args.status
                && ticket.frontmatter.status != status
            {
                return false;
            }
            if let Some(actor) = args.actor
                && ticket.frontmatter.actor != actor
            {
                return false;
            }
            if let Some(rc) = &root_cause_filter
                && !ticket.frontmatter.root_cause.to_lowercase().contains(rc)
            {
                return false;
            }
            if let Some(q) = &query_filter {
                let matches_any = ticket.frontmatter.id.to_lowercase().contains(q)
                    || ticket.frontmatter.root_cause.to_lowercase().contains(q)
                    || ticket.planned_edit.to_lowercase().contains(q)
                    || ticket.predicted_outcome.to_lowercase().contains(q)
                    || ticket
                        .execution_summary
                        .as_deref()
                        .is_some_and(|exec| exec.to_lowercase().contains(q))
                    || ticket
                        .observed_outcome
                        .as_deref()
                        .is_some_and(|obs| obs.to_lowercase().contains(q))
                    || ticket
                        .failure_hypothesis
                        .as_deref()
                        .is_some_and(|hyp| hyp.to_lowercase().contains(q))
                    || ticket
                        .revert_summary
                        .as_deref()
                        .is_some_and(|rev| rev.to_lowercase().contains(q))
                    || ticket
                        .frontmatter
                        .model
                        .as_deref()
                        .is_some_and(|m| m.to_lowercase().contains(q));
                if !matches_any {
                    return false;
                }
            }
            true
        })
        .map(|ticket| ticket.to_sim_ticket(&children_map))
        .collect();

    tickets.sort_by(|a, b| b.id.cmp(&a.id));

    Ok(SimListOutput {
        root: repo_root.to_string_lossy().into_owned(),
        sim_dir: sim_dir.to_string_lossy().into_owned(),
        total_tickets,
        tips,
        root_causes,
        tickets,
    })
}

fn require_non_blank(field: &str, value: &str) -> Result<String, ToolError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("{field} must not be empty"),
        });
    }
    Ok(trimmed.to_owned())
}

fn validate_ticket_id(id: &str) -> Result<(), ToolError> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid SIM ticket id: {id:?}"),
        });
    }
    Ok(())
}

fn resolve_repo_root(root: &str) -> Result<PathBuf, ToolError> {
    let raw = resolve_non_empty_path(root)?;
    let meta = fs::metadata(&raw).map_err(|err| map_io_error(err, &raw))?;
    if !meta.is_dir() {
        return Err(ToolError {
            code: ToolErrorCode::NotADirectory,
            message: format!("not a directory: {}", raw.display()),
        });
    }
    fs::canonicalize(&raw).map_err(|err| map_io_error(err, &raw))
}

fn load_all_tickets(sim_dir: &Path) -> Result<Vec<StoredTicket>, ToolError> {
    if !sim_dir.exists() {
        return Ok(Vec::new());
    }

    let read_dir = fs::read_dir(sim_dir).map_err(|err| map_io_error(err, sim_dir))?;
    let mut tickets = Vec::new();

    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| map_io_error(err, sim_dir))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Some(expected_id) = name.strip_suffix(".md") else {
            continue;
        };
        let path = entry.path();
        if !fs::metadata(&path)
            .map_err(|err| map_io_error(err, &path))?
            .is_file()
        {
            continue;
        }
        let raw = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;
        tickets.push(parse_ticket_markdown(expected_id, &path, &raw)?);
    }

    tickets.sort_by(|a, b| a.frontmatter.id.cmp(&b.frontmatter.id));
    Ok(tickets)
}

fn build_dag(tickets: &[StoredTicket]) -> (HashMap<String, Vec<String>>, Vec<String>) {
    let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
    for ticket in tickets {
        for parent in &ticket.frontmatter.parents {
            children_map
                .entry(parent.clone())
                .or_default()
                .push(ticket.frontmatter.id.clone());
        }
    }
    for children in children_map.values_mut() {
        children.sort();
    }

    let mut tips: Vec<String> = tickets
        .iter()
        .filter(|t| !children_map.contains_key(&t.frontmatter.id))
        .map(|t| t.frontmatter.id.clone())
        .collect();
    tips.sort();

    (children_map, tips)
}

fn render_ticket_markdown(ticket: &StoredTicket) -> Result<String, ToolError> {
    let raw_yaml = serde_saphyr::to_string(&ticket.frontmatter).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize SIM frontmatter: {err}"),
    })?;

    let mut yaml = raw_yaml.trim_end_matches(['\r', '\n']);
    if let Some(rest) = yaml
        .strip_prefix("---\r\n")
        .or_else(|| yaml.strip_prefix("---\n"))
    {
        yaml = rest;
    }
    if let Some(rest) = yaml
        .strip_suffix("\r\n...")
        .or_else(|| yaml.strip_suffix("\n..."))
    {
        yaml = rest;
    }
    let yaml = yaml.trim_end_matches(['\r', '\n']);

    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(yaml);
    out.push_str("\n---\n\n");
    out.push_str(HEADING_PLANNED);
    out.push_str("\n\n");
    out.push_str(ticket.planned_edit.trim());
    out.push_str("\n\n");
    out.push_str(HEADING_PREDICTED);
    out.push_str("\n\n");
    out.push_str(ticket.predicted_outcome.trim());
    out.push('\n');
    if let Some(execution) = ticket
        .execution_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_EXECUTION);
        out.push_str("\n\n");
        out.push_str(execution);
        out.push('\n');
    }
    out.push('\n');
    out.push_str(HEADING_OBSERVED);
    out.push('\n');
    if let Some(observed) = ticket
        .observed_outcome
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(observed);
        out.push('\n');
    }
    if let Some(hypothesis) = ticket
        .failure_hypothesis
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_FAILURE_HYPOTHESIS);
        out.push_str("\n\n");
        out.push_str(hypothesis);
        out.push('\n');
    }
    if let Some(revert_summary) = ticket
        .revert_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push('\n');
        out.push_str(HEADING_REVERT);
        out.push_str("\n\n");
        out.push_str(revert_summary);
        out.push('\n');
    }

    Ok(out)
}

fn parse_ticket_markdown(
    expected_id: &str,
    file_path: &Path,
    raw: &str,
) -> Result<StoredTicket, ToolError> {
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    if lines.first().copied() != Some("---") {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: missing opening YAML frontmatter '---'", file_path.display()),
        });
    }

    let Some(end_rel) = lines[1..].iter().position(|&line| line == "---") else {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: missing closing YAML frontmatter '---'", file_path.display()),
        });
    };
    let close_idx = 1 + end_rel;
    let yaml_str = lines[1..close_idx].join("\n");

    let frontmatter: SimFrontmatter = serde_saphyr::from_str(&yaml_str).map_err(|err| ToolError {
        code: ToolErrorCode::InvalidData,
        message: format!("{}: invalid SIM frontmatter: {err}", file_path.display()),
    })?;

    if frontmatter.id != expected_id {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: frontmatter id {:?} does not match filename id {:?}",
                file_path.display(),
                frontmatter.id,
                expected_id
            ),
        });
    }

    #[derive(Clone, Copy)]
    enum Section {
        Planned,
        Predicted,
        Execution,
        Observed,
        FailureHypothesis,
        Revert,
    }

    let mut current: Option<Section> = None;
    let mut saw_planned = false;
    let mut saw_predicted = false;
    let mut saw_execution = false;
    let mut saw_observed = false;
    let mut saw_failure_hypothesis = false;
    let mut saw_revert = false;
    let mut planned_lines = Vec::new();
    let mut predicted_lines = Vec::new();
    let mut execution_lines = Vec::new();
    let mut observed_lines = Vec::new();
    let mut hypothesis_lines = Vec::new();
    let mut revert_lines = Vec::new();

    for &line in &lines[(close_idx + 1)..] {
        if line == HEADING_PLANNED {
            current = Some(Section::Planned);
            saw_planned = true;
        } else if line == HEADING_PREDICTED {
            current = Some(Section::Predicted);
            saw_predicted = true;
        } else if line == HEADING_EXECUTION {
            current = Some(Section::Execution);
            saw_execution = true;
        } else if line == HEADING_OBSERVED {
            current = Some(Section::Observed);
            saw_observed = true;
        } else if line == HEADING_FAILURE_HYPOTHESIS {
            current = Some(Section::FailureHypothesis);
            saw_failure_hypothesis = true;
        } else if line == HEADING_REVERT {
            current = Some(Section::Revert);
            saw_revert = true;
        } else {
            match current {
                Some(Section::Planned) => planned_lines.push(line),
                Some(Section::Predicted) => predicted_lines.push(line),
                Some(Section::Execution) => execution_lines.push(line),
                Some(Section::Observed) => observed_lines.push(line),
                Some(Section::FailureHypothesis) => hypothesis_lines.push(line),
                Some(Section::Revert) => revert_lines.push(line),
                None if !line.trim().is_empty() => {
                    return Err(ToolError {
                        code: ToolErrorCode::InvalidData,
                        message: format!(
                            "{}: unexpected content before SIM headings",
                            file_path.display()
                        ),
                    });
                }
                None => {}
            }
        }
    }

    if !(saw_planned && saw_predicted && saw_observed) {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: missing required SIM Markdown sections", file_path.display()),
        });
    }

    let planned_edit = trim_section_lines(&planned_lines);
    let predicted_outcome = trim_section_lines(&predicted_lines);
    if planned_edit.is_empty() || predicted_outcome.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: planned_edit and predicted_outcome must not be empty",
                file_path.display()
            ),
        });
    }

    let execution_str = trim_section_lines(&execution_lines);
    let execution_summary = (!execution_str.is_empty()).then_some(execution_str);
    let observed_str = trim_section_lines(&observed_lines);
    let observed_outcome = (!observed_str.is_empty()).then_some(observed_str);
    let hypothesis_str = trim_section_lines(&hypothesis_lines);
    let failure_hypothesis = (!hypothesis_str.is_empty()).then_some(hypothesis_str);
    let revert_str = trim_section_lines(&revert_lines);
    let revert_summary = (!revert_str.is_empty()).then_some(revert_str);

    let has_execution = saw_execution || execution_summary.is_some();
    let has_hypothesis = saw_failure_hypothesis || failure_hypothesis.is_some();
    let has_revert = saw_revert || revert_summary.is_some();

    let invalid_reason = match frontmatter.status {
        SimStatus::Open => {
            (has_execution || observed_outcome.is_some() || has_hypothesis || has_revert)
                .then_some("open SIM ticket cannot contain execution, observation, hypothesis, or revert sections")
        }
        SimStatus::AwaitingVerification => {
            if execution_summary.is_none() {
                Some("awaiting_verification SIM ticket must include Execution Summary")
            } else if observed_outcome.is_some() || has_hypothesis || has_revert {
                Some("awaiting_verification SIM ticket cannot contain observation, hypothesis, or revert sections")
            } else {
                None
            }
        }
        SimStatus::RevertRequested => {
            if execution_summary.is_none()
                || observed_outcome.is_none()
                || failure_hypothesis.is_none()
            {
                Some("revert_requested SIM ticket must include Execution Summary, Observed Outcome, and Failure Hypothesis")
            } else if has_revert {
                Some("revert_requested SIM ticket cannot contain Revert Summary")
            } else {
                None
            }
        }
        SimStatus::Kept => {
            if observed_outcome.is_none() {
                Some("kept SIM ticket must include Observed Outcome")
            } else if has_hypothesis || has_revert {
                Some("kept SIM ticket cannot include Failure Hypothesis or Revert Summary")
            } else {
                None
            }
        }
        SimStatus::Reverted => {
            if observed_outcome.is_none() || failure_hypothesis.is_none() {
                Some("reverted SIM ticket must include Observed Outcome and Failure Hypothesis")
            } else {
                None
            }
        }
    };

    if let Some(reason) = invalid_reason {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!("{}: {reason}", file_path.display()),
        });
    }

    Ok(StoredTicket {
        file_path: file_path.to_path_buf(),
        frontmatter,
        planned_edit,
        predicted_outcome,
        execution_summary,
        observed_outcome,
        failure_hypothesis,
        revert_summary,
    })
}

fn trim_section_lines(lines: &[&str]) -> String {
    let start = lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .map_or(start, |idx| idx + 1);
    lines[start..end].join("\n")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-sim-{prefix}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn root(&self) -> String {
            self.path.to_string_lossy().into_owned()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn open_writes_valid_markdown_and_auto_links_parents() {
        let dir = TempDir::new("open-dag");
        let t1 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "missing_cap".to_owned(),
                planned_edit: "Add byte cap".to_owned(),
                predicted_outcome: "Large files stop at 256 KB".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        assert_eq!(t1.parents, Vec::<String>::new());
        assert_eq!(t1.status, SimStatus::Open);
        assert_eq!(t1.actor, Actor::Human);
        assert!(t1.is_tip);
        assert_eq!(t1.id.len(), 23);
        assert_eq!(&t1.id[16..17], "-");
        assert!(t1.id[17..].chars().all(|c| c.is_ascii_hexdigit()));

        let disk = fs::read_to_string(&t1.file_path).unwrap();
        assert!(disk.starts_with("---\n"));
        assert!(disk.contains(HEADING_PLANNED));
        assert!(disk.contains(HEADING_PREDICTED));
        assert!(disk.contains(HEADING_OBSERVED));

        let t2 = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "follow_up".to_owned(),
                planned_edit: "Trim partial UTF-8 tail".to_owned(),
                predicted_outcome: "No U+FFFD at boundary".to_owned(),
                parents: None,
                model: Some("local-coder".to_owned()),
            },
        )
        .unwrap();
        assert_eq!(t2.parents, vec![t1.id.clone()]);
        assert!(t2.is_tip);

        let t1_reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t1.id.clone(),
        })
        .unwrap();
        assert_eq!(t1_reloaded.children, vec![t2.id.clone()]);
        assert!(!t1_reloaded.is_tip);
    }

    #[test]
    fn branch_and_merge_dag_links_all_current_tips() {
        let dir = TempDir::new("branch-merge");
        let a = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "root".to_owned(),
                planned_edit: "Base edit".to_owned(),
                predicted_outcome: "Base passes".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let b = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "branch_b".to_owned(),
                planned_edit: "Branch B edit".to_owned(),
                predicted_outcome: "B passes".to_owned(),
                parents: Some(vec![a.id.clone()]),
                model: None,
            },
        )
        .unwrap();

        let c = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "branch_c".to_owned(),
                planned_edit: "Branch C edit".to_owned(),
                predicted_outcome: "C passes".to_owned(),
                parents: Some(vec![a.id.clone()]),
                model: None,
            },
        )
        .unwrap();

        let list = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap();
        let mut expected_tips = vec![b.id.clone(), c.id.clone()];
        expected_tips.sort();
        assert_eq!(list.tips, expected_tips);

        let d = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "merge".to_owned(),
                planned_edit: "Merge B and C".to_owned(),
                predicted_outcome: "Merged state passes".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();
        assert_eq!(d.parents, expected_tips);
    }

    #[test]
    fn keep_workflow_transitions_and_rejects_invalid_states() {
        let dir = TempDir::new("keep-flow");
        let t = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "yaml: \"special\" #chars".to_owned(),
                planned_edit: "## Details\n\nEdit parser".to_owned(),
                predicted_outcome: "## Expect\n\nAll green".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let premature_keep = sim_keep(
            Actor::Agent,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Cannot verify yet".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(premature_keep.code, ToolErrorCode::Conflict);

        let executed = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Updated parser bounds".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(executed.status, SimStatus::AwaitingVerification);
        assert_eq!(executed.executed_by, Some(Actor::Agent));
        assert!(executed.executed_at.is_some());
        assert_eq!(
            executed.execution_summary.as_deref(),
            Some("Updated parser bounds")
        );

        let double_exec = sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Again".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(double_exec.code, ToolErrorCode::Conflict);

        let kept = sim_keep(
            Actor::Human,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "All tests green".to_owned(),
            },
        )
        .unwrap();

        assert_eq!(kept.status, SimStatus::Kept);
        assert_eq!(kept.verified_by, Some(Actor::Human));
        assert!(kept.closed_at.is_some());
        assert_eq!(kept.planned_edit, "## Details\n\nEdit parser");
        assert_eq!(kept.predicted_outcome, "## Expect\n\nAll green");
        assert_eq!(
            kept.execution_summary.as_deref(),
            Some("Updated parser bounds")
        );
        assert_eq!(kept.observed_outcome.as_deref(), Some("All tests green"));
        assert_eq!(kept.failure_hypothesis, None);
        assert_eq!(kept.revert_summary, None);
        assert_eq!(kept.root_cause, "yaml: \"special\" #chars");
        let kept_disk = fs::read_to_string(&kept.file_path).unwrap();
        assert!(kept_disk.contains(HEADING_EXECUTION));
        assert!(!kept_disk.contains(HEADING_FAILURE_HYPOTHESIS));
        assert!(!kept_disk.contains(HEADING_REVERT));

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t.id.clone(),
        })
        .unwrap();
        assert_eq!(reloaded, kept);

        let conflict = sim_keep(
            Actor::Agent,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id,
                observed_outcome: "Try overwriting".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(conflict.code, ToolErrorCode::Conflict);
    }

    #[test]
    fn revert_workflow_transitions_and_query_indexing() {
        let dir = TempDir::new("revert-flow");

        let t = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "tachys_harness".to_owned(),
                planned_edit: "Add render test".to_owned(),
                predicted_outcome: "Fails assertions".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let early_revert_req = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Not executed".to_owned(),
                failure_hypothesis: "Too early".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(early_revert_req.code, ToolErrorCode::Conflict);

        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t.id.clone(),
                execution_summary: "Added test in app.rs".to_owned(),
            },
        )
        .unwrap();

        let early_mark_reverted = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t.id.clone(),
                revert_summary: "Not requested yet".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(early_mark_reverted.code, ToolErrorCode::Conflict);

        let blank_hyp = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Panicked".to_owned(),
                failure_hypothesis: "   ".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(blank_hyp.code, ToolErrorCode::InvalidInput);

        let revert_req = sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Panicked in tachys".to_owned(),
                failure_hypothesis: "Missing tachys ssr feature on native test target".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(revert_req.status, SimStatus::RevertRequested);
        assert_eq!(revert_req.verified_by, Some(Actor::Agent));
        assert!(revert_req.revert_requested_at.is_some());
        assert!(revert_req.closed_at.is_none());

        let keep_after_req = sim_keep(
            Actor::Human,
            &SimKeepArgs {
                root: dir.root(),
                id: t.id.clone(),
                observed_outcome: "Keep anyway".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(keep_after_req.code, ToolErrorCode::Conflict);

        let reverted = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t.id.clone(),
                revert_summary: "Removed test block from app.rs".to_owned(),
            },
        )
        .unwrap();
        assert_eq!(reverted.status, SimStatus::Reverted);
        assert_eq!(reverted.reverted_by, Some(Actor::Agent));
        assert!(reverted.closed_at.is_some());
        assert_eq!(
            reverted.revert_summary.as_deref(),
            Some("Removed test block from app.rs")
        );

        let disk = fs::read_to_string(&reverted.file_path).unwrap();
        assert!(disk.contains(HEADING_EXECUTION));
        assert!(disk.contains(HEADING_FAILURE_HYPOTHESIS));
        assert!(disk.contains(HEADING_REVERT));

        let reloaded = sim_get(&SimGetArgs {
            root: dir.root(),
            id: t.id.clone(),
        })
        .unwrap();
        assert_eq!(reloaded, reverted);

        for term in ["Added test in app.rs", "tachys ssr feature", "Removed test block"] {
            let searched = sim_list(&SimListArgs {
                root: dir.root(),
                status: None,
                root_cause: None,
                actor: None,
                query: Some(term.to_owned()),
            })
            .unwrap();
            assert_eq!(searched.tickets.len(), 1);
            assert_eq!(searched.tickets[0].id, t.id);
        }
    }

    #[test]
    fn parses_legacy_pre_woot_tickets_without_execution_or_revert_sections() {
        let dir = TempDir::new("legacy");
        let sim_dir = dir.path.join(".sim");
        fs::create_dir_all(&sim_dir).unwrap();

        fs::write(
            sim_dir.join("20261214T205910Z-ef1f6e.md"),
            "---\nid: 20261214T205910Z-ef1f6e\nparents: []\nstatus: kept\nroot_cause: legacy_kept\nactor: agent\nmodel: Orchestrator (Neon)\ncreated_at: \"2026-12-14T20:59:10Z\"\nclosed_at: \"2026-12-14T20:59:20Z\"\n---\n\n## Planned Edit & Rationale\n\nAdd dep\n\n## Predicted Outcome\n\nBuilds\n\n## Observed Outcome\n\nBuilt ok\n",
        )
        .unwrap();

        fs::write(
            sim_dir.join("20261214T205924Z-1ecdfe.md"),
            "---\nid: 20261214T205924Z-1ecdfe\nparents:\n- 20261214T205910Z-ef1f6e\nstatus: reverted\nroot_cause: legacy_rev\nactor: agent\ncreated_at: \"2026-12-14T20:59:24Z\"\nclosed_at: \"2026-12-14T21:00:50Z\"\n---\n\n## Planned Edit & Rationale\n\nAdd test\n\n## Predicted Outcome\n\nFails assertions\n\n## Observed Outcome\n\nPanicked\n\n## Failure Hypothesis\n\nMissing ssr\n",
        )
        .unwrap();

        let listed = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(listed.total_tickets, 2);
        let kept = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "20261214T205910Z-ef1f6e".to_owned(),
        })
        .unwrap();
        assert_eq!(kept.status, SimStatus::Kept);
        assert_eq!(kept.execution_summary, None);

        let rev = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "20261214T205924Z-1ecdfe".to_owned(),
        })
        .unwrap();
        assert_eq!(rev.status, SimStatus::Reverted);
        assert_eq!(rev.failure_hypothesis.as_deref(), Some("Missing ssr"));
        assert_eq!(rev.revert_summary, None);
    }

    #[test]
    fn list_handles_missing_dir_and_filters_research_queries() {
        let dir = TempDir::new("list-filter");
        let empty = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(empty.total_tickets, 0);
        assert!(empty.tickets.is_empty());

        let t1 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "parser_bug".to_owned(),
                planned_edit: "Handle CRLF".to_owned(),
                predicted_outcome: "Windows files parse".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();
        sim_mark_executed(
            Actor::Agent,
            &SimMarkExecutedArgs {
                root: dir.root(),
                id: t1.id.clone(),
                execution_summary: "Applied CRLF patch".to_owned(),
            },
        )
        .unwrap();
        sim_request_revert(
            Actor::Agent,
            &SimRequestRevertArgs {
                root: dir.root(),
                id: t1.id.clone(),
                observed_outcome: "Broke binary probe".to_owned(),
                failure_hypothesis: "CR stripping ran before UTF-8 probe".to_owned(),
            },
        )
        .unwrap();
        sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: t1.id.clone(),
                revert_summary: "Reverted CRLF patch".to_owned(),
            },
        )
        .unwrap();

        let t2 = sim_open(
            Actor::Agent,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "parser_bug".to_owned(),
                planned_edit: "Strip CR at line end".to_owned(),
                predicted_outcome: "Keeps binary probe".to_owned(),
                parents: None,
                model: Some("qwen-3b".to_owned()),
            },
        )
        .unwrap();

        let t3 = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "ui_scroll".to_owned(),
                planned_edit: "Sticky gutter".to_owned(),
                predicted_outcome: "Line numbers stay pinned".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap();

        let all = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(all.total_tickets, 3);
        assert_eq!(all.root_causes[0].root_cause, "parser_bug");
        assert_eq!(all.root_causes[0].count, 2);
        assert!(all.tickets[0].id > all.tickets[1].id && all.tickets[1].id > all.tickets[2].id);
        let ids: HashSet<&str> = all.tickets.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(
            ids,
            HashSet::from([t1.id.as_str(), t2.id.as_str(), t3.id.as_str()])
        );

        let by_status = sim_list(&SimListArgs {
            root: dir.root(),
            status: Some(SimStatus::Reverted),
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap();
        assert_eq!(by_status.tickets.len(), 1);
        assert_eq!(by_status.tickets[0].id, t1.id);

        let by_query = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: Some("parser".to_owned()),
            actor: Some(Actor::Agent),
            query: Some("qwen-3b".to_owned()),
        })
        .unwrap();
        assert_eq!(by_query.tickets.len(), 1);
        assert_eq!(by_query.tickets[0].id, t2.id);
    }

    #[test]
    fn validation_and_corrupt_file_errors() {
        let dir = TempDir::new("errors");

        let blank = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "  ".to_owned(),
                planned_edit: "x".to_owned(),
                predicted_outcome: "y".to_owned(),
                parents: None,
                model: None,
            },
        )
        .unwrap_err();
        assert_eq!(blank.code, ToolErrorCode::InvalidInput);

        let missing_parent = sim_open(
            Actor::Human,
            &SimOpenArgs {
                root: dir.root(),
                root_cause: "bug".to_owned(),
                planned_edit: "x".to_owned(),
                predicted_outcome: "y".to_owned(),
                parents: Some(vec!["20261214T000000Z-abcdef".to_owned()]),
                model: None,
            },
        )
        .unwrap_err();
        assert_eq!(missing_parent.code, ToolErrorCode::NotFound);

        let traversal = sim_get(&SimGetArgs {
            root: dir.root(),
            id: "../secret".to_owned(),
        })
        .unwrap_err();
        assert_eq!(traversal.code, ToolErrorCode::InvalidInput);

        let missing = sim_mark_reverted(
            Actor::Agent,
            &SimMarkRevertedArgs {
                root: dir.root(),
                id: "20261214T000000Z-abcdef".to_owned(),
                revert_summary: "none".to_owned(),
            },
        )
        .unwrap_err();
        assert_eq!(missing.code, ToolErrorCode::NotFound);

        let sim_dir = dir.path.join(".sim");
        fs::create_dir_all(&sim_dir).unwrap();
        fs::write(sim_dir.join("20261214T000000Z-bad000.md"), "not frontmatter").unwrap();
        let corrupt = sim_list(&SimListArgs {
            root: dir.root(),
            status: None,
            root_cause: None,
            actor: None,
            query: None,
        })
        .unwrap_err();
        assert_eq!(corrupt.code, ToolErrorCode::InvalidData);
    }
}
