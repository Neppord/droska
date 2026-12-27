use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use droska_store::ticket;
use droska_ui_proto::{
    EvalChallengeLog, EvalChallengeProgress, EvalChallengeTranscript, EvalChallengeTranscripts,
    EvalFinishReason, EvalRunDetail, EvalRunSummary, EvalRunsList, EvalTaskStatus,
};
use serde::Deserialize;

const LOG_TAIL_MAX_BYTES: u64 = 24 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    BadRequest(String),
    NotFound(String),
    Internal(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequest(msg) | Self::NotFound(msg) | Self::Internal(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for EvalError {}

#[derive(Debug, Deserialize)]
struct ManifestTask {
    task_id: String,
    entry_point: String,
}

#[derive(Debug, Deserialize)]
struct RunManifest {
    #[serde(default)]
    run_name: Option<String>,
    #[serde(default)]
    benchmark: Option<String>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    started_at_unix: Option<f64>,
    #[serde(default)]
    jobs: Option<usize>,
    #[serde(default)]
    tasks: Vec<ManifestTask>,
}

#[derive(Debug, Deserialize)]
struct ResultRecord {
    task_id: String,
    #[serde(default)]
    entry_point: String,
    #[serde(default)]
    droska_exit_code: Option<i32>,
    passed: bool,
    duration_sec: f64,
    #[serde(default)]
    tickets: usize,
    #[serde(default)]
    transcripts: usize,
    #[serde(default)]
    clean_worktree: Option<bool>,
    #[serde(default)]
    grade_error: Option<String>,
    #[serde(default)]
    droska_error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ActiveRecord {
    task_id: String,
    #[serde(default)]
    entry_point: String,
    started_at_unix: f64,
    #[serde(default)]
    pid: Option<u32>,
}

fn now_unix_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn is_safe_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains('/')
        && !seg.contains('\\')
        && !seg.contains('\0')
}

fn validate_segment(seg: &str, label: &str) -> Result<(), EvalError> {
    if is_safe_segment(seg) {
        Ok(())
    } else {
        Err(EvalError::BadRequest(format!(
            "invalid {label} path segment: {seg:?}"
        )))
    }
}

fn benchmarks_root(initial_dir: &Path) -> PathBuf {
    ticket::resolve_git_root(initial_dir)
        .unwrap_or_else(|_| initial_dir.to_path_buf())
        .join("benchmarks")
}

fn task_slug(task_id: &str) -> String {
    task_id.replace('/', "_")
}

fn slug_to_task_id(slug: &str) -> String {
    if let Some((prefix, suffix)) = slug.rsplit_once('_')
        && !prefix.is_empty()
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        return format!("{prefix}/{suffix}");
    }
    slug.to_owned()
}

fn natural_task_key(task_id: &str) -> (String, u64, String) {
    if let Some((prefix, suffix)) = task_id.rsplit_once('/')
        && let Ok(num) = suffix.parse::<u64>()
    {
        return (prefix.to_owned(), num, task_id.to_owned());
    }
    if let Some((prefix, suffix)) = task_id.rsplit_once('_')
        && let Ok(num) = suffix.parse::<u64>()
    {
        return (prefix.to_owned(), num, task_id.to_owned());
    }
    (task_id.to_owned(), u64::MAX, task_id.to_owned())
}

fn file_mtime_unix(path: &Path) -> f64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn count_files_with_ext(dir: &Path, ext: &str) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|e| {
            let p = e.path();
            p.is_file() && p.extension().is_some_and(|x| x == ext)
        })
        .count()
}

fn is_pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        Path::new("/proc").join(pid.to_string()).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct SpeedAccum {
    pp_tokens: usize,
    pp_ms: f64,
    tg_tokens: usize,
    tg_ms: f64,
    queue_ms: f64,
    draft_steps: usize,
    draft_proposed: usize,
    draft_accepted: usize,
}

impl SpeedAccum {
    fn add(&mut self, other: Self) {
        self.pp_tokens += other.pp_tokens;
        self.pp_ms += other.pp_ms;
        self.tg_tokens += other.tg_tokens;
        self.tg_ms += other.tg_ms;
        self.queue_ms += other.queue_ms;
        self.draft_steps += other.draft_steps;
        self.draft_proposed += other.draft_proposed;
        self.draft_accepted += other.draft_accepted;
    }

    fn pp_tok_per_sec(&self) -> Option<f64> {
        (self.pp_tokens > 0 && self.pp_ms > 0.0)
            .then_some((self.pp_tokens as f64) * 1000.0 / self.pp_ms)
    }

    fn tg_tok_per_sec(&self) -> Option<f64> {
        (self.tg_tokens > 0 && self.tg_ms > 0.0)
            .then_some((self.tg_tokens as f64) * 1000.0 / self.tg_ms)
    }

    fn queue_pct(&self) -> Option<f64> {
        let total = self.pp_ms + self.tg_ms + self.queue_ms;
        (total > 0.0).then_some(self.queue_ms * 100.0 / total)
    }

    fn mean_draft_accept_len(&self) -> Option<f64> {
        (self.draft_steps > 0).then_some((self.draft_accepted as f64) / (self.draft_steps as f64))
    }

    fn draft_accept_rate_pct(&self) -> Option<f64> {
        (self.draft_proposed > 0)
            .then_some((self.draft_accepted as f64) * 100.0 / (self.draft_proposed as f64))
    }
}

#[derive(Debug, Deserialize)]
struct LiveStatsRecord {
    #[serde(default)]
    pp_tokens: usize,
    #[serde(default)]
    pp_ms: f64,
    #[serde(default)]
    tg_tokens: usize,
    #[serde(default)]
    tg_ms: f64,
    #[serde(default)]
    queue_ms: f64,
    #[serde(default)]
    draft_steps: usize,
    #[serde(default)]
    draft_proposed: usize,
    #[serde(default)]
    draft_accepted: usize,
}

fn load_live_stats(run_dir: &Path, slug: &str) -> Option<(SpeedAccum, f64)> {
    let dir_path = run_dir
        .join("active")
        .join(format!("{slug}.stats.d"))
        .join("stats.json");
    let legacy_path = run_dir.join("active").join(format!("{slug}.stats.json"));
    let path = if dir_path.is_file() {
        dir_path
    } else {
        legacy_path
    };
    let raw = fs::read_to_string(&path).ok()?;
    let rec: LiveStatsRecord = serde_json::from_str(&raw).ok()?;
    let mtime = file_mtime_unix(&path);
    Some((
        SpeedAccum {
            pp_tokens: rec.pp_tokens,
            pp_ms: rec.pp_ms,
            tg_tokens: rec.tg_tokens,
            tg_ms: rec.tg_ms,
            queue_ms: rec.queue_ms,
            draft_steps: rec.draft_steps,
            draft_proposed: rec.draft_proposed,
            draft_accepted: rec.draft_accepted,
        },
        mtime,
    ))
}

fn parse_tok_and_ms(segment: &str) -> Option<(usize, f64)> {
    let (tok_str, rest) = segment.split_once(" tok (")?;
    let tok: usize = tok_str.trim().parse().ok()?;
    let (_, after_comma) = rest.split_once(", ")?;
    let (ms_str, _) = after_comma.split_once("ms)")?;
    let ms: f64 = ms_str.trim().parse().ok()?;
    Some((tok, ms))
}

fn parse_pld_stats(pld_rest: &str) -> Option<(usize, usize, usize)> {
    let ratio_part = pld_rest.split_whitespace().next()?;
    let (acc_str, prop_str) = ratio_part.split_once('/')?;
    let accepted: usize = acc_str.trim().parse().ok()?;
    let proposed: usize = prop_str.trim().parse().ok()?;
    let steps = pld_rest
        .split_once(" (")
        .and_then(|(_, inner)| inner.split_once(" hits"))
        .and_then(|(s, _)| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    Some((accepted, proposed, steps))
}

fn parse_qwen4_speed_stats(log_path: &Path) -> SpeedAccum {
    let Ok(file) = File::open(log_path) else {
        return SpeedAccum::default();
    };
    let mut acc = SpeedAccum::default();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Some(pos) = line.find("[qwen4] pp=") else {
            continue;
        };
        let rest = &line[pos + "[qwen4] pp=".len()..];
        let Some((pp_part, tg_part)) = rest.split_once(" | tg=") else {
            continue;
        };
        if let (Some((pp_tok, pp_ms)), Some((tg_tok, tg_ms))) =
            (parse_tok_and_ms(pp_part), parse_tok_and_ms(tg_part))
        {
            acc.pp_tokens += pp_tok;
            acc.pp_ms += pp_ms;
            acc.tg_tokens += tg_tok;
            acc.tg_ms += tg_ms;
            if let Some((_, q_rest)) = tg_part.split_once(" | q=")
                && let Some((ms_str, _)) = q_rest.split_once("ms")
                && let Ok(q_ms) = ms_str.trim().parse::<f64>()
            {
                acc.queue_ms += q_ms;
            }
            if let Some((_, pld_rest)) = tg_part.split_once(" | pld=")
                && let Some((accepted, proposed, steps)) = parse_pld_stats(pld_rest)
            {
                acc.draft_accepted += accepted;
                acc.draft_proposed += proposed;
                acc.draft_steps += steps;
            }
        }
    }
    acc
}

fn parse_live_phase(log_path: &Path) -> String {
    let Ok(text) = read_log_tail(log_path, LOG_TAIL_MAX_BYTES) else {
        return "Starting".to_owned();
    };
    for line in text.lines().rev() {
        if line.contains("[verifier]") {
            return "Verifier".to_owned();
        }
        if line.contains("ExecutingTool")
            || line.contains("[single-shot-wizard]")
            || line.contains("[multi-shot-wizard]")
        {
            return "Tool".to_owned();
        }
        if line.contains("discovering prerequisites") {
            return "Discovering".to_owned();
        }
        if line.contains("[requester]") {
            return "Requester".to_owned();
        }
    }
    "Starting".to_owned()
}

fn phase_fallback_pct(phase: &str) -> f64 {
    match phase {
        "Requester" => 30.0,
        "Tool" => 55.0,
        "Discovering" => 60.0,
        "Verifier" => 75.0,
        _ => 10.0,
    }
}

fn read_log_tail(path: &Path, max_bytes: u64) -> Result<String, std::io::Error> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let start = len.saturating_sub(max_bytes);
    if start > 0 {
        file.seek(SeekFrom::Start(start))?;
    }
    let mut buf = Vec::with_capacity((len - start) as usize);
    file.read_to_end(&mut buf)?;
    let mut offset = 0usize;
    if start > 0 {
        // Advance past any partial UTF-8 continuation byte at the truncation boundary.
        while offset < buf.len() && (buf[offset] & 0xC0) == 0x80 {
            offset += 1;
        }
    }
    Ok(String::from_utf8_lossy(&buf[offset..]).into_owned())
}

fn load_manifest(run_dir: &Path) -> Option<RunManifest> {
    let raw = fs::read_to_string(run_dir.join("manifest.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

fn is_record_passed(rec: &ResultRecord) -> bool {
    rec.passed
        && rec.droska_exit_code.is_none_or(|rc| rc == 0)
        && rec.clean_worktree.unwrap_or(true)
}

fn classify_text_stop_reason(text: &str) -> Option<EvalFinishReason> {
    let lower = text.to_ascii_lowercase();
    if lower.contains("timed out") {
        return Some(EvalFinishReason::Timeout);
    }
    if lower.contains("hit max_tokens")
        || lower.contains("max_tokens before stop")
        || lower.contains("truncated due to max_tokens")
        || lower.contains("finish_reason=length")
        || lower.contains("finish_reason: length")
        || lower.contains("\"finish_reason\":\"length\"")
        || lower.contains("context length")
        || lower.contains("context_length")
        || lower.contains("context window")
        || lower.contains("context limit")
        || lower.contains("maximum context")
        || lower.contains("prompt too long")
        || lower.contains("prompt is too long")
        || lower.contains("exceeds context")
        || lower.contains("max_seq_len")
        || (lower.contains("kv cache")
            && (lower.contains("full") || lower.contains("exceeds") || lower.contains("overflow")))
    {
        return Some(EvalFinishReason::ContextExhausted);
    }
    if lower.contains("--max-ticks")
        || (lower.contains("exceeded ") && lower.contains(" turns without"))
        || lower.contains("turn_budget_exhausted")
        || lower.contains("revision budget exhausted")
        || lower.contains("turn limit")
    {
        return Some(EvalFinishReason::TurnsExhausted);
    }
    None
}

fn extract_log_fatal_line(log_file: &Path) -> Option<String> {
    let text = read_log_tail(log_file, LOG_TAIL_MAX_BYTES).ok()?;
    for line in text.lines().rev() {
        let trimmed = line.trim();
        for prefix in ["[mikado-loop] ", "[ticket-loop] ", "[sim-loop] "] {
            if let Some(pos) = trimmed.rfind(prefix) {
                let candidate = &trimmed[pos..];
                if candidate.contains(" failed ") {
                    return Some(candidate.to_owned());
                }
            }
        }
        if let Some(pos) = trimmed.rfind("[droska-loop] ") {
            let candidate = &trimmed[pos..];
            if candidate.contains("panicked:") {
                return Some(candidate.to_owned());
            }
        }
        if trimmed.starts_with("error: ") && !trimmed.contains("event loop stalled") {
            return Some(trimmed.to_owned());
        }
    }
    None
}

fn classify_finish_reason(rec: &ResultRecord, log_file: &Path) -> (EvalFinishReason, Option<String>) {
    if rec.droska_exit_code.is_none_or(|rc| rc == 0)
        && rec.droska_error.is_none()
        && rec.clean_worktree.unwrap_or(true)
    {
        return (EvalFinishReason::Completed, None);
    }
    if let Some(err) = rec.droska_error.as_deref()
        && let Some(reason) = classify_text_stop_reason(err)
    {
        return (reason, None);
    }
    if rec.droska_exit_code == Some(-1) && rec.droska_error.is_none() {
        return (EvalFinishReason::Timeout, None);
    }
    if let Some(line) = extract_log_fatal_line(log_file) {
        let reason = classify_text_stop_reason(&line).unwrap_or(EvalFinishReason::Error);
        return (reason, Some(line));
    }
    (EvalFinishReason::Error, None)
}

fn load_results(run_dir: &Path) -> BTreeMap<String, ResultRecord> {
    let mut out = BTreeMap::new();
    let Ok(raw) = fs::read_to_string(run_dir.join("results.jsonl")) else {
        return out;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<ResultRecord>(trimmed) {
            out.insert(rec.task_id.clone(), rec);
        }
    }
    out
}

fn load_active(
    run_dir: &Path,
    completed: &BTreeMap<String, ResultRecord>,
) -> BTreeMap<String, ActiveRecord> {
    let mut out = BTreeMap::new();
    let Ok(entries) = fs::read_dir(run_dir.join("active")) else {
        return out;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_file()
            || path.extension().is_none_or(|e| e != "json")
            || path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".stats.json"))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(rec) = serde_json::from_str::<ActiveRecord>(&raw) else {
            continue;
        };
        if completed.contains_key(&rec.task_id) {
            continue;
        }
        if rec.pid.is_some_and(|pid| !is_pid_alive(pid)) {
            continue;
        }
        out.insert(rec.task_id.clone(), rec);
    }
    out
}

/// Discover all evaluation runs under `<repo>/benchmarks/<benchmark>/runs/<run_name>`.
pub fn list_eval_runs(initial_dir: &Path) -> EvalRunsList {
    let root = benchmarks_root(initial_dir);
    let mut runs = Vec::new();
    if let Ok(bench_entries) = fs::read_dir(&root) {
        for bench_entry in bench_entries.filter_map(Result::ok) {
            let bench_path = bench_entry.path();
            if !bench_path.is_dir() {
                continue;
            }
            let Some(benchmark) = bench_entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !is_safe_segment(&benchmark) {
                continue;
            }
            let runs_dir = bench_path.join("runs");
            let Ok(run_entries) = fs::read_dir(&runs_dir) else {
                continue;
            };
            for run_entry in run_entries.filter_map(Result::ok) {
                let run_path = run_entry.path();
                if !run_path.is_dir() {
                    continue;
                }
                let Some(run_name) = run_entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if !is_safe_segment(&run_name) {
                    continue;
                }
                if let Ok(detail) = load_eval_run_detail(initial_dir, &benchmark, &run_name) {
                    runs.push(detail.summary);
                }
            }
        }
    }
    runs.sort_by(|a, b| {
        b.updated_at_unix
            .total_cmp(&a.updated_at_unix)
            .then_with(|| a.benchmark.cmp(&b.benchmark))
            .then_with(|| a.run_name.cmp(&b.run_name))
    });
    EvalRunsList {
        runs_dir: root.to_string_lossy().into_owned(),
        runs,
    }
}

/// Load full summary and per-challenge ETA progress for one evaluation run.
pub fn load_eval_run_detail(
    initial_dir: &Path,
    benchmark: &str,
    run_name: &str,
) -> Result<EvalRunDetail, EvalError> {
    validate_segment(benchmark, "benchmark")?;
    validate_segment(run_name, "run_name")?;

    let run_dir = benchmarks_root(initial_dir)
        .join(benchmark)
        .join("runs")
        .join(run_name);
    if !run_dir.is_dir() {
        return Err(EvalError::NotFound(format!(
            "eval run not found: {benchmark}/{run_name}"
        )));
    }

    let now_unix = now_unix_sec();
    let manifest = load_manifest(&run_dir);
    let results = load_results(&run_dir);
    let active = load_active(&run_dir, &results);

    let mut updated_at_unix = file_mtime_unix(&run_dir);
    for p in [
        run_dir.join("manifest.json"),
        run_dir.join("results.jsonl"),
        run_dir.join("active"),
        run_dir.join("logs"),
    ] {
        updated_at_unix = updated_at_unix.max(file_mtime_unix(&p));
    }

    let mut task_entries: BTreeMap<String, String> = BTreeMap::new();
    let ordered_ids: Vec<String> = if let Some(m) = &manifest
        && !m.tasks.is_empty()
    {
        let mut ids = Vec::with_capacity(m.tasks.len());
        let mut seen = BTreeSet::new();
        for t in &m.tasks {
            task_entries.insert(t.task_id.clone(), t.entry_point.clone());
            if seen.insert(t.task_id.clone()) {
                ids.push(t.task_id.clone());
            }
        }
        for (tid, rec) in &results {
            task_entries
                .entry(tid.clone())
                .or_insert_with(|| rec.entry_point.clone());
            if seen.insert(tid.clone()) {
                ids.push(tid.clone());
            }
        }
        for (tid, rec) in &active {
            task_entries
                .entry(tid.clone())
                .or_insert_with(|| rec.entry_point.clone());
            if seen.insert(tid.clone()) {
                ids.push(tid.clone());
            }
        }
        ids
    } else {
        let mut id_set = BTreeSet::new();
        for (tid, rec) in &results {
            task_entries.insert(tid.clone(), rec.entry_point.clone());
            id_set.insert(tid.clone());
        }
        for (tid, rec) in &active {
            task_entries
                .entry(tid.clone())
                .or_insert_with(|| rec.entry_point.clone());
            id_set.insert(tid.clone());
        }
        if let Ok(repo_entries) = fs::read_dir(run_dir.join("repos")) {
            for entry in repo_entries.filter_map(Result::ok) {
                if !entry.path().is_dir() {
                    continue;
                }
                if let Some(slug) = entry.file_name().to_str() {
                    let tid = slug_to_task_id(slug);
                    task_entries.entry(tid.clone()).or_default();
                    id_set.insert(tid);
                }
            }
        }
        let mut ids: Vec<String> = id_set.into_iter().collect();
        ids.sort_by_key(|tid| natural_task_key(tid));
        ids
    };

    let jobs = manifest
        .as_ref()
        .and_then(|m| m.jobs)
        .unwrap_or(1)
        .max(1);

    let mut passed_tasks = 0usize;
    let mut failed_tasks = 0usize;
    let mut sum_completed_dur = 0.0_f64;
    for tid in &ordered_ids {
        if let Some(rec) = results.get(tid) {
            sum_completed_dur += rec.duration_sec.max(0.0);
            if is_record_passed(rec) {
                passed_tasks += 1;
            } else {
                failed_tasks += 1;
            }
        }
    }
    let completed_tasks = passed_tasks + failed_tasks;
    let avg_duration_sec =
        (completed_tasks > 0).then_some(sum_completed_dur / (completed_tasks as f64));

    let mut running_tasks = 0usize;
    let mut pending_tasks = 0usize;
    let mut finished_clean_tasks = 0usize;
    let mut timeout_tasks = 0usize;
    let mut turns_exhausted_tasks = 0usize;
    let mut context_exhausted_tasks = 0usize;
    let mut error_tasks = 0usize;
    let mut total_tickets = 0usize;
    let mut total_transcripts = 0usize;
    let mut total_speed = SpeedAccum::default();
    let mut live_tg_sum = 0.0_f64;
    let mut active_tg_slots = 0usize;
    let mut sum_running_frac = 0.0_f64;
    let mut sum_running_eta = 0.0_f64;
    let mut challenges = Vec::with_capacity(ordered_ids.len());

    for tid in ordered_ids {
        let slug = task_slug(&tid);
        let log_file = run_dir.join("logs").join(format!("{slug}.droska.log"));
        let log_path = log_file.is_file().then(|| {
            updated_at_unix = updated_at_unix.max(file_mtime_unix(&log_file));
            log_file.to_string_lossy().into_owned()
        });
        let entry_point = task_entries.get(&tid).cloned().unwrap_or_default();

        if let Some(rec) = results.get(&tid) {
            total_tickets += rec.tickets;
            total_transcripts += rec.transcripts;
            let speed = parse_qwen4_speed_stats(&log_file);
            total_speed.add(speed);
            let passed = is_record_passed(rec);
            let (finish_reason, fatal_log_line) = classify_finish_reason(rec, &log_file);
            match finish_reason {
                EvalFinishReason::Completed => finished_clean_tasks += 1,
                EvalFinishReason::Timeout => timeout_tasks += 1,
                EvalFinishReason::TurnsExhausted => turns_exhausted_tasks += 1,
                EvalFinishReason::ContextExhausted => context_exhausted_tasks += 1,
                EvalFinishReason::Error => error_tasks += 1,
            }
            let error = if passed {
                None
            } else {
                rec.grade_error
                    .as_deref()
                    .map(|s| s.lines().last().unwrap_or(s).to_owned())
                    .or_else(|| {
                        if rec
                            .droska_error
                            .as_deref()
                            .is_some_and(|e| e.contains("event loop stalled"))
                            && let Some(line) = fatal_log_line
                        {
                            Some(line)
                        } else {
                            rec.droska_error
                                .as_deref()
                                .map(|s| s.lines().last().unwrap_or(s).to_owned())
                        }
                    })
                    .or_else(|| {
                        (rec.clean_worktree == Some(false)).then(|| "dirty worktree".to_owned())
                    })
                    .or_else(|| {
                        rec.droska_exit_code
                            .filter(|&rc| rc != 0)
                            .map(|rc| format!("droska exited with {rc}"))
                    })
            };
            challenges.push(EvalChallengeProgress {
                task_id: tid,
                slug,
                entry_point: if entry_point.is_empty() {
                    rec.entry_point.clone()
                } else {
                    entry_point
                },
                status: if passed {
                    EvalTaskStatus::Passed
                } else {
                    EvalTaskStatus::Failed
                },
                finish_reason: Some(finish_reason),
                phase: None,
                duration_sec: Some(rec.duration_sec),
                elapsed_sec: None,
                eta_sec: Some(0.0),
                progress_pct: 100.0,
                tickets: rec.tickets,
                transcripts: rec.transcripts,
                pp_tok_per_sec: speed.pp_tok_per_sec(),
                tg_tok_per_sec: speed.tg_tok_per_sec(),
                queue_sec: speed.queue_ms / 1000.0,
                prompt_tokens: speed.pp_tokens,
                generated_tokens: speed.tg_tokens,
                draft_accepted: speed.draft_accepted,
                draft_proposed: speed.draft_proposed,
                draft_steps: speed.draft_steps,
                mean_draft_accept_len: speed.mean_draft_accept_len(),
                clean_worktree: rec.clean_worktree,
                droska_exit_code: rec.droska_exit_code,
                error,
                log_path,
            });
        } else if let Some(act) = active.get(&tid) {
            running_tasks += 1;
            let elapsed = (now_unix - act.started_at_unix).max(0.0);
            let phase = parse_live_phase(&log_file);
            let mut speed = parse_qwen4_speed_stats(&log_file);
            let stats_dir_exists = run_dir.join("active").join(format!("{slug}.stats.d")).is_dir();
            if let Some((live, live_mtime)) = load_live_stats(&run_dir, &slug) {
                speed.add(live);
                updated_at_unix = updated_at_unix.max(live_mtime);
                if let Some(tps) = live.tg_tok_per_sec() {
                    live_tg_sum += tps;
                    active_tg_slots += 1;
                }
            } else if !stats_dir_exists
                && let Some(tps) = speed.tg_tok_per_sec()
            {
                live_tg_sum += tps;
                active_tg_slots += 1;
            }
            total_speed.add(speed);
            let repo_dir = run_dir.join("repos").join(&slug);
            let tickets = count_files_with_ext(&repo_dir.join(".droska/tickets"), "md");
            let transcripts =
                count_files_with_ext(&repo_dir.join(".droska").join("transcripts"), "json");
            total_tickets += tickets;
            total_transcripts += transcripts;
            let (progress_pct, eta_sec) = match avg_duration_sec {
                Some(avg) if avg > 0.0 => {
                    let pct = ((elapsed / avg) * 100.0).clamp(2.0, 99.0);
                    let eta = (avg - elapsed).max(0.0);
                    sum_running_eta += eta;
                    (pct, Some(eta))
                }
                _ => (phase_fallback_pct(&phase), None),
            };
            sum_running_frac += progress_pct / 100.0;
            challenges.push(EvalChallengeProgress {
                task_id: tid,
                slug,
                entry_point: if entry_point.is_empty() {
                    act.entry_point.clone()
                } else {
                    entry_point
                },
                status: EvalTaskStatus::Running,
                finish_reason: None,
                phase: Some(phase),
                duration_sec: None,
                elapsed_sec: Some(elapsed),
                eta_sec,
                progress_pct,
                tickets,
                transcripts,
                pp_tok_per_sec: speed.pp_tok_per_sec(),
                tg_tok_per_sec: speed.tg_tok_per_sec(),
                queue_sec: speed.queue_ms / 1000.0,
                prompt_tokens: speed.pp_tokens,
                generated_tokens: speed.tg_tokens,
                draft_accepted: speed.draft_accepted,
                draft_proposed: speed.draft_proposed,
                draft_steps: speed.draft_steps,
                mean_draft_accept_len: speed.mean_draft_accept_len(),
                clean_worktree: None,
                droska_exit_code: None,
                error: None,
                log_path,
            });
        } else {
            pending_tasks += 1;
            challenges.push(EvalChallengeProgress {
                task_id: tid,
                slug,
                entry_point,
                status: EvalTaskStatus::Pending,
                finish_reason: None,
                phase: None,
                duration_sec: None,
                elapsed_sec: None,
                eta_sec: avg_duration_sec,
                progress_pct: 0.0,
                tickets: 0,
                transcripts: 0,
                pp_tok_per_sec: None,
                tg_tok_per_sec: None,
                queue_sec: 0.0,
                prompt_tokens: 0,
                generated_tokens: 0,
                draft_accepted: 0,
                draft_proposed: 0,
                draft_steps: 0,
                mean_draft_accept_len: None,
                clean_worktree: None,
                droska_exit_code: None,
                error: None,
                log_path,
            });
        }
    }

    let total_tasks = challenges.len();
    let progress_pct = if total_tasks == 0 {
        0.0
    } else {
        (((completed_tasks as f64) + sum_running_frac) / (total_tasks as f64) * 100.0)
            .clamp(0.0, 100.0)
    };
    let pass_rate_pct = (completed_tasks > 0)
        .then_some((passed_tasks as f64) / (completed_tasks as f64) * 100.0);
    let eta_sec = if pending_tasks == 0 && running_tasks == 0 {
        Some(0.0)
    } else {
        avg_duration_sec.map(|avg| ((pending_tasks as f64) * avg + sum_running_eta) / (jobs as f64))
    };
    let elapsed_sec = if running_tasks > 0
        && let Some(st) = manifest.as_ref().and_then(|m| m.started_at_unix)
    {
        Some((now_unix - st).max(0.0))
    } else if completed_tasks > 0 {
        Some(sum_completed_dur / (jobs as f64))
    } else {
        None
    };

    let target = manifest
        .as_ref()
        .and_then(|m| m.target.clone())
        .unwrap_or_else(|| "legacy run".to_owned());
    let summary = EvalRunSummary {
        run_name: manifest
            .as_ref()
            .and_then(|m| m.run_name.clone())
            .unwrap_or_else(|| run_name.to_owned()),
        benchmark: manifest
            .as_ref()
            .and_then(|m| m.benchmark.clone())
            .unwrap_or_else(|| benchmark.to_owned()),
        target,
        total_tasks,
        completed_tasks,
        passed_tasks,
        failed_tasks,
        running_tasks,
        pending_tasks,
        finished_clean_tasks,
        timeout_tasks,
        turns_exhausted_tasks,
        context_exhausted_tasks,
        error_tasks,
        progress_pct,
        pass_rate_pct,
        avg_duration_sec,
        eta_sec,
        elapsed_sec,
        total_tickets,
        total_transcripts,
        avg_pp_tok_per_sec: total_speed.pp_tok_per_sec(),
        avg_tg_tok_per_sec: total_speed.tg_tok_per_sec(),
        total_tg_tok_per_sec: (running_tasks > 0).then_some(live_tg_sum),
        active_tg_slots,
        avg_draft_accept_len: total_speed.mean_draft_accept_len(),
        draft_accept_rate_pct: total_speed.draft_accept_rate_pct(),
        total_queue_sec: total_speed.queue_ms / 1000.0,
        queue_pct: total_speed.queue_pct(),
        jobs,
        updated_at_unix,
    };

    Ok(EvalRunDetail {
        summary,
        challenges,
    })
}

/// Read up to the trailing 24 KiB of `<repo>/benchmarks/<benchmark>/runs/<run_name>/logs/<slug>.droska.log`
/// alongside the live structured Mikado/ticket activity graph from `repos/<slug>/`.
pub fn load_eval_challenge_log(
    initial_dir: &Path,
    benchmark: &str,
    run_name: &str,
    slug: &str,
) -> Result<EvalChallengeLog, EvalError> {
    validate_segment(benchmark, "benchmark")?;
    validate_segment(run_name, "run_name")?;
    validate_segment(slug, "slug")?;

    let run_dir = benchmarks_root(initial_dir)
        .join(benchmark)
        .join("runs")
        .join(run_name);
    let log_file = run_dir.join("logs").join(format!("{slug}.droska.log"));
    if !log_file.is_file() {
        return Err(EvalError::NotFound(format!(
            "eval log not found: {benchmark}/{run_name}/{slug}"
        )));
    }
    let log_tail = read_log_tail(&log_file, LOG_TAIL_MAX_BYTES)
        .map_err(|err| EvalError::Internal(format!("failed reading eval log: {err}")))?;

    let repo_dir = run_dir.join("repos").join(slug);
    let graph = if repo_dir.is_dir() {
        let built = droska_graph::build_activity_graph(
            &repo_dir,
            droska_graph::ActivityGraphFilter::All,
            None,
            None,
        );
        if !built.goals.is_empty()
            || !built.orphan_tickets.is_empty()
            || !built.orphan_transcripts.is_empty()
        {
            Some(built)
        } else {
            None
        }
    } else {
        None
    };

    let task_id = slug_to_task_id(slug);
    let results = load_results(&run_dir);
    let active = load_active(&run_dir, &results);
    let live_phase = active
        .contains_key(&task_id)
        .then(|| parse_live_phase(&log_file));

    Ok(EvalChallengeLog {
        task_id,
        log_path: log_file.to_string_lossy().into_owned(),
        log_tail,
        graph,
        live_phase,
    })
}

/// Load a bounded batch of recorded transcripts from `repos/<slug>/.droska/transcripts/`
/// for graph node/ticket drill-down, preserving first-seen ID order and omitting `tools` / `token_trace`.
pub fn load_eval_challenge_transcripts(
    initial_dir: &Path,
    benchmark: &str,
    run_name: &str,
    slug: &str,
    ids: &[String],
) -> Result<EvalChallengeTranscripts, EvalError> {
    const MAX_BATCH: usize = 128;

    validate_segment(benchmark, "benchmark")?;
    validate_segment(run_name, "run_name")?;
    validate_segment(slug, "slug")?;
    if ids.is_empty() {
        return Err(EvalError::BadRequest(
            "transcript ids must not be empty".to_owned(),
        ));
    }
    if ids.len() > MAX_BATCH {
        return Err(EvalError::BadRequest(format!(
            "too many transcript ids requested ({} > {MAX_BATCH})",
            ids.len()
        )));
    }

    let transcripts_dir = benchmarks_root(initial_dir)
        .join(benchmark)
        .join("runs")
        .join(run_name)
        .join("repos")
        .join(slug)
        .join(".droska")
        .join("transcripts");

    let mut seen = BTreeSet::new();
    let mut transcripts = Vec::with_capacity(ids.len());
    for raw_id in ids {
        let id = raw_id.as_str();
        validate_segment(id, "transcript_id")?;
        if !seen.insert(id) {
            continue;
        }
        let path = transcripts_dir.join(format!("{id}.json"));
        if !path.is_file() {
            return Err(EvalError::NotFound(format!("transcript not found: {id}")));
        }
        let tr = droska_store::transcript::load_transcript(&path).map_err(|err| {
            EvalError::Internal(format!("failed loading transcript {id}: {}", err.message))
        })?;
        transcripts.push(EvalChallengeTranscript {
            id: tr.id,
            role: tr.role,
            phase: tr.phase,
            mikado_goal_id: tr.mikado_goal_id,
            mikado_node_id: tr.mikado_node_id,
            ticket_id: tr.ticket_id,
            model: tr.model,
            started_at: tr.started_at,
            finished_at: tr.finished_at,
            outcome: tr.outcome,
            error: tr.error,
            messages: tr.messages,
        });
    }

    Ok(EvalChallengeTranscripts { transcripts })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "droska_eval_{label}_{}_{}_{}",
            std::process::id(),
            seq,
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_manifest_completed_active_and_pending_with_eta_and_phase() {
        let repo = temp_dir("manifest");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("demo");
        fs::create_dir_all(run_dir.join("active")).unwrap();
        fs::create_dir_all(run_dir.join("logs")).unwrap();
        fs::create_dir_all(
            run_dir
                .join("repos")
                .join("HumanEval_1")
                .join(".droska/tickets"),
        )
        .unwrap();
        fs::create_dir_all(
            run_dir
                .join("repos")
                .join("HumanEval_1")
                .join(".droska")
                .join("transcripts"),
        )
        .unwrap();

        let now = now_unix_sec();
        fs::write(
            run_dir.join("manifest.json"),
            serde_json::json!({
                "run_name": "demo",
                "benchmark": "humaneval",
                "target": "model_dir=/m",
                "started_at_unix": now - 100.0,
                "jobs": 1,
                "tasks": [
                    { "task_id": "HumanEval/0", "entry_point": "has_close" },
                    { "task_id": "HumanEval/1", "entry_point": "separate_paren" },
                    { "task_id": "HumanEval/2", "entry_point": "truncate_num" }
                ]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            run_dir.join("results.jsonl"),
            serde_json::json!({
                "task_id": "HumanEval/0",
                "entry_point": "has_close",
                "droska_exit_code": 0,
                "passed": true,
                "duration_sec": 80.0,
                "tickets": 1,
                "transcripts": 3,
                "clean_worktree": true,
                "grade_error": null,
                "droska_error": null
            })
            .to_string()
                + "\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("active").join("HumanEval_1.json"),
            serde_json::json!({
                "task_id": "HumanEval/1",
                "entry_point": "separate_paren",
                "started_at_unix": now - 20.0,
                "pid": std::process::id()
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_1.droska.log"),
            "[requester] creating ticket\n[verifier] verifying ticket\n",
        )
        .unwrap();
        fs::write(
            run_dir
                .join("repos")
                .join("HumanEval_1")
                .join(".droska/tickets")
                .join("t1.md"),
            "ticket",
        )
        .unwrap();
        fs::write(
            run_dir
                .join("repos")
                .join("HumanEval_1")
                .join(".droska")
                .join("transcripts")
                .join("tr1.json"),
            "{}",
        )
        .unwrap();

        let runs = list_eval_runs(&repo);
        assert_eq!(runs.runs.len(), 1);
        assert_eq!(runs.runs[0].total_tasks, 3);
        assert_eq!(runs.runs[0].passed_tasks, 1);
        assert_eq!(runs.runs[0].running_tasks, 1);
        assert_eq!(runs.runs[0].pending_tasks, 1);

        let detail = load_eval_run_detail(&repo, "humaneval", "demo").unwrap();
        assert_eq!(detail.challenges[0].status, EvalTaskStatus::Passed);
        assert_eq!(detail.challenges[0].progress_pct, 100.0);
        assert_eq!(detail.challenges[1].status, EvalTaskStatus::Running);
        assert_eq!(detail.challenges[1].phase.as_deref(), Some("Verifier"));
        assert!(
            detail.challenges[1].progress_pct >= 20.0 && detail.challenges[1].progress_pct <= 40.0
        );
        assert!(detail.challenges[1].eta_sec.unwrap() > 40.0);
        assert_eq!(detail.challenges[1].tickets, 1);
        assert_eq!(detail.challenges[1].transcripts, 1);
        assert_eq!(detail.challenges[2].status, EvalTaskStatus::Pending);
        assert_eq!(detail.challenges[2].progress_pct, 0.0);
        assert_eq!(detail.challenges[2].eta_sec, Some(80.0));
        assert!(detail.summary.eta_sec.unwrap() > 120.0);

        let log = load_eval_challenge_log(&repo, "humaneval", "demo", "HumanEval_1").unwrap();
        assert!(log.log_tail.contains("[verifier]"));

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn supports_legacy_runs_and_rejects_path_traversal() {
        let repo = temp_dir("legacy");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("old");
        fs::create_dir_all(run_dir.join("repos").join("HumanEval_10")).unwrap();
        fs::write(
            run_dir.join("results.jsonl"),
            serde_json::json!({
                "task_id": "HumanEval/2",
                "entry_point": "trunc",
                "passed": false,
                "duration_sec": 12.0,
                "tickets": 1,
                "transcripts": 2,
                "grade_error": "line1\nAssertionError"
            })
            .to_string()
                + "\n",
        )
        .unwrap();

        let detail = load_eval_run_detail(&repo, "humaneval", "old").unwrap();
        assert_eq!(detail.summary.total_tasks, 2);
        assert_eq!(detail.challenges[0].task_id, "HumanEval/2");
        assert_eq!(detail.challenges[0].error.as_deref(), Some("AssertionError"));
        assert_eq!(detail.challenges[1].task_id, "HumanEval/10");
        assert_eq!(detail.challenges[1].status, EvalTaskStatus::Pending);

        assert!(matches!(
            load_eval_run_detail(&repo, "..", "old").unwrap_err(),
            EvalError::BadRequest(_)
        ));
        assert!(matches!(
            load_eval_run_detail(&repo, "humaneval", "a/b").unwrap_err(),
            EvalError::BadRequest(_)
        ));
        assert!(matches!(
            load_eval_challenge_log(&repo, "humaneval", "old", "../x").unwrap_err(),
            EvalError::BadRequest(_)
        ));

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn marks_passed_record_failed_on_nonzero_exit_or_dirty_worktree() {
        let repo = temp_dir("strict-pass");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("strict");
        fs::create_dir_all(&run_dir).unwrap();
        let line1 = serde_json::json!({
            "task_id": "HumanEval/2",
            "entry_point": "truncate_number",
            "droska_exit_code": 1,
            "passed": true,
            "duration_sec": 239.8,
            "tickets": 1,
            "transcripts": 3,
            "clean_worktree": true,
            "grade_error": null,
            "droska_error": "error: event loop stalled"
        })
        .to_string();
        let line2 = serde_json::json!({
            "task_id": "HumanEval/3",
            "entry_point": "below_zero",
            "droska_exit_code": 0,
            "passed": true,
            "duration_sec": 100.0,
            "tickets": 1,
            "transcripts": 3,
            "clean_worktree": false,
            "grade_error": null,
            "droska_error": null
        })
        .to_string();
        fs::write(run_dir.join("results.jsonl"), format!("{line1}\n{line2}\n")).unwrap();

        let detail = load_eval_run_detail(&repo, "humaneval", "strict").unwrap();
        assert_eq!(detail.summary.passed_tasks, 0);
        assert_eq!(detail.summary.failed_tasks, 2);
        assert_eq!(detail.challenges[0].status, EvalTaskStatus::Failed);
        assert_eq!(
            detail.challenges[0].error.as_deref(),
            Some("error: event loop stalled")
        );
        assert_eq!(detail.challenges[1].status, EvalTaskStatus::Failed);
        assert_eq!(detail.challenges[1].error.as_deref(), Some("dirty worktree"));

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn eval_challenge_log_includes_nested_mikado_activity_graph_and_live_phase() {
        use std::process::Command;

        use droska_protocol::{
            MikadoAction, MikadoAddPrerequisitesArgs, MikadoCreateGoalArgs, MikadoOutput,
            MikadoPrerequisiteSpec, MikadoStartExperimentArgs, Role, TicketAction,
            TicketMarkExecutedArgs, TicketMarkRevertedArgs, TicketRequestRevertArgs, TicketStatus,
            TicketToolCall,
        };
        use droska_store::mikado;
        use droska_ui_proto::ActivityNodeItem;

        let repo = temp_dir("graph-log");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("live");
        let task_repo = run_dir.join("repos").join("HumanEval_0");
        fs::create_dir_all(run_dir.join("logs")).unwrap();
        fs::create_dir_all(run_dir.join("active")).unwrap();
        fs::create_dir_all(&task_repo).unwrap();
        fs::write(task_repo.join("solution.py"), "pass\n").unwrap();
        for git_args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Eval Test"],
            vec!["config", "user.email", "eval@droska.local"],
            vec!["add", "solution.py"],
            vec!["commit", "-q", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&task_repo)
                    .args(git_args)
                    .status()
                    .unwrap()
                    .success()
            );
        }

        let root_str = task_repo.to_string_lossy().into_owned();
        let goal = match mikado::dispatch(
            Role::Human,
            &MikadoAction::CreateGoal(MikadoCreateGoalArgs {
                root: root_str.clone(),
                description: "Implement has_close_elements.".to_owned(),
            }),
        )
        .unwrap()
        {
            MikadoOutput::CreateGoal(g) => g,
            other => panic!("expected CreateGoal, got {other:?}"),
        };
        let exp1 = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root_str.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: goal.goal_id.clone(),
                subject: "Naive edit".to_owned(),
                rationale: "Try direct edit".to_owned(),
                predicted_outcome: "Passes".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({}),
                }),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(e) => e,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        let ticket1 = exp1.ticket.id;
        ticket::dispatch(
            Role::ToolExecutor,
            &TicketAction::MarkExecuted(TicketMarkExecutedArgs {
                root: root_str.clone(),
                id: ticket1.clone(),
                execution_summary: "ran edit".to_owned(),
            }),
        )
        .unwrap();
        ticket::dispatch(
            Role::Verifier,
            &TicketAction::RequestRevert(TicketRequestRevertArgs {
                root: root_str.clone(),
                id: ticket1.clone(),
                observed_outcome: "failed".to_owned(),
                failure_hypothesis: "missing helper".to_owned(),
            }),
        )
        .unwrap();
        mikado::sync_active_experiment(&task_repo).unwrap().unwrap();
        let after_prereq = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::AddPrerequisites(MikadoAddPrerequisitesArgs {
                root: root_str.clone(),
                goal_id: goal.goal_id.clone(),
                parent_node_id: goal.goal_id.clone(),
                prerequisites: vec![MikadoPrerequisiteSpec {
                    description: "Add helper function".to_owned(),
                }],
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
                root: root_str.clone(),
                id: ticket1.clone(),
                revert_summary: "Reverted naive edit.".to_owned(),
            }),
        )
        .unwrap();
        let child_id = after_prereq
            .nodes
            .iter()
            .find(|n| n.id == goal.goal_id)
            .unwrap()
            .children[0]
            .clone();
        let exp2 = match mikado::dispatch(
            Role::Requester,
            &MikadoAction::StartExperiment(MikadoStartExperimentArgs {
                root: root_str.clone(),
                goal_id: goal.goal_id.clone(),
                node_id: child_id.clone(),
                subject: "Create helper".to_owned(),
                rationale: "Need helper".to_owned(),
                predicted_outcome: "Helper works".to_owned(),
                tool_call: Some(TicketToolCall {
                    tool: "edit_file".to_owned(),
                    args: serde_json::json!({}),
                }),
                model: None,
            }),
        )
        .unwrap()
        {
            MikadoOutput::StartExperiment(e) => e,
            other => panic!("expected StartExperiment, got {other:?}"),
        };
        assert_eq!(exp2.ticket.status, TicketStatus::Open);

        fs::write(
            run_dir.join("logs").join("HumanEval_0.droska.log"),
            "[requester] creating ticket\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("active").join("HumanEval_0.json"),
            serde_json::json!({
                "task_id": "HumanEval/0",
                "entry_point": "has_close_elements",
                "started_at_unix": now_unix_sec() - 5.0,
                "pid": std::process::id()
            })
            .to_string(),
        )
        .unwrap();

        let resp = load_eval_challenge_log(&repo, "humaneval", "live", "HumanEval_0").unwrap();
        assert_eq!(resp.live_phase.as_deref(), Some("Requester"));
        let g = resp.graph.expect("graph should be populated");
        assert_eq!(g.goals.len(), 1);
        let ActivityNodeItem::Ticket(ticket_edge) = &g.goals[0].items[0] else {
            panic!("expected first item to be Ticket edge");
        };
        assert_eq!(ticket_edge.id, ticket1);
        assert_eq!(ticket_edge.tool.as_deref(), Some("edit_file"));
        assert_eq!(ticket_edge.discovered_nodes.len(), 1);
        assert_eq!(ticket_edge.discovered_nodes[0].id, child_id);
        let ActivityNodeItem::Ticket(child_ticket) = &ticket_edge.discovered_nodes[0].items[0]
        else {
            panic!("expected child ticket edge");
        };
        assert_eq!(child_ticket.id, exp2.ticket.id);
        assert_eq!(child_ticket.status, TicketStatus::Open);

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn parse_qwen4_speed_stats_aggregates_turns_and_weighted_summary() {
        let repo = temp_dir("speed-stats");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("spd");
        fs::create_dir_all(run_dir.join("logs")).unwrap();
        fs::create_dir_all(run_dir.join("active")).unwrap();
        fs::write(
            run_dir.join("manifest.json"),
            serde_json::json!({
                "run_name": "spd",
                "benchmark": "humaneval",
                "target": "model_dir=/x",
                "jobs": 1,
                "tasks": [
                    { "task_id": "HumanEval/0", "entry_point": "a" },
                    { "task_id": "HumanEval/1", "entry_point": "b" }
                ]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            run_dir.join("results.jsonl"),
            serde_json::json!({
                "task_id": "HumanEval/0",
                "entry_point": "a",
                "passed": true,
                "duration_sec": 10.0,
                "tickets": 1,
                "transcripts": 2
            })
            .to_string()
                + "\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_0.droska.log"),
            "some text[qwen4] pp=1000 tok (25.0 tok/s, 40000ms) | tg=100 tok (10.0 tok/s, 10000ms) | pld=12/20\n\
             [qwen4] pp=500 tok (50.0 tok/s, 10000ms) | tg=200 tok (20.0 tok/s, 10000ms) | q=1500ms | pld=30/71 (18 hits, avg 1.67)\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_1.droska.log"),
            "[qwen4] pp=500 tok (10.0 tok/s, 50000ms) | tg=100 tok (5.0 tok/s, 20000ms)\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("active").join("HumanEval_1.json"),
            serde_json::json!({
                "task_id": "HumanEval/1",
                "entry_point": "b",
                "started_at_unix": now_unix_sec() - 5.0,
                "pid": std::process::id()
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            run_dir.join("active").join("HumanEval_1.stats.json"),
            serde_json::json!({
                "pp_tokens": 500,
                "pp_ms": 50000.0,
                "tg_tokens": 50,
                "tg_ms": 10000.0,
                "queue_ms": 500.0,
                "draft_steps": 2,
                "draft_proposed": 9,
                "draft_accepted": 6
            })
            .to_string(),
        )
        .unwrap();

        let detail = load_eval_run_detail(&repo, "humaneval", "spd").unwrap();
        assert_eq!(detail.summary.total_tasks, 2);
        assert_eq!(detail.summary.running_tasks, 1);
        assert!((detail.challenges[0].pp_tok_per_sec.unwrap() - 30.0).abs() < 1e-6);
        assert!((detail.challenges[0].tg_tok_per_sec.unwrap() - 15.0).abs() < 1e-6);
        assert!((detail.challenges[0].queue_sec - 1.5).abs() < 1e-6);
        assert_eq!(detail.challenges[0].prompt_tokens, 1500);
        assert_eq!(detail.challenges[0].generated_tokens, 300);
        assert_eq!(detail.challenges[0].draft_accepted, 42);
        assert_eq!(detail.challenges[0].draft_proposed, 91);
        assert_eq!(detail.challenges[0].draft_steps, 18);
        assert!((detail.challenges[0].mean_draft_accept_len.unwrap() - (42.0 / 18.0)).abs() < 1e-6);
        // HumanEval/1 merges completed log (500/50s pp, 100/20s tg) + live stats (500/50s pp, 50/10s tg, 0.5s q, 6/9 in 2 hits)
        assert!((detail.challenges[1].pp_tok_per_sec.unwrap() - 10.0).abs() < 1e-6);
        assert!((detail.challenges[1].tg_tok_per_sec.unwrap() - 5.0).abs() < 1e-6);
        assert!((detail.challenges[1].queue_sec - 0.5).abs() < 1e-6);
        assert_eq!(detail.challenges[1].draft_accepted, 6);
        assert_eq!(detail.challenges[1].draft_proposed, 9);
        assert_eq!(detail.challenges[1].draft_steps, 2);
        assert!((detail.challenges[1].mean_draft_accept_len.unwrap() - 3.0).abs() < 1e-6);
        // Weighted summary: pp = 2500 / 150s, tg = 450 / 50s = 9.0 t/s, q = 2.0s / 202s, pld = 48/100 (20 hits => avg 2.40, 48%)
        assert!((detail.summary.avg_pp_tok_per_sec.unwrap() - (2500.0 / 150.0)).abs() < 1e-6);
        assert!((detail.summary.avg_tg_tok_per_sec.unwrap() - 9.0).abs() < 1e-6);
        assert!((detail.summary.total_tg_tok_per_sec.unwrap() - 5.0).abs() < 1e-6);
        assert_eq!(detail.summary.active_tg_slots, 1);
        assert_eq!(detail.summary.finished_clean_tasks, 1);
        assert!((detail.summary.total_queue_sec - 2.0).abs() < 1e-6);
        assert!((detail.summary.queue_pct.unwrap() - (2.0 * 100.0 / 202.0)).abs() < 1e-6);
        assert!((detail.summary.avg_draft_accept_len.unwrap() - 2.4).abs() < 1e-6);
        assert!((detail.summary.draft_accept_rate_pct.unwrap() - 48.0).abs() < 1e-6);

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn loads_isolated_stats_dir_in_preference_to_legacy_stats_file() {
        let repo = temp_dir("stats_dir");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("iso");
        fs::create_dir_all(run_dir.join("active").join("HumanEval_0.stats.d")).unwrap();
        fs::write(
            run_dir.join("active").join("HumanEval_0.stats.json"),
            r#"{"pp_tokens":10,"pp_ms":100.0,"tg_tokens":1,"tg_ms":100.0}"#,
        )
        .unwrap();
        fs::write(
            run_dir
                .join("active")
                .join("HumanEval_0.stats.d")
                .join("stats.json"),
            r#"{"pp_tokens":200,"pp_ms":1000.0,"tg_tokens":40,"tg_ms":2000.0}"#,
        )
        .unwrap();
        let (acc_dir, _) = load_live_stats(&run_dir, "HumanEval_0").unwrap();
        assert_eq!(acc_dir.pp_tokens, 200);
        assert_eq!(acc_dir.tg_tokens, 40);

        fs::write(
            run_dir.join("active").join("HumanEval_1.stats.json"),
            r#"{"pp_tokens":50,"pp_ms":500.0,"tg_tokens":5,"tg_ms":500.0}"#,
        )
        .unwrap();
        let (acc_legacy, _) = load_live_stats(&run_dir, "HumanEval_1").unwrap();
        assert_eq!(acc_legacy.pp_tokens, 50);
        assert_eq!(acc_legacy.tg_tokens, 5);

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn load_eval_challenge_transcripts_dedupes_preserves_order_and_validates() {
        let repo = temp_dir("transcripts-batch");
        let tr_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("demo")
            .join("repos")
            .join("HumanEval_0")
            .join(".droska")
            .join("transcripts");
        fs::create_dir_all(&tr_dir).unwrap();

        for (id, role, phase) in [
            ("tr-1", "requester", "plan_experiment"),
            ("tr-2", "verifier", "verify"),
        ] {
            fs::write(
                tr_dir.join(format!("{id}.json")),
                serde_json::json!({
                    "id": id,
                    "role": role,
                    "phase": phase,
                    "started_at": "2026-12-25T00:00:00Z",
                    "finished_at": "2026-12-25T00:00:05Z",
                    "outcome": "succeeded",
                    "tools": [{ "name": "huge_schema" }],
                    "messages": [{ "role": "user", "content": format!("msg for {id}") }]
                })
                .to_string(),
            )
            .unwrap();
        }

        let batch = load_eval_challenge_transcripts(
            &repo,
            "humaneval",
            "demo",
            "HumanEval_0",
            &["tr-2".to_owned(), "tr-1".to_owned(), "tr-2".to_owned()],
        )
        .unwrap();
        assert_eq!(batch.transcripts.len(), 2);
        assert_eq!(batch.transcripts[0].id, "tr-2");
        assert_eq!(batch.transcripts[1].id, "tr-1");
        assert_eq!(
            batch.transcripts[0].messages[0].content.as_deref(),
            Some("msg for tr-2")
        );

        assert!(matches!(
            load_eval_challenge_transcripts(&repo, "humaneval", "demo", "HumanEval_0", &[])
                .unwrap_err(),
            EvalError::BadRequest(_)
        ));
        assert!(matches!(
            load_eval_challenge_transcripts(
                &repo,
                "humaneval",
                "demo",
                "HumanEval_0",
                &["../x".to_owned()]
            )
            .unwrap_err(),
            EvalError::BadRequest(_)
        ));
        assert!(matches!(
            load_eval_challenge_transcripts(
                &repo,
                "humaneval",
                "demo",
                "HumanEval_0",
                &["missing-id".to_owned()]
            )
            .unwrap_err(),
            EvalError::NotFound(_)
        ));

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn classifies_finish_reasons_independently_of_grading_outcome() {
        let repo = temp_dir("finish-reasons");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("reasons");
        fs::create_dir_all(run_dir.join("logs")).unwrap();

        let records = vec![
            serde_json::json!({
                "task_id": "HumanEval/0",
                "entry_point": "clean_pass",
                "droska_exit_code": 0,
                "passed": true,
                "duration_sec": 10.0,
                "clean_worktree": true
            }),
            serde_json::json!({
                "task_id": "HumanEval/1",
                "entry_point": "clean_fail_assert",
                "droska_exit_code": 0,
                "passed": false,
                "duration_sec": 11.0,
                "clean_worktree": true,
                "grade_error": "AssertionError"
            }),
            serde_json::json!({
                "task_id": "HumanEval/2",
                "entry_point": "clean_fail_grade_timeout",
                "droska_exit_code": 0,
                "passed": false,
                "duration_sec": 12.0,
                "clean_worktree": true,
                "grade_error": "docker grading timed out after 30s"
            }),
            serde_json::json!({
                "task_id": "HumanEval/3",
                "entry_point": "wall_timeout",
                "droska_exit_code": -1,
                "passed": false,
                "duration_sec": 1800.0,
                "clean_worktree": true,
                "droska_error": "droska run timed out after 1800s"
            }),
            serde_json::json!({
                "task_id": "HumanEval/4",
                "entry_point": "max_ticks",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 900.0,
                "clean_worktree": true,
                "droska_error": "error: reached --max-ticks limit (25) before completion: pending ticket"
            }),
            serde_json::json!({
                "task_id": "HumanEval/5",
                "entry_point": "verifier_turns",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 600.0,
                "clean_worktree": true,
                "droska_error": "error: event loop stalled with pending ticket t1"
            }),
            serde_json::json!({
                "task_id": "HumanEval/6",
                "entry_point": "qwen_max_tokens",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 500.0,
                "clean_worktree": true,
                "droska_error": "error: event loop stalled with incomplete Mikado goal"
            }),
            serde_json::json!({
                "task_id": "HumanEval/7",
                "entry_point": "openai_max_tokens",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 400.0,
                "clean_worktree": true,
                "droska_error": "error: event loop stalled with pending ticket t2"
            }),
            serde_json::json!({
                "task_id": "HumanEval/8",
                "entry_point": "contract_violation",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 300.0,
                "clean_worktree": true,
                "droska_error": "error: event loop stalled with incomplete Mikado goal"
            }),
            serde_json::json!({
                "task_id": "HumanEval/9",
                "entry_point": "dirty_wt",
                "droska_exit_code": 0,
                "passed": false,
                "duration_sec": 50.0,
                "clean_worktree": false
            }),
            serde_json::json!({
                "task_id": "HumanEval/10",
                "entry_point": "midline_sim_loop",
                "droska_exit_code": 1,
                "passed": false,
                "duration_sec": 450.0,
                "clean_worktree": true,
                "droska_error": "error: event loop stalled"
            }),
        ];
        let results_body = records
            .iter()
            .map(serde_json::Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(run_dir.join("results.jsonl"), results_body).unwrap();

        fs::write(
            run_dir.join("logs").join("HumanEval_5.droska.log"),
            "[ticket-loop] Verifying failed for ticket t1 (fix): agent contract violation: Verifier exceeded 16 turns without calling keep or revert\n\
             error: event loop stalled with pending ticket t1\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_6.droska.log"),
            "[mikado-loop] CreatingTicket failed for g1/n1: local Qwen4 response hit max_tokens before stop token\n\
             error: event loop stalled with incomplete Mikado goal\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_7.droska.log"),
            "[ticket-loop] Verifying failed for ticket t2 (verify): OpenAI response truncated due to max_tokens (finish_reason=length)\n\
             error: event loop stalled with pending ticket t2\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_8.droska.log"),
            "<think>Maybe the context window or timed out earlier? No, just check the code.</think>\n\
             [mikado-loop] CreatingTicket failed for g1/n1: missing non-empty 'ticket_subject'\n\
             error: event loop stalled with incomplete Mikado goal\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("logs").join("HumanEval_10.droska.log"),
            "</tool_call>[sim-loop] RevisingTicket failed for ticket t3: local Qwen4 response hit max_tokens before stop token\n\
             error: event loop stalled\n",
        )
        .unwrap();

        let detail = load_eval_run_detail(&repo, "humaneval", "reasons").unwrap();
        assert_eq!(detail.challenges.len(), 11);
        let by_id = |id: &str| {
            detail
                .challenges
                .iter()
                .find(|c| c.task_id == id)
                .unwrap()
        };

        assert_eq!(by_id("HumanEval/0").status, EvalTaskStatus::Passed);
        assert_eq!(by_id("HumanEval/0").finish_reason, Some(EvalFinishReason::Completed));

        assert_eq!(by_id("HumanEval/1").status, EvalTaskStatus::Failed);
        assert_eq!(by_id("HumanEval/1").finish_reason, Some(EvalFinishReason::Completed));

        assert_eq!(by_id("HumanEval/2").status, EvalTaskStatus::Failed);
        assert_eq!(by_id("HumanEval/2").finish_reason, Some(EvalFinishReason::Completed));

        assert_eq!(by_id("HumanEval/3").finish_reason, Some(EvalFinishReason::Timeout));
        assert_eq!(by_id("HumanEval/4").finish_reason, Some(EvalFinishReason::TurnsExhausted));

        assert_eq!(by_id("HumanEval/5").finish_reason, Some(EvalFinishReason::TurnsExhausted));
        assert!(
            by_id("HumanEval/5")
                .error
                .as_deref()
                .unwrap()
                .starts_with("[ticket-loop] Verifying failed")
        );

        assert_eq!(by_id("HumanEval/6").finish_reason, Some(EvalFinishReason::ContextExhausted));
        assert_eq!(by_id("HumanEval/7").finish_reason, Some(EvalFinishReason::ContextExhausted));
        assert_eq!(by_id("HumanEval/8").finish_reason, Some(EvalFinishReason::Error));
        assert_eq!(by_id("HumanEval/9").finish_reason, Some(EvalFinishReason::Error));
        assert_eq!(by_id("HumanEval/10").finish_reason, Some(EvalFinishReason::ContextExhausted));
        assert!(
            by_id("HumanEval/10")
                .error
                .as_deref()
                .unwrap()
                .starts_with("[sim-loop] RevisingTicket failed")
        );

        assert_eq!(detail.summary.finished_clean_tasks, 3);
        assert_eq!(detail.summary.timeout_tasks, 1);
        assert_eq!(detail.summary.turns_exhausted_tasks, 2);
        assert_eq!(detail.summary.context_exhausted_tasks, 3);
        assert_eq!(detail.summary.error_tasks, 2);
        assert_eq!(detail.summary.total_tg_tok_per_sec, None);
        assert_eq!(detail.summary.active_tg_slots, 0);

        let _ = fs::remove_dir_all(&repo);
    }

    #[test]
    fn computes_live_total_tg_across_active_decoding_slots() {
        let repo = temp_dir("live-total-tg");
        let run_dir = repo
            .join("benchmarks")
            .join("humaneval")
            .join("runs")
            .join("live");
        fs::create_dir_all(run_dir.join("logs")).unwrap();
        fs::create_dir_all(run_dir.join("active")).unwrap();
        let pid = std::process::id();
        let started = now_unix_sec() - 20.0;

        for (i, entry) in ["a", "b", "c", "d"].into_iter().enumerate() {
            fs::write(
                run_dir.join("active").join(format!("HumanEval_{i}.json")),
                serde_json::json!({
                    "task_id": format!("HumanEval/{i}"),
                    "entry_point": entry,
                    "started_at_unix": started,
                    "pid": pid
                })
                .to_string(),
            )
            .unwrap();
            fs::create_dir_all(run_dir.join("active").join(format!("HumanEval_{i}.stats.d")))
                .unwrap();
        }
        // Task 0: decoding at 4.0 t/s
        fs::write(
            run_dir
                .join("active")
                .join("HumanEval_0.stats.d")
                .join("stats.json"),
            r#"{"pp_tokens":100,"pp_ms":1000.0,"tg_tokens":40,"tg_ms":10000.0}"#,
        )
        .unwrap();
        // Task 1: decoding at 6.0 t/s
        fs::write(
            run_dir
                .join("active")
                .join("HumanEval_1.stats.d")
                .join("stats.json"),
            r#"{"pp_tokens":100,"pp_ms":1000.0,"tg_tokens":30,"tg_ms":5000.0}"#,
        )
        .unwrap();
        // Task 2: prefill only (older log must NOT contribute to live total)
        fs::write(
            run_dir.join("logs").join("HumanEval_2.droska.log"),
            "[qwen4] pp=500 tok (100.0 tok/s, 5000ms) | tg=100 tok (5.0 tok/s, 20000ms)\n",
        )
        .unwrap();
        fs::write(
            run_dir
                .join("active")
                .join("HumanEval_2.stats.d")
                .join("stats.json"),
            r#"{"pp_tokens":500,"pp_ms":2000.0,"tg_tokens":0,"tg_ms":0.0}"#,
        )
        .unwrap();
        // Task 3: stats.d exists without stats.json (between turns / running tool; older log must NOT contribute)
        fs::write(
            run_dir.join("logs").join("HumanEval_3.droska.log"),
            "[qwen4] pp=500 tok (100.0 tok/s, 5000ms) | tg=100 tok (7.0 tok/s, 14285ms)\n",
        )
        .unwrap();

        let detail = load_eval_run_detail(&repo, "humaneval", "live").unwrap();
        assert_eq!(detail.summary.running_tasks, 4);
        assert_eq!(detail.summary.active_tg_slots, 2);
        assert!((detail.summary.total_tg_tok_per_sec.unwrap() - 10.0).abs() < 1e-6);

        let _ = fs::remove_dir_all(&repo);
    }
}
