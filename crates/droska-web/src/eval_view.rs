use std::collections::HashMap;
#[cfg(target_arch = "wasm32")]
use std::time::Duration;

use droska_protocol::{TranscriptMessageRole, TranscriptOutcome};
use droska_ui_proto::{
    EvalChallengeLog, EvalChallengeProgress, EvalChallengeTranscript, EvalFinishReason,
    EvalRunDetail, EvalRunSummary, EvalRunsList, EvalTaskStatus,
};
use leptos::html::{Div, Pre};
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos::web_sys::HtmlPreElement;

use crate::api;
use crate::mikado_graph::{
    GraphSelection, MikadoGraphSvg, ResolvedSelection, resolve_selection, role_display_name,
    role_short_name, step_icon, ticket_status_label,
};
use crate::sidebar::{DrawerId, MainView, ResizableSidebar, SidebarState};

#[derive(Clone, Copy, PartialEq, Eq)]
enum InspectorMode {
    Split,
    Graph,
    Log,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChallengeFilter {
    All,
    Running,
    Passed,
    Failed,
    Pending,
    Timeout,
    TurnsExhausted,
    ContextExhausted,
    Error,
}

#[derive(Clone, PartialEq, Eq)]
enum RunsStatus {
    Loading,
    Ready,
    Error(String),
}

#[derive(Clone, PartialEq, Eq)]
enum DetailStatus {
    Empty,
    Loading,
    Ready,
    Error(String),
}

#[derive(Clone, PartialEq, Eq)]
enum LogStatus {
    Closed,
    Loading(String),
    Ready,
    Error(String),
}

#[derive(Clone, Copy)]
struct PollCtx {
    alive: RwSignal<bool>,
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    auto_poll: RwSignal<bool>,
    selected_run: RwSignal<Option<(String, String)>>,
    selected_slug: RwSignal<Option<String>>,
    runs_status: RwSignal<RunsStatus>,
    runs_data: RwSignal<Option<EvalRunsList>>,
    detail_status: RwSignal<DetailStatus>,
    detail_data: RwSignal<Option<EvalRunDetail>>,
    log_status: RwSignal<LogStatus>,
    log_data: RwSignal<Option<EvalChallengeLog>>,
    log_pre_ref: NodeRef<Pre>,
}

fn set_if_changed<T: PartialEq + Send + Sync + 'static>(sig: RwSignal<T>, next: T) {
    if sig.try_with_untracked(|cur| cur != &next) == Some(true) {
        let _ = sig.try_set(next);
    }
}

fn is_scrolled_near_bottom(el: &HtmlPreElement) -> bool {
    el.scroll_height() - el.scroll_top() - el.client_height() <= 32
}

fn scroll_log_to_bottom(log_pre_ref: NodeRef<Pre>) {
    request_animation_frame(move || {
        if let Some(el) = log_pre_ref.try_get_untracked().flatten() {
            el.set_scroll_top(el.scroll_height());
        }
    });
}

fn apply_log_update(ctx: PollCtx, log: EvalChallengeLog, force_scroll: bool) {
    let (changed, tail_changed) = ctx
        .log_data
        .try_with_untracked(|cur| match cur {
            None => (true, true),
            Some(prev) => (prev != &log, prev.log_tail != log.log_tail),
        })
        .unwrap_or((true, true));
    if !changed && !force_scroll {
        set_if_changed(ctx.log_status, LogStatus::Ready);
        return;
    }
    let should_scroll = force_scroll
        || (tail_changed
            && ctx
                .log_pre_ref
                .try_get_untracked()
                .flatten()
                .is_some_and(|el| is_scrolled_near_bottom(&el)));
    if changed {
        let _ = ctx.log_data.try_set(Some(log));
    }
    set_if_changed(ctx.log_status, LogStatus::Ready);
    if should_scroll {
        scroll_log_to_bottom(ctx.log_pre_ref);
    }
}

pub fn format_duration_sec(sec: f64) -> String {
    if !sec.is_finite() || sec <= 0.0 {
        return "0s".to_owned();
    }
    if sec < 60.0 {
        return format!("{sec:.1}s");
    }
    let total = sec.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m}m")
    } else {
        format!("{m}m {s:02}s")
    }
}

fn run_status_pill(summary: &EvalRunSummary) -> (&'static str, &'static str) {
    if summary.running_tasks > 0 {
        ("Running", "eval-pill eval-pill-running")
    } else if summary.total_tasks > 0 && summary.pending_tasks == 0 {
        ("Completed", "eval-pill eval-pill-passed")
    } else {
        ("Partial", "eval-pill eval-pill-pending")
    }
}

fn run_header_status_text(summary: &EvalRunSummary) -> String {
    if summary.running_tasks > 0 {
        format!(
            "{}/{} done · {} running",
            summary.completed_tasks, summary.total_tasks, summary.running_tasks
        )
    } else if summary.pending_tasks > 0 {
        format!(
            "{}/{} done · {} pending",
            summary.completed_tasks, summary.total_tasks, summary.pending_tasks
        )
    } else {
        format!("{}/{} done", summary.completed_tasks, summary.total_tasks)
    }
}

fn format_grouped_usize(n: usize) -> String {
    let digits = n.to_string();
    let len = digits.len();
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn challenge_tokens_label(c: &EvalChallengeProgress) -> Option<String> {
    let total = c.prompt_tokens + c.generated_tokens;
    (total > 0).then(|| format!("{} tok", format_grouped_usize(total)))
}

fn challenge_tokens_tooltip(c: &EvalChallengeProgress) -> String {
    let total = c.prompt_tokens + c.generated_tokens;
    if total > 0 {
        format!(
            "{} tokens (PP: {} + TG: {})",
            format_grouped_usize(total),
            format_grouped_usize(c.prompt_tokens),
            format_grouped_usize(c.generated_tokens)
        )
    } else {
        String::new()
    }
}

fn finish_reason_pill(reason: EvalFinishReason) -> (&'static str, &'static str, &'static str) {
    match reason {
        EvalFinishReason::Completed => (
            "Clean",
            "eval-finish-pill eval-finish-clean",
            "Finished cleanly (exit 0, clean worktree)",
        ),
        EvalFinishReason::Timeout => (
            "Time",
            "eval-finish-pill eval-finish-timeout",
            "Wall-clock timeout reached before completion",
        ),
        EvalFinishReason::TurnsExhausted => (
            "Turns",
            "eval-finish-pill eval-finish-turns",
            "Turn or tick limit exhausted before completion",
        ),
        EvalFinishReason::ContextExhausted => (
            "Context",
            "eval-finish-pill eval-finish-context",
            "Context or max_tokens limit exhausted before completion",
        ),
        EvalFinishReason::Error => (
            "Error",
            "eval-finish-pill eval-finish-error",
            "Terminated abnormally due to error or stall",
        ),
    }
}

fn format_finish_summary(summary: &EvalRunSummary) -> String {
    if summary.completed_tasks == 0 {
        return "—".to_owned();
    }
    let mut parts = vec![format!(
        "{}/{} clean",
        summary.finished_clean_tasks, summary.completed_tasks
    )];
    if summary.timeout_tasks > 0 {
        parts.push(format!("{} time", summary.timeout_tasks));
    }
    if summary.turns_exhausted_tasks > 0 {
        parts.push(format!("{} turns", summary.turns_exhausted_tasks));
    }
    if summary.context_exhausted_tasks > 0 {
        parts.push(format!("{} ctx", summary.context_exhausted_tasks));
    }
    if summary.error_tasks > 0 {
        parts.push(format!("{} err", summary.error_tasks));
    }
    parts.join(" · ")
}

fn format_total_tg(summary: &EvalRunSummary) -> String {
    match summary.total_tg_tok_per_sec {
        Some(v) => format!("{v:.1} t/s ({}/{})", summary.active_tg_slots, summary.running_tasks),
        None => "—".to_owned(),
    }
}

fn refresh_once(ctx: PollCtx, show_loading: bool) {
    if show_loading {
        set_if_changed(ctx.runs_status, RunsStatus::Loading);
    }
    spawn_local(async move {
        if ctx.alive.try_get_untracked() != Some(true) {
            return;
        }
        match api::fetch_eval_runs().await {
            Ok(list) => {
                let mut cur = ctx.selected_run.try_get_untracked().flatten();
                if let Some((ref bench, ref name)) = cur
                    && !list
                        .runs
                        .iter()
                        .any(|r| r.benchmark == *bench && r.run_name == *name)
                {
                    cur = None;
                }
                if cur.is_none()
                    && let Some(first) = list.runs.first()
                {
                    let key = (first.benchmark.clone(), first.run_name.clone());
                    let _ = ctx.selected_run.try_set(Some(key.clone()));
                    cur = Some(key);
                }
                set_if_changed(ctx.runs_data, Some(list));
                set_if_changed(ctx.runs_status, RunsStatus::Ready);

                if let Some((bench, name)) = cur {
                    if show_loading {
                        set_if_changed(ctx.detail_status, DetailStatus::Loading);
                    }
                    match api::fetch_eval_run_detail(&bench, &name).await {
                        Ok(detail) => {
                            let active_slug = ctx.selected_slug.try_get_untracked().flatten();
                            let refresh_log = active_slug.as_ref().is_some_and(|slug| {
                                detail.challenges.iter().any(|c| {
                                    c.slug == *slug
                                        && (c.status == EvalTaskStatus::Running || show_loading)
                                })
                            });
                            set_if_changed(ctx.detail_data, Some(detail));
                            set_if_changed(ctx.detail_status, DetailStatus::Ready);
                            if refresh_log
                                && let Some(slug) = active_slug
                                && let Ok(log) =
                                    api::fetch_eval_challenge_log(&bench, &name, &slug).await
                                && ctx.selected_slug.try_get_untracked().flatten().as_deref()
                                    == Some(slug.as_str())
                            {
                                apply_log_update(ctx, log, false);
                            }
                        }
                        Err(err) => {
                            set_if_changed(ctx.detail_status, DetailStatus::Error(err));
                        }
                    }
                } else {
                    set_if_changed(ctx.detail_data, None);
                    set_if_changed(ctx.detail_status, DetailStatus::Empty);
                }
            }
            Err(err) => {
                set_if_changed(ctx.runs_status, RunsStatus::Error(err));
            }
        }
    });
}

fn schedule_poll(ctx: PollCtx) {
    #[cfg(target_arch = "wasm32")]
    set_timeout(
        move || {
            if ctx.alive.try_get_untracked() != Some(true) {
                return;
            }
            if ctx.auto_poll.try_get_untracked() == Some(true) {
                refresh_once(ctx, false);
            }
            schedule_poll(ctx);
        },
        Duration::from_millis(2000),
    );
    #[cfg(not(target_arch = "wasm32"))]
    let _ = ctx;
}

fn load_challenge_log(ctx: PollCtx, benchmark: String, run_name: String, slug: String) {
    let same_slug_ready = ctx.selected_slug.try_get_untracked().flatten().as_deref()
        == Some(slug.as_str())
        && ctx.log_status.try_get_untracked() == Some(LogStatus::Ready);
    let _ = ctx.selected_slug.try_set(Some(slug.clone()));
    if !same_slug_ready {
        set_if_changed(ctx.log_status, LogStatus::Loading(slug.clone()));
    }
    spawn_local(async move {
        if ctx.alive.try_get_untracked() != Some(true) {
            return;
        }
        match api::fetch_eval_challenge_log(&benchmark, &run_name, &slug).await {
            Ok(log) => {
                if ctx.selected_slug.try_get_untracked().flatten().as_deref()
                    == Some(slug.as_str())
                {
                    apply_log_update(ctx, log, !same_slug_ready);
                }
            }
            Err(err) => {
                if ctx.selected_slug.try_get_untracked().flatten().as_deref()
                    == Some(slug.as_str())
                {
                    set_if_changed(ctx.log_status, LogStatus::Error(err));
                }
            }
        }
    });
}

fn stacked_bar_widths(summary: &EvalRunSummary) -> (f64, f64, f64) {
    let total = summary.total_tasks.max(1) as f64;
    let passed_pct = (summary.passed_tasks as f64 / total * 100.0).clamp(0.0, 100.0);
    let failed_pct = (summary.failed_tasks as f64 / total * 100.0).clamp(0.0, 100.0);
    let running_pct = (summary.progress_pct - passed_pct - failed_pct).clamp(0.0, 100.0);
    (passed_pct, failed_pct, running_pct)
}

fn render_stacked_bar(
    summary: Memo<Option<EvalRunSummary>>,
    extra_class: &'static str,
) -> impl IntoView {
    let widths = Memo::new(move |_| {
        summary.with(|s| s.as_ref().map(stacked_bar_widths).unwrap_or((0.0, 0.0, 0.0)))
    });
    view! {
        <div class=format!("eval-overall-bar {extra_class}")>
            <div class="eval-bar-seg eval-bar-passed" style=move || format!("width: {:.2}%", widths.get().0)></div>
            <div class="eval-bar-seg eval-bar-failed" style=move || format!("width: {:.2}%", widths.get().1)></div>
            <div class="eval-bar-seg eval-bar-running" style=move || format!("width: {:.2}%", widths.get().2)></div>
        </div>
    }
}

fn challenge_timing_text(c: &EvalChallengeProgress) -> String {
    match c.status {
        EvalTaskStatus::Passed | EvalTaskStatus::Failed => c
            .duration_sec
            .map(format_duration_sec)
            .unwrap_or_else(|| "done".to_owned()),
        EvalTaskStatus::Running => c
            .elapsed_sec
            .map(format_duration_sec)
            .unwrap_or_else(|| "running".to_owned()),
        EvalTaskStatus::Pending => "queued".to_owned(),
    }
}

fn compact_phase_label(phase: &str) -> &str {
    phase
        .strip_prefix("tool:")
        .or_else(|| phase.strip_prefix("single_shot_wizard:"))
        .or_else(|| phase.strip_prefix("multi_shot_wizard:"))
        .unwrap_or(phase)
}

fn render_transcript_card(
    tr: EvalChallengeTranscript,
    role_rep_label: String,
    show_system_prompts: RwSignal<bool>,
) -> impl IntoView {
    let outcome_icon = match tr.outcome {
        TranscriptOutcome::Succeeded => "✅",
        TranscriptOutcome::Failed => "❌",
    };
    let msg_count = tr.messages.len();
    let phase = tr.phase;
    let model = tr.model;
    let error = tr.error;
    let messages = tr.messages;
    view! {
        <article class="eval-tr-card">
            <div class="eval-tr-head">
                <div class="eval-tr-head-left">
                    <span class="eval-tr-outcome">{outcome_icon}</span>
                    <span class="eval-tr-role eval-mono">{role_rep_label}</span>
                    <span class="eval-tr-phase eval-mono">{phase}</span>
                </div>
                <div class="eval-tr-head-right eval-mono">
                    {model.map(|m| view! { <span class="eval-muted">{m}</span> })}
                    <span class="eval-muted">{format!("{msg_count} msgs")}</span>
                </div>
            </div>
            {error.map(|err| view! {
                <div class="eval-tr-error eval-mono">{err}</div>
            })}
            <div class="eval-tr-messages">
                {move || {
                    let include_sys = show_system_prompts.get();
                    messages
                        .iter()
                        .filter(|m| include_sys || m.role != TranscriptMessageRole::System)
                        .map(|m| {
                            let (role_label, role_cls) = match m.role {
                                TranscriptMessageRole::System => ("SYSTEM".to_owned(), "eval-tr-msg eval-tr-msg-sys"),
                                TranscriptMessageRole::User => ("USER".to_owned(), "eval-tr-msg eval-tr-msg-user"),
                                TranscriptMessageRole::Assistant => ("ASSISTANT".to_owned(), "eval-tr-msg eval-tr-msg-asst"),
                                TranscriptMessageRole::Tool => {
                                    let name = m.tool_name.as_deref().unwrap_or("tool");
                                    let exit = m
                                        .exit_code
                                        .map(|c| format!(" [exit={c}]"))
                                        .unwrap_or_default();
                                    (format!("TOOL {name}{exit}"), "eval-tr-msg eval-tr-msg-tool")
                                }
                            };
                            let tok_meta = match (m.prompt_tokens, m.generated_tokens) {
                                (Some(p), Some(g)) => Some(format!("pp {p} · tg {g}")),
                                (Some(p), None) => Some(format!("pp {p}")),
                                (None, Some(g)) => Some(format!("tg {g}")),
                                (None, None) => None,
                            };
                            let reasoning = m.reasoning.clone().filter(|r| !r.is_empty());
                            let content = m.content.clone().filter(|c| !c.is_empty());
                            let tool_calls = m.tool_calls.clone();
                            view! {
                                <div class=role_cls>
                                    <div class="eval-tr-msg-head eval-mono">
                                        <span>{role_label}</span>
                                        {tok_meta.map(|tm| view! { <span class="eval-muted">{tm}</span> })}
                                    </div>
                                    {reasoning.map(|r| view! {
                                        <div class="eval-tr-thinking">
                                            <div class="eval-tr-thinking-label eval-mono">"THINKING"</div>
                                            <pre class="eval-tr-pre">{r}</pre>
                                        </div>
                                    })}
                                    {content.map(|c| view! {
                                        <pre class="eval-tr-pre">{c}</pre>
                                    })}
                                    {(!tool_calls.is_empty()).then(|| view! {
                                        <div class="eval-tr-tool-calls">
                                            {tool_calls.into_iter().map(|tc| {
                                                let args = serde_json::to_string_pretty(&tc.arguments)
                                                    .unwrap_or_else(|_| tc.arguments.to_string());
                                                view! {
                                                    <div class="eval-tr-tool-call">
                                                        <div class="eval-tr-tool-name eval-mono">{format!("-> {}", tc.name)}</div>
                                                        <pre class="eval-tr-pre">{args}</pre>
                                                    </div>
                                                }
                                            }).collect_view()}
                                        </div>
                                    })}
                                </div>
                            }
                        })
                        .collect_view()
                }}
            </div>
        </article>
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalFocusRequest {
    pub seq: u64,
    pub benchmark: Option<String>,
    pub run_name: Option<String>,
    pub task_slug: Option<String>,
}

#[component]
pub fn EvalView(
    on_open_raw_file: Callback<String>,
    focus_request: RwSignal<Option<EvalFocusRequest>>,
) -> impl IntoView {
    let alive = RwSignal::new(true);
    let auto_poll = RwSignal::new(true);
    let selected_run = RwSignal::new(None::<(String, String)>);
    let selected_slug = RwSignal::new(None::<String>);
    let runs_status = RwSignal::new(RunsStatus::Loading);
    let runs_data = RwSignal::new(None::<EvalRunsList>);
    let detail_status = RwSignal::new(DetailStatus::Empty);
    let detail_data = RwSignal::new(None::<EvalRunDetail>);
    let log_status = RwSignal::new(LogStatus::Closed);
    let log_data = RwSignal::new(None::<EvalChallengeLog>);
    let log_pre_ref = NodeRef::<Pre>::new();
    let filter = RwSignal::new(ChallengeFilter::All);
    let inspector_mode = RwSignal::new(InspectorMode::Split);
    let inspector_main = RwSignal::new(false);
    let graph_selection = RwSignal::new(None::<GraphSelection>);
    let transcript_cache = RwSignal::new(HashMap::<String, EvalChallengeTranscript>::new());
    let transcript_loading = RwSignal::new(false);
    let transcript_error = RwSignal::new(None::<String>);
    let show_system_prompts = RwSignal::new(false);
    let graph_split_pct = RwSignal::new(50.0_f64);
    let split_dragging = RwSignal::new(false);
    let inspector_body_ref = NodeRef::<Div>::new();
    let search_query = RwSignal::new(String::new());

    let clear_drilldown = move || {
        graph_selection.set(None);
        transcript_cache.set(HashMap::new());
        transcript_loading.set(false);
        transcript_error.set(None);
    };

    let close_inspector = move || {
        inspector_main.set(false);
        selected_slug.set(None);
        log_status.set(LogStatus::Closed);
        log_data.set(None);
        clear_drilldown();
    };

    #[cfg(target_arch = "wasm32")]
    {
        let move_handle = window_event_listener(leptos::ev::mousemove, move |ev| {
            if !split_dragging.get_untracked() {
                return;
            }
            let Some(el) = inspector_body_ref.try_get_untracked().flatten() else {
                return;
            };
            let Some((left, _, width)) = crate::mikado_graph::div_client_rect(&el) else {
                return;
            };
            if width <= 0.0 {
                return;
            }
            let pct = ((ev.client_x() as f64 - left) / width * 100.0).clamp(25.0, 75.0);
            graph_split_pct.set(pct);
        });
        let up_handle = window_event_listener(leptos::ev::mouseup, move |_| {
            if split_dragging.get_untracked() {
                split_dragging.set(false);
            }
        });
        on_cleanup(move || {
            move_handle.remove();
            up_handle.remove();
        });
    }

    let ctx = PollCtx {
        alive,
        auto_poll,
        selected_run,
        selected_slug,
        runs_status,
        runs_data,
        detail_status,
        detail_data,
        log_status,
        log_data,
        log_pre_ref,
    };

    on_cleanup(move || {
        alive.set(false);
    });

    let last_focus_seq = RwSignal::new(0u64);
    if let Some(req) = focus_request.get_untracked() {
        last_focus_seq.set(req.seq);
        if let (Some(bench), Some(name)) = (req.benchmark, req.run_name) {
            selected_run.set(Some((bench, name)));
            selected_slug.set(req.task_slug);
        }
    }

    refresh_once(ctx, true);
    schedule_poll(ctx);

    let sidebar_state = expect_context::<SidebarState>();

    let on_select_run = move |bench: String, name: String| {
        sidebar_state.main_view.set(MainView::Eval);
        inspector_main.set(false);
        clear_drilldown();
        selected_run.set(Some((bench.clone(), name.clone())));
        selected_slug.set(None);
        log_status.set(LogStatus::Closed);
        log_data.set(None);
        detail_data.set(None);
        detail_status.set(DetailStatus::Loading);
        spawn_local(async move {
            match api::fetch_eval_run_detail(&bench, &name).await {
                Ok(detail) => {
                    if selected_run.try_get_untracked().flatten() == Some((bench, name)) {
                        let _ = detail_data.try_set(Some(detail));
                        set_if_changed(detail_status, DetailStatus::Ready);
                    }
                }
                Err(err) => {
                    if selected_run.try_get_untracked().flatten() == Some((bench, name)) {
                        set_if_changed(detail_status, DetailStatus::Error(err));
                    }
                }
            }
        });
    };

    Effect::new(move |_| {
        let Some(req) = focus_request.get() else {
            return;
        };
        if req.seq <= last_focus_seq.get_untracked() {
            return;
        }
        last_focus_seq.set(req.seq);
        inspector_main.set(false);
        clear_drilldown();
        if let (Some(bench), Some(name)) = (req.benchmark, req.run_name) {
            let slug = req.task_slug;
            on_select_run(bench.clone(), name.clone());
            if let Some(slug) = slug {
                load_challenge_log(ctx, bench, name, slug);
            }
        } else {
            refresh_once(ctx, true);
        }
    });

    let runs_dir = Memo::new(move |_| {
        runs_data.with(|d| d.as_ref().map(|l| l.runs_dir.clone()).unwrap_or_default())
    });
    let run_keys = Memo::new(move |_| {
        runs_data.with(|d| {
            d.as_ref()
                .map(|l| {
                    l.runs
                        .iter()
                        .map(|r| (r.benchmark.clone(), r.run_name.clone()))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
    });
    let summary_memo =
        Memo::new(move |_| detail_data.with(|d| d.as_ref().map(|x| x.summary.clone())));
    let log_tail_memo = Memo::new(move |_| {
        log_data.with(|l| l.as_ref().map(|x| x.log_tail.clone()).unwrap_or_default())
    });
    let graph_memo = Memo::new(move |_| log_data.with(|l| l.as_ref().and_then(|x| x.graph.clone())));
    let live_phase_memo =
        Memo::new(move |_| log_data.with(|l| l.as_ref().and_then(|x| x.live_phase.clone())));
    let task_id_memo = Memo::new(move |_| {
        log_data.with(|l| l.as_ref().map(|x| x.task_id.clone()).unwrap_or_default())
    });

    Effect::new(move |_| {
        let sel = graph_selection.get();
        let graph = graph_memo.get();
        let run = selected_run.get();
        let slug = selected_slug.get();
        let (Some(sel), Some(graph), Some((bench, run_name)), Some(slug)) = (sel, graph, run, slug)
        else {
            let _ = transcript_loading.try_set(false);
            let _ = transcript_error.try_set(None);
            return;
        };
        let Some(resolved) = resolve_selection(&graph, &sel) else {
            let _ = transcript_loading.try_set(false);
            let _ = transcript_error.try_set(None);
            return;
        };
        let required_ids = match resolved {
            ResolvedSelection::MikadoNode { transcript_ids, .. }
            | ResolvedSelection::Ticket { transcript_ids, .. }
            | ResolvedSelection::Transcript { transcript_ids, .. } => transcript_ids,
        };
        let missing: Vec<String> = transcript_cache.with_untracked(|cache| {
            required_ids
                .into_iter()
                .filter(|id| !cache.contains_key(id))
                .collect()
        });
        if missing.is_empty() {
            let _ = transcript_loading.try_set(false);
            let _ = transcript_error.try_set(None);
            return;
        }
        let _ = transcript_loading.try_set(true);
        let _ = transcript_error.try_set(None);
        let expected_run = (bench.clone(), run_name.clone());
        let expected_slug = slug.clone();
        spawn_local(async move {
            let res =
                api::fetch_eval_challenge_transcripts(&bench, &run_name, &slug, &missing).await;
            if alive.try_get_untracked() != Some(true)
                || selected_run.try_get_untracked().flatten().as_ref() != Some(&expected_run)
                || selected_slug.try_get_untracked().flatten().as_deref()
                    != Some(expected_slug.as_str())
            {
                return;
            }
            let _ = transcript_loading.try_set(false);
            match res {
                Ok(batch) => {
                    let _ = transcript_cache.try_update(|cache| {
                        for tr in batch.transcripts {
                            cache.insert(tr.id.clone(), tr);
                        }
                    });
                }
                Err(err) => {
                    let _ = transcript_error.try_set(Some(err));
                }
            }
        });
    });

    let selected_challenge_status = Memo::new(move |_| {
        let slug = selected_slug.get()?;
        detail_data.with(|d| {
            d.as_ref()
                .and_then(|detail| detail.challenges.iter().find(|c| c.slug == slug))
                .map(|c| c.status)
        })
    });
    let filtered_slugs = Memo::new(move |_| {
        let active_filter = filter.get();
        let q = search_query.get().trim().to_ascii_lowercase();
        detail_data.with(|d| {
            d.as_ref()
                .map(|detail| {
                    detail
                        .challenges
                        .iter()
                        .filter(|c| match active_filter {
                            ChallengeFilter::All => true,
                            ChallengeFilter::Running => c.status == EvalTaskStatus::Running,
                            ChallengeFilter::Passed => c.status == EvalTaskStatus::Passed,
                            ChallengeFilter::Failed => c.status == EvalTaskStatus::Failed,
                            ChallengeFilter::Pending => c.status == EvalTaskStatus::Pending,
                            ChallengeFilter::Timeout => {
                                c.finish_reason == Some(EvalFinishReason::Timeout)
                            }
                            ChallengeFilter::TurnsExhausted => {
                                c.finish_reason == Some(EvalFinishReason::TurnsExhausted)
                            }
                            ChallengeFilter::ContextExhausted => {
                                c.finish_reason == Some(EvalFinishReason::ContextExhausted)
                            }
                            ChallengeFilter::Error => {
                                c.finish_reason == Some(EvalFinishReason::Error)
                            }
                        })
                        .filter(|c| {
                            q.is_empty()
                                || c.task_id.to_ascii_lowercase().contains(&q)
                                || c.entry_point.to_ascii_lowercase().contains(&q)
                        })
                        .map(|c| c.slug.clone())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
    });

    view! {
        <div class=move || {
            let st = expect_context::<SidebarState>();
            let show_drawer = st.is_drawer_open(DrawerId::Eval);
            let show_main = st.main_view.get() == MainView::Eval;
            match (show_drawer, show_main) {
                (true, true) => "slot-group",
                (true, false) => "slot-group hide-main",
                (false, true) => "slot-group hide-drawer",
                (false, false) => "slot-group hide-drawer hide-main",
            }
        }>
            <ResizableSidebar class="eval-sidebar" drawer=DrawerId::Eval>
                <div class="eval-sidebar-header">
                    <span class="eval-sidebar-title">"Eval Runs"</span>
                    <div class="eval-sidebar-actions">
                        <button
                            type="button"
                            class=move || {
                                if auto_poll.get() {
                                    "nav-btn eval-poll-btn active"
                                } else {
                                    "nav-btn eval-poll-btn"
                                }
                            }
                            on:click=move |_| auto_poll.set(!auto_poll.get_untracked())
                            title="Toggle 2s auto-refresh"
                        >
                            {move || if auto_poll.get() { "Auto 2s" } else { "Paused" }}
                        </button>
                        <button
                            type="button"
                            class="nav-btn"
                            on:click=move |_| refresh_once(ctx, false)
                        >
                            "Refresh"
                        </button>
                    </div>
                </div>
                <div class="eval-run-list">
                    {move || match runs_status.get() {
                        RunsStatus::Loading => {
                            view! { <div class="eval-empty">"Loading eval runs…"</div> }.into_any()
                        }
                        RunsStatus::Error(err) => {
                            view! { <div class="eval-error">{err}</div> }.into_any()
                        }
                        RunsStatus::Ready => view! {
                            <Show when=move || run_keys.with(|v| v.is_empty())>
                                <div class="eval-empty">
                                    {move || format!("No runs found under {}", runs_dir.get())}
                                </div>
                            </Show>
                            <For
                                each=move || run_keys.get()
                                key=|k| k.clone()
                                children=move |(bench, name)| {
                                    let is_sel_bench = bench.clone();
                                    let is_sel_name = name.clone();
                                    let click_bench = bench.clone();
                                    let click_name = name.clone();
                                    let card_bench = bench.clone();
                                    let card_name = name.clone();
                                    let run_memo = Memo::new(move |_| {
                                        runs_data.with(|d| {
                                            d.as_ref().and_then(|list| {
                                                list.runs
                                                    .iter()
                                                    .find(|r| {
                                                        r.benchmark == card_bench
                                                            && r.run_name == card_name
                                                    })
                                                    .cloned()
                                            })
                                        })
                                    });
                                    view! {
                                        <button
                                            type="button"
                                            class=move || {
                                                if selected_run.get().as_ref()
                                                    == Some(&(is_sel_bench.clone(), is_sel_name.clone()))
                                                {
                                                    "eval-run-card active"
                                                } else {
                                                    "eval-run-card"
                                                }
                                            }
                                            on:click=move |_| {
                                                on_select_run(click_bench.clone(), click_name.clone())
                                            }
                                        >
                                            <div class="eval-run-card-top">
                                                <span class="eval-run-name">{name.clone()}</span>
                                                <span class="eval-bench-tag">{bench.clone()}</span>
                                            </div>
                                            <div class="eval-run-card-mid">
                                                <span class="eval-mono">
                                                    {move || {
                                                        run_memo.with(|r| {
                                                            r.as_ref()
                                                                .map(|x| format!("{}/{}", x.completed_tasks, x.total_tasks))
                                                                .unwrap_or_default()
                                                        })
                                                    }}
                                                </span>
                                                <span class="eval-muted">
                                                    {move || {
                                                        run_memo.with(|r| {
                                                            r.as_ref()
                                                                .map(|x| {
                                                                    if x.running_tasks > 0 {
                                                                        format!("{} running", x.running_tasks)
                                                                    } else if x.pending_tasks == 0 && x.total_tasks > 0 {
                                                                        "Done".to_owned()
                                                                    } else {
                                                                        format!("{} pending", x.pending_tasks)
                                                                    }
                                                                })
                                                                .unwrap_or_default()
                                                        })
                                                    }}
                                                </span>
                                            </div>
                                            {render_stacked_bar(run_memo, "eval-mini-bar")}
                                        </button>
                                    }
                                }
                            />
                        }
                        .into_any(),
                    }}
                </div>
            </ResizableSidebar>

            <main class=move || {
                if inspector_main.get() && log_status.get() != LogStatus::Closed {
                    "eval-main slot-main eval-main-focused"
                } else {
                    "eval-main slot-main"
                }
            }>
                {move || match detail_status.get() {
                    DetailStatus::Empty => {
                        view! { <div class="eval-empty">"Select an evaluation run."</div> }
                            .into_any()
                    }
                    DetailStatus::Loading => {
                        view! { <div class="eval-empty">"Loading run details…"</div> }.into_any()
                    }
                    DetailStatus::Error(err) => {
                        view! { <div class="eval-error">{err}</div> }.into_any()
                    }
                    DetailStatus::Ready => view! {
                        <div class="eval-header">
                            <div class="eval-header-left">
                                <div class="eval-title-row">
                                    <h2 class="eval-run-title">
                                        {move || summary_memo.with(|s| s.as_ref().map(|x| x.run_name.clone()).unwrap_or_default())}
                                    </h2>
                                    <span class="eval-bench-tag">
                                        {move || summary_memo.with(|s| s.as_ref().map(|x| x.benchmark.clone()).unwrap_or_default())}
                                    </span>
                                    <span class=move || {
                                        summary_memo.with(|s| {
                                            s.as_ref().map(|x| run_status_pill(x).1).unwrap_or("eval-pill")
                                        })
                                    }>
                                        {move || {
                                            summary_memo.with(|s| {
                                                s.as_ref().map(|x| run_status_pill(x).0).unwrap_or_default()
                                            })
                                        }}
                                    </span>
                                </div>
                                <div
                                    class="eval-target eval-mono"
                                    title=move || summary_memo.with(|s| s.as_ref().map(|x| x.target.clone()).unwrap_or_default())
                                >
                                    {move || summary_memo.with(|s| s.as_ref().map(|x| x.target.clone()).unwrap_or_default())}
                                </div>
                            </div>
                            <div class="eval-header-right">
                                <span class="eval-overall-pct eval-mono">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref().map(|x| format!("{:.1}%", x.progress_pct)).unwrap_or_default()
                                        })
                                    }}
                                </span>
                                <span class="eval-muted">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref().map(run_header_status_text).unwrap_or_default()
                                        })
                                    }}
                                </span>
                            </div>
                        </div>

                        {render_stacked_bar(summary_memo, "eval-header-bar")}

                        <div class="eval-kpi-grid">
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Pass@1"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .and_then(|x| x.pass_rate_pct)
                                                .map(|p| format!("{p:.1}%"))
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div
                                class="eval-kpi-card"
                                title="Clean completions vs timeout / turns / context / error"
                            >
                                <div class="eval-kpi-label">"Finish"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .map(format_finish_summary)
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Avg"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .and_then(|x| x.avg_duration_sec)
                                                .map(format_duration_sec)
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Elapsed"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .and_then(|x| x.elapsed_sec)
                                                .map(format_duration_sec)
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Tickets"</div>
                                <div class="eval-kpi-value">
                                    {move || summary_memo.with(|s| s.as_ref().map(|x| x.total_tickets).unwrap_or(0))}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Transcripts"</div>
                                <div class="eval-kpi-value">
                                    {move || summary_memo.with(|s| s.as_ref().map(|x| x.total_transcripts).unwrap_or(0))}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"PP"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .and_then(|x| x.avg_pp_tok_per_sec)
                                                .map(|v| format!("{v:.1} t/s"))
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"TG"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .and_then(|x| x.avg_tg_tok_per_sec)
                                                .map(|v| format!("{v:.1} t/s"))
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div
                                class="eval-kpi-card"
                                title="Live aggregate token generation across currently decoding slots (active/running)"
                            >
                                <div class="eval-kpi-label">"Total TG"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref()
                                                .map(format_total_tg)
                                                .unwrap_or_else(|| "—".to_owned())
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"PLD"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            match s.as_ref().map(|x| (x.avg_draft_accept_len, x.draft_accept_rate_pct)) {
                                                Some((Some(mean), Some(rate))) => format!("{mean:.2} tok ({rate:.0}%)"),
                                                Some((None, Some(rate))) => format!("{rate:.0}%"),
                                                _ => "—".to_owned(),
                                            }
                                        })
                                    }}
                                </div>
                            </div>
                            <div class="eval-kpi-card">
                                <div class="eval-kpi-label">"Queue"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            match s.as_ref().and_then(|x| {
                                                (x.total_queue_sec >= 0.05)
                                                    .then_some(x.queue_pct.map(|p| (p, x.total_queue_sec)))
                                                    .flatten()
                                            }) {
                                                Some((pct, sec)) => {
                                                    format!("{pct:.1}% ({})", format_duration_sec(sec))
                                                }
                                                None => "—".to_owned(),
                                            }
                                        })
                                    }}
                                </div>
                            </div>
                        </div>

                        <div class="eval-toolbar">
                            <div class="eval-filter-tabs">
                                {[
                                    (ChallengeFilter::All, "All"),
                                    (ChallengeFilter::Running, "Running"),
                                    (ChallengeFilter::Passed, "Passed"),
                                    (ChallengeFilter::Failed, "Failed"),
                                    (ChallengeFilter::Pending, "Pending"),
                                ]
                                .into_iter()
                                .map(|(tab, label)| {
                                    view! {
                                        <button
                                            type="button"
                                            class=move || {
                                                if filter.get() == tab {
                                                    "eval-filter-btn active"
                                                } else {
                                                    "eval-filter-btn"
                                                }
                                            }
                                            on:click=move |_| filter.set(tab)
                                        >
                                            {move || {
                                                let count = summary_memo.with(|s| {
                                                    s.as_ref().map(|x| match tab {
                                                    ChallengeFilter::All => x.total_tasks,
                                                    ChallengeFilter::Running => x.running_tasks,
                                                    ChallengeFilter::Passed => x.passed_tasks,
                                                    ChallengeFilter::Failed => x.failed_tasks,
                                                    ChallengeFilter::Pending => x.pending_tasks,
                                                    ChallengeFilter::Timeout => x.timeout_tasks,
                                                    ChallengeFilter::TurnsExhausted => {
                                                        x.turns_exhausted_tasks
                                                    }
                                                    ChallengeFilter::ContextExhausted => {
                                                        x.context_exhausted_tasks
                                                    }
                                                    ChallengeFilter::Error => x.error_tasks,
                                                }).unwrap_or(0)
                                            });
                                            format!("{label} ({count})")
                                        }}
                                    </button>
                                }
                            })
                            .collect_view()}
                            {[
                                (ChallengeFilter::Timeout, "Timeout"),
                                (ChallengeFilter::TurnsExhausted, "Turns"),
                                (ChallengeFilter::ContextExhausted, "Context"),
                                (ChallengeFilter::Error, "Error"),
                            ]
                            .into_iter()
                            .map(|(tab, label)| {
                                let count_for_tab = move || {
                                    summary_memo.with(|s| {
                                        s.as_ref().map(|x| match tab {
                                            ChallengeFilter::Timeout => x.timeout_tasks,
                                            ChallengeFilter::TurnsExhausted => {
                                                x.turns_exhausted_tasks
                                            }
                                            ChallengeFilter::ContextExhausted => {
                                                x.context_exhausted_tasks
                                            }
                                            ChallengeFilter::Error => x.error_tasks,
                                            _ => 0,
                                        }).unwrap_or(0)
                                    })
                                };
                                view! {
                                    <Show when=move || { count_for_tab() > 0 || filter.get() == tab }>
                                        <button
                                            type="button"
                                            class=move || {
                                                if filter.get() == tab {
                                                    "eval-filter-btn active"
                                                } else {
                                                    "eval-filter-btn"
                                                }
                                            }
                                            on:click=move |_| filter.set(tab)
                                        >
                                            {move || format!("{label} ({})", count_for_tab())}
                                        </button>
                                    </Show>
                                }
                            })
                            .collect_view()}
                            </div>
                            <input
                                type="text"
                                class="eval-search"
                                placeholder="Filter task_id or entry_point…"
                                prop:value=move || search_query.get()
                                on:input=move |ev| search_query.set(event_target_value(&ev))
                            />
                        </div>

                        <div class="eval-content">
                            <div class=move || {
                                if log_status.get() == LogStatus::Closed {
                                    "eval-challenge-list"
                                } else {
                                    "eval-challenge-list eval-challenge-list-compact"
                                }
                            }>
                                <Show when=move || filtered_slugs.with(|v| v.is_empty())>
                                    <div class="eval-empty">"No challenges match filter."</div>
                                </Show>
                                <For
                                    each=move || filtered_slugs.get()
                                    key=|slug| slug.clone()
                                    children=move |slug| {
                                        let slug_data = slug.clone();
                                        let slug_sel = slug.clone();
                                        let slug_click = slug.clone();
                                        let slug_dbl = slug.clone();
                                        let row_data = Memo::new(move |_| {
                                            detail_data.with(|d| {
                                                d.as_ref().and_then(|detail| {
                                                    detail
                                                        .challenges
                                                        .iter()
                                                        .find(|c| c.slug == slug_data)
                                                        .cloned()
                                                })
                                            })
                                        });
                                        view! {
                                            <div
                                                class=move || {
                                                    if selected_slug.get().as_deref() == Some(slug_sel.as_str()) {
                                                        "eval-challenge-row active"
                                                    } else {
                                                        "eval-challenge-row"
                                                    }
                                                }
                                                on:click=move |_| {
                                                    let can_open = row_data.with_untracked(|r| {
                                                        r.as_ref().is_some_and(|c| c.log_path.is_some())
                                                    });
                                                    if can_open
                                                        && let Some((bench, name)) =
                                                            summary_memo.with_untracked(|s| {
                                                                s.as_ref().map(|x| {
                                                                    (x.benchmark.clone(), x.run_name.clone())
                                                                })
                                                            })
                                                    {
                                                        if selected_slug.get_untracked().as_deref()
                                                            != Some(slug_click.as_str())
                                                        {
                                                            clear_drilldown();
                                                        }
                                                        load_challenge_log(
                                                            ctx,
                                                            bench,
                                                            name,
                                                            slug_click.clone(),
                                                        );
                                                    }
                                                }
                                                on:dblclick=move |_| {
                                                    let can_open = row_data.with_untracked(|r| {
                                                        r.as_ref().is_some_and(|c| c.log_path.is_some())
                                                    });
                                                    if can_open
                                                        && let Some((bench, name)) =
                                                            summary_memo.with_untracked(|s| {
                                                                s.as_ref().map(|x| {
                                                                    (x.benchmark.clone(), x.run_name.clone())
                                                                })
                                                            })
                                                    {
                                                        if selected_slug.get_untracked().as_deref()
                                                            != Some(slug_dbl.as_str())
                                                        {
                                                            clear_drilldown();
                                                        }
                                                        inspector_main.set(true);
                                                        load_challenge_log(
                                                            ctx,
                                                            bench,
                                                            name,
                                                            slug_dbl.clone(),
                                                        );
                                                    }
                                                }
                                            >
                                                <div class="eval-challenge-id">
                                                    <span class=move || {
                                                        row_data.with(|r| match r.as_ref().map(|c| c.status) {
                                                            Some(EvalTaskStatus::Passed) => "eval-badge eval-badge-passed",
                                                            Some(EvalTaskStatus::Failed) => "eval-badge eval-badge-failed",
                                                            Some(EvalTaskStatus::Running) => "eval-badge eval-badge-running",
                                                            _ => "eval-badge eval-badge-pending",
                                                        })
                                                    }>
                                                        {move || {
                                                            row_data.with(|r| match r.as_ref().map(|c| c.status) {
                                                                Some(EvalTaskStatus::Passed) => "PASS",
                                                                Some(EvalTaskStatus::Failed) => "FAIL",
                                                                Some(EvalTaskStatus::Running) => "RUN",
                                                                _ => "WAIT",
                                                            })
                                                        }}
                                                    </span>
                                                    <div class="eval-challenge-names">
                                                        <span class="eval-mono eval-task-id">
                                                            {move || row_data.with(|r| r.as_ref().map(|c| c.task_id.clone()).unwrap_or_default())}
                                                        </span>
                                                        <span class="eval-entry-point">
                                                            {move || row_data.with(|r| r.as_ref().map(|c| c.entry_point.clone()).unwrap_or_default())}
                                                        </span>
                                                    </div>
                                                    <Show when=move || row_data.with(|r| r.as_ref().and_then(|c| c.phase.as_ref()).is_some())>
                                                        <span class="eval-phase-pill">
                                                            {move || row_data.with(|r| r.as_ref().and_then(|c| c.phase.clone()).unwrap_or_default())}
                                                        </span>
                                                    </Show>
                                                    <Show when=move || row_data.with(|r| r.as_ref().and_then(|c| c.finish_reason).is_some())>
                                                        <span
                                                            class=move || {
                                                                row_data.with(|r| {
                                                                    r.as_ref()
                                                                        .and_then(|c| c.finish_reason)
                                                                        .map(|reason| finish_reason_pill(reason).1)
                                                                        .unwrap_or("eval-finish-pill")
                                                                })
                                                            }
                                                            title=move || {
                                                                row_data.with(|r| {
                                                                    r.as_ref()
                                                                        .and_then(|c| c.finish_reason)
                                                                        .map(|reason| finish_reason_pill(reason).2)
                                                                        .unwrap_or("")
                                                                })
                                                            }
                                                        >
                                                            {move || {
                                                                row_data.with(|r| {
                                                                    r.as_ref()
                                                                        .and_then(|c| c.finish_reason)
                                                                        .map(|reason| finish_reason_pill(reason).0)
                                                                        .unwrap_or("")
                                                                })
                                                            }}
                                                        </span>
                                                    </Show>
                                                </div>
                                                <div class="eval-challenge-bar-wrap">
                                                    <div
                                                        class="eval-challenge-bar"
                                                        title=move || row_data.with(|r| r.as_ref().map(challenge_tokens_tooltip).unwrap_or_default())
                                                    >
                                                        <div
                                                            class=move || {
                                                                row_data.with(|r| match r.as_ref().map(|c| c.status) {
                                                                    Some(EvalTaskStatus::Passed) => "eval-bar-seg eval-bar-passed",
                                                                    Some(EvalTaskStatus::Failed) => "eval-bar-seg eval-bar-failed",
                                                                    Some(EvalTaskStatus::Running) => "eval-bar-seg eval-bar-running",
                                                                    _ => "eval-bar-seg eval-bar-pending",
                                                                })
                                                            }
                                                            style=move || {
                                                                let pct = row_data.with(|r| {
                                                                    r.as_ref().map(|c| c.progress_pct.clamp(0.0, 100.0)).unwrap_or(0.0)
                                                                });
                                                                format!("width: {pct:.1}%")
                                                            }
                                                        ></div>
                                                        <Show when=move || row_data.with(|r| r.as_ref().and_then(challenge_tokens_label).is_some())>
                                                            <span class="eval-bar-label eval-mono">
                                                                {move || row_data.with(|r| r.as_ref().and_then(challenge_tokens_label).unwrap_or_default())}
                                                            </span>
                                                        </Show>
                                                    </div>
                                                    <Show when=move || row_data.with(|r| r.as_ref().and_then(|c| c.error.as_ref()).is_some())>
                                                        <div
                                                            class="eval-challenge-error eval-mono"
                                                            title=move || row_data.with(|r| r.as_ref().and_then(|c| c.error.clone()).unwrap_or_default())
                                                        >
                                                            {move || row_data.with(|r| r.as_ref().and_then(|c| c.error.clone()).unwrap_or_default())}
                                                        </div>
                                                    </Show>
                                                </div>
                                                <div class="eval-challenge-meta">
                                                    <span class="eval-mono eval-timing">
                                                        {move || row_data.with(|r| r.as_ref().map(challenge_timing_text).unwrap_or_default())}
                                                    </span>
                                                    <span class="eval-muted">
                                                        {move || row_data.with(|r| r.as_ref().map(|c| format!("ticket:{} tr:{}", c.tickets, c.transcripts)).unwrap_or_default())}
                                                    </span>
                                                    <Show when=move || row_data.with(|r| r.as_ref().is_some_and(|c| c.pp_tok_per_sec.is_some() || c.tg_tok_per_sec.is_some() || c.queue_sec >= 0.05 || c.mean_draft_accept_len.is_some() || c.draft_proposed > 0))>
                                                        <span class="eval-muted eval-mono">
                                                            {move || {
                                                                row_data.with(|r| {
                                                                    r.as_ref()
                                                                        .map(|c| {
                                                                            let pp = c.pp_tok_per_sec.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".to_owned());
                                                                            let tg = c.tg_tok_per_sec.map(|v| format!("{v:.1}")).unwrap_or_else(|| "—".to_owned());
                                                                            let q = if c.queue_sec >= 0.05 {
                                                                                format!(" · q {}", format_duration_sec(c.queue_sec))
                                                                            } else {
                                                                                String::new()
                                                                            };
                                                                            let pld = if let Some(mean) = c.mean_draft_accept_len {
                                                                                format!(" · pld {mean:.2}")
                                                                            } else if c.draft_proposed > 0 {
                                                                                format!(" · pld {}/{}", c.draft_accepted, c.draft_proposed)
                                                                            } else {
                                                                                String::new()
                                                                            };
                                                                            format!("pp {pp} · tg {tg} t/s{q}{pld}")
                                                                        })
                                                                        .unwrap_or_default()
                                                                })
                                                            }}
                                                        </span>
                                                    </Show>
                                                </div>
                                            </div>
                                        }
                                    }
                                />
                            </div>

                            {move || match log_status.get() {
                                LogStatus::Closed => ().into_any(),
                                LogStatus::Loading(slug) => view! {
                                    <div class="eval-log-panel">
                                        <div class="eval-log-header">
                                            <div class="eval-log-header-left">
                                                <Show when=move || inspector_main.get()>
                                                    <button
                                                        type="button"
                                                        class="nav-btn"
                                                        on:click=move |_| inspector_main.set(false)
                                                    >
                                                        "← Challenges"
                                                    </button>
                                                </Show>
                                                <span class="eval-mono">{format!("Log: {slug}")}</span>
                                            </div>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| close_inspector()
                                            >
                                                "Close"
                                            </button>
                                        </div>
                                        <div class="eval-empty">"Loading log…"</div>
                                    </div>
                                }
                                .into_any(),
                                LogStatus::Error(err) => view! {
                                    <div class="eval-log-panel">
                                        <div class="eval-log-header">
                                            <div class="eval-log-header-left">
                                                <Show when=move || inspector_main.get()>
                                                    <button
                                                        type="button"
                                                        class="nav-btn"
                                                        on:click=move |_| inspector_main.set(false)
                                                    >
                                                        "← Challenges"
                                                    </button>
                                                </Show>
                                                <span>"Log error"</span>
                                            </div>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| close_inspector()
                                            >
                                                "Close"
                                            </button>
                                        </div>
                                        <div class="eval-error">{err}</div>
                                    </div>
                                }
                                .into_any(),
                                LogStatus::Ready => view! {
                                    <div class="eval-log-panel">
                                        <div class="eval-log-header">
                                            <div class="eval-log-header-left">
                                                <Show when=move || inspector_main.get()>
                                                    <button
                                                        type="button"
                                                        class="nav-btn"
                                                        on:click=move |_| inspector_main.set(false)
                                                    >
                                                        "← Challenges"
                                                    </button>
                                                </Show>
                                                <span class="eval-mono eval-inspector-title">
                                                    {move || {
                                                        let task = log_data.with(|l| {
                                                            l.as_ref().map(|x| x.task_id.clone()).unwrap_or_default()
                                                        });
                                                        if inspector_main.get() {
                                                            let run_name = summary_memo.with(|s| {
                                                                s.as_ref().map(|x| x.run_name.clone()).unwrap_or_default()
                                                            });
                                                            format!("{run_name} / {task}")
                                                        } else {
                                                            format!("{task} — inspector")
                                                        }
                                                    }}
                                                </span>
                                                <Show when=move || inspector_main.get() && selected_challenge_status.get().is_some()>
                                                    <span class=move || match selected_challenge_status.get() {
                                                        Some(EvalTaskStatus::Passed) => "eval-badge eval-badge-passed",
                                                        Some(EvalTaskStatus::Failed) => "eval-badge eval-badge-failed",
                                                        Some(EvalTaskStatus::Running) => "eval-badge eval-badge-running",
                                                        _ => "eval-badge eval-badge-pending",
                                                    }>
                                                        {move || match selected_challenge_status.get() {
                                                            Some(EvalTaskStatus::Passed) => "PASS",
                                                            Some(EvalTaskStatus::Failed) => "FAIL",
                                                            Some(EvalTaskStatus::Running) => "RUN",
                                                            _ => "WAIT",
                                                        }}
                                                    </span>
                                                </Show>
                                                <div class="eval-inspector-tabs">
                                                    {[
                                                        (InspectorMode::Split, "Split"),
                                                        (InspectorMode::Graph, "Graph"),
                                                        (InspectorMode::Log, "Log"),
                                                    ]
                                                    .into_iter()
                                                    .map(|(mode, label)| {
                                                        view! {
                                                            <button
                                                                type="button"
                                                                class=move || {
                                                                    if inspector_mode.get() == mode {
                                                                        "eval-inspector-btn active"
                                                                    } else {
                                                                        "eval-inspector-btn"
                                                                    }
                                                                }
                                                                on:click=move |_| inspector_mode.set(mode)
                                                            >
                                                                {label}
                                                            </button>
                                                        }
                                                    })
                                                    .collect_view()}
                                                </div>
                                            </div>
                                            <div class="eval-sidebar-actions">
                                                <button
                                                    type="button"
                                                    class=move || {
                                                        if inspector_main.get() {
                                                            "nav-btn mgraph-fs-btn active"
                                                        } else {
                                                            "nav-btn mgraph-fs-btn"
                                                        }
                                                    }
                                                    on:click=move |_| inspector_main.update(|v| *v = !*v)
                                                >
                                                    "Main"
                                                </button>
                                                <button
                                                    type="button"
                                                    class="nav-btn"
                                                    on:click=move |_| {
                                                        if let Some(full_path) = log_data
                                                            .with_untracked(|l| l.as_ref().map(|x| x.log_path.clone()))
                                                        {
                                                            on_open_raw_file.run(full_path);
                                                        }
                                                    }
                                                >
                                                    "Open full log in Files"
                                                </button>
                                                <button
                                                    type="button"
                                                    class="nav-btn"
                                                    on:click=move |_| close_inspector()
                                                >
                                                    "Close"
                                                </button>
                                            </div>
                                        </div>
                                        <div
                                            node_ref=inspector_body_ref
                                            class=move || match inspector_mode.get() {
                                                InspectorMode::Split => "eval-inspector-body mode-split",
                                                InspectorMode::Graph => "eval-inspector-body mode-graph",
                                                InspectorMode::Log => "eval-inspector-body mode-log",
                                            }
                                        >
                                            <div
                                                class=move || {
                                                    if inspector_mode.get() == InspectorMode::Log {
                                                        "eval-graph-pane eval-pane-hidden"
                                                    } else {
                                                        "eval-graph-pane"
                                                    }
                                                }
                                                style=move || {
                                                    if inspector_mode.get() == InspectorMode::Split {
                                                        format!("flex: 0 0 {:.2}%;", graph_split_pct.get())
                                                    } else {
                                                        String::new()
                                                    }
                                                }
                                            >
                                                {view! {
                                                    <MikadoGraphSvg
                                                        graph=graph_memo
                                                        live_phase=live_phase_memo
                                                        title=task_id_memo
                                                        selection=graph_selection
                                                        is_main=Signal::derive(move || inspector_main.get())
                                                        on_toggle_main=Callback::new(move |_| inspector_main.update(|v| *v = !*v))
                                                        show_detail_card=Signal::derive(move || inspector_mode.get() == InspectorMode::Graph)
                                                        on_inspect_logs=Callback::new(move |_| inspector_mode.set(InspectorMode::Split))
                                                    />
                                                }.into_any()}
                                            </div>
                                            <div
                                                class=move || {
                                                    if inspector_mode.get() != InspectorMode::Split {
                                                        "eval-split-handle eval-pane-hidden"
                                                    } else if split_dragging.get() {
                                                        "eval-split-handle dragging"
                                                    } else {
                                                        "eval-split-handle"
                                                    }
                                                }
                                                role="separator"
                                                aria-orientation="vertical"
                                                title="Drag to resize · Double-click to reset"
                                                on:mousedown=move |ev| {
                                                    ev.prevent_default();
                                                    split_dragging.set(true);
                                                }
                                                on:dblclick=move |_| graph_split_pct.set(50.0)
                                            />
                                            <div class=move || {
                                                if inspector_mode.get() == InspectorMode::Graph {
                                                    "eval-log-pane eval-pane-hidden"
                                                } else {
                                                    "eval-log-pane"
                                                }
                                            }>
                                                {move || {
                                                    let resolved = graph_selection.get().and_then(|sel| {
                                                        graph_memo.with(|g| g.as_ref().and_then(|x| resolve_selection(x, &sel)))
                                                    });
                                                    let Some(resolved) = resolved else {
                                                        return view! {
                                                            <pre class="eval-log-body" node_ref=log_pre_ref>
                                                                {move || log_tail_memo.get()}
                                                            </pre>
                                                        }.into_any();
                                                    };

                                                    let (header_tag, header_title, transcript_ids, step_labels) = match &resolved {
                                                        ResolvedSelection::MikadoNode { is_goal, status_label, node_id, steps, transcript_ids, role, .. } => {
                                                            let tag = if *is_goal { "GOAL" } else { "NODE" };
                                                            let labels: HashMap<String, String> = steps
                                                                .iter()
                                                                .filter(|s| role.is_none_or(|r| s.step.role == r))
                                                                .map(|s| {
                                                                    let prefix = if s.ticket_id.is_some() {
                                                                        format!("{} #{}", role_display_name(s.step.role), s.role_rep)
                                                                    } else {
                                                                        format!("{} #{} (node)", role_display_name(s.step.role), s.role_rep)
                                                                    };
                                                                    (s.step.id.clone(), prefix)
                                                                })
                                                                .collect();
                                                            (tag, format!("{status_label} · {node_id}"), transcript_ids.clone(), labels)
                                                        }
                                                        ResolvedSelection::Ticket { status, tool, ticket_id, visible_steps, selected_transcript_id, transcript_ids, .. } => {
                                                            let t = tool.as_deref().unwrap_or("none");
                                                            let labels: HashMap<String, String> = visible_steps
                                                                .iter()
                                                                .filter(|s| selected_transcript_id.as_deref().is_none_or(|id| id == s.step.id))
                                                                .map(|s| {
                                                                    (
                                                                        s.step.id.clone(),
                                                                        format!("{} #{}/{}", role_display_name(s.step.role), s.role_rep, s.role_total),
                                                                    )
                                                                })
                                                                .collect();
                                                            ("TICKET", format!("{} · {t} · {ticket_id}", ticket_status_label(*status)), transcript_ids.clone(), labels)
                                                        }
                                                        ResolvedSelection::Transcript { step, transcript_ids } => {
                                                            let mut labels = HashMap::new();
                                                            labels.insert(step.id.clone(), role_display_name(step.role).to_owned());
                                                            ("STEP", step.id.clone(), transcript_ids.clone(), labels)
                                                        }
                                                    };

                                                    let scope_details = match resolved {
                                                        ResolvedSelection::MikadoNode { node_id, description, role, role_counts, direct_tickets, .. } => {
                                                            let nid_all = node_id.clone();
                                                            let total_steps: usize = role_counts.iter().map(|(_, c)| *c).sum();
                                                            view! {
                                                                <div class="eval-scope-desc">{description}</div>
                                                                {(!direct_tickets.is_empty()).then(|| view! {
                                                                    <div class="eval-scope-row">
                                                                        <span class="eval-scope-row-label eval-mono">"Tickets:"</span>
                                                                        {direct_tickets.into_iter().map(|tk| {
                                                                            let tid = tk.id.clone();
                                                                            let label = format!("{} {} ({})", ticket_status_label(tk.status), tk.id.rsplit('-').next().unwrap_or(&tk.id), tk.transcripts.len());
                                                                            view! {
                                                                                <button
                                                                                    type="button"
                                                                                    class="eval-scope-pill"
                                                                                    title=tk.subject
                                                                                    on:click=move |_| {
                                                                                        graph_selection.set(Some(GraphSelection::Ticket {
                                                                                            ticket_id: tid.clone(),
                                                                                            role: None,
                                                                                            transcript_id: None,
                                                                                        }));
                                                                                    }
                                                                                >
                                                                                    {label}
                                                                                </button>
                                                                            }
                                                                        }).collect_view()}
                                                                    </div>
                                                                })}
                                                                {(role_counts.len() > 1).then(|| view! {
                                                                    <div class="eval-scope-row">
                                                                        <span class="eval-scope-row-label eval-mono">"Role:"</span>
                                                                        <button
                                                                            type="button"
                                                                            class=if role.is_none() { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                            on:click=move |_| {
                                                                                graph_selection.set(Some(GraphSelection::MikadoNode {
                                                                                    node_id: nid_all.clone(),
                                                                                    role: None,
                                                                                }));
                                                                            }
                                                                        >
                                                                            {format!("All ({total_steps})")}
                                                                        </button>
                                                                        {role_counts.into_iter().map(|(r, count)| {
                                                                            let nid_r = node_id.clone();
                                                                            let active = role == Some(r);
                                                                            view! {
                                                                                <button
                                                                                    type="button"
                                                                                    class=if active { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                                    on:click=move |_| {
                                                                                        graph_selection.set(Some(GraphSelection::MikadoNode {
                                                                                            node_id: nid_r.clone(),
                                                                                            role: Some(r),
                                                                                        }));
                                                                                    }
                                                                                >
                                                                                    {format!("{} ({count})", role_display_name(r))}
                                                                                </button>
                                                                            }
                                                                        }).collect_view()}
                                                                    </div>
                                                                })}
                                                            }.into_any()
                                                        }
                                                        ResolvedSelection::Ticket { ticket_id, subject, role, selected_transcript_id, role_counts, visible_steps, all_steps, .. } => {
                                                            let tid_all_roles = ticket_id.clone();
                                                            let tid_all_steps = ticket_id.clone();
                                                            let total_all = all_steps.len();
                                                            let step_row_label = if role.is_some() { "Run:" } else { "Step:" };
                                                            let vis_count = visible_steps.len();
                                                            view! {
                                                                <div class="eval-scope-desc">{subject}</div>
                                                                <div class="eval-scope-row">
                                                                    <span class="eval-scope-row-label eval-mono">"Role:"</span>
                                                                    <button
                                                                        type="button"
                                                                        class=if role.is_none() { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                        on:click=move |_| {
                                                                            graph_selection.set(Some(GraphSelection::Ticket {
                                                                                ticket_id: tid_all_roles.clone(),
                                                                                role: None,
                                                                                transcript_id: None,
                                                                            }));
                                                                        }
                                                                    >
                                                                        {format!("All ({total_all})")}
                                                                    </button>
                                                                    {role_counts.into_iter().map(|(r, count)| {
                                                                        let tid_r = ticket_id.clone();
                                                                        let active = role == Some(r);
                                                                        view! {
                                                                            <button
                                                                                type="button"
                                                                                class=if active { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                                on:click=move |_| {
                                                                                    graph_selection.set(Some(GraphSelection::Ticket {
                                                                                        ticket_id: tid_r.clone(),
                                                                                        role: Some(r),
                                                                                        transcript_id: None,
                                                                                    }));
                                                                                }
                                                                            >
                                                                                {format!("{} ({count})", role_display_name(r))}
                                                                            </button>
                                                                        }
                                                                    }).collect_view()}
                                                                </div>
                                                                {(!visible_steps.is_empty()).then(|| view! {
                                                                    <div class="eval-scope-row">
                                                                        <span class="eval-scope-row-label eval-mono">{step_row_label}</span>
                                                                        <button
                                                                            type="button"
                                                                            class=if selected_transcript_id.is_none() { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                            on:click=move |_| {
                                                                                graph_selection.set(Some(GraphSelection::Ticket {
                                                                                    ticket_id: tid_all_steps.clone(),
                                                                                    role,
                                                                                    transcript_id: None,
                                                                                }));
                                                                            }
                                                                        >
                                                                            {format!("All ({vis_count})")}
                                                                        </button>
                                                                        {visible_steps.into_iter().map(|s| {
                                                                            let tid_s = ticket_id.clone();
                                                                            let sid = s.step.id.clone();
                                                                            let srole = s.step.role;
                                                                            let active = selected_transcript_id.as_deref() == Some(sid.as_str());
                                                                            let label = if role.is_some() {
                                                                                format!("#{} {} {}", s.role_rep, compact_phase_label(&s.step.phase), step_icon(s.step.status))
                                                                            } else {
                                                                                format!("{} #{} {} {}", role_short_name(s.step.role), s.role_rep, compact_phase_label(&s.step.phase), step_icon(s.step.status))
                                                                            };
                                                                            view! {
                                                                                <button
                                                                                    type="button"
                                                                                    class=if active { "eval-scope-pill active" } else { "eval-scope-pill" }
                                                                                    on:click=move |_| {
                                                                                        graph_selection.set(Some(GraphSelection::Ticket {
                                                                                            ticket_id: tid_s.clone(),
                                                                                            role: Some(srole),
                                                                                            transcript_id: Some(sid.clone()),
                                                                                        }));
                                                                                    }
                                                                                >
                                                                                    {label}
                                                                                </button>
                                                                            }
                                                                        }).collect_view()}
                                                                    </div>
                                                                })}
                                                            }.into_any()
                                                        }
                                                        ResolvedSelection::Transcript { step, .. } => {
                                                            view! {
                                                                <div class="eval-scope-desc eval-mono">
                                                                    {format!("{} {} · {} · {} msgs", step_icon(step.status), role_display_name(step.role), step.phase, step.message_count)}
                                                                </div>
                                                            }.into_any()
                                                        }
                                                    };

                                                    view! {
                                                        <div class="eval-scope-bar">
                                                            <div class="eval-scope-head">
                                                                <div class="eval-scope-head-left">
                                                                    <span class="eval-scope-tag">{header_tag}</span>
                                                                    <span class="eval-mono eval-scope-title">{header_title}</span>
                                                                </div>
                                                                <div class="eval-sidebar-actions">
                                                                    <button
                                                                        type="button"
                                                                        class=move || {
                                                                            if show_system_prompts.get() {
                                                                                "nav-btn mgraph-zoom-btn active"
                                                                            } else {
                                                                                "nav-btn mgraph-zoom-btn"
                                                                            }
                                                                        }
                                                                        on:click=move |_| show_system_prompts.update(|v| *v = !*v)
                                                                    >
                                                                        "System"
                                                                    </button>
                                                                    <button
                                                                        type="button"
                                                                        class="nav-btn mgraph-zoom-btn"
                                                                        on:click=move |_| graph_selection.set(None)
                                                                    >
                                                                        "× All logs"
                                                                    </button>
                                                                </div>
                                                            </div>
                                                            {scope_details}
                                                        </div>
                                                        <div class="eval-scoped-body">
                                                            {move || {
                                                                if transcript_ids.is_empty() {
                                                                    return view! {
                                                                        <div class="eval-empty eval-scope-empty">
                                                                            <span>"No recorded transcripts for this node yet."</span>
                                                                            <button
                                                                                type="button"
                                                                                class="nav-btn"
                                                                                on:click=move |_| graph_selection.set(None)
                                                                            >
                                                                                "Show full droska.log"
                                                                            </button>
                                                                        </div>
                                                                    }.into_any();
                                                                }
                                                                if let Some(err) = transcript_error.get() {
                                                                    return view! {
                                                                        <div class="eval-error">{format!("Failed loading transcripts: {err}")}</div>
                                                                    }.into_any();
                                                                }
                                                                let items: Vec<EvalChallengeTranscript> = transcript_cache.with(|cache| {
                                                                    transcript_ids
                                                                        .iter()
                                                                        .filter_map(|id| cache.get(id).cloned())
                                                                        .collect()
                                                                });
                                                                if items.is_empty() && transcript_loading.get() {
                                                                    return view! {
                                                                        <div class="eval-empty">"Loading transcripts…"</div>
                                                                    }.into_any();
                                                                }
                                                                view! {
                                                                    {transcript_loading.get().then(|| view! {
                                                                        <div class="eval-muted eval-scope-loading">"Loading remaining transcripts…"</div>
                                                                    })}
                                                                    {items.into_iter().map(|tr| {
                                                                        let label = step_labels
                                                                            .get(&tr.id)
                                                                            .cloned()
                                                                            .unwrap_or_else(|| role_display_name(tr.role).to_owned());
                                                                        render_transcript_card(tr, label, show_system_prompts)
                                                                    }).collect_view()}
                                                                }.into_any()
                                                            }}
                                                        </div>
                                                    }.into_any()
                                                }}
                                            </div>
                                        </div>
                                    </div>
                                }
                                .into_any(),
                            }}
                        </div>
                    }
                    .into_any(),
                }}
            </main>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_summary() -> EvalRunSummary {
        EvalRunSummary {
            run_name: "demo".to_owned(),
            benchmark: "humaneval".to_owned(),
            target: "model_dir=/x".to_owned(),
            total_tasks: 25,
            completed_tasks: 0,
            passed_tasks: 0,
            failed_tasks: 0,
            running_tasks: 0,
            pending_tasks: 25,
            finished_clean_tasks: 0,
            timeout_tasks: 0,
            turns_exhausted_tasks: 0,
            context_exhausted_tasks: 0,
            error_tasks: 0,
            progress_pct: 0.0,
            pass_rate_pct: None,
            avg_duration_sec: None,
            elapsed_sec: None,
            total_tickets: 0,
            total_transcripts: 0,
            avg_pp_tok_per_sec: None,
            avg_tg_tok_per_sec: None,
            total_tg_tok_per_sec: None,
            active_tg_slots: 0,
            avg_draft_accept_len: None,
            draft_accept_rate_pct: None,
            total_queue_sec: 0.0,
            queue_pct: None,
            jobs: 9,
            updated_at_unix: 0.0,
        }
    }

    #[test]
    fn finish_reason_pill_maps_all_variants() {
        assert_eq!(
            finish_reason_pill(EvalFinishReason::Completed).0,
            "Clean"
        );
        assert_eq!(
            finish_reason_pill(EvalFinishReason::Completed).1,
            "eval-finish-pill eval-finish-clean"
        );
        assert_eq!(finish_reason_pill(EvalFinishReason::Timeout).0, "Time");
        assert_eq!(
            finish_reason_pill(EvalFinishReason::TurnsExhausted).0,
            "Turns"
        );
        assert_eq!(
            finish_reason_pill(EvalFinishReason::ContextExhausted).0,
            "Context"
        );
        assert_eq!(finish_reason_pill(EvalFinishReason::Error).0, "Error");
    }

    #[test]
    fn format_finish_summary_handles_empty_clean_and_mixed() {
        let mut s = sample_summary();
        assert_eq!(format_finish_summary(&s), "—");

        s.completed_tasks = 10;
        s.finished_clean_tasks = 10;
        assert_eq!(format_finish_summary(&s), "10/10 clean");

        s.completed_tasks = 25;
        s.finished_clean_tasks = 18;
        s.timeout_tasks = 4;
        s.turns_exhausted_tasks = 1;
        s.context_exhausted_tasks = 1;
        s.error_tasks = 1;
        assert_eq!(
            format_finish_summary(&s),
            "18/25 clean · 4 time · 1 turns · 1 ctx · 1 err"
        );
    }

    #[test]
    fn format_total_tg_handles_idle_decoding_and_prefill() {
        let mut s = sample_summary();
        assert_eq!(format_total_tg(&s), "—");

        s.running_tasks = 9;
        s.active_tg_slots = 8;
        s.total_tg_tok_per_sec = Some(30.24);
        assert_eq!(format_total_tg(&s), "30.2 t/s (8/9)");

        s.active_tg_slots = 0;
        s.total_tg_tok_per_sec = Some(0.0);
        assert_eq!(format_total_tg(&s), "0.0 t/s (0/9)");
    }

    fn sample_challenge(status: EvalTaskStatus) -> EvalChallengeProgress {
        EvalChallengeProgress {
            task_id: "HumanEval/0".to_owned(),
            slug: "HumanEval_0".to_owned(),
            entry_point: "f".to_owned(),
            status,
            finish_reason: None,
            phase: None,
            duration_sec: None,
            elapsed_sec: None,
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
            log_path: None,
        }
    }

    #[test]
    fn format_grouped_usize_inserts_commas() {
        assert_eq!(format_grouped_usize(0), "0");
        assert_eq!(format_grouped_usize(849), "849");
        assert_eq!(format_grouped_usize(2767), "2,767");
        assert_eq!(format_grouped_usize(21590), "21,590");
        assert_eq!(format_grouped_usize(1_234_567), "1,234,567");
    }

    #[test]
    fn challenge_tokens_label_and_tooltip_sum_pp_and_tg() {
        let mut c = sample_challenge(EvalTaskStatus::Running);
        assert_eq!(challenge_tokens_label(&c), None);
        assert_eq!(challenge_tokens_tooltip(&c), "");

        c.prompt_tokens = 1918;
        c.generated_tokens = 849;
        assert_eq!(challenge_tokens_label(&c).as_deref(), Some("2,767 tok"));
        assert_eq!(
            challenge_tokens_tooltip(&c),
            "2,767 tokens (PP: 1,918 + TG: 849)"
        );
    }

    #[test]
    fn challenge_timing_and_header_status_omit_eta() {
        let mut c = sample_challenge(EvalTaskStatus::Pending);
        assert_eq!(challenge_timing_text(&c), "queued");

        c.status = EvalTaskStatus::Running;
        assert_eq!(challenge_timing_text(&c), "running");
        c.elapsed_sec = Some(75.0);
        assert_eq!(challenge_timing_text(&c), "1m 15s");

        c.status = EvalTaskStatus::Passed;
        c.duration_sec = Some(120.0);
        assert_eq!(challenge_timing_text(&c), "2m 00s");

        let mut s = sample_summary();
        s.total_tasks = 10;
        s.completed_tasks = 3;
        s.running_tasks = 2;
        s.pending_tasks = 5;
        assert_eq!(run_header_status_text(&s), "3/10 done · 2 running");

        s.running_tasks = 0;
        assert_eq!(run_header_status_text(&s), "3/10 done · 5 pending");

        s.pending_tasks = 0;
        assert_eq!(run_header_status_text(&s), "3/10 done");
    }
}
