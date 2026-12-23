use std::time::Duration;

use droska_protocol::{
    EvalChallengeLog, EvalChallengeProgress, EvalRunDetail, EvalRunSummary, EvalRunsList,
    EvalTaskStatus,
};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChallengeFilter {
    All,
    Running,
    Passed,
    Failed,
    Pending,
}

#[derive(Clone)]
enum RunsState {
    Loading,
    Loaded(EvalRunsList),
    Error(String),
}

#[derive(Clone)]
enum DetailState {
    Empty,
    Loading,
    Loaded(Box<EvalRunDetail>),
    Error(String),
}

#[derive(Clone)]
enum LogState {
    Closed,
    Loading(String),
    Loaded(EvalChallengeLog),
    Error(String),
}

#[derive(Clone, Copy)]
struct PollCtx {
    alive: RwSignal<bool>,
    auto_poll: RwSignal<bool>,
    selected_run: RwSignal<Option<(String, String)>>,
    selected_slug: RwSignal<Option<String>>,
    runs_state: RwSignal<RunsState>,
    detail_state: RwSignal<DetailState>,
    log_state: RwSignal<LogState>,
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

fn refresh_once(ctx: PollCtx, show_loading: bool) {
    if show_loading {
        let _ = ctx.runs_state.try_set(RunsState::Loading);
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
                let _ = ctx.runs_state.try_set(RunsState::Loaded(list));

                if let Some((bench, name)) = cur {
                    if show_loading {
                        let _ = ctx.detail_state.try_set(DetailState::Loading);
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
                            let _ = ctx.detail_state.try_set(DetailState::Loaded(Box::new(detail)));
                            if refresh_log
                                && let Some(slug) = active_slug
                                && let Ok(log) =
                                    api::fetch_eval_challenge_log(&bench, &name, &slug).await
                                && ctx.selected_slug.try_get_untracked().flatten().as_deref()
                                    == Some(slug.as_str())
                            {
                                let _ = ctx.log_state.try_set(LogState::Loaded(log));
                            }
                        }
                        Err(err) => {
                            let _ = ctx.detail_state.try_set(DetailState::Error(err));
                        }
                    }
                } else {
                    let _ = ctx.detail_state.try_set(DetailState::Empty);
                }
            }
            Err(err) => {
                let _ = ctx.runs_state.try_set(RunsState::Error(err));
            }
        }
    });
}

fn schedule_poll(ctx: PollCtx) {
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
}

fn load_challenge_log(ctx: PollCtx, benchmark: String, run_name: String, slug: String) {
    let _ = ctx.selected_slug.try_set(Some(slug.clone()));
    let _ = ctx.log_state.try_set(LogState::Loading(slug.clone()));
    spawn_local(async move {
        if ctx.alive.try_get_untracked() != Some(true) {
            return;
        }
        match api::fetch_eval_challenge_log(&benchmark, &run_name, &slug).await {
            Ok(log) => {
                if ctx.selected_slug.try_get_untracked().flatten().as_deref()
                    == Some(slug.as_str())
                {
                    let _ = ctx.log_state.try_set(LogState::Loaded(log));
                }
            }
            Err(err) => {
                if ctx.selected_slug.try_get_untracked().flatten().as_deref()
                    == Some(slug.as_str())
                {
                    let _ = ctx.log_state.try_set(LogState::Error(err));
                }
            }
        }
    });
}

fn render_stacked_bar(summary: &EvalRunSummary, extra_class: &'static str) -> impl IntoView + use<> {
    let total = summary.total_tasks.max(1) as f64;
    let passed_pct = (summary.passed_tasks as f64 / total * 100.0).clamp(0.0, 100.0);
    let failed_pct = (summary.failed_tasks as f64 / total * 100.0).clamp(0.0, 100.0);
    let running_pct = (summary.progress_pct - passed_pct - failed_pct).clamp(0.0, 100.0);
    view! {
        <div class=format!("eval-overall-bar {extra_class}")>
            <div class="eval-bar-seg eval-bar-passed" style=format!("width: {passed_pct:.2}%")></div>
            <div class="eval-bar-seg eval-bar-failed" style=format!("width: {failed_pct:.2}%")></div>
            <div class="eval-bar-seg eval-bar-running" style=format!("width: {running_pct:.2}%")></div>
        </div>
    }
}

fn challenge_timing_text(c: &EvalChallengeProgress) -> String {
    match c.status {
        EvalTaskStatus::Passed | EvalTaskStatus::Failed => c
            .duration_sec
            .map(format_duration_sec)
            .unwrap_or_else(|| "done".to_owned()),
        EvalTaskStatus::Running => {
            let elapsed = c.elapsed_sec.map(format_duration_sec).unwrap_or_default();
            match c.eta_sec {
                Some(eta) => format!("{elapsed} · ETA {}", format_duration_sec(eta)),
                None => format!("{elapsed} · ETA --"),
            }
        }
        EvalTaskStatus::Pending => match c.eta_sec {
            Some(eta) => format!("ETA ~{}", format_duration_sec(eta)),
            None => "queued".to_owned(),
        },
    }
}

#[component]
pub fn EvalView(on_open_raw_file: Callback<String>) -> impl IntoView {
    let alive = RwSignal::new(true);
    let auto_poll = RwSignal::new(true);
    let selected_run = RwSignal::new(None::<(String, String)>);
    let selected_slug = RwSignal::new(None::<String>);
    let runs_state = RwSignal::new(RunsState::Loading);
    let detail_state = RwSignal::new(DetailState::Empty);
    let log_state = RwSignal::new(LogState::Closed);
    let filter = RwSignal::new(ChallengeFilter::All);
    let search_query = RwSignal::new(String::new());

    let ctx = PollCtx {
        alive,
        auto_poll,
        selected_run,
        selected_slug,
        runs_state,
        detail_state,
        log_state,
    };

    on_cleanup(move || {
        alive.set(false);
    });

    refresh_once(ctx, true);
    schedule_poll(ctx);

    let on_select_run = move |bench: String, name: String| {
        selected_run.set(Some((bench.clone(), name.clone())));
        selected_slug.set(None);
        log_state.set(LogState::Closed);
        detail_state.set(DetailState::Loading);
        spawn_local(async move {
            match api::fetch_eval_run_detail(&bench, &name).await {
                Ok(detail) => {
                    if selected_run.try_get_untracked().flatten() == Some((bench, name)) {
                        let _ = detail_state.try_set(DetailState::Loaded(Box::new(detail)));
                    }
                }
                Err(err) => {
                    let _ = detail_state.try_set(DetailState::Error(err));
                }
            }
        });
    };

    view! {
        <div class="eval-layout">
            <aside class="eval-sidebar">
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
                    {move || match runs_state.get() {
                        RunsState::Loading => {
                            view! { <div class="eval-empty">"Loading eval runs…"</div> }.into_any()
                        }
                        RunsState::Error(err) => {
                            view! { <div class="eval-error">{err}</div> }.into_any()
                        }
                        RunsState::Loaded(list) if list.runs.is_empty() => view! {
                            <div class="eval-empty">
                                {format!("No runs found under {}", list.runs_dir)}
                            </div>
                        }
                        .into_any(),
                        RunsState::Loaded(list) => list
                            .runs
                            .into_iter()
                            .map(|run| {
                                let bench = run.benchmark.clone();
                                let name = run.run_name.clone();
                                let is_sel_bench = bench.clone();
                                let is_sel_name = name.clone();
                                let pass_label =
                                    format!("{}/{}", run.passed_tasks, run.total_tasks);
                                let eta_label = if run.running_tasks > 0 {
                                    match run.eta_sec {
                                        Some(eta) => format!("ETA {}", format_duration_sec(eta)),
                                        None => "Running".to_owned(),
                                    }
                                } else if run.pending_tasks == 0 && run.total_tasks > 0 {
                                    "Done".to_owned()
                                } else {
                                    format!("{} pending", run.pending_tasks)
                                };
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
                                        on:click=move |_| on_select_run(bench.clone(), name.clone())
                                    >
                                        <div class="eval-run-card-top">
                                            <span class="eval-run-name">{run.run_name.clone()}</span>
                                            <span class="eval-bench-tag">{run.benchmark.clone()}</span>
                                        </div>
                                        <div class="eval-run-card-mid">
                                            <span class="eval-mono">{pass_label}</span>
                                            <span class="eval-muted">{eta_label}</span>
                                        </div>
                                        {render_stacked_bar(&run, "eval-mini-bar")}
                                    </button>
                                }
                            })
                            .collect_view()
                            .into_any(),
                    }}
                </div>
            </aside>

            <main class="eval-main">
                {move || match detail_state.get() {
                    DetailState::Empty => {
                        view! { <div class="eval-empty">"Select an evaluation run."</div> }
                            .into_any()
                    }
                    DetailState::Loading => {
                        view! { <div class="eval-empty">"Loading run details…"</div> }.into_any()
                    }
                    DetailState::Error(err) => {
                        view! { <div class="eval-error">{err}</div> }.into_any()
                    }
                    DetailState::Loaded(detail) => {
                        let detail = *detail;
                        let summary = detail.summary;
                        let (pill_text, pill_class) = run_status_pill(&summary);
                        let overall_eta = if summary.running_tasks == 0 && summary.pending_tasks == 0
                        {
                            "Done".to_owned()
                        } else {
                            match summary.eta_sec {
                                Some(eta) => format!("ETA {}", format_duration_sec(eta)),
                                None => "ETA --".to_owned(),
                            }
                        };
                        let pass_rate = summary
                            .pass_rate_pct
                            .map(|p| format!("{p:.1}%"))
                            .unwrap_or_else(|| "—".to_owned());
                        let avg_dur = summary
                            .avg_duration_sec
                            .map(format_duration_sec)
                            .unwrap_or_else(|| "—".to_owned());
                        let elapsed = summary
                            .elapsed_sec
                            .map(format_duration_sec)
                            .unwrap_or_else(|| "—".to_owned());
                        let run_bench = summary.benchmark.clone();
                        let run_name = summary.run_name.clone();
                        let challenges = detail.challenges;

                        view! {
                            <div class="eval-header">
                                <div class="eval-header-left">
                                    <div class="eval-title-row">
                                        <h2 class="eval-run-title">{summary.run_name.clone()}</h2>
                                        <span class="eval-bench-tag">{summary.benchmark.clone()}</span>
                                        <span class=pill_class>{pill_text}</span>
                                    </div>
                                    <div class="eval-target eval-mono">{summary.target.clone()}</div>
                                </div>
                                <div class="eval-header-right">
                                    <span class="eval-overall-pct eval-mono">
                                        {format!("{:.1}%", summary.progress_pct)}
                                    </span>
                                    <span class="eval-muted">
                                        {format!("{}/{} done · {overall_eta}", summary.completed_tasks, summary.total_tasks)}
                                    </span>
                                </div>
                            </div>

                            {render_stacked_bar(&summary, "eval-header-bar")}

                            <div class="eval-kpi-grid">
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"Pass@1"</div>
                                    <div class="eval-kpi-value">{pass_rate}</div>
                                </div>
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"Avg / challenge"</div>
                                    <div class="eval-kpi-value">{avg_dur}</div>
                                </div>
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"Elapsed"</div>
                                    <div class="eval-kpi-value">{elapsed}</div>
                                </div>
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"Remaining ETA"</div>
                                    <div class="eval-kpi-value">{overall_eta}</div>
                                </div>
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"SIM tickets"</div>
                                    <div class="eval-kpi-value">{summary.total_sim_tickets}</div>
                                </div>
                                <div class="eval-kpi-card">
                                    <div class="eval-kpi-label">"Transcripts"</div>
                                    <div class="eval-kpi-value">{summary.total_transcripts}</div>
                                </div>
                            </div>

                            <div class="eval-toolbar">
                                <div class="eval-filter-tabs">
                                    {[
                                        (ChallengeFilter::All, "All", summary.total_tasks),
                                        (ChallengeFilter::Running, "Running", summary.running_tasks),
                                        (ChallengeFilter::Passed, "Passed", summary.passed_tasks),
                                        (ChallengeFilter::Failed, "Failed", summary.failed_tasks),
                                        (ChallengeFilter::Pending, "Pending", summary.pending_tasks),
                                    ]
                                    .into_iter()
                                    .map(|(tab, label, count)| {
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
                                                {format!("{label} ({count})")}
                                            </button>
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

                            <div class="eval-challenge-list">
                                {move || {
                                    let active_filter = filter.get();
                                    let q = search_query.get().trim().to_ascii_lowercase();
                                    let rows: Vec<_> = challenges
                                        .iter()
                                        .filter(|c| match active_filter {
                                            ChallengeFilter::All => true,
                                            ChallengeFilter::Running => c.status == EvalTaskStatus::Running,
                                            ChallengeFilter::Passed => c.status == EvalTaskStatus::Passed,
                                            ChallengeFilter::Failed => c.status == EvalTaskStatus::Failed,
                                            ChallengeFilter::Pending => c.status == EvalTaskStatus::Pending,
                                        })
                                        .filter(|c| {
                                            q.is_empty()
                                                || c.task_id.to_ascii_lowercase().contains(&q)
                                                || c.entry_point.to_ascii_lowercase().contains(&q)
                                        })
                                        .cloned()
                                        .collect();

                                    if rows.is_empty() {
                                        return view! {
                                            <div class="eval-empty">"No challenges match filter."</div>
                                        }
                                        .into_any();
                                    }
                                    rows.into_iter()
                                        .map(|c| {
                                            let (badge_text, badge_cls, bar_cls) = match c.status {
                                                EvalTaskStatus::Passed => {
                                                    ("PASS", "eval-badge eval-badge-passed", "eval-bar-seg eval-bar-passed")
                                                }
                                                EvalTaskStatus::Failed => {
                                                    ("FAIL", "eval-badge eval-badge-failed", "eval-bar-seg eval-bar-failed")
                                                }
                                                EvalTaskStatus::Running => {
                                                    ("RUN", "eval-badge eval-badge-running", "eval-bar-seg eval-bar-running")
                                                }
                                                EvalTaskStatus::Pending => {
                                                    ("WAIT", "eval-badge eval-badge-pending", "eval-bar-seg eval-bar-pending")
                                                }
                                            };
                                            let timing = challenge_timing_text(&c);
                                            let pct = c.progress_pct.clamp(0.0, 100.0);
                                            let slug_click = c.slug.clone();
                                            let slug_sel = c.slug.clone();
                                            let b_click = run_bench.clone();
                                            let n_click = run_name.clone();
                                            let has_log = c.log_path.is_some();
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
                                                        if has_log {
                                                            load_challenge_log(
                                                                ctx,
                                                                b_click.clone(),
                                                                n_click.clone(),
                                                                slug_click.clone(),
                                                            );
                                                        }
                                                    }
                                                >
                                                    <div class="eval-challenge-id">
                                                        <span class=badge_cls>{badge_text}</span>
                                                        <div class="eval-challenge-names">
                                                            <span class="eval-mono eval-task-id">{c.task_id.clone()}</span>
                                                            <span class="eval-entry-point">{c.entry_point.clone()}</span>
                                                        </div>
                                                        {c.phase.clone().map(|p| view! {
                                                            <span class="eval-phase-pill">{p}</span>
                                                        })}
                                                    </div>
                                                    <div class="eval-challenge-bar-wrap">
                                                        <div class="eval-challenge-bar">
                                                            <div class=bar_cls style=format!("width: {pct:.1}%")></div>
                                                        </div>
                                                        {c.error.clone().map(|err| view! {
                                                            <div class="eval-challenge-error eval-mono">{err}</div>
                                                        })}
                                                    </div>
                                                    <div class="eval-challenge-meta">
                                                        <span class="eval-mono eval-timing">{timing}</span>
                                                        <span class="eval-muted">
                                                            {format!("sim:{} tr:{}", c.sim_tickets, c.transcripts)}
                                                        </span>
                                                    </div>
                                                </div>
                                            }
                                        })
                                        .collect_view()
                                        .into_any()
                                }}
                            </div>

                            {move || match log_state.get() {
                                LogState::Closed => ().into_any(),
                                LogState::Loading(slug) => view! {
                                    <div class="eval-log-panel">
                                        <div class="eval-log-header">
                                            <span class="eval-mono">{format!("Log: {slug}")}</span>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| {
                                                    selected_slug.set(None);
                                                    log_state.set(LogState::Closed);
                                                }
                                            >
                                                "Close"
                                            </button>
                                        </div>
                                        <div class="eval-empty">"Loading log…"</div>
                                    </div>
                                }
                                .into_any(),
                                LogState::Error(err) => view! {
                                    <div class="eval-log-panel">
                                        <div class="eval-log-header">
                                            <span>"Log error"</span>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| {
                                                    selected_slug.set(None);
                                                    log_state.set(LogState::Closed);
                                                }
                                            >
                                                "Close"
                                            </button>
                                        </div>
                                        <div class="eval-error">{err}</div>
                                    </div>
                                }
                                .into_any(),
                                LogState::Loaded(log) => {
                                    let full_path = log.log_path.clone();
                                    view! {
                                        <div class="eval-log-panel">
                                            <div class="eval-log-header">
                                                <span class="eval-mono">{format!("{} — tail", log.task_id)}</span>
                                                <div class="eval-sidebar-actions">
                                                    <button
                                                        type="button"
                                                        class="nav-btn"
                                                        on:click=move |_| on_open_raw_file.run(full_path.clone())
                                                    >
                                                        "Open full log in Files"
                                                    </button>
                                                    <button
                                                        type="button"
                                                        class="nav-btn"
                                                        on:click=move |_| {
                                                            selected_slug.set(None);
                                                            log_state.set(LogState::Closed);
                                                        }
                                                    >
                                                        "Close"
                                                    </button>
                                                </div>
                                            </div>
                                            <pre class="eval-log-body">{log.log_tail}</pre>
                                        </div>
                                    }
                                    .into_any()
                                }
                            }}
                        }
                        .into_any()
                    }
                }}
            </main>
        </div>
    }
}
