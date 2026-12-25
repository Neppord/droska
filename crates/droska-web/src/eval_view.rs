#[cfg(target_arch = "wasm32")]
use std::time::Duration;

use droska_ui_proto::{
    EvalChallengeLog, EvalChallengeProgress, EvalRunDetail, EvalRunSummary, EvalRunsList,
    EvalTaskStatus,
};
use leptos::html::Pre;
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos::web_sys::HtmlPreElement;

use crate::api;
use crate::sidebar::{DrawerSide, MainView, ResizableSidebar, SidebarState};
use crate::mikado_graph::MikadoGraphSvg;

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

fn run_overall_eta(summary: &EvalRunSummary) -> String {
    if summary.running_tasks == 0 && summary.pending_tasks == 0 {
        "Done".to_owned()
    } else {
        match summary.eta_sec {
            Some(eta) => format!("ETA {}", format_duration_sec(eta)),
            None => "ETA --".to_owned(),
        }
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
    let runs_status = RwSignal::new(RunsStatus::Loading);
    let runs_data = RwSignal::new(None::<EvalRunsList>);
    let detail_status = RwSignal::new(DetailStatus::Empty);
    let detail_data = RwSignal::new(None::<EvalRunDetail>);
    let log_status = RwSignal::new(LogStatus::Closed);
    let log_data = RwSignal::new(None::<EvalChallengeLog>);
    let log_pre_ref = NodeRef::<Pre>::new();
    let filter = RwSignal::new(ChallengeFilter::All);
    let inspector_mode = RwSignal::new(InspectorMode::Split);
    let search_query = RwSignal::new(String::new());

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

    refresh_once(ctx, true);
    schedule_poll(ctx);

    let sidebar_state = expect_context::<SidebarState>();

    let on_select_run = move |bench: String, name: String| {
        sidebar_state.main_view.set(MainView::Eval);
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
            let show_drawer = st.right_drawer.get() == Some(crate::sidebar::RightDrawer::Eval);
            let show_main = st.main_view.get() == MainView::Eval;
            match (show_drawer, show_main) {
                (true, true) => "slot-group",
                (true, false) => "slot-group hide-main",
                (false, true) => "slot-group hide-drawer",
                (false, false) => "slot-group hide-drawer hide-main",
            }
        }>
            <ResizableSidebar class="eval-sidebar" side=DrawerSide::Right>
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
                                                                .map(|x| format!("{}/{}", x.passed_tasks, x.total_tasks))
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
                                                                        match x.eta_sec {
                                                                            Some(eta) => format!("ETA {}", format_duration_sec(eta)),
                                                                            None => "Running".to_owned(),
                                                                        }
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

            <main class="eval-main slot-main">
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
                                            s.as_ref()
                                                .map(|x| {
                                                    format!(
                                                        "{}/{} done · {}",
                                                        x.completed_tasks,
                                                        x.total_tasks,
                                                        run_overall_eta(x)
                                                    )
                                                })
                                                .unwrap_or_default()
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
                                <div class="eval-kpi-label">"ETA"</div>
                                <div class="eval-kpi-value">
                                    {move || {
                                        summary_memo.with(|s| {
                                            s.as_ref().map(run_overall_eta).unwrap_or_else(|| "ETA --".to_owned())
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
                                                    }).unwrap_or(0)
                                                });
                                                format!("{label} ({count})")
                                            }}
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
                                                        load_challenge_log(
                                                            ctx,
                                                            bench,
                                                            name,
                                                            slug_click.clone(),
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
                                                </div>
                                                <div class="eval-challenge-bar-wrap">
                                                    <div class="eval-challenge-bar">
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
                                            <span class="eval-mono">{format!("Log: {slug}")}</span>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| {
                                                    selected_slug.set(None);
                                                    log_status.set(LogStatus::Closed);
                                                    log_data.set(None);
                                                }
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
                                            <span>"Log error"</span>
                                            <button
                                                type="button"
                                                class="nav-btn"
                                                on:click=move |_| {
                                                    selected_slug.set(None);
                                                    log_status.set(LogStatus::Closed);
                                                    log_data.set(None);
                                                }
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
                                                <span class="eval-mono">
                                                    {move || {
                                                        log_data.with(|l| {
                                                            l.as_ref()
                                                                .map(|x| format!("{} — inspector", x.task_id))
                                                                .unwrap_or_default()
                                                        })
                                                    }}
                                                </span>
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
                                                    on:click=move |_| {
                                                        selected_slug.set(None);
                                                        log_status.set(LogStatus::Closed);
                                                        log_data.set(None);
                                                    }
                                                >
                                                    "Close"
                                                </button>
                                            </div>
                                        </div>
                                        <div class=move || match inspector_mode.get() {
                                            InspectorMode::Split => "eval-inspector-body mode-split",
                                            InspectorMode::Graph => "eval-inspector-body mode-graph",
                                            InspectorMode::Log => "eval-inspector-body mode-log",
                                        }>
                                            <div class=move || {
                                                if inspector_mode.get() == InspectorMode::Log {
                                                    "eval-graph-pane eval-pane-hidden"
                                                } else {
                                                    "eval-graph-pane"
                                                }
                                            }>
                                                <MikadoGraphSvg graph=graph_memo live_phase=live_phase_memo title=task_id_memo />
                                            </div>
                                            <div class=move || {
                                                if inspector_mode.get() == InspectorMode::Graph {
                                                    "eval-log-pane eval-pane-hidden"
                                                } else {
                                                    "eval-log-pane"
                                                }
                                            }>
                                                <pre class="eval-log-body" node_ref=log_pre_ref>
                                                    {move || log_tail_memo.get()}
                                                </pre>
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
