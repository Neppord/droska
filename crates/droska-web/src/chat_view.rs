use std::time::Duration;

use droska_protocol::{ChatMessageRole, ChatToolTrace, ChatTurn};
use droska_ui_proto::{ChatJobState, ChatJobStatus};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;

const CHAT_POLL_MS: u64 = 350;

#[derive(Clone)]
struct DisplayMessage {
    role: ChatMessageRole,
    content: String,
    tool_calls: Vec<ChatToolTrace>,
}

fn format_elapsed(ms: u64) -> String {
    format!("{:.1}s", (ms as f64) / 1000.0)
}

#[component]
pub fn ChatView(workspace_dir: RwSignal<String>) -> impl IntoView {
    let messages = RwSignal::new(Vec::<DisplayMessage>::new());
    let draft = RwSignal::new(String::new());
    let active_job = RwSignal::new(None::<ChatJobStatus>);
    let error = RwSignal::new(None::<String>);
    let req_seq = RwSignal::new(0u64);

    let stop_active = move || {
        let next_seq = req_seq.get_untracked() + 1;
        req_seq.set(next_seq);
        if let Some(job) = active_job.get_untracked() {
            let job_id = job.id;
            spawn_local(async move {
                let _ = api::cancel_chat(&job_id).await;
            });
        }
        active_job.set(None);
    };

    let poll_job = move |job_id: String, seq: u64| {
        fn tick(
            job_id: String,
            seq: u64,
            req_seq: RwSignal<u64>,
            active_job: RwSignal<Option<ChatJobStatus>>,
            messages: RwSignal<Vec<DisplayMessage>>,
            error: RwSignal<Option<String>>,
        ) {
            if req_seq.get_untracked() != seq {
                return;
            }
            spawn_local(async move {
                match api::fetch_chat_status(&job_id).await {
                    Ok(status) => {
                        if req_seq.get_untracked() != seq {
                            return;
                        }
                        match status.state {
                            ChatJobState::Running => {
                                active_job.set(Some(status));
                                set_timeout(
                                    move || tick(job_id, seq, req_seq, active_job, messages, error),
                                    Duration::from_millis(CHAT_POLL_MS),
                                );
                            }
                            ChatJobState::Done => {
                                active_job.set(None);
                                messages.update(|list| {
                                    list.push(DisplayMessage {
                                        role: ChatMessageRole::Assistant,
                                        content: status.reply.unwrap_or_default(),
                                        tool_calls: status.tool_calls,
                                    });
                                });
                            }
                            ChatJobState::Error => {
                                active_job.set(None);
                                error.set(Some(
                                    status
                                        .error
                                        .unwrap_or_else(|| "chat request failed".to_owned()),
                                ));
                            }
                            ChatJobState::Cancelled => {
                                active_job.set(None);
                            }
                        }
                    }
                    Err(msg) => {
                        if req_seq.get_untracked() != seq {
                            return;
                        }
                        active_job.set(None);
                        error.set(Some(msg));
                    }
                }
            });
        }

        set_timeout(
            move || tick(job_id, seq, req_seq, active_job, messages, error),
            Duration::from_millis(CHAT_POLL_MS),
        );
    };

    let submit_message = move || {
        let text = draft.get_untracked();
        let trimmed = text.trim().to_owned();
        if trimmed.is_empty() || active_job.get_untracked().is_some() {
            return;
        }

        let seq = req_seq.get_untracked() + 1;
        req_seq.set(seq);
        draft.set(String::new());
        error.set(None);

        messages.update(|list| {
            list.push(DisplayMessage {
                role: ChatMessageRole::User,
                content: trimmed.clone(),
                tool_calls: Vec::new(),
            });
        });

        let payload: Vec<ChatTurn> = messages
            .get_untracked()
            .into_iter()
            .map(|m| ChatTurn {
                role: m.role,
                content: m.content,
            })
            .collect();

        active_job.set(Some(ChatJobStatus {
            id: String::new(),
            state: ChatJobState::Running,
            phase: "Starting…".to_owned(),
            elapsed_ms: 0,
            stream_preview: String::new(),
            tool_calls: Vec::new(),
            reply: None,
            error: None,
        }));

        spawn_local(async move {
            match api::start_chat(payload).await {
                Ok(status) => {
                    if req_seq.get_untracked() != seq {
                        let _ = api::cancel_chat(&status.id).await;
                        return;
                    }
                    let id = status.id.clone();
                    active_job.set(Some(status));
                    poll_job(id, seq);
                }
                Err(msg) => {
                    if req_seq.get_untracked() != seq {
                        return;
                    }
                    active_job.set(None);
                    error.set(Some(msg));
                }
            }
        });
    };

    let on_submit = move |ev: leptos::ev::SubmitEvent| {
        ev.prevent_default();
        submit_message();
    };

    let on_keydown = move |ev: leptos::ev::KeyboardEvent| {
        if ev.key() == "Enter" && !ev.shift_key() {
            ev.prevent_default();
            submit_message();
        }
    };

    let is_running = move || active_job.with(Option::is_some);

    view! {
        <main class="chat-shell">
            <div class="chat-header">
                <div class="chat-header-meta">
                    <span class="chat-title">"Ask about this project"</span>
                    <span class="chat-subtitle">
                        {move || {
                            let dir = workspace_dir.get();
                            if dir.is_empty() {
                                "Read-only · unsaved".to_owned()
                            } else {
                                format!("{dir} · read-only · unsaved")
                            }
                        }}
                    </span>
                </div>
                <button
                    type="button"
                    class="nav-btn"
                    disabled=move || !is_running() && messages.with(Vec::is_empty) && error.with(Option::is_none)
                    on:click=move |_| {
                        stop_active();
                        messages.set(Vec::new());
                        error.set(None);
                    }
                >
                    "Clear"
                </button>
            </div>

            <div class="chat-messages">
                <Show
                    when=move || !messages.with(Vec::is_empty) || is_running()
                    fallback=move || view! {
                        <div class="chat-empty">
                            <div class="chat-empty-title">"Ask anything about this repository"</div>
                            <div class="chat-empty-body">
                                "This is an ephemeral side chat ("<code>"btw"</code>") with read-only tools only. Nothing is saved or modified."
                            </div>
                        </div>
                    }
                >
                    <For
                        each=move || messages.get().into_iter().enumerate()
                        key=|(idx, _)| *idx
                        children=move |(_, msg)| {
                            let is_user = msg.role == ChatMessageRole::User;
                            let cls = if is_user {
                                "chat-msg chat-msg-user"
                            } else {
                                "chat-msg chat-msg-assistant"
                            };
                            let label = if is_user { "You" } else { "droska" };
                            view! {
                                <article class=cls>
                                    <div class="chat-msg-role">{label}</div>
                                    {(!msg.tool_calls.is_empty()).then(|| view! {
                                        <div class="chat-tool-traces">
                                            {msg.tool_calls.into_iter().map(|tc| {
                                                let badge_cls = if tc.ok {
                                                    "chat-tool-pill ok"
                                                } else {
                                                    "chat-tool-pill err"
                                                };
                                                let mark = if tc.ok { "✓" } else { "!" };
                                                view! {
                                                    <span class=badge_cls title=tc.args_preview>
                                                        {format!("{mark} {}", tc.tool)}
                                                    </span>
                                                }
                                            }).collect_view()}
                                        </div>
                                    })}
                                    <div class="chat-msg-content">{msg.content}</div>
                                </article>
                            }
                        }
                    />
                </Show>

                {move || active_job.get().map(|job| {
                    let status_line = format!("{} · {}", job.phase, format_elapsed(job.elapsed_ms));
                    let has_preview = !job.stream_preview.trim().is_empty();
                    view! {
                        <article class="chat-msg chat-msg-assistant chat-msg-live">
                            <div class="chat-msg-role chat-live-header">
                                <span class="chat-spinner" aria-hidden="true" />
                                <span>{status_line}</span>
                            </div>
                            {(!job.tool_calls.is_empty()).then(|| view! {
                                <div class="chat-tool-traces">
                                    {job.tool_calls.into_iter().map(|tc| {
                                        let badge_cls = if tc.ok {
                                            "chat-tool-pill ok"
                                        } else {
                                            "chat-tool-pill err"
                                        };
                                        let mark = if tc.ok { "✓" } else { "!" };
                                        view! {
                                            <span class=badge_cls title=tc.args_preview>
                                                {format!("{mark} {}", tc.tool)}
                                            </span>
                                        }
                                    }).collect_view()}
                                </div>
                            })}
                            {has_preview.then(|| view! {
                                <pre class="chat-stream-preview">{job.stream_preview}</pre>
                            })}
                        </article>
                    }
                })}

                {move || error.get().map(|err| view! {
                    <div class="chat-error" role="alert">{err}</div>
                })}
            </div>

            <form class="chat-composer" on:submit=on_submit>
                <textarea
                    class="chat-input"
                    rows="2"
                    placeholder="Ask about files, architecture, tests, git state… (Enter to send, Shift+Enter for newline)"
                    disabled=is_running
                    prop:value=move || draft.get()
                    on:input=move |ev| draft.set(event_target_value(&ev))
                    on:keydown=on_keydown
                />
                <Show
                    when=is_running
                    fallback=move || view! {
                        <button
                            type="submit"
                            class="nav-btn go-btn chat-send-btn"
                            disabled=move || draft.with(|s| s.trim().is_empty())
                        >
                            "Send"
                        </button>
                    }
                >
                    <button
                        type="button"
                        class="nav-btn chat-stop-btn"
                        on:click=move |_| stop_active()
                    >
                        "Stop"
                    </button>
                </Show>
            </form>
        </main>
    }
}
