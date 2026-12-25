use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use droska_protocol::{ChatMessageRole, ChatToolTrace, ChatTurn};
use droska_ui_proto::{ChatJobState, ChatJobStatus};
use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api;

const CHAT_POLL_MS: u64 = 350;
static NEXT_CHAT_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
struct DisplayMessage {
    role: ChatMessageRole,
    content: String,
    tool_calls: Vec<ChatToolTrace>,
}

fn format_elapsed(ms: u64) -> String {
    format!("{:.1}s", (ms as f64) / 1000.0)
}

fn next_chat_session_id() -> String {
    let seq = NEXT_CHAT_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    #[cfg(target_arch = "wasm32")]
    {
        let now_ms = leptos::web_sys::js_sys::Date::now() as u64;
        let rand_bits = (leptos::web_sys::js_sys::Math::random() * 4_294_967_296.0) as u32;
        format!("web-{now_ms:x}-{rand_bits:08x}-{seq}")
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        format!("web-{now_ms:x}-{seq}")
    }
}

fn pop_trailing_user_message(messages: &mut Vec<DisplayMessage>) -> Option<String> {
    if messages
        .last()
        .is_some_and(|m| m.role == ChatMessageRole::User)
    {
        messages.pop().map(|m| m.content)
    } else {
        None
    }
}

fn rollback_pending_user_turn(
    messages: RwSignal<Vec<DisplayMessage>>,
    draft: RwSignal<String>,
) {
    let mut popped = None;
    let _ = messages.try_update(|list| {
        popped = pop_trailing_user_message(list);
    });
    if let Some(content) = popped
        && draft.try_with_untracked(String::is_empty) == Some(true)
    {
        let _ = draft.try_set(content);
    }
}

#[component]
pub fn ChatView(workspace_dir: RwSignal<String>) -> impl IntoView {
    let messages = RwSignal::new(Vec::<DisplayMessage>::new());
    let draft = RwSignal::new(String::new());
    let active_job = RwSignal::new(None::<ChatJobStatus>);
    let error = RwSignal::new(None::<String>);
    let req_seq = RwSignal::new(0u64);
    let session_id = RwSignal::new(next_chat_session_id());

    let cancel_active_job = move || {
        let next_seq = req_seq.get_untracked() + 1;
        req_seq.set(next_seq);
        if let Some(job) = active_job.get_untracked() {
            let job_id = job.id;
            if !job_id.is_empty() {
                spawn_local(async move {
                    let _ = api::cancel_chat(&job_id).await;
                });
            }
        }
        active_job.set(None);
    };

    let stop_active = move || {
        cancel_active_job();
        rollback_pending_user_turn(messages, draft);
    };

    let poll_job = move |job_id: String, seq: u64| {
        fn tick(
            job_id: String,
            seq: u64,
            req_seq: RwSignal<u64>,
            active_job: RwSignal<Option<ChatJobStatus>>,
            messages: RwSignal<Vec<DisplayMessage>>,
            draft: RwSignal<String>,
            error: RwSignal<Option<String>>,
        ) {
            if req_seq.try_get_untracked() != Some(seq) {
                return;
            }
            spawn_local(async move {
                match api::fetch_chat_status(&job_id).await {
                    Ok(status) => {
                        if req_seq.try_get_untracked() != Some(seq) {
                            return;
                        }
                        match status.state {
                            ChatJobState::Running => {
                                let _ = active_job.try_set(Some(status));
                                set_timeout(
                                    move || {
                                        tick(job_id, seq, req_seq, active_job, messages, draft, error)
                                    },
                                    Duration::from_millis(CHAT_POLL_MS),
                                );
                            }
                            ChatJobState::Done => {
                                let _ = active_job.try_set(None);
                                let _ = messages.try_update(|list| {
                                    list.push(DisplayMessage {
                                        role: ChatMessageRole::Assistant,
                                        content: status.reply.unwrap_or_default(),
                                        tool_calls: status.tool_calls,
                                    });
                                });
                            }
                            ChatJobState::Error => {
                                let _ = active_job.try_set(None);
                                rollback_pending_user_turn(messages, draft);
                                let _ = error.try_set(Some(
                                    status
                                        .error
                                        .unwrap_or_else(|| "chat request failed".to_owned()),
                                ));
                            }
                            ChatJobState::Cancelled => {
                                let _ = active_job.try_set(None);
                                rollback_pending_user_turn(messages, draft);
                            }
                        }
                    }
                    Err(msg) => {
                        if req_seq.try_get_untracked() != Some(seq) {
                            return;
                        }
                        let _ = active_job.try_set(None);
                        rollback_pending_user_turn(messages, draft);
                        let _ = error.try_set(Some(msg));
                    }
                }
            });
        }

        set_timeout(
            move || tick(job_id, seq, req_seq, active_job, messages, draft, error),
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
        let current_session_id = session_id.get_untracked();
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
            thinking_preview: String::new(),
            stream_preview: String::new(),
            tool_calls: Vec::new(),
            reply: None,
            error: None,
        }));

        spawn_local(async move {
            match api::start_chat(Some(current_session_id), payload).await {
                Ok(status) => {
                    if req_seq.try_get_untracked() != Some(seq) {
                        let _ = api::cancel_chat(&status.id).await;
                        return;
                    }
                    let id = status.id.clone();
                    let _ = active_job.try_set(Some(status));
                    poll_job(id, seq);
                }
                Err(msg) => {
                    if req_seq.try_get_untracked() != Some(seq) {
                        return;
                    }
                    let _ = active_job.try_set(None);
                    rollback_pending_user_turn(messages, draft);
                    let _ = error.try_set(Some(msg));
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
                        cancel_active_job();
                        let old_session = session_id.get_untracked();
                        session_id.set(next_chat_session_id());
                        spawn_local(async move {
                            let _ = api::clear_chat_session(&old_session).await;
                        });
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
                    let thinking_text = job.thinking_preview.trim().to_owned();
                    let has_thinking = !thinking_text.is_empty();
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
                            {has_thinking.then(|| view! {
                                <div class="chat-thinking-preview">
                                    <div class="chat-thinking-label">"Thinking"</div>
                                    <pre class="chat-thinking-body">{thinking_text}</pre>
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pop_trailing_user_message_only_pops_unanswered_user_turn() {
        let mut msgs = vec![
            DisplayMessage {
                role: ChatMessageRole::User,
                content: "first".to_owned(),
                tool_calls: Vec::new(),
            },
            DisplayMessage {
                role: ChatMessageRole::Assistant,
                content: "reply".to_owned(),
                tool_calls: Vec::new(),
            },
            DisplayMessage {
                role: ChatMessageRole::User,
                content: "follow-up".to_owned(),
                tool_calls: Vec::new(),
            },
        ];

        assert_eq!(pop_trailing_user_message(&mut msgs).as_deref(), Some("follow-up"));
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs.last().unwrap().role, ChatMessageRole::Assistant);
        assert_eq!(pop_trailing_user_message(&mut msgs), None);
        assert_eq!(msgs.len(), 2);
    }

    #[test]
    fn next_chat_session_id_is_unique_and_non_empty() {
        let a = next_chat_session_id();
        let b = next_chat_session_id();
        assert!(!a.is_empty());
        assert_ne!(a, b);
    }
}
