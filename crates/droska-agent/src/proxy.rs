use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use droska_infer_proto::serve::{ClientRequest, ServerEvent, TurnStats};

use crate::backend::{ChatBackend, ToolResultMessage};
use crate::error::AgentError;
use crate::openai::{OpenAiChatBackend, OpenAiClient};
use crate::pi_backend::{PiBackend, PiConfig};

/// Backend served by `droska proxy` over the same NDJSON wire protocol as `droska-infer serve`.
#[derive(Clone)]
pub enum ProxyBackend {
    Pi(PiConfig),
    OpenAi {
        client: Arc<OpenAiClient>,
        max_tokens: Option<usize>,
        temperature: Option<f32>,
    },
}

struct SlotSemaphore {
    available: Mutex<usize>,
    cv: Condvar,
}

impl SlotSemaphore {
    fn new(max_slots: usize) -> Self {
        Self {
            available: Mutex::new(max_slots),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self) {
        let mut avail = self.available.lock().unwrap_or_else(|e| e.into_inner());
        while *avail == 0 {
            avail = self.cv.wait(avail).unwrap_or_else(|e| e.into_inner());
        }
        *avail -= 1;
    }

    fn release(&self) {
        let mut avail = self.available.lock().unwrap_or_else(|e| e.into_inner());
        *avail += 1;
        self.cv.notify_one();
    }
}

struct SlotGuard<'a> {
    sem: &'a SlotSemaphore,
    acquired: bool,
}

impl<'a> SlotGuard<'a> {
    fn new(sem: &'a SlotSemaphore) -> Self {
        Self {
            sem,
            acquired: false,
        }
    }

    fn ensure_acquired(&mut self) {
        if !self.acquired {
            self.sem.acquire();
            self.acquired = true;
        }
    }
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        if self.acquired {
            self.sem.release();
        }
    }
}

fn write_event(writer: &mut impl Write, event: &ServerEvent) -> Result<(), std::io::Error> {
    let line = serde_json::to_string(event)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.write_all(line.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn handle_proxy_client<R, W, F>(
    mut reader: BufReader<R>,
    mut writer: W,
    max_slots: usize,
    sem: Arc<SlotSemaphore>,
    factory: Arc<F>,
) where
    R: Read,
    W: Write,
    F: Fn() -> Box<dyn ChatBackend> + Send + Sync + 'static,
{
    let mut slot = SlotGuard::new(&sem);
    let mut active_backend: Option<Box<dyn ChatBackend>> = None;
    let mut line = String::new();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: ClientRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let _ = write_event(
                    &mut writer,
                    &ServerEvent::Error {
                        message: format!("invalid request JSON: {err}"),
                    },
                );
                break;
            }
        };
        match req {
            ClientRequest::Ping => {
                if write_event(&mut writer, &ServerEvent::Pong { max_slots }).is_err() {
                    break;
                }
            }
            ClientRequest::Close => break,
            ClientRequest::StartTurn {
                system,
                history,
                user,
                tools,
                ..
            } => {
                slot.ensure_acquired();
                let mut backend = factory();
                let mut stream_ok = true;
                let res = {
                    let mut on_chunk = |text: &str| {
                        if stream_ok {
                            stream_ok = write_event(
                                &mut writer,
                                &ServerEvent::Chunk {
                                    text: text.to_owned(),
                                },
                            )
                            .is_ok();
                        }
                    };
                    backend.start_turn_with_history(&system, &history, &user, &tools, &mut on_chunk)
                };
                if !stream_ok {
                    break;
                }
                match res {
                    Ok(parsed) => {
                        active_backend = Some(backend);
                        if write_event(
                            &mut writer,
                            &ServerEvent::Done {
                                parsed,
                                stats: TurnStats::default(),
                                token_trace: None,
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = write_event(
                            &mut writer,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        );
                        break;
                    }
                }
            }
            ClientRequest::ContinueToolResults { outputs, call_ids } => {
                let Some(backend) = active_backend.as_mut() else {
                    let _ = write_event(
                        &mut writer,
                        &ServerEvent::Error {
                            message: "continue_tool_results sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let results: Vec<ToolResultMessage> = outputs
                    .into_iter()
                    .enumerate()
                    .map(|(idx, content)| ToolResultMessage {
                        call_id: call_ids.get(idx).cloned().flatten(),
                        content,
                    })
                    .collect();
                let mut stream_ok = true;
                let res = {
                    let mut on_chunk = |text: &str| {
                        if stream_ok {
                            stream_ok = write_event(
                                &mut writer,
                                &ServerEvent::Chunk {
                                    text: text.to_owned(),
                                },
                            )
                            .is_ok();
                        }
                    };
                    backend.continue_with_tool_results(&results, &mut on_chunk)
                };
                if !stream_ok {
                    break;
                }
                match res {
                    Ok(parsed) => {
                        if write_event(
                            &mut writer,
                            &ServerEvent::Done {
                                parsed,
                                stats: TurnStats::default(),
                                token_trace: None,
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = write_event(
                            &mut writer,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        );
                        break;
                    }
                }
            }
            ClientRequest::ContinueUser { message } => {
                let Some(backend) = active_backend.as_mut() else {
                    let _ = write_event(
                        &mut writer,
                        &ServerEvent::Error {
                            message: "continue_user sent before start_turn".into(),
                        },
                    );
                    break;
                };
                let mut stream_ok = true;
                let res = {
                    let mut on_chunk = |text: &str| {
                        if stream_ok {
                            stream_ok = write_event(
                                &mut writer,
                                &ServerEvent::Chunk {
                                    text: text.to_owned(),
                                },
                            )
                            .is_ok();
                        }
                    };
                    backend.continue_with_user_message(&message, &mut on_chunk)
                };
                if !stream_ok {
                    break;
                }
                match res {
                    Ok(parsed) => {
                        if write_event(
                            &mut writer,
                            &ServerEvent::Done {
                                parsed,
                                stats: TurnStats::default(),
                                token_trace: None,
                            },
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = write_event(
                            &mut writer,
                            &ServerEvent::Error {
                                message: err.to_string(),
                            },
                        );
                        break;
                    }
                }
            }
            ClientRequest::ScoreSequence { .. } => {
                if write_event(
                    &mut writer,
                    &ServerEvent::Error {
                        message: "score_sequence is not supported by proxy backend".into(),
                    },
                )
                .is_err()
                {
                    break;
                }
            }
            ClientRequest::ReloadAdapter { .. } => {
                if write_event(
                    &mut writer,
                    &ServerEvent::Error {
                        message: "reload_adapter is not supported by proxy backend".into(),
                    },
                )
                .is_err()
                {
                    break;
                }
            }
        }
    }
}

/// Bind an NDJSON proxy server on `HOST:PORT` or `unix:PATH` backed by `factory`.
pub fn start_proxy_with_factory<F>(
    factory: Arc<F>,
    listen_addr: &str,
    max_slots: usize,
) -> Result<(String, JoinHandle<()>), AgentError>
where
    F: Fn() -> Box<dyn ChatBackend> + Send + Sync + 'static,
{
    if max_slots == 0 {
        return Err(AgentError::InvalidArgs("max_slots must be >= 1".into()));
    }
    let sem = Arc::new(SlotSemaphore::new(max_slots));

    if let Some(sock_str) = listen_addr.strip_prefix("unix:") {
        #[cfg(unix)]
        {
            use std::os::unix::net::UnixListener;

            let socket_path = Path::new(sock_str);
            if let Some(parent) = socket_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if socket_path.symlink_metadata().is_ok() {
                std::fs::remove_file(socket_path)?;
            }
            let listener = UnixListener::bind(socket_path).map_err(|err| {
                AgentError::InvalidArgs(format!(
                    "failed to bind unix:{}: {err}",
                    socket_path.display()
                ))
            })?;
            let bound = format!("unix:{}", socket_path.display());
            let accept_handle = thread::spawn(move || {
                for incoming in listener.incoming() {
                    let Ok(stream) = incoming else {
                        continue;
                    };
                    let sem_c = Arc::clone(&sem);
                    let factory_c = Arc::clone(&factory);
                    thread::spawn(move || {
                        let Ok(read_stream) = stream.try_clone() else {
                            return;
                        };
                        handle_proxy_client(
                            BufReader::new(read_stream),
                            stream,
                            max_slots,
                            sem_c,
                            factory_c,
                        );
                    });
                }
            });
            return Ok((bound, accept_handle));
        }
        #[cfg(not(unix))]
        {
            let _ = sock_str;
            return Err(AgentError::InvalidArgs(
                "unix: listen addresses are only supported on Unix".into(),
            ));
        }
    }

    let listener = TcpListener::bind(listen_addr).map_err(|err| {
        AgentError::InvalidArgs(format!("failed to bind {listen_addr}: {err}"))
    })?;
    let bound = listener.local_addr()?.to_string();
    let accept_handle = thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else {
                continue;
            };
            let sem_c = Arc::clone(&sem);
            let factory_c = Arc::clone(&factory);
            thread::spawn(move || {
                let _ = stream.set_nodelay(true);
                let Ok(read_stream) = stream.try_clone() else {
                    return;
                };
                handle_proxy_client(
                    BufReader::new(read_stream),
                    stream,
                    max_slots,
                    sem_c,
                    factory_c,
                );
            });
        }
    });
    Ok((bound, accept_handle))
}

/// Bind `listen_addr` (`HOST:PORT` or `unix:PATH`), print `READY listen=<addr> max_slots=<n>`, and proxy forever.
pub fn run_backend_proxy(
    backend: ProxyBackend,
    listen_addr: &str,
    max_slots: usize,
) -> Result<(), AgentError> {
    let factory: Arc<dyn Fn() -> Box<dyn ChatBackend> + Send + Sync> = match backend {
        ProxyBackend::Pi(cfg) => Arc::new(move || Box::new(PiBackend::new(cfg.clone()))),
        ProxyBackend::OpenAi {
            client,
            max_tokens,
            temperature,
        } => Arc::new(move || {
            Box::new(OpenAiChatBackend::new(
                Arc::clone(&client),
                max_tokens,
                temperature,
            ))
        }),
    };
    let (bound_addr, accept_handle) =
        start_proxy_with_factory(Arc::new(move || factory()), listen_addr, max_slots)?;
    println!("READY listen={bound_addr} max_slots={max_slots}");
    let _ = std::io::stdout().flush();
    let _ = accept_handle.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use droska_infer_proto::tokenizer::{
        ChatMessage, ParsedAssistantResponse, ReasoningEffort, ToolCall,
    };
    use serde_json::{Value, json};

    #[cfg(unix)]
    #[test]
    fn unix_proxy_roundtrip_with_remote_backend() {
        use crate::backend::RemoteQwen4ChatBackend;

        #[derive(Default)]
        struct Recorded {
            system: String,
            history: Vec<ChatMessage>,
            user: String,
            tools: Vec<Value>,
            tool_results: Vec<ToolResultMessage>,
            user_messages: Vec<String>,
        }

        struct MockBackend {
            recorded: Arc<Mutex<Recorded>>,
        }

        impl ChatBackend for MockBackend {
            fn start_turn(
                &mut self,
                system_prompt: &str,
                user_prompt: &str,
                tools: &[Value],
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                self.start_turn_with_history(system_prompt, &[], user_prompt, tools, on_chunk)
            }

            fn start_turn_with_history(
                &mut self,
                system_prompt: &str,
                history: &[ChatMessage],
                user_prompt: &str,
                tools: &[Value],
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                let mut rec = self.recorded.lock().unwrap();
                rec.system = system_prompt.to_owned();
                rec.history = history.to_vec();
                rec.user = user_prompt.to_owned();
                rec.tools = tools.to_vec();
                on_chunk("hi ");
                on_chunk("there");
                Ok(ParsedAssistantResponse {
                    reasoning_content: Some("thinking".to_owned()),
                    content: Some("hi there".to_owned()),
                    tool_calls: vec![ToolCall {
                        id: Some("call_abc".to_owned()),
                        name: "read_file".to_owned(),
                        arguments: json!({"path": "solution.py"}),
                    }],
                })
            }

            fn continue_with_tool_results(
                &mut self,
                results: &[ToolResultMessage],
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                self.recorded
                    .lock()
                    .unwrap()
                    .tool_results
                    .extend_from_slice(results);
                on_chunk("after tool");
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("after tool".to_owned()),
                    tool_calls: Vec::new(),
                })
            }

            fn continue_with_user_message(
                &mut self,
                message: &str,
                on_chunk: &mut dyn FnMut(&str),
            ) -> Result<ParsedAssistantResponse, AgentError> {
                self.recorded
                    .lock()
                    .unwrap()
                    .user_messages
                    .push(message.to_owned());
                on_chunk("after user");
                Ok(ParsedAssistantResponse {
                    reasoning_content: None,
                    content: Some("after user".to_owned()),
                    tool_calls: Vec::new(),
                })
            }
        }

        let sock_path = std::env::temp_dir().join(format!(
            "droska-proxy-test-{}.sock",
            std::process::id()
        ));
        let listen = format!("unix:{}", sock_path.display());
        let recorded = Arc::new(Mutex::new(Recorded::default()));
        let rec_clone = Arc::clone(&recorded);
        let (bound, _handle) = start_proxy_with_factory(
            Arc::new(move || {
                Box::new(MockBackend {
                    recorded: Arc::clone(&rec_clone),
                }) as Box<dyn ChatBackend>
            }),
            &listen,
            2,
        )
        .unwrap();
        assert_eq!(bound, listen);

        let mut client =
            RemoteQwen4ChatBackend::new(listen.clone(), ReasoningEffort::High, 1024, None);
        let tools = vec![json!({"type": "function", "function": {"name": "read_file"}})];
        let prior_history = vec![
            ChatMessage::user("first question"),
            ChatMessage::assistant(
                Some("first answer".to_owned()),
                Some("first thought".to_owned()),
                Vec::new(),
            ),
        ];
        let mut chunks = String::new();
        let r1 = client
            .start_turn_with_history("sys prompt", &prior_history, "user prompt", &tools, &mut |c| {
                chunks.push_str(c);
            })
            .unwrap();
        assert_eq!(chunks, "hi there");
        assert_eq!(r1.reasoning_content.as_deref(), Some("thinking"));
        assert_eq!(r1.tool_calls.len(), 1);
        assert_eq!(r1.tool_calls[0].id.as_deref(), Some("call_abc"));

        let mut chunks2 = String::new();
        let r2 = client
            .continue_with_tool_results(
                &[ToolResultMessage {
                    call_id: Some("call_abc".to_owned()),
                    content: "file contents".to_owned(),
                }],
                &mut |c| chunks2.push_str(c),
            )
            .unwrap();
        assert_eq!(chunks2, "after tool");
        assert_eq!(r2.content.as_deref(), Some("after tool"));

        let mut chunks3 = String::new();
        let r3 = client
            .continue_with_user_message("please retry", &mut |c| chunks3.push_str(c))
            .unwrap();
        assert_eq!(chunks3, "after user");
        assert_eq!(r3.content.as_deref(), Some("after user"));

        drop(client);

        let rec = recorded.lock().unwrap();
        assert_eq!(rec.system, "sys prompt");
        assert_eq!(rec.history, prior_history);
        assert_eq!(rec.user, "user prompt");
        assert_eq!(rec.tools, tools);
        assert_eq!(rec.tool_results.len(), 1);
        assert_eq!(rec.tool_results[0].call_id.as_deref(), Some("call_abc"));
        assert_eq!(rec.tool_results[0].content, "file contents");
        assert_eq!(rec.user_messages, vec!["please retry".to_owned()]);

        let _ = std::fs::remove_file(&sock_path);
    }
}
