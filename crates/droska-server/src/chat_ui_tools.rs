use std::fs;
use std::path::{Path, PathBuf};

use droska_agent::chat::{ChatUiToolOutcome, ChatUiTools};
use droska_ui_proto::{UiAction, UiDrawer};
use serde_json::{Value, json};

pub struct WebChatUiTools {
    root: PathBuf,
}

impl WebChatUiTools {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    fn handle_open_file(&self, args: &Value) -> ChatUiToolOutcome {
        let Some(raw_path) = args
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return err_outcome("`path` must be a non-empty string.");
        };

        let line = match args.get("line") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_u64() {
                Some(n) if n >= 1 => Some(n as usize),
                _ => return err_outcome("`line` must be a 1-based positive integer (>= 1)."),
            },
        };
        let open_drawer = args
            .get("open_drawer")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let canon_root = match fs::canonicalize(&self.root) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(format!(
                    "failed to canonicalize workspace root {}: {err}",
                    self.root.display()
                ));
            }
        };
        let candidate = {
            let p = Path::new(raw_path);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                canon_root.join(p)
            }
        };
        let canon_target = match fs::canonicalize(&candidate) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(format!(
                    "cannot open `{raw_path}`: {err}. Hint: locate the exact path with `find_files` or `list_dir` first."
                ));
            }
        };
        if !canon_target.starts_with(&canon_root) {
            return err_outcome(format!(
                "refusing to open `{raw_path}` because it is outside the workspace root."
            ));
        }
        let meta = match fs::metadata(&canon_target) {
            Ok(m) => m,
            Err(err) => return err_outcome(format!("cannot stat `{raw_path}`: {err}")),
        };
        if !meta.is_file() {
            return err_outcome(format!(
                "`{raw_path}` is not a regular file (use `list_dir` for directories)."
            ));
        }

        let rel = canon_target
            .strip_prefix(&canon_root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| canon_target.to_string_lossy().replace('\\', "/"));
        let abs_path = canon_target.to_string_lossy().into_owned();
        let loc = match line {
            Some(l) => format!("{rel}:{l}"),
            None => rel,
        };
        ChatUiToolOutcome {
            ok: true,
            content: format!("Opened `{loc}` in the Files view."),
            action: Some(UiAction::OpenFile {
                path: abs_path,
                line,
                open_drawer,
            }),
        }
    }

    fn handle_set_drawer(&self, args: &Value) -> ChatUiToolOutcome {
        let Some(raw_drawer) = args
            .get("drawer")
            .and_then(Value::as_str)
            .map(str::trim)
            .map(str::to_ascii_lowercase)
        else {
            return err_outcome(
                "`drawer` must be one of: files, tools, mikado, tickets, eval, chat.",
            );
        };
        let drawer = match raw_drawer.as_str() {
            "files" => UiDrawer::Files,
            "tools" => UiDrawer::Tools,
            "mikado" => UiDrawer::Mikado,
            "tickets" => UiDrawer::Tickets,
            "eval" => UiDrawer::Eval,
            "chat" => UiDrawer::Chat,
            other => {
                return err_outcome(format!(
                    "unknown drawer `{other}`; expected one of: files, tools, mikado, tickets, eval, chat."
                ));
            }
        };
        let open = args.get("open").and_then(Value::as_bool).unwrap_or(true);
        let requested_focus = args
            .get("focus_main")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let focus_main = requested_focus && drawer != UiDrawer::Chat;

        let verb = if open { "Opened" } else { "Closed" };
        let suffix = if focus_main {
            " and focused it in the main pane"
        } else {
            ""
        };
        ChatUiToolOutcome {
            ok: true,
            content: format!("{verb} the `{raw_drawer}` drawer{suffix}."),
            action: Some(UiAction::SetDrawer {
                drawer,
                open,
                focus_main,
            }),
        }
    }

    fn handle_open_eval(&self, args: &Value) -> ChatUiToolOutcome {
        let benchmark_filter = args
            .get("benchmark")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let run_name_query = args
            .get("run_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let task_query = args
            .get("task_slug")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let open_drawer = args
            .get("open_drawer")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let all_runs = droska_eval::list_eval_runs(&self.root).runs;
        let filtered: Vec<_> = all_runs
            .into_iter()
            .filter(|r| match benchmark_filter {
                Some(b) => r.benchmark.eq_ignore_ascii_case(b),
                None => true,
            })
            .collect();

        if filtered.is_empty() {
            let note = match benchmark_filter {
                Some(b) => format!("Opened Eval view, but no runs were found for benchmark `{b}`."),
                None => "Opened Eval view, but no evaluation runs were found under `benchmarks/`."
                    .to_owned(),
            };
            return ChatUiToolOutcome {
                ok: true,
                content: note,
                action: Some(UiAction::OpenEval {
                    benchmark: None,
                    run_name: None,
                    task_slug: None,
                    open_drawer,
                }),
            };
        }

        let selected = match run_name_query {
            None => filtered[0].clone(),
            Some(query) => {
                let exact: Vec<_> = filtered
                    .iter()
                    .filter(|r| r.run_name.eq_ignore_ascii_case(query))
                    .collect();
                if exact.len() == 1 {
                    exact[0].clone()
                } else {
                    let q_lower = query.to_ascii_lowercase();
                    let sub: Vec<_> = filtered
                        .iter()
                        .filter(|r| r.run_name.to_ascii_lowercase().contains(&q_lower))
                        .collect();
                    if sub.len() == 1 {
                        sub[0].clone()
                    } else if sub.is_empty() {
                        let available = filtered
                            .iter()
                            .take(10)
                            .map(|r| format!("{}/{}", r.benchmark, r.run_name))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return err_outcome(format!(
                            "no eval run matched `{query}`. Available runs: {available}"
                        ));
                    } else {
                        let matches = sub
                            .iter()
                            .take(10)
                            .map(|r| format!("{}/{}", r.benchmark, r.run_name))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return err_outcome(format!(
                            "eval run `{query}` is ambiguous. Matching runs: {matches}"
                        ));
                    }
                }
            }
        };

        let resolved_slug = match task_query {
            None => None,
            Some(query) => {
                let detail = match droska_eval::load_eval_run_detail(
                    &self.root,
                    &selected.benchmark,
                    &selected.run_name,
                ) {
                    Ok(d) => d,
                    Err(err) => {
                        return err_outcome(format!(
                            "failed to load eval run `{}/{}`: {err}",
                            selected.benchmark, selected.run_name
                        ));
                    }
                };
                match detail.challenges.iter().find(|c| {
                    c.slug.eq_ignore_ascii_case(query) || c.task_id.eq_ignore_ascii_case(query)
                }) {
                    Some(ch) => Some(ch.slug.clone()),
                    None => {
                        let available = detail
                            .challenges
                            .iter()
                            .take(12)
                            .map(|c| format!("{} ({})", c.task_id, c.slug))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return err_outcome(format!(
                            "no challenge matched `{query}` in `{}/{}`. Available: {available}",
                            selected.benchmark, selected.run_name
                        ));
                    }
                }
            }
        };

        let pass_rate = selected
            .pass_rate_pct
            .map(|p| format!("{p:.1}%"))
            .unwrap_or_else(|| "n/a".to_owned());
        let task_note = resolved_slug
            .as_deref()
            .map(|s| format!(" (challenge `{s}`)"))
            .unwrap_or_default();
        let content = format!(
            "Opened Eval run `{}/{}`{task_note}: {}/{} completed ({} passed, {} failed, {} running, pass@1 {pass_rate}).",
            selected.benchmark,
            selected.run_name,
            selected.completed_tasks,
            selected.total_tasks,
            selected.passed_tasks,
            selected.failed_tasks,
            selected.running_tasks,
        );

        ChatUiToolOutcome {
            ok: true,
            content,
            action: Some(UiAction::OpenEval {
                benchmark: Some(selected.benchmark),
                run_name: Some(selected.run_name),
                task_slug: resolved_slug,
                open_drawer,
            }),
        }
    }
}

fn err_outcome(message: impl Into<String>) -> ChatUiToolOutcome {
    ChatUiToolOutcome {
        ok: false,
        content: message.into(),
        action: None,
    }
}

impl ChatUiTools for WebChatUiTools {
    fn schemas(&self) -> Vec<Value> {
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "ui__open_file",
                    "description": "Open a workspace file in the user's Files editor view, optionally scrolling to and highlighting a 1-based line number.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Workspace-relative or absolute path to an existing regular file inside the workspace root."
                            },
                            "line": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Optional 1-based line number to scroll to and highlight."
                            },
                            "open_drawer": {
                                "type": "boolean",
                                "description": "Whether to also open the Files drawer (default false)."
                            }
                        },
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "ui__set_drawer",
                    "description": "Open or close one of the IDE perimeter drawers, optionally focusing it in the main pane.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "drawer": {
                                "type": "string",
                                "enum": ["files", "tools", "mikado", "tickets", "eval", "chat"],
                                "description": "Target drawer name."
                            },
                            "open": {
                                "type": "boolean",
                                "description": "True to open the drawer, false to close it (default true)."
                            },
                            "focus_main": {
                                "type": "boolean",
                                "description": "If true, also show the drawer's view in the main pane (ignored for `chat`; default false)."
                            }
                        },
                        "required": ["drawer"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "ui__open_eval",
                    "description": "Open the Eval view focused on the latest evaluation run (or a specific benchmark/run/challenge) and return its summary.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "benchmark": {
                                "type": "string",
                                "description": "Optional benchmark name filter (e.g. `humaneval`)."
                            },
                            "run_name": {
                                "type": "string",
                                "description": "Optional run name (exact or unique substring). Omit to open the latest run."
                            },
                            "task_slug": {
                                "type": "string",
                                "description": "Optional challenge slug or task ID to open inside the run."
                            },
                            "open_drawer": {
                                "type": "boolean",
                                "description": "Whether to open the Eval drawer (default true)."
                            }
                        }
                    }
                }
            }),
        ]
    }

    fn invoke(&self, name: &str, args: &Value) -> Option<ChatUiToolOutcome> {
        match name {
            "ui__open_file" => Some(self.handle_open_file(args)),
            "ui__set_drawer" => Some(self.handle_set_drawer(args)),
            "ui__open_eval" => Some(self.handle_open_eval(args)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "droska-chat-ui-tools-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_eval_run(root: &Path, benchmark: &str, run_name: &str, task_id: &str) {
        let run_dir = root
            .join("benchmarks")
            .join(benchmark)
            .join("runs")
            .join(run_name);
        fs::create_dir_all(&run_dir).unwrap();
        let manifest = json!({
            "run_name": run_name,
            "benchmark": benchmark,
            "target": "model_dir=/m",
            "started_at_unix": 1000.0,
            "jobs": 1,
            "tasks": [
                { "task_id": task_id, "entry_point": "solve" }
            ]
        });
        fs::write(run_dir.join("manifest.json"), manifest.to_string()).unwrap();
        let result_line = json!({
            "task_id": task_id,
            "entry_point": "solve",
            "droska_exit_code": 0,
            "passed": true,
            "duration_sec": 1.25
        });
        fs::write(run_dir.join("results.jsonl"), format!("{result_line}\n")).unwrap();
    }

    #[test]
    fn open_file_validates_workspace_bounds_regular_files_and_line_numbers() {
        let ws = TempDir::new("ws");
        let outside = TempDir::new("outside");
        fs::create_dir_all(ws.path().join("src")).unwrap();
        let lib_path = ws.path().join("src/lib.rs");
        fs::write(&lib_path, "pub fn a() {}\n").unwrap();
        let outside_file = outside.path().join("secret.txt");
        fs::write(&outside_file, "nope").unwrap();

        let tools = WebChatUiTools::new(ws.path().to_path_buf());
        let canon_lib = fs::canonicalize(&lib_path).unwrap().to_string_lossy().into_owned();

        // Relative path + line
        let ok_rel = tools
            .invoke(
                "ui__open_file",
                &json!({ "path": "src/lib.rs", "line": 7, "open_drawer": true }),
            )
            .unwrap();
        assert!(ok_rel.ok);
        assert_eq!(
            ok_rel.action,
            Some(UiAction::OpenFile {
                path: canon_lib.clone(),
                line: Some(7),
                open_drawer: true,
            })
        );

        // Absolute path without line
        let ok_abs = tools
            .invoke("ui__open_file", &json!({ "path": canon_lib }))
            .unwrap();
        assert!(ok_abs.ok);
        assert_eq!(
            ok_abs.action,
            Some(UiAction::OpenFile {
                path: canon_lib,
                line: None,
                open_drawer: false,
            })
        );

        // Escape outside root
        let esc = tools
            .invoke("ui__open_file", &json!({ "path": outside_file.to_string_lossy() }))
            .unwrap();
        assert!(!esc.ok);
        assert!(esc.action.is_none());
        assert!(esc.content.contains("outside"));

        // Relative ../ escape
        let esc_rel = tools
            .invoke("ui__open_file", &json!({ "path": "../nonexistent.txt" }))
            .unwrap();
        assert!(!esc_rel.ok);
        assert!(esc_rel.action.is_none());

        // Directory rejected
        let dir_err = tools
            .invoke("ui__open_file", &json!({ "path": "src" }))
            .unwrap();
        assert!(!dir_err.ok);
        assert!(dir_err.content.contains("not a regular file"));

        // Missing file gives hint
        let missing = tools
            .invoke("ui__open_file", &json!({ "path": "src/missing.rs" }))
            .unwrap();
        assert!(!missing.ok);
        assert!(missing.content.contains("find_files"));

        // line: 0 rejected
        let bad_line = tools
            .invoke("ui__open_file", &json!({ "path": "src/lib.rs", "line": 0 }))
            .unwrap();
        assert!(!bad_line.ok);
        assert!(bad_line.content.contains(">= 1"));

        // Unknown tool returns None
        assert!(tools.invoke("read_file", &json!({})).is_none());
    }

    #[test]
    fn set_drawer_parses_enum_and_disables_focus_main_for_chat() {
        let ws = TempDir::new("drawer");
        let tools = WebChatUiTools::new(ws.path().to_path_buf());

        let tools_res = tools
            .invoke(
                "ui__set_drawer",
                &json!({ "drawer": "tools", "open": true, "focus_main": true }),
            )
            .unwrap();
        assert!(tools_res.ok);
        assert_eq!(
            tools_res.action,
            Some(UiAction::SetDrawer {
                drawer: UiDrawer::Tools,
                open: true,
                focus_main: true,
            })
        );

        let chat_res = tools
            .invoke(
                "ui__set_drawer",
                &json!({ "drawer": "chat", "open": false, "focus_main": true }),
            )
            .unwrap();
        assert!(chat_res.ok);
        assert_eq!(
            chat_res.action,
            Some(UiAction::SetDrawer {
                drawer: UiDrawer::Chat,
                open: false,
                focus_main: false,
            })
        );

        let bad = tools
            .invoke("ui__set_drawer", &json!({ "drawer": "unknown" }))
            .unwrap();
        assert!(!bad.ok);
        assert!(bad.action.is_none());
    }

    #[test]
    fn open_eval_handles_empty_latest_exact_substring_ambiguous_and_task_slug() {
        let ws = TempDir::new("eval");
        let tools = WebChatUiTools::new(ws.path().to_path_buf());

        // Empty benchmarks dir still opens Eval view cleanly.
        let empty = tools.invoke("ui__open_eval", &json!({})).unwrap();
        assert!(empty.ok);
        assert_eq!(
            empty.action,
            Some(UiAction::OpenEval {
                benchmark: None,
                run_name: None,
                task_slug: None,
                open_drawer: true,
            })
        );

        write_eval_run(ws.path(), "humaneval", "alpha-run-1", "HumanEval/0");
        std::thread::sleep(std::time::Duration::from_millis(20));
        write_eval_run(ws.path(), "humaneval", "alpha-run-2", "HumanEval/1");
        write_eval_run(ws.path(), "humaneval", "beta-run", "HumanEval/2");

        // Latest when run_name omitted
        let latest = tools.invoke("ui__open_eval", &json!({})).unwrap();
        assert!(latest.ok);
        assert!(matches!(latest.action, Some(UiAction::OpenEval { benchmark: Some(_), run_name: Some(_), task_slug: None, open_drawer: true })));

        // Exact match
        let exact = tools
            .invoke(
                "ui__open_eval",
                &json!({ "benchmark": "humaneval", "run_name": "alpha-run-1", "task_slug": "HumanEval/0" }),
            )
            .unwrap();
        assert!(exact.ok, "unexpected err: {}", exact.content);
        assert_eq!(
            exact.action,
            Some(UiAction::OpenEval {
                benchmark: Some("humaneval".to_owned()),
                run_name: Some("alpha-run-1".to_owned()),
                task_slug: Some("HumanEval_0".to_owned()),
                open_drawer: true,
            })
        );

        // Unique substring match
        let sub = tools
            .invoke("ui__open_eval", &json!({ "run_name": "beta" }))
            .unwrap();
        assert!(sub.ok);
        assert_eq!(
            sub.action,
            Some(UiAction::OpenEval {
                benchmark: Some("humaneval".to_owned()),
                run_name: Some("beta-run".to_owned()),
                task_slug: None,
                open_drawer: true,
            })
        );

        // Ambiguous substring
        let amb = tools
            .invoke("ui__open_eval", &json!({ "run_name": "alpha-run" }))
            .unwrap();
        assert!(!amb.ok);
        assert!(amb.content.contains("ambiguous"));

        // Unknown challenge slug
        let bad_task = tools
            .invoke(
                "ui__open_eval",
                &json!({ "run_name": "beta-run", "task_slug": "missing" }),
            )
            .unwrap();
        assert!(!bad_task.ok);
        assert!(bad_task.content.contains("no challenge matched"));

        // Unknown run
        let missing = tools
            .invoke("ui__open_eval", &json!({ "run_name": "nope" }))
            .unwrap();
        assert!(!missing.ok);
        assert!(missing.content.contains("no eval run matched"));
    }
}
