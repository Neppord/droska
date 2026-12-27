<p align="center">
  <img src="docs/droska-logo.png" alt="droska" width="200" />
</p>

# droska

**droska** is a local coding harness, inference engine, and training platform written in Rust. It is built around tight integration for small local models and one core invariant:

> **Humans should always be able to use the exact same tools an agent can use.**
Running human actions and agent actions through a single shared tool boundary makes every step transparent, makes intervention seamless without switching applications, and generates structured, high-signal trajectories for research and model training.

---

> **Agents and Humans are good at different things.**
Agents read super fast, and has no issue making sense of complicated text.
Humans are good at being critical against what is written and therefore can tolerate missleading advice.

## Workspace Architecture

`droska` is an all-Rust Cargo workspace (edition 2024) organized as a 15-crate DAG:

| Layer | Crate | Purpose |
| --- | --- | --- |
| 0 | `crates/droska-infer-proto` | Pure serde wire DTOs for `droska-infer serve` (`ClientRequest`, `ServerEvent`, `ReasoningEffort`, `ToolCall`, `ParsedAssistantResponse`, `InferError`). |
| 0 | `crates/droska-protocol` | Cross-target wire types (`Actor`, `ToolCall`, `ToolRequest`, `ToolOutput`, `ToolResponse`, `ToolError`, `AppContext`, and ticket/Mikado/transcript schema) shared by native crates and WASM. |
| 0 | `crates/droska-ui-proto` | HTTP/UI DTOs shared by `droska-server`, `droska-loop`, `droska-graph`, `droska-eval`, and `droska-web` (eval, activity graph, chat job, and execution status types). |
| 1 | `crates/droska-infer` | Standalone local Qwen4-MoE inference engine and `droska-infer serve` binary (built with `--release` for full optimization). |
| 1 | `crates/droska-store` | Git-committable `.droska/tickets/`, `.droska/mikado/`, `.droska/transcripts/`, and local `.droska/wizard_examples/` storage, frontmatter parsing, and repository locking. |
| 1 | `crates/droska-tools` | Canonical Rust tool implementations (`ToolRegistry`: filesystem, search, git, LSP/doctest, and wizard tools) backed by `droska-store`. |
| 1 | `crates/droska-openai` | OpenAI-compatible HTTP client and session wrapper (`ureq`). |
| 1 | `crates/droska-graph` | Read-only Mikado, ticket, and transcript activity graph builder. |
| 1 | `crates/droska-eval` | Eval run discovery, detail, and challenge log loader with typed `EvalError`. |
| 2 | `crates/droska-agent` | Multi-role agent backends (remote Qwen4 over Unix socket, `pi`, OpenAI), requester/verifier/executor, proxy, chat, and lazy `droska-infer serve` supervisor (`SharedQwen4`). |
| 2 | `crates/droska-loop` | Async `DroskaEventLoop` and runtime builders (`build_agent_runtime`, `build_local_qwen4_runtime`, `build_remote_qwen4_runtime`, `build_pi_agent_runtime`). |
| 3 | `crates/droska-mcp` | Standalone `droska-mcp` MCP server binary over `droska-protocol`, `droska-store`, and `droska-tools`. |
| 3 | `crates/droska-server` | Axum HTTP router and REST API library (`127.0.0.1:3000`) serving the compiled WASM frontend. |
| 3 | `crates/droska-cli` | `droska` CLI binary (`serve`, `goal`, `log`, `proxy`, `run`; bare `droska` runs `droska serve`). |
| 3 | `crates/droska-web` | Leptos 0.8 CSR frontend compiled to `wasm32-unknown-unknown` via Trunk (`Files` browser/reader + `Tickets` workbench). |

---

## Shared Tool Boundary & Endpoints

- `GET /api/context` — returns `initial_dir` (server CWD) and optional `home_dir`.
- `POST /api/tools/invoke` — accepts `ToolRequest { actor: "human" | "agent", call: ... }` and dispatches directly into `droska_tools::invoke`:
  - `list_dir` — lists directories anywhere on the local filesystem (with `~` expansion, symlink handling, and `show_hidden` toggle).
  - `read_file` — probes for binary content and streams bounded 1-based line windows (`DEFAULT_MAX_LINES = 1000`, `MAX_OUTPUT_BYTES = 262144`).
  - `POST /api/ticket` (`open`, `mark_executed`, `keep`, `request_revert`, `mark_reverted`, `get`, `list`) — manages git-committable Self-Improvement Memory tickets and the 3-role WoOT handoff under `.droska/tickets/`.

Every interaction in the web UI calls `POST /api/tools/invoke` with `actor: "human"`.

---

## Ticket Protocol (`.droska/tickets/*.md`, Self-Improvement Memory / SIM)

Inspired by Google DeepMind / Google Cloud AI's *Self-Improvement Memory* work, `droska` records every edit attempt as an individual Markdown ticket under `<repo>/.droska/tickets/<YYYYMMDDTHHMMSSZ>-<6-hex>.md` so history commits cleanly into git without branch merge conflicts:

- **Git-commit-style parent DAG**: Each ticket stores `parents` in YAML frontmatter. When `parents` is omitted on `open`, it automatically links to all current DAG tips (entries not yet referenced as a parent).
- **One ticket per edit action (5-state 3-role WoOT handoff)**:
  1. **Requester (`open` → `open`)**: Declare `root_cause`, `planned_edit`, and `predicted_outcome`.
  2. **Tool Wizard (`mark_executed` → `awaiting_verification`)**: Perform the edit and record `execution_summary`.
  3. **Verifier**: Independently inspect against `predicted_outcome`:
     - `keep` → `kept` (records `observed_outcome` and archives).
     - `request_revert` → `revert_requested` (records `observed_outcome` and required non-blank `failure_hypothesis`).
  4. **Tool Wizard (`mark_reverted` → `reverted`)**: Undo the change, record `revert_summary`, and archive.
  - Invalid transitions or mutations on terminal `kept` / `reverted` tickets fail with `ToolErrorCode::Conflict`. See [docs/woot-strategy.md](docs/woot-strategy.md).

---

## Repository Layout (`.droska/`)

| Directory | Tracked in git? | Purpose |
| --- | --- | --- |
| `.droska/tickets/` | Yes (protected) | SIM edit tickets and 3-role WoOT handoff records (`*.md`). |
| `.droska/mikado/` | Yes (protected) | Mikado prerequisite graph nodes and goal state (`*.md`). |
| `.droska/transcripts/` | Yes (protected) | Recorded agent conversation transcripts (`*.json`). |
| `.droska/wizards/` | Yes (workspace-editable) | Repository-defined Markdown Wizard tools (`*.md`), hot-reloaded into `ToolRegistry`. |
| `.droska/wizard_examples/` | No (gitignored) | Local wizard invocation examples and promotion catalogs (`index.json`, `catalog.json`). |
| `.droska/models/` | No (gitignored) | Local quantized Qwen4 model checkpoints. |

---

## Building, Testing, and Running

Ensure `~/.cargo/bin` (with `wasm32-unknown-unknown` target and `trunk`) is on `PATH`:

```bash
# Run native unit & integration tests (all 14 default-members crates; excludes droska-web)
cargo test

# Run droska-web UI unit tests (renders Leptos views via native tachys/ssr dev-dep)
cargo test -p droska-web

# Lint native and WASM targets
cargo clippy --all-targets -- -D warnings
cargo clippy -p droska-web --target wasm32-unknown-unknown --all-targets -- -D warnings

# Build the Leptos WASM bundle into crates/droska-web/dist
(cd crates/droska-web && trunk build --release)

# Build droska-infer with full optimizations (lto = "thin", codegen-units = 1, target-cpu=native)
cargo build --release -p droska-infer --bin droska-infer

# Build and run droska / app binaries with fast incremental rebuilds
# (lto = false, codegen-units = 16, incremental = true)
cargo run --profile release-fast -p droska-cli --bin droska -- serve
```

`droska` does not link `droska-infer` directly. For local Qwen4 inference it lazily spawns `droska-infer serve` over a Unix socket, resolving the binary from `exe_dir/droska-infer`, `exe_dir/../release/droska-infer`, `exe_dir/../../release/droska-infer`, or `PATH`. Running `./install.sh` builds `crates/droska-web/dist` (`trunk build --release`), installs `droska-infer` with full release optimizations, and installs `droska` with `--profile release-fast` into `~/.cargo/bin`.

---

## Strategy, Case Study, & Roadmap

- See [docs/color-scheme.md](docs/color-scheme.md) for the active **Twilight Darcula** UI color scheme and geometry tokens used by `droska-web`.
- See [docs/woot-strategy.md](docs/woot-strategy.md) for the official **Wizard of Oz Tooling (WoOT)** strategy and 3-role state machine.
- See [docs/sim-collaboration-case-study.md](docs/sim-collaboration-case-study.md) for a walkthrough of how human and agent collaborated via `droska`'s live SIM loop to build and refine the protocol while implementing the eye-icon hidden-files toggle.
- **Next milestones**:
  1. **Mikado** prerequisite graph integration alongside `.droska/tickets/`.
  2. **Edit actions** gated on open tickets.
  3. **Local inference & training** integrated directly with harness trajectories.
