# droska

**droska** is a local coding harness, inference engine, and training platform written in Rust. It is built around tight integration for small local models and one core invariant:

> **Humans should always be able to use the exact same tools an agent can use.**

Running human actions and agent actions through a single shared tool boundary makes every step transparent, makes intervention seamless without switching applications, and generates structured, high-signal trajectories for research and model training.

---

## Workspace Architecture

`droska` is an all-Rust Cargo workspace (edition 2024):

| Crate | Purpose |
| --- | --- |
| `crates/droska-protocol` | Cross-target wire types (`Actor`, `ToolCall`, `ToolRequest`, `ToolOutput`, `ToolResponse`, `ToolError`, `AppContext`, and ticket types) shared by native crates and WASM. |
| `crates/droska-tools` | Canonical Rust tool implementations (`droska_tools::invoke(actor, call)`): directory listing, bounded streaming file reading, and `.tickets/*.md` ticket DAG storage. |
| `crates/droska-server` | Axum HTTP server (`127.0.0.1:3000`) exposing `GET /api/context`, `POST /api/tools/invoke`, and serving the compiled WASM frontend. |
| `crates/droska-web` | Leptos 0.8 CSR frontend compiled to `wasm32-unknown-unknown` via Trunk (`Files` browser/reader + `Tickets` workbench). |

---

## Shared Tool Boundary & Endpoints

- `GET /api/context` — returns `initial_dir` (server CWD) and optional `home_dir`.
- `POST /api/tools/invoke` — accepts `ToolRequest { actor: "human" | "agent", call: ... }` and dispatches directly into `droska_tools::invoke`:
  - `list_dir` — lists directories anywhere on the local filesystem (with `~` expansion, symlink handling, and `show_hidden` toggle).
  - `read_file` — probes for binary content and streams bounded 1-based line windows (`DEFAULT_MAX_LINES = 1000`, `MAX_OUTPUT_BYTES = 262144`).
  - `ticket_open` / `ticket_mark_executed` / `ticket_keep` / `ticket_request_revert` / `ticket_mark_reverted` / `ticket_get` / `ticket_list` — manages git-committable Self-Improvement Memory tickets and the 3-role WoOT handoff under `.tickets/`.

Every interaction in the web UI calls `POST /api/tools/invoke` with `actor: "human"`.

---

## Ticket Protocol (`.tickets/*.md`, Self-Improvement Memory / SIM)

Inspired by Google DeepMind / Google Cloud AI's *Self-Improvement Memory* work, `droska` records every edit attempt as an individual Markdown ticket under `<repo>/.tickets/<YYYYMMDDTHHMMSSZ>-<6-hex>.md` so history commits cleanly into git without branch merge conflicts:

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

## Building, Testing, and Running

Ensure `~/.cargo/bin` (with `wasm32-unknown-unknown` target and `trunk`) is on `PATH`:

```bash
# Run native unit & integration tests (droska-protocol, droska-tools, droska-server)
cargo test

# Run droska-web UI unit tests (renders Leptos views via native tachys/ssr dev-dep)
cargo test -p droska-web

# Lint native and WASM targets
cargo clippy --all-targets -- -D warnings
cargo clippy -p droska-web --target wasm32-unknown-unknown --all-targets -- -D warnings

# Build the Leptos WASM bundle into crates/droska-web/dist
(cd crates/droska-web && trunk build)

# Start the server on http://127.0.0.1:3000
cargo run -p droska-server
```

---

## Strategy, Case Study, & Roadmap

- See [docs/woot-strategy.md](docs/woot-strategy.md) for the official **Wizard of Oz Tooling (WoOT)** strategy and 3-role state machine.
- See [docs/sim-collaboration-case-study.md](docs/sim-collaboration-case-study.md) for a walkthrough of how human and agent collaborated via `droska`'s live SIM loop to build and refine the protocol while implementing the eye-icon hidden-files toggle.
- **Next milestones**:
  1. **Mikado** prerequisite graph integration alongside `.tickets/`.
  2. **Edit actions** gated on open tickets.
  3. **Local inference & training** integrated directly with harness trajectories.
