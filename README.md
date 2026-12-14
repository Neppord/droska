# droska

**droska** is a local coding harness, inference engine, and training platform written in Rust. It is built around tight integration for small local models and one core invariant:

> **Humans should always be able to use the exact same tools an agent can use.**

Running human actions and agent actions through a single shared tool boundary makes every step transparent, makes intervention seamless without switching applications, and generates structured, high-signal trajectories for research and model training.

---

## Workspace Architecture

`droska` is an all-Rust Cargo workspace (edition 2024):

| Crate | Purpose |
| --- | --- |
| `crates/droska-protocol` | Cross-target wire types (`Actor`, `ToolCall`, `ToolRequest`, `ToolOutput`, `ToolResponse`, `ToolError`, `AppContext`, and SIM types) shared by native crates and WASM. |
| `crates/droska-tools` | Canonical Rust tool implementations (`droska_tools::invoke(actor, call)`): directory listing, bounded streaming file reading, and `.sim/*.md` ticket DAG storage. |
| `crates/droska-server` | Axum HTTP server (`127.0.0.1:3000`) exposing `GET /api/context`, `POST /api/tools/invoke`, and serving the compiled WASM frontend. |
| `crates/droska-web` | Leptos 0.8 CSR frontend compiled to `wasm32-unknown-unknown` via Trunk (`Files` browser/reader + `SIM` ticket workbench). |

---

## Shared Tool Boundary & Endpoints

- `GET /api/context` — returns `initial_dir` (server CWD) and optional `home_dir`.
- `POST /api/tools/invoke` — accepts `ToolRequest { actor: "human" | "agent", call: ... }` and dispatches directly into `droska_tools::invoke`:
  - `list_dir` — lists directories anywhere on the local filesystem (with `~` expansion, symlink handling, and `show_hidden` toggle).
  - `read_file` — probes for binary content and streams bounded 1-based line windows (`DEFAULT_MAX_LINES = 1000`, `MAX_OUTPUT_BYTES = 262144`).
  - `sim_open` / `sim_close` / `sim_get` / `sim_list` — manages git-committable Self-Improvement Memory tickets under `.sim/`.

Every interaction in the web UI calls `POST /api/tools/invoke` with `actor: "human"`.

---

## SIM Protocol (`.sim/*.md`)

Inspired by Google DeepMind / Google Cloud AI's *Self-Improvement Memory* work, `droska` records every edit attempt as an individual Markdown ticket under `<repo>/.sim/<YYYYMMDDTHHMMSSZ>-<6-hex>.md` so history commits cleanly into git without branch merge conflicts:

- **Git-commit-style parent DAG**: Each ticket stores `parents` in YAML frontmatter. When `parents` is omitted on `sim_open`, it automatically links to all current DAG tips (entries not yet referenced as a parent).
- **One ticket per edit action (before & after)**:
  1. **Before editing (`sim_open`)**: Declare `root_cause`, `planned_edit`, and `predicted_outcome`. Ticket starts as `status: open`.
  2. **After verifying (`sim_close`)**: Record `observed_outcome` and close with one of two final verdicts:
     - `kept` — change matched intent and remains in the repo (`failure_hypothesis` disallowed).
     - `reverted` — change failed or was undone; **requires** a non-blank `failure_hypothesis` explaining *why* it diverged from `predicted_outcome`.
  - Closed tickets are immutable (a second `sim_close` returns `ToolErrorCode::Conflict`).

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

## Case Study & Roadmap

- See [docs/sim-collaboration-case-study.md](docs/sim-collaboration-case-study.md) for a walkthrough of how human and agent collaborated via `droska`'s live SIM loop to build and refine the protocol while implementing the eye-icon hidden-files toggle.
- **Next milestones**:
  1. **Mikado** prerequisite graph integration alongside `.sim/`.
  2. **Edit actions** gated on open SIM tickets.
  3. **Local inference & training** integrated directly with harness trajectories.
