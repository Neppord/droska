# Case Study: Building and Dogfooding SIM via Human–Agent Collaboration

This document captures how we built `droska`'s Self-Improvement Memory (SIM) protocol and immediately tested it end-to-end on a real UI task — discovering a real schema flaw mid-flight, refining the protocol together, and completing the feature through strict TDD with one SIM ticket per edit action.

> **Note:** This historical walkthrough refers to `.sim/` as it existed on 2026-12-14. Ticket storage has since moved into `.droska/tickets/` alongside `.droska/mikado/`, `.droska/transcripts/`, `.droska/wizards/`, `.droska/wizard_examples/`, and `.droska/models/`.

---

## Goal

Validate `droska`'s SIM workflow by acting as a live agent against `POST http://127.0.0.1:3000/api/tools/invoke` (`actor: "agent"`) while executing a concrete UI change:

- Move the hidden-files toggle out of `.topbar` (next to the file path input) and into `.filter-bar` (next to `.filter-input`).
- Replace the `"Hidden"` text label with an inline eye SVG symbol (`eye_icon`).
- Follow strict TDD: add a failing unit test first (expecting red), then implement and style the change (turning green).

---

## How Human & Agent Collaborated

### 1. Co-designing the SIM protocol
- **Human direction**: Grounded the integration in Google's *Self-Improvement Memory* concept — requiring a SIM ticket before and after every edit action, stored as git-committable Markdown files with YAML frontmatter under `.sim/` that link `parents` like git commits, with strictly one SIM ticket per individual edit action.
- **Agent implementation**: Designed and built the cross-target wire types (`droska-protocol`), `.sim/<id>.md` DAG persistence and validation (`droska-tools`), HTTP dispatch (`droska-server`), and the `SIM` workbench tab (`droska-web`).

### 2. Live agent dogfooding & hitting an unexpected failure
The human asked the agent to act as a `droska` agent and add a failing unit test for the moved eye-icon toggle:

1. **Ticket 1 (`20261214T205910Z-ef1f6e`, `kept`)**: Added `any_spawner = "0.3"` to `crates/droska-web/Cargo.toml` so native unit tests could initialize a `CustomExecutor` and render Leptos views via `to_html()`.
2. **Ticket 2 (`20261214T205924Z-1ecdfe`, originally closed as `failed`, later migrated to `reverted`)**: Added `app::tests::hidden_files_toggle_is_eye_button_next_to_filter` in `crates/droska-web/src/app.rs`. Instead of failing on the placement assertions, `cargo test -p droska-web` panicked inside `tachys`:
   `You are rendering AnyAttribute to HTML without the ssr feature enabled.`
3. **Ticket 3 (`20261214T210100Z-5abdc9`, `kept`)**: Enabled `tachys = { version = "0.2", features = ["ssr"] }` exclusively under `[target.'cfg(not(target_arch = "wasm32"))'.dev-dependencies]` in `crates/droska-web/Cargo.toml`. Rendering `<App />` natively succeeded without touching WASM CSR builds, and the test now failed on the two expected assertions.

### 3. Human inspection sharpening the protocol in real time
Inspecting the archived `.sim/*.md` tickets directly revealed two gaps in our first SIM schema:
1. **Missing `failure_hypothesis`**: In Ticket 2, the empirical panic output (`Observed Outcome`) and the causal diagnosis *why* it failed had to be crammed into the same section.
2. **Ambiguous `failed` vs. `reverted` statuses**: Having both `failed` and `reverted` overlapped outcome and code disposition.

Together, we decided to collapse final SIM statuses strictly to **`kept | reverted`** (enforcing Mikado-style discipline: failed edits are reverted and require a non-blank `failure_hypothesis`, while `kept` tickets disallow `failure_hypothesis`), updated `droska-protocol`, `droska-tools`, `droska-server`, `droska-web`, and migrated `20261214T205924Z-1ecdfe.md` with its separate `## Failure Hypothesis` section.

### 4. Completing the clean TDD Red → Green cycle
After restarting `droska-server` with the updated binary:
1. **Ticket 4 (`20261214T211359Z-e50320`, `kept`)**: Re-added `app::tests::hidden_files_toggle_is_eye_button_next_to_filter` wrapped in `untrack` (silencing spurious native tracking warnings) and verified the clean expected red failure.
2. **Ticket 5 (`20261214T211706Z-a8011b`, `kept`)**: Removed `"Hidden"` from `.topbar`, added `eye_icon(visible: bool)` in `crates/droska-web/src/app.rs`, and placed the `.icon-toggle-btn` button inside `.filter-bar`. `cargo test -p droska-web` turned green (`1 passed; 0 failed`).
3. **Ticket 6 (`20261214T211733Z-d53c48`, `kept`)**: Updated `.filter-bar` and `.icon-toggle-btn` rules in `crates/droska-web/styles.css`, rebuilt the WASM bundle via `trunk build`, and verified the updated assets live on `http://127.0.0.1:3000/`.

---

## Feature Ticket DAG Summary

| Order | Ticket ID | Parents | Root Cause | Status | Action Summary |
| --- | --- | --- | --- | --- | --- |
| 1 | `20261214T205910Z-ef1f6e` | `[]` | `droska_web_unit_test_harness` | `kept` | Added `any_spawner` dev-dependency in `crates/droska-web/Cargo.toml`. |
| 2 | `20261214T205924Z-1ecdfe` | `ef1f6e` | `hidden_files_toggle_placement_and_icon` | `reverted` | Initial UI test panicked in `tachys`; recorded `Failure Hypothesis` for missing native `tachys/ssr`. |
| 3 | `20261214T210100Z-5abdc9` | `1ecdfe` | `droska_web_unit_test_harness` | `kept` | Added native-only `tachys = { features = ["ssr"] }` dev-dependency. |
| 4 | `20261214T211359Z-e50320` | `5abdc9` | `hidden_files_toggle_placement_and_icon` | `kept` | Retried failing UI test with `untrack`; verified clean expected red assertions. |
| 5 | `20261214T211706Z-a8011b` | `e50320` | `hidden_files_toggle_placement_and_icon` | `kept` | Moved toggle to `.filter-bar` with `eye_icon`; UI test passed (`1 passed; 0 failed`). |
| 6 | `20261214T211733Z-d53c48` | `a8011b` | `hidden_files_toggle_placement_and_icon` | `kept` | Styled `.filter-bar` + `.icon-toggle-btn` in `styles.css` and rebuilt WASM via `trunk build`. |

*(Tickets 7 and 8 subsequently documented this work in `README.md` and `docs/sim-collaboration-case-study.md` under `project_and_sim_documentation`.)*

---

## Why This Matters for `droska`

- **Transparent human–agent co-engineering**: Because humans and agents use the exact same `POST /api/tools/invoke` interface and inspect the same `.sim/` files in the web UI, design flaws in the tooling itself show up immediately during real work.
- **High-signal training & continual improvement data**: Reverted attempts are not silently lost in scrollback — each dead end preserves `Planned Edit`, `Predicted Outcome`, `Observed Outcome`, and `Failure Hypothesis` in a linked DAG committed to git history.
- **Clean bridge to Mikado & edit actions**: Enforcing `kept | reverted` with mandatory `failure_hypothesis` creates the exact prerequisite-discovery loop needed for the upcoming Mikado integration and gated edit actions.
