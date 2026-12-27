# Wizard of Oz Tooling (WoOT) Strategy

**Wizard of Oz Tooling (WoOT)** is `droska`'s official strategy for designing, testing, and evolving tools before implementing them natively in Rust. Instead of writing complex deterministic tooling up front and hoping an agent can use it well, an agent (or human) acts *as* the tool behind the canonical SIM ticket boundary until the contract and ergonomics are proven.

---

## Why WoOT Exists in `droska`

- **Validate ergonomics before committing to code**: Running real tasks through a simulated tool immediately exposes missing fields, awkward schemas, and edge cases before investing in native Rust AST/diff/sandbox implementations.
- **Keep Requester and Verifier decoupled from implementation**: Because the handoff contract lives on the SIM ticket in `.droska/tickets/<id>.md`, graduating a Tool Wizard into a deterministic tool inside `droska-tools` requires zero changes to how the Requester plans edits or how the Verifier grades them.
- **Role-interchangeable data for small local models**: Every role in the loop can be played by a Human, a frontier Agent, a specialized Small Local Model, or a native Rust tool — and every handoff records structured supervision (`planned_edit`, `predicted_outcome`, `execution_summary`, `observed_outcome`, `failure_hypothesis`, `revert_summary`) into git history.

---

## The 3-Role Handoff Loop

```mermaid
stateDiagram-v2
    [*] --> open: Requester calls open
    open --> awaiting_verification: Tool Wizard calls mark_executed
    awaiting_verification --> kept: Verifier calls keep
    awaiting_verification --> revert_requested: Verifier calls request_revert
    revert_requested --> reverted: Tool Wizard calls mark_reverted
    kept --> [*]
    reverted --> [*]
```

### 1. Requester (Agent 1 or Human)
- **Action**: `open` via `POST /api/ticket` (`→ open`)
- **Inputs**: `root_cause`, `planned_edit`, `predicted_outcome` (plus optional `parents` / `model`; `parents` auto-links to all current DAG tips when omitted).
- **Boundary**: The Requester states *what* should change and *what outcome is predicted*, then yields. It never executes the edit directly or grades its own work.

### 2. Tool Wizard (Agent 2, Human, or later a Native Rust Tool)
- **Actions** (via `POST /api/ticket`):
  - `mark_executed` (`open → awaiting_verification`, records `executed_by`, `executed_at`, and `execution_summary`)
  - `mark_reverted` (`revert_requested → reverted`, records `reverted_by`, `closed_at`, and `revert_summary`)
- **Boundary**: The Tool Wizard performs the requested edit action (or reverts it when directed) and reports objectively what changed. It never decides whether the predicted outcome passed or failed.

### 3. Verifier (Agent 3 or Human)
- **Actions** (via `POST /api/ticket`):
  - `keep` (`awaiting_verification → kept`, records `verified_by`, `closed_at`, and `observed_outcome`)
  - `request_revert` (`awaiting_verification → revert_requested`, records `verified_by`, `revert_requested_at`, `observed_outcome`, and non-blank `failure_hypothesis`)
- **Boundary**: The Verifier checks the live repo/tests independently against `predicted_outcome`. If it passes, the ticket closes as `kept` and control returns to the Requester. If it diverges, the Verifier records objective observations plus a causal `failure_hypothesis`, sends the baton back to the Tool Wizard to undo the change, and waits for `mark_reverted` (`reverted`) before handing back to the Requester.

Invalid state transitions (for example calling `keep` on `open`, `mark_reverted` before `revert_requested`, or mutating terminal `kept`/`reverted` tickets) are rejected with `ToolErrorCode::Conflict`.

---

## Graduating a Tool Wizard to Native Rust

A WoOT-prototyped tool (defined as Markdown under `.droska/wizards/<name>.md`) is ready to graduate into `crates/droska-tools` when:
1. Its input/output contract stabilizes across real tasks without repeated schema changes.
2. Execution and revert behavior are deterministic and safely enforceable in Rust.
3. Its recorded promotion examples/catalogs under `.droska/wizard_examples/` and SIM trajectory archive under `.droska/tickets/` provide clear test cases (including failure cases captured under `reverted` tickets) for unit/integration tests in `droska-tools`.

Once graduated, `droska-tools` implements the exact same action and transition semantics behind `POST /api/tools/invoke`, leaving Requester, Verifier, and `.droska/tickets/` trajectory capture intact.

---

## Connection to Mikado & Training

- **Mikado integration**: When a Verifier triggers `request_revert` and records a `failure_hypothesis`, the reverted ticket becomes a concrete prerequisite signal for the Mikado dependency graph (`.droska/mikado/`) while keeping the repository clean.
- **Training & distillation**: Each completed `.droska/tickets/<id>.md` ticket forms an end-to-end training/evaluation record linking planning (Requester), tool execution/revert (Tool Wizard), and independent critique + diagnosis (Verifier).
