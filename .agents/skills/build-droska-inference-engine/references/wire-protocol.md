# Wire Protocol and Scheduling Contract

Any external backend (Track B) or alternate in-tree engine (Track A) plugs into `droska` and `scripts/eval_humaneval.py` via the newline-delimited JSON (NDJSON) TCP or Unix-socket server implemented in [serve.rs](../../../../crates/droska-infer/src/serve.rs).

## 1. CLI and Startup Handshake

`scripts/eval_humaneval.py` launches the binary placed next to `droska` over a host-side Unix domain socket (so task containers run with `--network=none`):

```bash
<bin_dir>/droska-infer serve \
  --model-dir <PATH> \
  --listen unix:<SOCKET_PATH> \
  --max-slots <N>
```

- Support both `HOST:PORT` (TCP; `127.0.0.1:0` allocates an ephemeral port) and `unix:PATH` (Unix domain socket; create parent dirs and unlink any stale file before binding).
- Once weights are loaded and the listener is bound, print **exactly one line** to stdout and flush immediately:
  ```text
  READY listen=<HOST:PORT|unix:PATH> max_slots=<N>
  ```
- Send human-readable startup/load diagnostics to **stderr** (redirected to `infer_server.log`).
- Set `TCP_NODELAY` on TCP client sockets.
- Each connection holds at most one stateful slot (acquired on first `start_turn`, released on `close` or EOF/disconnect).

## 2. Client Requests (`ClientRequest`, NDJSON)

Tagged with `"type"` in `snake_case`:

| `type` | Fields | Behavior |
|---|---|---|
| `"ping"` | *(none)* | Reply `{"type":"pong","max_slots":<N>}`. |
| `"start_turn"` | `system: string`, `user: string`, `tools: JSON[]`, `effort: "off"\|"low"\|"high"\|"xhigh"`, `max_tokens: usize`, `temperature: float\|null` | Reset slot cache, encode chat prompt + tool schemas, prefill, stream generation until stop/limit/error. |
| `"continue_tool_results"` | `outputs: string[]`, optional `call_ids?: (string\|null)[]` | Encode tool-result continuation suffix against existing slot KV/GDN/PLE state, prefill suffix, generate next turn. (`call_ids` is optional and used by `droska proxy` to preserve OpenAI `tool_call_id`s.) |
| `"continue_user"` | `message: string` | Encode user continuation suffix (e.g., parse/loop retry hint) against existing slot state, prefill suffix, generate next turn. |
| `"close"` | *(none)* | Release slot and close connection. |

## 3. Server Events (`ServerEvent`, NDJSON)

Tagged with `"type"` in `snake_case`:

```json
{"type":"pong","max_slots":32}
{"type":"chunk","text":"..."}
{"type":"progress","pp_tokens":256,"pp_ms":640.2,"tg_tokens":12,"tg_ms":3600.0,"queue_ms":1200.0,"draft_steps":4,"draft_proposed":16,"draft_accepted":11}
{"type":"done","parsed":{"reasoning_content":"...","content":"...","tool_calls":[{"id":null,"name":"...","arguments":{}}]},"stats":{"pp_tokens":1500,"pp_ms":3900.0,"tg_tokens":72,"tg_ms":20900.0,"queue_ms":4200.0,"draft_steps":10,"draft_proposed":37,"draft_accepted":32}}
{"type":"turn_error","kind":"malformed|aborted_loop|max_tokens","message":"...","stats":{...}}
{"type":"error","message":"..."}
```

- `chunk` streams valid UTF-8 incrementally (buffer partial multi-byte UTF-8 sequences before emitting).
- `progress` emits roughly every `1000 ms` (and on final prefill completion) so the Eval dashboard stays live; clients write it atomically to `DROSKA_STATS_FILE`.
- `parsed` (`ParsedAssistantResponse` in [tokenizer.rs](../../../../crates/droska-infer/src/tokenizer.rs)):
  - `reasoning_content: string | null`
  - `content: string | null`
  - `tool_calls: [{ id: string | null, name: string, arguments: object }]`
- `turn_error` is recoverable (the client keeps the slot open and may send `continue_user` to retry `malformed` or `aborted_loop`). `error` is fatal for the turn/request.

## 4. Sampling, PLD, and Scheduling Invariants

- **Official Qwen4 sampling defaults** ([generate.rs](../../../../crates/droska-infer/src/generate.rs)):
  - **Thinking (`low`/`high`/`xhigh`):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `abort_on_loop=true`.
  - **Non-thinking (`off`):** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`, `abort_on_loop=true`.
  - If client passes explicit `temperature <= 0.0`, switch to greedy (`temperature=0.0`).
- **4-gram Prompt Lookup Decoding (PLD):**
  - Default `PLD_NGRAM = 4`, `DEFAULT_PLD_DRAFT_TOKENS = 4`.
  - Only propose draft tokens that exist in `lm_head_vocab_size` (since draft verification compares local logits).
  - Verify speculatively using lossless rejection sampling against the target distribution (`verify_draft_token`) and roll back rejected KV/GDN/PLE state via checkpoint swap (`O(1)`).
  - Forward accepted/committed stop tokens through the stateful layers (`StopForward`) so subsequent `continue_tool_results` / `continue_user` turns see exact cache alignment.
- **Strict 1-PP-at-a-time scheduler:**
  - Maintain a FIFO `pp_queue` of slots in `Prefill`.
  - **If `pp_queue` is non-empty:** schedule **only** the head PP slot in a full `PREFILL_CHUNK` (e.g., `256` tokens on CPU; larger on GPU). Pause all other queued PPs and all TG slots immediately. This saturates compute with large `B` and keeps `n_out == 0` on intermediate chunks so the tail-skip optimization fires.
  - **If `pp_queue` is empty:** batch **all** runnable TG slots (`ReadyToSample`, `ReplayCommit`, `StopForward`) together in one forward pass.
- **Exact time accounting (`TurnStats`):**
  - Record `enqueued_at` before slot acquisition / command enqueue.
  - After every forward step (`step_ms`), add `step_ms` to:
    - `pp_ms` for the active PP slot,
    - `tg_ms` for every slot executed in the TG batch,
    - `queue_ms` for every runnable slot that stayed paused/queued during that step.
  - This guarantees reported `tg tok/s` reflects actual active decode speed rather than wall time inflated by another slot's prefill.
