import { type ExtensionAPI, isToolCallEventType } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

const DEFAULT_DROSKA_URL = process.env.DROSKA_URL ?? "http://127.0.0.1:3000";
const POLL_INTERVAL_MS = 1000;

interface DroskaState {
  baseUrl: string;
  enforceEventLoop: boolean;
}

async function fetchJson<T>(
  url: string,
  init?: RequestInit,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch(url, {
    ...init,
    signal,
    headers: {
      "content-type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from ${url}: ${text}`);
  }
  return JSON.parse(text) as T;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error("Aborted"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error("Aborted"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function postSim(
  baseUrl: string,
  role: "human" | "requester" | "woot_wizard" | "verifier",
  action: string,
  args: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<any> {
  const resp = await fetchJson<any>(
    `${baseUrl}/api/sim`,
    {
      method: "POST",
      body: JSON.stringify({ role, action: { action, args } }),
    },
    signal,
  );
  if (resp?.result?.status === "err") {
    const err = resp.result.error;
    throw new Error(`droska SIM error (${err?.code ?? "unknown"}): ${err?.message ?? JSON.stringify(err)}`);
  }
  return resp?.result?.output?.result ?? resp;
}

async function postMikado(
  baseUrl: string,
  role: "human" | "requester" | "woot_wizard" | "verifier",
  action: string,
  args: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<any> {
  const resp = await fetchJson<any>(
    `${baseUrl}/api/mikado`,
    {
      method: "POST",
      body: JSON.stringify({ role, action: { action, args } }),
    },
    signal,
  );
  if (resp?.result?.status === "err") {
    const err = resp.result.error;
    throw new Error(`droska Mikado error (${err?.code ?? "unknown"}): ${err?.message ?? JSON.stringify(err)}`);
  }
  return resp?.result?.output?.result ?? resp;
}

function formatTicketSummary(ticket: any): string {
  const lines = [
    `Ticket: ${ticket.id}`,
    `Status: ${ticket.status}`,
    `Subject: ${ticket.subject}`,
  ];
  if (ticket.tool_call) {
    lines.push(`Tool: ${ticket.tool_call.tool}(${JSON.stringify(ticket.tool_call.args)})`);
  }
  if (ticket.execution_summary) {
    lines.push(`Execution Summary:\n${ticket.execution_summary}`);
  }
  if (ticket.observed_outcome) {
    lines.push(`Observed Outcome:\n${ticket.observed_outcome}`);
  }
  if (ticket.failure_hypothesis) {
    lines.push(`Failure Hypothesis:\n${ticket.failure_hypothesis}`);
  }
  if (ticket.revert_summary) {
    lines.push(`Revert Summary:\n${ticket.revert_summary}`);
  }
  return lines.join("\n");
}

export default function droskaExtension(pi: ExtensionAPI) {
  const state: DroskaState = {
    baseUrl: DEFAULT_DROSKA_URL.replace(/\/+$/, ""),
    enforceEventLoop: false,
  };

  function updateStatus(ctx: { ui: { setStatus: (key: string, text: string | undefined) => void } }) {
    const mode = state.enforceEventLoop ? "enforced" : "connected";
    ctx.ui.setStatus("droska", `droska: ${mode} (${state.baseUrl})`);
  }

  pi.on("session_start", async (_event, ctx) => {
    try {
      await fetchJson(`${state.baseUrl}/api/context`);
      updateStatus(ctx);
      ctx.ui.notify(`Connected to droska at ${state.baseUrl}`, "info");
    } catch {
      ctx.ui.setStatus("droska", `droska: offline (${state.baseUrl})`);
    }
  });

  // When enforceEventLoop is enabled, block direct write/edit in Pi so all mutations
  // flow through droska's SIM + WoOT + Verifier event loop.
  pi.on("tool_call", async (event) => {
    if (!state.enforceEventLoop) return;
    if (isToolCallEventType("write", event) || isToolCallEventType("edit", event)) {
      return {
        block: true,
        reason:
          "Droska event-loop mode is active: do not edit files directly. " +
          "Use `droska_tools` to inspect available tools and `droska_sim_open` (or `droska_mikado_create_goal`) " +
          "so the edit is executed and verified through droska's SIM event loop.",
      };
    }
  });

  // --- Commands ---

  pi.registerCommand("droska-url", {
    description: "Show or set the droska-server URL (default: http://127.0.0.1:3000)",
    handler: async (args, ctx) => {
      const trimmed = args.trim();
      if (trimmed) {
        state.baseUrl = trimmed.replace(/\/+$/, "");
        updateStatus(ctx);
        ctx.ui.notify(`droska URL set to ${state.baseUrl}`, "info");
      } else {
        ctx.ui.notify(`droska URL: ${state.baseUrl}`, "info");
      }
    },
  });

  pi.registerCommand("droska-mode", {
    description: "Toggle droska event-loop enforcement (on|off) for Pi write/edit calls",
    handler: async (args, ctx) => {
      const arg = args.trim().toLowerCase();
      if (arg === "on" || arg === "true") {
        state.enforceEventLoop = true;
      } else if (arg === "off" || arg === "false") {
        state.enforceEventLoop = false;
      } else {
        state.enforceEventLoop = !state.enforceEventLoop;
      }
      updateStatus(ctx);
      ctx.ui.notify(
        `droska event-loop enforcement: ${state.enforceEventLoop ? "ON (direct edit/write blocked)" : "OFF"}`,
        "info",
      );
    },
  });

  pi.registerCommand("droska-status", {
    description: "Check droska-server health, SIM tickets, and Mikado loop state",
    handler: async (_args, ctx) => {
      try {
        const context = await fetchJson<{ initial_dir: string }>(`${state.baseUrl}/api/context`);
        const root = ctx.cwd || context.initial_dir;
        const simList = await postSim(state.baseUrl, "human", "list", { root });
        const mikadoList = await postMikado(state.baseUrl, "human", "list", { root });
        const tickets = simList?.tickets ?? [];
        const active = tickets.filter((t: any) => !["kept", "reverted"].includes(t.status));
        updateStatus(ctx);
        ctx.ui.notify(
          `droska OK (${root}) | SIM: ${active.length} active / ${tickets.length} total | Mikado: ${JSON.stringify(mikadoList?.engine_state ?? "idle")}`,
          "info",
        );
      } catch (err) {
        ctx.ui.notify(`droska unreachable at ${state.baseUrl}: ${(err as Error).message}`, "error");
      }
    },
  });

  // --- Tools ---

  pi.registerTool({
    name: "droska_tools",
    label: "Droska Tools",
    description:
      "List all tools registered in droska-server's ToolRegistry (Rust and Wizard tools) that can be invoked via droska_sim_open.",
    parameters: Type.Object({}),
    async execute(_toolCallId, _params, signal) {
      const catalog = await fetchJson<any>(`${state.baseUrl}/api/tools`, undefined, signal);
      return {
        content: [{ type: "text", text: JSON.stringify(catalog, null, 2) }],
        details: { catalog },
      };
    },
  });

  pi.registerTool({
    name: "droska_sim_open",
    label: "Droska SIM Open",
    description:
      "Open a SIM ticket in droska and let droska's autonomous event loop execute the attached tool_call, run the Verifier, and revert if verification fails.",
    parameters: Type.Object({
      subject: Type.String({ description: "Short title for the edit attempt" }),
      rationale: Type.String({ description: "Why this edit is needed" }),
      predicted_outcome: Type.String({
        description: "Concrete, verifiable outcome expected after the edit",
      }),
      tool: Type.Optional(
        Type.String({
          description: "Registered droska tool name to execute (from droska_tools)",
        }),
      ),
      args: Type.Optional(
        Type.Record(Type.String(), Type.Any(), {
          description: "JSON arguments for the droska tool",
        }),
      ),
      wait: Type.Optional(
        Type.Boolean({
          description:
            "Wait for droska's event loop to finish executing and verifying the ticket (default: true)",
        }),
      ),
      timeout_seconds: Type.Optional(
        Type.Number({
          description: "Maximum seconds to wait when wait=true (default: 300)",
        }),
      ),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const root = ctx.cwd;
      const tool_call = params.tool
        ? { tool: params.tool, args: params.args ?? {} }
        : null;

      let ticket = await postSim(
        state.baseUrl,
        "requester",
        "open",
        {
          root,
          subject: params.subject,
          rationale: params.rationale,
          tool_call,
          predicted_outcome: params.predicted_outcome,
          parents: null,
          model: "pi",
        },
        signal,
      );

      const shouldWait = params.wait ?? true;
      if (!shouldWait || !tool_call) {
        return {
          content: [{ type: "text", text: formatTicketSummary(ticket) }],
          details: { ticket },
        };
      }

      const deadline = Date.now() + (params.timeout_seconds ?? 300) * 1000;
      while (Date.now() < deadline) {
        await sleep(POLL_INTERVAL_MS, signal);

        const execStatus = await fetchJson<any>(
          `${state.baseUrl}/api/sim/executions/${encodeURIComponent(ticket.id)}`,
          undefined,
          signal,
        );
        ticket = await postSim(state.baseUrl, "human", "get", { root, id: ticket.id }, signal);

        onUpdate?.({
          content: [
            {
              type: "text",
              text: `Ticket ${ticket.id}: status=${ticket.status}, loop=${JSON.stringify(execStatus)}`,
            },
          ],
          details: { ticket, execStatus },
        });

        if (ticket.status === "kept" || ticket.status === "reverted") {
          return {
            content: [{ type: "text", text: formatTicketSummary(ticket) }],
            details: { ticket, execStatus },
          };
        }

        if (execStatus && typeof execStatus === "object" && "failed" in execStatus) {
          throw new Error(
            `droska event loop failed on ticket ${ticket.id}: ${JSON.stringify(execStatus.failed)}`,
          );
        }
      }

      return {
        content: [
          {
            type: "text",
            text: `Timed out waiting for ticket ${ticket.id}.\n\n${formatTicketSummary(ticket)}`,
          },
        ],
        details: { ticket, timedOut: true },
      };
    },
  });

  pi.registerTool({
    name: "droska_sim_list",
    label: "Droska SIM List",
    description: "List SIM tickets in the current repository via droska-server.",
    parameters: Type.Object({
      status: Type.Optional(
        Type.String({
          description:
            "Optional status filter: open | awaiting_verification | kept | revert_requested | reverted",
        }),
      ),
      query: Type.Optional(Type.String({ description: "Optional substring search" })),
    }),
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const out = await postSim(
        state.baseUrl,
        "human",
        "list",
        {
          root: ctx.cwd,
          status: params.status ?? null,
          subject: null,
          actor: null,
          query: params.query ?? null,
        },
        signal,
      );
      return {
        content: [{ type: "text", text: JSON.stringify(out, null, 2) }],
        details: { out },
      };
    },
  });

  pi.registerTool({
    name: "droska_mikado_create_goal",
    label: "Droska Mikado Goal",
    description:
      "Create a top-level Mikado goal in droska and optionally wait for droska's autonomous Requester/Wizard/Verifier event loop to complete it.",
    parameters: Type.Object({
      description: Type.String({ description: "Goal description for the Mikado graph" }),
      wait: Type.Optional(
        Type.Boolean({
          description: "Wait for droska's Mikado event loop to finish the goal (default: false)",
        }),
      ),
      timeout_seconds: Type.Optional(
        Type.Number({
          description: "Maximum seconds to wait when wait=true (default: 600)",
        }),
      ),
    }),
    async execute(_toolCallId, params, signal, onUpdate, ctx) {
      const root = ctx.cwd;
      let graph = await postMikado(
        state.baseUrl,
        "human",
        "create_goal",
        { root, description: params.description },
        signal,
      );

      if (!params.wait) {
        return {
          content: [{ type: "text", text: JSON.stringify(graph, null, 2) }],
          details: { graph },
        };
      }

      const goalId = graph.goal_id;
      const deadline = Date.now() + (params.timeout_seconds ?? 600) * 1000;
      while (Date.now() < deadline) {
        await sleep(POLL_INTERVAL_MS * 2, signal);

        const execStatus = await fetchJson<any>(
          `${state.baseUrl}/api/mikado/executions/${encodeURIComponent(goalId)}`,
          undefined,
          signal,
        );
        graph = await postMikado(state.baseUrl, "human", "get", { root, goal_id: goalId }, signal);

        onUpdate?.({
          content: [
            {
              type: "text",
              text: `Mikado goal ${goalId}: loop=${JSON.stringify(execStatus)}`,
            },
          ],
          details: { graph, execStatus },
        });

        const rootNode = (graph.nodes ?? []).find((n: any) => n.id === goalId);
        if (rootNode?.status === "done") {
          return {
            content: [{ type: "text", text: `Mikado goal ${goalId} completed.\n\n${JSON.stringify(graph, null, 2)}` }],
            details: { graph, execStatus },
          };
        }

        if (execStatus && typeof execStatus === "object" && "failed" in execStatus) {
          throw new Error(
            `droska Mikado loop failed on goal ${goalId}: ${JSON.stringify(execStatus.failed)}`,
          );
        }
      }

      return {
        content: [
          {
            type: "text",
            text: `Timed out waiting for Mikado goal ${goalId}.\n\n${JSON.stringify(graph, null, 2)}`,
          },
        ],
        details: { graph, timedOut: true },
      };
    },
  });

  pi.registerTool({
    name: "droska_mikado_status",
    label: "Droska Mikado Status",
    description: "List Mikado goals and current autonomous engine state in droska.",
    parameters: Type.Object({}),
    async execute(_toolCallId, _params, signal, _onUpdate, ctx) {
      const out = await postMikado(state.baseUrl, "human", "list", { root: ctx.cwd }, signal);
      return {
        content: [{ type: "text", text: JSON.stringify(out, null, 2) }],
        details: { out },
      };
    },
  });
}
