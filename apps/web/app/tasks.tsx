"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";

const states = ["pending", "planning", "queued", "running", "awaiting_approval", "paused", "blocked", "completed", "failed", "cancelled"] as const;
type Status = typeof states[number];
export type TaskView = "tasks" | "approvals";
type Control = "pause" | "resume" | "cancel" | "retry";
type Data = Record<string, unknown>;

export interface Task {
  id: string; title: string; objective: string; status: Status; requested_state: Status | null;
  provider: string; model: string; endpoint: string; credential_source: string;
  plan_version: number; completed_steps: number; total_steps: number | null;
  retry_of: string | null; conversation_id: string | null;
  active_ms: number; result: Data | null; error_code: string | null; retryable: boolean;
  created_at: string; started_at: string | null; completed_at: string | null;
}
interface Step {
  id: string; kind: string; tool: string | null; dependencies: string[];
  expected_output: string; arguments_json: string;
  bindings: { target: string; step: string; field: string | null }[];
}
interface Attempt {
  id: string; step_id: string; kind: string; number: number; status: string;
  inputs: Data; output: Data | null; error_code: string | null; latency_ms: number | null;
  input_tokens: number | null; output_tokens: number | null; inherited: boolean;
  created_at: string; finished_at: string | null;
}
interface Detail {
  task: Task; attempts: Attempt[];
  plan: { steps: Step[]; completion_criteria: string } | null;
}
interface TaskEvent { id: number; kind: string; data: Data; created_at: string }
interface Approval {
  id: string; task_id: string; step_id: string; tool: string; arguments: Data;
  plan_version: number; reason: string; expected_effect: string;
  status: "pending" | "approved" | "rejected" | "revoked";
  created_at: string; decided_at: string | null; consumed_at: string | null;
}

const PAGE = 25;
const EXAMPLE = "Read my notes, summarize the important information, and save the summary as a new note.";
const terminal = new Set(["completed", "failed", "cancelled"]);
const statesWithPause = new Set(["pending", "planning", "queued", "running", "awaiting_approval"]);
const blockedCredentials = new Set(["credential_missing", "provider_auth"]);

const label = (value: string) => value.replaceAll("_", " ");
const msg = (error: unknown) => error instanceof Error ? error.message : "The request failed.";
const displayTime = (value: string | null) => value ? new Date(value).toLocaleString() : "—";
const duration = (ms: number | null) => ms === null ? "—" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;

function usePoll(load: () => Promise<void>, onError: (value: string) => void) {
  useEffect(() => {
    let closed = false;
    let timer: number;
    async function refresh() {
      try {
        await load();
      } catch (error) {
        if (!closed) onError(msg(error));
      } finally {
        if (!closed) timer = window.setTimeout(refresh, 1400);
      }
    }
    void refresh();
    return () => { closed = true; window.clearTimeout(timer); };
  }, [load, onError]);
}

function Badge({ value }: { value: string }) {
  return <span className={`task-status task-status-${value}`}>{label(value)}</span>;
}

function Json({ value }: { value: unknown }) {
  return <pre className="task-json">{JSON.stringify(value, null, 2)}</pre>;
}

function Pager({ page, more, setPage }: { page: number; more: boolean; setPage: (value: number) => void }) {
  if (!page && !more) return null;
  return <div className="task-actions task-pager">
    <button className="inference-secondary" disabled={!page} onClick={() => setPage(page - 1)}>Previous</button>
    <button className="inference-secondary" disabled={!more} onClick={() => setPage(page + 1)}>Next</button>
  </div>;
}

function Controls({ task, busy, onAction }: { task: Task; busy: boolean; onAction: (v: Control) => void }) {
  if (task.requested_state) return <p className="task-muted" role="status">{task.requested_state === "paused" ? "Pause" : "Cancellation"} requested</p>;
  const actions: Control[] = [];
  if (statesWithPause.has(task.status)) actions.push("pause");
  if (task.status === "paused" || (task.status === "blocked" && blockedCredentials.has(task.error_code ?? ""))) actions.push("resume");
  if (!terminal.has(task.status)) actions.push("cancel");
  if (task.status === "failed" && task.retryable) actions.push("retry");
  return <div className="task-actions">
    {actions.map(action => <button key={action} disabled={busy} className="inference-secondary task-capitalize" onClick={() => onAction(action)}>{action}</button>)}
  </div>;
}

function Execution({ detail, events, loadMore }: { detail: Detail; events: TaskEvent[]; loadMore: (() => void) | null }) {
  const { task, plan, attempts } = detail;
  const model = attempts.filter(a => !a.inherited && (a.kind === "inference" || a.kind === "planning"));
  const tools = attempts.filter(a => !a.inherited && a.kind === "tool");
  const total = (key: "input_tokens" | "output_tokens") =>
    model.length && model.every(a => a[key] !== null) ? model.reduce((sum, a) => sum + (a[key] ?? 0), 0) : "—";
  return <>
    <section className="task-section">
      <h3>Execution</h3>
      <dl className="task-metrics">
        <div><dt>Provider and model</dt><dd>{task.provider} · {task.model}</dd></div>
        {task.endpoint && <div><dt>Endpoint</dt><dd>{task.endpoint}</dd></div>}
        <div><dt>Active budget used</dt><dd>{duration(task.active_ms)}</dd></div>
        {task.started_at && task.completed_at &&
          <div><dt>Elapsed execution</dt><dd>{duration(new Date(task.completed_at).getTime() - new Date(task.started_at).getTime())}</dd></div>}
        <div><dt>Model attempts</dt><dd>{model.length}</dd></div>
        <div><dt>Tool attempts</dt><dd>{tools.length}</dd></div>
        <div><dt>Input / output tokens</dt><dd>{total("input_tokens")} / {total("output_tokens")}</dd></div>
        <div><dt>Started</dt><dd>{displayTime(task.started_at)}</dd></div>
        {task.completed_at && <div><dt>Finished</dt><dd>{displayTime(task.completed_at)}</dd></div>}
      </dl>
    </section>
    {task.result && <section className="task-section"><h3>Final result</h3><Json value={task.result} /></section>}
    <section className="task-section">
      <h3>Plan {plan && <small>Version {task.plan_version}</small>}</h3>
      {plan ? <>
        <ol className="task-plan">
          {plan.steps.map(step => <li key={step.id}>
            <div><code>{step.id}</code><span>{step.tool ? label(step.tool) : label(step.kind)}</span></div>
            <p>{step.expected_output}</p>
            {!!step.dependencies.length && <p className="task-muted">Depends on {step.dependencies.join(", ")}</p>}
            <details><summary>Plan inputs</summary><Json value={{ arguments: JSON.parse(step.arguments_json), from_steps: step.bindings }} /></details>
          </li>)}
        </ol>
        <p className="task-muted">{plan.completion_criteria}</p>
      </> : <p className="task-muted">No validated plan yet.</p>}
    </section>
    <section className="task-section">
      <h3>Step attempts</h3>
      {attempts.length ? attempts.map(attempt => <details className="task-attempt" key={attempt.id}>
        <summary><span><code>{attempt.step_id === "$plan" ? "planning" : attempt.step_id}</code> · Attempt {attempt.number}{attempt.inherited && " · Reused checkpoint"}</span>
          <span>{duration(attempt.latency_ms)}</span><Badge value={attempt.status} /></summary>
        <p className="task-muted">{displayTime(attempt.created_at)}{attempt.error_code && ` · ${label(attempt.error_code)}`}</p>
        {(attempt.kind === "planning" || attempt.kind === "inference") &&
          <p className="task-muted">Input / output tokens {attempt.input_tokens ?? "—"} / {attempt.output_tokens ?? "—"}</p>}
        <h4>Input</h4><Json value={attempt.inputs} />
        {attempt.output && <><h4>Output</h4><Json value={attempt.output} /></>}
      </details>) : <p className="task-muted">No attempts recorded yet.</p>}
    </section>
    <section className="task-section">
      <h3>Event history</h3>
      {events.length ? <ol className="task-events">
        {events.map(event => <li key={event.id}><details>
          <summary><span className="task-capitalize">{label(event.kind)}</span> <time>{displayTime(event.created_at)}</time></summary>
          <Json value={event.data} />
        </details></li>)}
      </ol> : <p className="task-muted">No events loaded.</p>}
      {loadMore && <button className="inference-secondary" onClick={loadMore}>Show more events</button>}
    </section>
  </>;
}

function TaskList({ selected, choose, ready, model, openApprovals }: {
  selected: string | null; choose: (id: string | null) => void; ready: boolean; model: string | undefined;
  openApprovals: () => void;
}) {
  const [tasks, setTasks] = useState<Task[]>([]);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [events, setEvents] = useState<TaskEvent[]>([]);
  const [eventLimit, setEventLimit] = useState(40);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("");
  const [page, setPage] = useState(0);
  const [draft, setDraft] = useState("");
  const [newTask, showNewTask] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");
  const [connectionError, setConnectionError] = useState("");
  const selectedRef = useRef(selected);
  const request = useRef(0);
  const submission = useRef<{ objective: string; key: string } | null>(null);
  selectedRef.current = selected;

  const load = useCallback(async () => {
    const id = ++request.current;
    const search = new URLSearchParams({ q: query.trim(), limit: String(PAGE + 1), offset: String(page * PAGE) });
    if (status) search.set("status", status);
    const next = await api<Task[]>(`/tasks?${search}`);
    if (id !== request.current) return;
    setTasks(next); setLoaded(true); setConnectionError("");
    if (!selected || selectedRef.current !== selected) return;
    const history: TaskEvent[] = [];
    const current = await api<Detail>(`/tasks/${selected}`);
    while (history.length < eventLimit) {
      const limit = Math.min(200, eventLimit - history.length);
      const entries = await api<TaskEvent[]>(`/tasks/${selected}/events?limit=${limit}&after=${history.at(-1)?.id ?? 0}`);
      history.push(...entries);
      if (entries.length < limit) break;
    }
    if (id === request.current && selectedRef.current === selected) {
      setDetail(current); setEvents(history);
    }
  }, [query, page, status, selected, eventLimit]);
  usePoll(load, setConnectionError);

  function select(id: string | null) {
    setEventLimit(40);
    choose(id);
  }

  async function create(event: FormEvent) {
    event.preventDefault();
    const objective = draft.trim();
    if (!objective || busy) return;
    if (submission.current?.objective !== objective) submission.current = { objective, key: crypto.randomUUID() };
    setBusy(true); setError("");
    try {
      const task = await api<Task>("/tasks", { objective }, submission.current.key);
      submission.current = null;
      setDraft(""); showNewTask(false); setPage(0); setStatus(""); setQuery("");
      select(task.id);
    } catch (error) { setError(msg(error)); }
    finally { setBusy(false); }
  }

  async function act(action: Control) {
    if (busy || !selected) return;
    setBusy(true); setError("");
    try {
      const task = await api<Task>(`/tasks/${selected}/${action}`, {});
      if (task.id !== selected) select(task.id);
      else await load();
    } catch (error) { setError(msg(error)); }
    finally { setBusy(false); }
  }

  const visible = detail?.task.id === selected ? detail : null;
  return <div className="task-workspace">
    <header className="task-heading"><h1>Tasks</h1>
      <button className="inference-primary" disabled={!ready} onClick={() => showNewTask(!newTask)} aria-expanded={newTask}>{newTask ? "Close form" : "New task"}</button>
    </header>
    {(error || connectionError) && <div className="run-error task-error" role="alert">{error || connectionError}</div>}
    {newTask && <form className="task-form" onSubmit={create}>
      <label htmlFor="task-objective">Objective</label>
      <textarea id="task-objective" rows={3} maxLength={12000} value={draft} onChange={e => setDraft(e.target.value)} required />
      <div className="task-actions">
        {model === "mock-v1" && <button type="button" className="inference-secondary" onClick={() => setDraft(EXAMPLE)}>Try the notes workflow</button>}
        <button className="inference-primary" disabled={!draft.trim() || busy}>Submit task</button>
      </div>
      {model && <p className="task-muted">Submitted with {model}</p>}
    </form>}
    <div className={`task-columns ${selected ? "has-task-selection" : ""}`}>
      <section className="task-list" aria-label="Task history">
        <div className="task-filters">
          <input type="search" aria-label="Search tasks" placeholder="Search tasks" value={query} maxLength={200} onChange={e => { setQuery(e.target.value); setPage(0); }} />
          <select aria-label="Filter tasks by status" value={status} onChange={e => { setStatus(e.target.value); setPage(0); }}>
            <option value="">All statuses</option>{states.map(value => <option key={value} value={value}>{label(value)}</option>)}
          </select>
        </div>
        {tasks.slice(0, PAGE).map(task => <button className="task-row" type="button" key={task.id} onClick={() => select(task.id)} aria-current={selected === task.id ? "true" : undefined}>
          <strong>{task.title}</strong><Badge value={task.status} />
          <small>{task.total_steps === null ? "Plan pending" : `${task.completed_steps} of ${task.total_steps} steps`}</small>
        </button>)}
        {!tasks.length && <p className="task-muted task-placeholder">{!loaded ? "Loading tasks…" : query || status ? "No matching tasks." : "No tasks yet."}</p>}
        <Pager page={page} more={tasks.length > PAGE} setPage={setPage} />
      </section>
      <article className="task-detail" aria-label="Task detail">
        {selected && <button className="inference-secondary task-back" onClick={() => select(null)}>Back to tasks</button>}
        {visible ? <>
          <div className="task-detail-heading"><h2>{visible.task.title}</h2><Badge value={visible.task.status} /></div>
          <p className="task-objective">{visible.task.objective}</p>
          {visible.task.retry_of && <button className="task-link" onClick={() => select(visible.task.retry_of)}>View previous task</button>}
          {visible.task.total_steps !== null && <div className="task-progress"><progress value={visible.task.completed_steps} max={visible.task.total_steps} aria-label="Completed workflow steps" />
            <span>{visible.task.completed_steps} of {visible.task.total_steps} steps</span></div>}
          {visible.task.error_code && <p className="run-error">{label(visible.task.error_code)}</p>}
          {visible.task.status === "blocked" && blockedCredentials.has(visible.task.error_code ?? "") &&
            <p className="task-muted">Restore the {visible.task.provider} credential in Inference settings, then resume this task.</p>}
          {visible.task.status === "awaiting_approval" &&
            <button className="inference-primary" onClick={openApprovals}>Review pending approval</button>}
          <Controls task={visible.task} busy={busy} onAction={act} />
          <Execution detail={visible} events={events} loadMore={events.length === eventLimit ? () => setEventLimit(eventLimit + 40) : null} />
        </> : <p className="task-muted task-placeholder">{selected ? "Loading task details…" : "Select a task to view its plan and execution history."}</p>}
      </article>
    </div>
  </div>;
}

function ApprovalInbox({ openTask }: { openTask: (id: string) => void }) {
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [status, setStatus] = useState("pending");
  const [page, setPage] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [connectionError, setConnectionError] = useState("");
  const request = useRef(0);
  const load = useCallback(async () => {
    const id = ++request.current;
    const current = await api<Approval[]>(`/approvals?status=${status}&limit=${PAGE + 1}&offset=${page * PAGE}`);
    if (id === request.current) { setApprovals(current); setLoaded(true); setConnectionError(""); }
  }, [status, page]);
  usePoll(load, setConnectionError);

  async function decide(approval: Approval, decision: "approved" | "rejected") {
    if (busy) return;
    setBusy(approval.id); setError("");
    try {
      await api(`/tasks/${approval.task_id}/approvals/${approval.id}`, { decision });
      await load();
    } catch (cause) { setError(msg(cause)); }
    finally { setBusy(""); }
  }

  return <div className="task-workspace approval-workspace">
    <header className="task-heading"><h1>Approval inbox</h1>
      <select aria-label="Approval status" value={status} onChange={e => { setStatus(e.target.value); setPage(0); }}>
        {["pending", "approved", "rejected", "revoked"].map(value => <option value={value} key={value}>{label(value)}</option>)}
      </select>
    </header>
    {(error || connectionError) && <div className="run-error task-error" role="alert">{error || connectionError}</div>}
    {!approvals.length && <p className="task-muted task-placeholder">{loaded ? `No ${status} approvals.` : "Loading approvals…"}</p>}
    {approvals.slice(0, PAGE).map(approval => <article className="approval-card" key={approval.id}>
      <div className="task-detail-heading"><h2>{label(approval.tool)}</h2><Badge value={approval.status} /></div>
      <p>{approval.expected_effect}</p>
      <p className="task-muted">{approval.reason}</p>
      <p className="task-muted">Step <code>{approval.step_id}</code> · Plan {approval.plan_version} · {displayTime(approval.created_at)}</p>
      <h3>Exact arguments</h3><Json value={approval.arguments} />
      {!!approval.decided_at && <p className="task-muted">Decided {displayTime(approval.decided_at)}{approval.consumed_at && ` · Used ${displayTime(approval.consumed_at)}`}</p>}
      <div className="task-actions">
        <button className="inference-secondary" onClick={() => openTask(approval.task_id)}>View task</button>
        {approval.status === "pending" && <>
          <button className="inference-secondary" disabled={!!busy} onClick={() => decide(approval, "rejected")}>Reject action</button>
          <button className="inference-primary" disabled={!!busy} onClick={() => decide(approval, "approved")}>Approve action</button>
        </>}
      </div>
    </article>)}
    <Pager page={page} more={approvals.length > PAGE} setPage={setPage} />
  </div>;
}

export function TaskWorkspace({ view, selected, choose, openTask, openApprovals, ready, model }: {
  view: TaskView; selected: string | null; choose: (id: string | null) => void;
  openTask: (id: string) => void; openApprovals: () => void; ready: boolean; model?: string;
}) {
  return view === "tasks"
    ? <TaskList selected={selected} choose={choose} ready={ready} model={model} openApprovals={openApprovals} />
    : <ApprovalInbox openTask={openTask} />;
}
