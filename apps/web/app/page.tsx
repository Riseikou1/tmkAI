"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api, Conversation, Detail, Settings, Tool } from "./api";
import { ExecutionDetails, InferencePanel } from "./inference";
import { Observability } from "./observability";
import { Task, TaskView, TaskWorkspace } from "./tasks";

type WorkspaceView = TaskView | "chat" | "observability";

const suggestions = [
  { icon: "◷", title: "Current time", prompt: "What time is it?" },
  { icon: "✳", title: "Quick calculation", prompt: "Calculate 24 * 7" },
  { icon: "≡", title: "Local notes", prompt: "Show my notes" },
];

function ToolActivity({ tool }: { tool: Tool }) {
  return <details className="tool">
    <summary><span className="tool-icon">⌘</span><span>{tool.name.replaceAll("_", " ")}</span>
      <span className={"tool-status " + tool.status}>{tool.status}</span><span className="chevron">⌄</span></summary>
    <div className="tool-data"><span>INPUT</span><pre>{formatArguments(tool.arguments)}</pre>
      <span>RESULT</span><pre>{tool.result ? JSON.stringify(tool.result, null, 2) : "Awaiting result"}</pre></div>
  </details>;
}

function formatArguments(value: string) {
  try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
}

function dateLabel(value: string) {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date(value));
}

export default function Workspace() {
  const [list, setList] = useState<Conversation[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [creating, setCreating] = useState(false);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [view, setView] = useState<WorkspaceView>("chat");
  const [selectedTask, setSelectedTask] = useState<string | null>(null);
  const [submittingTask, setSubmittingTask] = useState(false);
  const taskSubmission = useRef<{ objective: string; conversation: string | null; key: string } | null>(null);
  useEffect(() => {
    const previous = localStorage.getItem("tmkai-view");
    if (previous === "tasks" || previous === "approvals" || previous === "observability") setView(previous);
    setSelectedTask(localStorage.getItem("tmkai-task"));
  }, []);
  const active = useRef<string | null>(null);
  const detailRequest = useRef(0);
  const end = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);

  const refreshList = useCallback(async () => {
    const conversations = await api<Conversation[]>("/conversations");
    setList(conversations);
    return conversations;
  }, []);

  const initialize = useCallback(async () => {
    setLoading(true); setError("");
    try {
      const [conversations, config] = await Promise.all([refreshList(), api<Settings>("/settings")]);
      setSettings(config);
      const last = localStorage.getItem("tmkai-conversation");
      const id = conversations.find(c => c.id === last)?.id ?? conversations[0]?.id ?? null;
      active.current = id; setSelected(id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not connect to the local API.");
    } finally { setLoading(false); }
  }, [refreshList]);

  useEffect(() => { void initialize(); }, [initialize]);

  const refreshDetail = useCallback(async (id: string) => {
    const request = ++detailRequest.current;
    const value = await api<Detail>("/conversations/" + id);
    if (active.current === id && request === detailRequest.current) setDetail(value);
  }, []);

  useEffect(() => {
    if (!selected) return;
    setDetailLoading(true);
    let alive = true;
    refreshDetail(selected).catch(cause => {
      if (alive) setError(cause instanceof Error ? cause.message : "Could not load conversation.");
    }).finally(() => { if (alive) setDetailLoading(false); });
    return () => { alive = false; };
  }, [selected, refreshDetail]);

  const activeProvider = settings?.providers.find(item => item.id === settings.provider);
  const missingKey = settings?.connection.status === "missing_key";
  const running = !!detail?.runs.some(run => run.status === "running");
  useEffect(() => {
    if (!selected || !(pending || running)) return;
    let polling = false;
    const interval = window.setInterval(async () => {
      if (polling) return;
      polling = true;
      try { await refreshDetail(selected); } catch { /* Send result or next poll handles recovery. */ }
      finally { polling = false; }
    }, 650);
    return () => window.clearInterval(interval);
  }, [pending, running, selected, refreshDetail]);

  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [detail?.messages.length, pending]);

  function changeView(next: WorkspaceView) {
    setView(next); setSidebar(false);
    localStorage.setItem("tmkai-view", next);
  }

  function chooseTask(id: string | null) {
    setSelectedTask(id);
    if (id) localStorage.setItem("tmkai-task", id);
    else localStorage.removeItem("tmkai-task");
  }

  function openTask(id: string) {
    chooseTask(id); changeView("tasks");
  }

  async function submitTask() {
    const objective = draft.trim();
    if (!objective || submittingTask || !settings) return;
    const previous = taskSubmission.current;
    if (previous?.objective !== objective || previous.conversation !== selected) {
      taskSubmission.current = { objective, conversation: selected, key: crypto.randomUUID() };
    }
    setSubmittingTask(true); setError("");
    try {
      const task = await api<Task>("/tasks", { objective, conversation_id: selected }, taskSubmission.current?.key);
      taskSubmission.current = null;
      setDraft(current => current.trim() === objective ? "" : current);
      openTask(task.id);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not submit the task.");
    } finally { setSubmittingTask(false); }
  }

  function choose(id: string) {
    changeView("chat");
    if (id !== active.current) { active.current = id; setDetail(null); setSelected(id); }
    localStorage.setItem("tmkai-conversation", id);
    setSidebar(false); setError("");
  }

  async function createConversation() {
    const conversation = await api<Conversation>("/conversations", {});
    setList(previous => [conversation, ...previous]);
    choose(conversation.id);
    return conversation.id;
  }

  async function newConversation() {
    if (creating || pending) return;
    setCreating(true); setError("");
    try { await createConversation(); setDraft(""); composer.current?.focus(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Could not create conversation."); }
    finally { setCreating(false); }
  }

  async function send(event: FormEvent) {
    event.preventDefault();
    const content = draft.trim();
    if (!content || pending || running || creating || loading || missingKey) return;
    setPending(true); setError(""); setDraft("");
    let id = selected;
    try {
      if (!id) id = await createConversation();
      await api("/conversations/" + id + "/messages", { content });
      await Promise.all([refreshDetail(id), refreshList()]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not send message.");
      if (id) await refreshDetail(id).catch(() => {});
      setDraft(content);
    } finally { setPending(false); }
  }

  const busy = pending || running || creating;
  const empty = !detail?.messages.length && !detailLoading;
  return <div className="workspace">
    {sidebar && <button className="mobile-backdrop" aria-label="Close sidebar" onClick={() => setSidebar(false)} />}
    <aside className={"sidebar " + (sidebar ? "open" : "")}>
      <div className="brand"><span className="brand-mark">t<span>·</span></span><span>tmk<span className="brand-ai">AI</span></span></div>
      <button className="new-chat" disabled={pending || creating || loading || !settings} onClick={newConversation}><span>＋</span> New conversation</button>
      <nav className="workspace-nav" aria-label="Workspace">
        <button className={`history-item ${view === "tasks" ? "selected" : ""}`} aria-current={view === "tasks" ? "page" : undefined} onClick={() => changeView("tasks")}>Tasks</button>
        <button className={`history-item ${view === "approvals" ? "selected" : ""}`} aria-current={view === "approvals" ? "page" : undefined} onClick={() => changeView("approvals")}>Approval inbox</button>
        <button className={`history-item ${view === "observability" ? "selected" : ""}`} aria-current={view === "observability" ? "page" : undefined} onClick={() => changeView("observability")}>Observability</button>
      </nav>
      <div className="sidebar-title">CONVERSATIONS</div>
      <nav aria-label="Conversation history" className="history">
        {loading ? <p className="history-empty">Loading conversations…</p> : list.length ? list.map(item =>
          <button key={item.id} className={"history-item " + (view === "chat" && item.id === selected ? "selected" : "")}
            disabled={pending} onClick={() => choose(item.id)} aria-current={view === "chat" && item.id === selected ? "page" : undefined}>
            <span className="chat-icon">◫</span><span className="truncate">{item.title}</span></button>
        ) : <p className="history-empty">Your conversations will appear here.</p>}
      </nav>
      <div className="sidebar-footer">
        <button className="settings-button" aria-expanded={showSettings} onClick={() => { setShowSettings(!showSettings); setSidebar(false); }}>
          <span className="settings-icon">⚙</span><span><strong>Inference settings</strong><small>{settings ? settings.model : "Unavailable"}</small></span><span className="chevron">›</span>
        </button>
        <div className="profile"><span className="avatar">L</span><div><strong>Local workspace</strong><small>Single user · M4</small></div></div>
      </div>
    </aside>
    <main className="main">
      <header className="topbar">
        <div className="topbar-title"><button className="mobile-toggle" aria-label="Open sidebar" onClick={() => setSidebar(true)}>☰</button><span>{view === "chat" ? detail?.conversation.title || "Assistant" : "Agent workstation"}</span></div>
        <button className="provider-pill" onClick={() => setShowSettings(!showSettings)} aria-expanded={showSettings}>
          <span className={"dot " + (settings?.connection.status === "ready" ? "connected" : "")} />
          {activeProvider?.label ?? "API unavailable"}<span>⌄</span>
        </button>
      </header>
      {showSettings && (settings
        ? <InferencePanel settings={settings} onChange={setSettings} onClose={() => setShowSettings(false)} />
        : <section className="settings-panel" aria-label="Inference settings"><p>Connect the API to view inference settings.</p></section>)}
      {view === "observability" ? <Observability /> : view !== "chat" ? <TaskWorkspace view={view} selected={selectedTask} choose={chooseTask}
        openTask={openTask} openApprovals={() => changeView("approvals")} ready={!!settings} model={settings?.model} /> : <>
      <div className="conversation-scroll">
        {error && <div className="error-banner" role="alert"><span>{error}</span><button onClick={() => { if (!settings) void initialize(); else if (selected) void refreshDetail(selected).then(() => setError("")).catch(() => {}); else setError(""); }}>{settings ? "Refresh" : "Retry"}</button></div>}
        {loading || detailLoading ? <div className="loading-state" role="status"><span className="spinner" /> Loading workspace…</div> : empty ? <section className="empty-state">
          <div className="empty-symbol">t<span>·</span></div>
          <h1>How can I help?</h1><p>Your personal intelligence workspace.</p>
          <div className="suggestions">{suggestions.map(item => <button key={item.title} disabled={busy || !settings} onClick={() => { setDraft(item.prompt); composer.current?.focus(); }}><span className="suggestion-icon">{item.icon}</span><span>{item.title}</span><span className="suggestion-arrow">↗</span></button>)}</div>
          {settings?.provider === "mock" && <p className="mock-note">Mock inference is active. Try one of the supported requests.</p>}
        </section> : <div className="thread">
          {detail?.messages.map(message => {
            const run = detail.runs.find(r => r.id === message.run_id);
            return <article key={message.id} className={"message " + message.role}>
              <div className="message-meta"><span className={message.role === "assistant" ? "message-mark" : "user-mark"}>{message.role === "assistant" ? "t·" : "L"}</span><strong>{message.role === "assistant" ? "tmkAI" : "You"}</strong><time>{dateLabel(message.created_at)}</time></div>
              <div className="message-content">{message.content}</div>
              {run && (message.role === "assistant" || run.status !== "completed") &&
                <ExecutionDetails run={run} settings={settings} />}
              {message.role === "user" && run && <div className="run-activity">
                {run.tools.length > 0 && <div className="activity-label">TOOL ACTIVITY</div>}
                {run.tools.map(tool => <ToolActivity key={tool.id} tool={tool} />)}
                {run.status === "running" && <div className="run-label" role="status"><span className="spinner" /> Executing request</div>}
                {run.error_message && <div className="run-error" role="alert">{run.error_message}</div>}
              </div>}
            </article>;
          })}
          {pending && !running && <div className="run-label" role="status"><span className="spinner" /> Processing request</div>}
          <div ref={end} />
        </div>}
      </div>
      <footer className="composer-area">
        <form onSubmit={send} className="composer">
          <textarea ref={composer} aria-label="Message" placeholder="Message tmkAI…" value={draft} maxLength={12000} rows={2}
            onChange={event => setDraft(event.target.value)} onKeyDown={event => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); }
            }} disabled={loading || !settings} />
          <div className="composer-bottom"><span><span className="dot connected" /> {busy ? "Working…" : "Local workspace"}</span><div className="chat-submit"><button className="chat-task-submit" type="button"
            disabled={!draft.trim() || submittingTask || !settings} onClick={submitTask}>{submittingTask ? "Submitting…" : "Run as task"}</button><button type="submit" aria-label="Send message" disabled={!draft.trim() || busy || loading || !settings || missingKey}>↑</button></div></div>
        </form>
        <div className="composer-note">{missingKey ? <button onClick={() => setShowSettings(true)}>Set an API key to send messages</button> :
          activeProvider?.mode === "mock" ? "Mock mode · No external API calls" :
          activeProvider?.mode === "local" ? "Local inference · Ollama" :
          activeProvider?.mode === "cloud" ? `Cloud BYOK · ${activeProvider.label}` : "Local workspace"}</div>
      </footer>
      </>}
    </main>
  </div>;
}
