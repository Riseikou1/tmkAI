"use client";

import { FormEvent, useRef, useState } from "react";
import { api, Capabilities, Connection, Run, Settings } from "./api";

const modeLabels = {
  mock: "Mock mode",
  cloud: "Cloud · Bring your own key",
  local: "Local inference",
};

const capabilityLabels = {
  text: "Text generation",
  tools: "Tool calling",
  structured_outputs: "Structured output",
  vision: "Vision",
  streaming: "Streaming",
} as const;

function ModelCapabilities({ value }: { value: Capabilities | undefined }) {
  if (!value) return <p className="settings-help">Test the connection to inspect this model’s capabilities.</p>;
  return <dl className="capability-list">
    {Object.entries(capabilityLabels).map(([key, label]) => {
      const supported = value[key as keyof typeof capabilityLabels];
      const modelOnly = key === "vision" || key === "streaming";
      return <div key={key}><dt>{label}</dt><dd>{supported ? modelOnly ? "Model supports" : "Supported" : "Unavailable"}</dd></div>;
    })}
    {value.context_window !== null && <div><dt>Model context limit</dt><dd>{value.context_window.toLocaleString()} tokens</dd></div>}
  </dl>;
}

export function InferencePanel({ settings, onChange, onClose }: {
  settings: Settings;
  onChange: (settings: Settings) => void;
  onClose: () => void;
}) {
  const [providerId, setProvider] = useState(settings.provider);
  const [model, setModel] = useState(settings.model);
  const [endpoint, setEndpoint] = useState(settings.endpoint);
  const [clear, setClear] = useState(false);
  const [edited, setEdited] = useState(false);
  const [connection, setConnection] = useState<Connection | null>(settings.connection);
  const [models, setModels] = useState<string[]>(settings.connection.models);
  const [busy, setBusy] = useState<"save" | "check" | "discover" | null>(null);
  const [feedback, setFeedback] = useState("");
  const [failed, setFailed] = useState(false);
  const password = useRef<HTMLInputElement>(null);
  const provider = settings.providers.find(item => item.id === providerId)!;
  const choices = Array.from(new Set([...models, ...Object.keys(provider.models)]));
  const isLocal = provider.mode === "local";
  const active = providerId === settings.provider && model === settings.model && (!isLocal || endpoint === settings.endpoint);

  function invalidate() {
    setEdited(true);
    setConnection(null);
    setFeedback("");
  }

  async function apply(action: "save" | "check" | "discover") {
    if (busy) return;
    setBusy(action);
    setFeedback("");
    setFailed(false);
    const key = password.current?.value.trim();
    const body = {
      provider: providerId,
      model: model.trim(),
      ...(isLocal ? { endpoint: endpoint.trim() } : {}),
      ...(key && !clear ? { api_key: key } : {}),
      ...(clear ? { clear_session_key: true } : {}),
    };
    try {
      if (action === "save") {
        const saved = await api<Settings>("/settings", body);
        if (password.current) password.current.value = "";
        setClear(false);
        setEdited(false);
        setModel(saved.model);
        setEndpoint(saved.endpoint);
        setConnection(saved.connection);
        onChange(saved);
        setFeedback("Inference settings saved.");
      } else {
        const result = await api<Connection>(`/settings/${action}`, body);
        if (isLocal) setModels(result.models);
        setFailed(result.status !== "ready");
        if (action === "check") {
          setConnection(result);
          setFeedback(result.message ?? "Connection verified for this model.");
          if (active && !key && !clear) {
            onChange({ ...settings, capabilities: result.capabilities, connection: result });
          }
        } else {
          setFeedback(result.message ?? (result.models.length ? "Select an installed model." : "No local models found."));
        }
      }
    } catch (cause) {
      setFailed(true);
      setFeedback(cause instanceof Error ? cause.message : "Could not update inference settings.");
    } finally {
      setBusy(null);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void apply("save");
  }

  const capabilities = isLocal ? (connection?.status === "ready" ? connection.capabilities : undefined) : connection?.capabilities ?? provider.models[model] ?? {
    text: true, tools: false, structured_outputs: false, vision: false, streaming: false, context_window: null,
  };
  const state = connection?.status;
  const status = state === "ready" ? "Ready" : state === "unavailable" ? "Unavailable" :
    state === "missing_key" ? "API key required" : "Connection untested";
  return <section className="settings-panel" aria-label="Inference settings">
    <div className="settings-heading">
      <h2>Inference settings</h2>
      <button type="button" onClick={onClose} disabled={!!busy} aria-label="Close settings">×</button>
    </div>
    <form onSubmit={submit} autoComplete="off">
      <fieldset disabled={!!busy}>
        <label htmlFor="provider">Provider</label>
        <select id="provider" value={providerId} onChange={event => {
          const next = settings.providers.find(item => item.id === event.target.value)!;
          if (password.current) password.current.value = "";
          setProvider(next.id);
          setModel(next.selected_model);
          setModels([]);
          setClear(false);
          invalidate();
        }}>
          {settings.providers.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
        </select>
        <div className="inference-mode"><span>{modeLabels[provider.mode]}</span><span className={state === "unavailable" || state === "missing_key" ? "connection-error" : ""}><span className={`dot ${state === "ready" ? "connected" : ""}`} /> {status}</span></div>
        <div className="inference-mode">
          <label htmlFor="model">Model</label>
          {!isLocal && model !== provider.default_model && <button type="button" className="model-default"
            onClick={() => { setModel(provider.default_model); invalidate(); }}>
            Use default model
          </button>}
        </div>
        <input id="model" list="model-options" value={model} maxLength={150} required
          readOnly={provider.mode === "mock"} onChange={event => { setModel(event.target.value); invalidate(); }} />
        <datalist id="model-options">{choices.map(choice => <option key={choice} value={choice} />)}</datalist>
        {isLocal && <>
          <label htmlFor="endpoint">Ollama endpoint</label>
          <input id="endpoint" value={endpoint} maxLength={250} required onChange={event => {
            setEndpoint(event.target.value); setModels([]); invalidate();
          }} />
          <button className="inference-secondary" type="button" onClick={() => void apply("discover")} disabled={!model.trim() || !endpoint.trim()}>
            {busy === "discover" ? "Discovering…" : "Discover installed models"}
          </button>
          {!!models.length && <select aria-label="Installed Ollama models" value={models.includes(model) ? model : ""}
            onChange={event => { setModel(event.target.value); invalidate(); }}>
            <option value="" disabled>Choose an installed model</option>
            {models.map(item => <option value={item} key={item}>{item}</option>)}
          </select>}
        </>}
        {provider.mode === "cloud" && <>
          <label htmlFor="api-key">API key</label>
          <input key={provider.id} id="api-key" name="api-key" type="password" autoComplete="new-password"
            ref={password} maxLength={512} disabled={clear} onChange={invalidate}
            placeholder={provider.credential_source === "environment" ? "Configured in server environment" :
              provider.credential_source === "session" ? "Configured for this session" : "Enter your own key"} />
          {provider.credential_source === "session" && <label className="session-clear"><input type="checkbox" checked={clear}
            onChange={event => { setClear(event.target.checked); invalidate(); }} /> Clear the session key on save</label>}
          <p className="settings-help">Keys entered here stay in server memory until restart. Set a key in the server environment to keep it across restarts. Inference sends conversation context to {provider.label} and may incur charges.</p>
        </>}
        <div className="inference-actions">
          <button type="button" className="inference-secondary" onClick={() => void apply("check")}
            disabled={!model.trim() || (isLocal && !endpoint.trim())}>{busy === "check" ? "Testing…" : "Test connection"}</button>
          <button type="submit" className="inference-primary" disabled={!edited || !model.trim() || (isLocal && !endpoint.trim())}>
            {busy === "save" ? "Saving…" : "Save settings"}
          </button>
        </div>
      </fieldset>
    </form>
    {feedback && <p className={`inference-feedback ${failed ? "connection-error" : ""}`} role={failed ? "alert" : "status"}>{feedback}</p>}
    <details className="capability-details">
      <summary>Model capabilities</summary>
      <ModelCapabilities value={capabilities} />
    </details>
  </section>;
}

function metric(value: number | null, unit = "") {
  return value === null ? "—" : `${value.toLocaleString()}${unit}`;
}

export function ExecutionDetails({ run, settings }: { run: Run; settings: Settings | null }) {
  const provider = settings?.providers.find(item => item.id === run.provider)?.label ?? run.provider;
  return <details className="execution-details">
    <summary><span className="execution-model">{provider} · {run.model}</span><span>{run.status}</span></summary>
    <dl>
      <div><dt>Execution time</dt><dd>{metric(run.duration_ms, " ms")}</dd></div>
      <div><dt>Inference time</dt><dd>{metric(run.inference_latency_ms, " ms")}</dd></div>
      <div><dt>Input tokens</dt><dd>{metric(run.input_tokens)}</dd></div>
      <div><dt>Output tokens</dt><dd>{metric(run.output_tokens)}</dd></div>
      <div><dt>Model calls</dt><dd>{metric(run.model_calls)}</dd></div>
      <div><dt>Tool calls</dt><dd>{run.tool_calls}</dd></div>
      {run.error_code && <div><dt>Error</dt><dd>{run.error_code.replaceAll("_", " ")}</dd></div>}
    </dl>
    {run.requests.length > 0 && <ol className="model-requests" aria-label="Model requests">
      {run.requests.map(item => <li key={item.step}>
        <span>Request {item.step}{item.status === "running" ? " · Running" : ""}</span>
        <span>{metric(item.latency_ms, " ms")} · {metric(item.input_tokens)} in / {metric(item.output_tokens)} out{item.error_code ? ` · ${item.error_code.replaceAll("_", " ")}` : ""}</span>
      </li>)}
    </ol>}
  </details>;
}
