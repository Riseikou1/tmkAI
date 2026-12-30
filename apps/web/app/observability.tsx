"use client";

import { useEffect, useState } from "react";
import { api } from "./api";

type RunKind = "chat" | "workflow";
type Metrics = Record<string, number | null>;

interface RunHeader {
  trace_id: string;
  run_id: string;
  kind: RunKind;
  provider: string;
  model: string;
  status: string;
  error_code: string | null;
  started_at: string;
  finished_at: string | null;
  duration_ms: number | null;
}

interface Span {
  span_id: string;
  parent_id: string;
  kind: string;
  name: string;
  started_at: string;
  status: string | null;
  error_code: string | null;
  latency_ms: number | null;
  retry_delay_ms: number | null;
  validation_code: string | null;
  approval_id: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: string | null;
  step_id: string | null;
  attempt: number | null;
  inherited: boolean;
}

interface Trace extends RunHeader {
  version: number;
  root_span_id: string;
  spans: Span[];
  model_calls: number;
  tool_calls: number;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: string | null;
}

interface Experiment {
  provider: string;
  model: string;
  application_version: string;
  planner_prompt_version: string;
  response_source: string;
  runtime: Record<string, unknown>;
}

interface ReportSummary {
  id: string;
  created_at: string;
  suite: string;
  case_count: number;
  experiment: Experiment;
  metrics: Metrics;
}

interface CaseResult {
  id: string;
  category: string;
  status: string;
  error_code: string | null;
  task_success: boolean;
  execution_success: boolean;
  latency_ms: number | null;
  checks: Record<string, boolean>;
}

interface Report {
  metrics: Metrics;
  experiment: Experiment;
  results: CaseResult[];
}

interface Change { metric: string; baseline: number | null; candidate: number | null; delta: number | null; threshold: number | null; regression: boolean }
interface Comparison { changes: Change[]; regressed: boolean }

const PAGE_SIZE = 25;
const label = (value: string) => value.replaceAll("_", " ");
const stamp = (value: string) => new Date(value).toLocaleString();
const errorText = (value: unknown) => value instanceof Error ? value.message : "The request failed.";

function measurement(value: number | string | null, suffix = "") {
  return value === null ? "—" : String(value) + suffix;
}

function metric(value: number | null, name: string) {
  if (value === null) return "—";
  if (name.endsWith("_rate") || name === "tool_call_correctness") return (value * 100).toFixed(1) + "%";
  return value.toLocaleString(undefined, { maximumFractionDigits: name.endsWith("_usd") ? 10 : 2 });
}

function MetricGrid({ values }: { values: [string, string][] }) {
  return <dl className="task-metrics observation-metrics">
    {values.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
  </dl>;
}

function TraceDetail({ trace }: { trace: Trace }) {
  const [onlyProblems, setOnlyProblems] = useState(false);
  const visible = trace.spans.filter(span => !onlyProblems || span.error_code || /retry|recover/.test(span.name));
  return <>
    <div className="observation-detail-title">
      <div><h2>{trace.kind === "chat" ? "Chat execution" : "Durable workflow"}</h2>
        <p>{trace.provider} · {trace.model}</p></div>
      <span className={"observation-status " + trace.status}>{label(trace.status)}</span>
    </div>
    {trace.error_code && <p className="observation-code">{label(trace.error_code)}</p>}
    <MetricGrid values={[
      ["Requests", `${trace.model_calls} model · ${trace.tool_calls} tool`],
      ["Input / output tokens", `${measurement(trace.input_tokens)} / ${measurement(trace.output_tokens)}`],
      ["Wall time", measurement(trace.duration_ms, " ms")],
      ["Estimated USD", measurement(trace.estimated_cost_usd)],
    ]}/>
    <details className="observation-identifiers">
      <summary>Identifiers and timestamps</summary>
      <MetricGrid values={[
        ["Trace ID", trace.trace_id], ["Run ID", trace.run_id], ["Contract version", String(trace.version)],
        ["Started", stamp(trace.started_at)], ["Finished", trace.finished_at ? stamp(trace.finished_at) : "—"],
      ]}/>
    </details>
    <div className="observation-section-title"><h3>Timeline</h3>
      <label><input type="checkbox" checked={onlyProblems} onChange={event => setOnlyProblems(event.target.checked)}/> Retries and errors</label>
    </div>
    {visible.length === 0 && <p className="task-placeholder">{onlyProblems ? "No retries or errors in this trace." : "No execution spans recorded."}</p>}
    <ol className="observation-timeline">
      {visible.map(span => <li key={span.span_id} id={span.span_id} className={span.parent_id === trace.root_span_id ? "" : "observation-child"}>
        <details>
          <summary>
            <span className="observation-span-kind">{span.kind}</span>
            <strong>{label(span.name)}</strong>
            {span.step_id && <span>{span.step_id}</span>}
            {span.error_code && <span className="observation-code">{label(span.error_code)}</span>}
            <time dateTime={span.started_at}>{new Date(span.started_at).toLocaleTimeString()}</time>
          </summary>
          <dl className="task-metrics observation-metrics">
            <div><dt>Status</dt><dd>{span.status ? label(span.status) : "—"}{span.inherited && " · inherited"}</dd></div>
            <div><dt>{span.retry_delay_ms !== null ? "Backoff" : "Latency"}</dt><dd>{measurement(span.retry_delay_ms ?? span.latency_ms, " ms")}</dd></div>
            {span.validation_code && <div><dt>Validation</dt><dd>{label(span.validation_code)}</dd></div>}
            {span.approval_id && <div><dt>Approval ID</dt><dd>{span.approval_id}</dd></div>}
            {span.kind === "model" && <>
              <div><dt>Input / output tokens</dt><dd>{measurement(span.input_tokens)} / {measurement(span.output_tokens)}</dd></div>
              <div><dt>Estimated USD</dt><dd>{measurement(span.estimated_cost_usd)}</dd></div>
            </>}
            <div><dt>Parent</dt><dd>{span.parent_id === trace.root_span_id ? "Run" : <a className="task-link" href={`#${span.parent_id}`} onClick={() => setOnlyProblems(false)}>{span.parent_id}</a>}</dd></div>
          </dl>
        </details>
      </li>)}
    </ol>
  </>;
}

function RunHistory({ revision }: { revision: number }) {
  const [kind, setKind] = useState<RunKind | "">("");
  const [runs, setRuns] = useState<RunHeader[]>([]);
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<RunHeader | null>(null);
  const [trace, setTrace] = useState<Trace | null>(null);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState("");
  const [traceError, setTraceError] = useState("");
  const [inspecting, setInspecting] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true); setListError("");
    void api<RunHeader[]>(`/observability/runs?limit=${PAGE_SIZE}&offset=${offset}${kind ? `&kind=${kind}` : ""}`)
      .then(value => { if (active) setRuns(value); })
      .catch(cause => { if (active) setListError(errorText(cause)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [kind, offset, revision]);

  useEffect(() => {
    if (!selected) return;
    let active = true;
    setTraceError("");
    void api<Trace>(`/observability/runs/${selected.kind}/${selected.run_id}`)
      .then(value => { if (active) setTrace(value); })
      .catch(cause => { if (active) setTraceError(errorText(cause)); });
    return () => { active = false; };
  }, [selected, revision]);

  return <div className={`task-columns${inspecting ? " has-task-selection" : ""}`}>
    <section className="task-list" aria-label="Execution history">
      <div className="observation-section-title"><h2>Execution history</h2>
        <select aria-label="Execution type" value={kind} onChange={event => {
          setKind(event.target.value as RunKind | ""); setOffset(0);
        }}><option value="">All runs</option><option value="chat">Chat</option><option value="workflow">Workflows</option></select>
      </div>
      {listError && <p className="error-banner" role="alert">{listError}</p>}
      {loading ? <p role="status">Loading runs…</p> : runs.length === 0 && !listError && <p>No persisted executions yet.</p>}
      {runs.map(run => <button key={run.kind + run.run_id}
        className={`observation-row${selected?.run_id === run.run_id ? " selected" : ""}`}
        onClick={() => { setSelected(run); setInspecting(true); }}
        aria-pressed={selected?.run_id === run.run_id}>
        <span><strong>{run.kind === "chat" ? "Chat" : "Workflow"} · {run.model}</strong><small>{stamp(run.started_at)}</small></span>
        <span className={"observation-status " + run.status}>{label(run.status)}</span>
      </button>)}
      {(offset > 0 || runs.length === PAGE_SIZE) && <div className="task-actions task-pager">
        <button className="secondary" disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>Previous</button>
        <button className="secondary" disabled={runs.length < PAGE_SIZE || loading} onClick={() => setOffset(offset + PAGE_SIZE)}>Next</button>
      </div>}
    </section>
    <section className="task-detail" aria-label="Trace inspection">
      <button className="secondary task-back" onClick={() => setInspecting(false)}>Back to runs</button>
      {traceError ? <p className="error-banner" role="alert">{traceError}</p>
        : trace && trace.run_id === selected?.run_id ? <TraceDetail key={trace.run_id} trace={trace}/>
        : <p className="task-placeholder" role="status">{selected ? "Loading trace…" : "Select an execution to inspect its trace."}</p>}
    </section>
  </div>;
}

function ExperimentName({ experiment }: { experiment: Experiment }) {
  return <>{experiment.provider} · {experiment.model} · {label(experiment.response_source)}</>;
}

function EvaluationHistory({ revision }: { revision: number }) {
  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [selected, setSelected] = useState("");
  const [report, setReport] = useState<Report | null>(null);
  const [baseline, setBaseline] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [historyError, setHistoryError] = useState("");
  const [detailError, setDetailError] = useState("");
  const [compareError, setCompareError] = useState("");
  const [loading, setLoading] = useState(true);
  const [inspecting, setInspecting] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true); setHistoryError("");
    void api<ReportSummary[]>("/observability/evaluations").then(value => { if (active) setReports(value); })
      .catch(cause => { if (active) setHistoryError(errorText(cause)); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [revision]);

  useEffect(() => {
    if (!selected) return;
    let active = true;
    setReport(null); setDetailError("");
    void api<Report>(`/observability/evaluations/${selected}`).then(value => { if (active) setReport(value); })
      .catch(cause => { if (active) setDetailError(errorText(cause)); });
    return () => { active = false; };
  }, [selected, revision]);

  useEffect(() => {
    setComparison(null); setCompareError("");
    if (!baseline || !selected || baseline === selected) return;
    let active = true;
    void api<Comparison>(`/observability/evaluations/compare?baseline=${baseline}&candidate=${selected}`)
      .then(value => { if (active) setComparison(value); })
      .catch(cause => { if (active) setCompareError(errorText(cause)); });
    return () => { active = false; };
  }, [baseline, selected, revision]);

  return <div className={`task-columns${inspecting ? " has-task-selection" : ""}`}>
    <section className="task-list" aria-label="Evaluation reports">
      <div className="observation-section-title"><h2>Evaluation reports</h2></div>
      {historyError && <p className="error-banner" role="alert">{historyError}</p>}
      {loading ? <p role="status">Loading reports…</p> : reports.length === 0 && !historyError && <p>No evaluation reports have been published.</p>}
      {reports.map(item => <button key={item.id} aria-pressed={item.id === selected}
        className={`observation-row${item.id === selected ? " selected" : ""}`}
        onClick={() => {
          setSelected(item.id); setInspecting(true);
          if (item.id === baseline) setBaseline("");
        }}>
        <span><strong><ExperimentName experiment={item.experiment}/></strong>
          <small>{stamp(item.created_at)} · {item.case_count} cases</small></span>
      </button>)}
    </section>
    <section className="task-detail" aria-label="Evaluation details">
      <button className="secondary task-back" onClick={() => setInspecting(false)}>Back to reports</button>
      {detailError ? <p className="error-banner" role="alert">{detailError}</p> : !report
        ? <p className="task-placeholder" role="status">{selected ? "Loading evaluation…" : "Select a report to view results."}</p>
        : <>
          <div className="observation-detail-title"><div><h2><ExperimentName experiment={report.experiment}/></h2>
            <p>App {report.experiment.application_version} · Planner {report.experiment.planner_prompt_version}</p></div></div>
          <MetricGrid values={Object.entries(report.metrics).map(([key, value]) => [label(key), metric(value, key)])}/>
          <details className="observation-identifiers"><summary>Runtime configuration</summary>
            <pre className="task-json">{JSON.stringify(report.experiment.runtime, null, 2)}</pre>
          </details>
          <div className="observation-section-title"><h3>Experiment comparison</h3></div>
          <div className="observation-baseline">
            <label htmlFor="observation-baseline">Baseline</label>
            <select id="observation-baseline" value={baseline} onChange={event => setBaseline(event.target.value)}>
              <option value="">Select an evaluation</option>
              {reports.filter(item => item.id !== selected).map(item =>
                <option key={item.id} value={item.id}>{item.experiment.model} · {stamp(item.created_at)}</option>)}
            </select>
          </div>
          {compareError && <p className="error-banner" role="alert">{compareError}</p>}
          {comparison && <div className="observation-table">
            <p role="status">{comparison.regressed ? "Regression threshold exceeded" : "Within configured thresholds"}</p>
            <table><caption className="sr-only">Baseline and candidate metrics</caption><thead><tr>
              <th scope="col">Metric</th><th scope="col">Baseline</th><th scope="col">Candidate</th><th scope="col">Change</th>
            </tr></thead><tbody>{comparison.changes.map(change => <tr key={change.metric}>
              <th scope="row">{label(change.metric)}</th>
              <td>{metric(change.baseline, change.metric)}</td><td>{metric(change.candidate, change.metric)}</td>
              <td className={change.regression ? "observation-code" : ""}>{metric(change.delta, change.metric)}{change.regression && " · regression"}</td>
            </tr>)}</tbody></table>
          </div>}
          <div className="observation-section-title"><h3>Case results</h3></div>
          {report.results.map(result => <details className="task-attempt" key={result.id}>
            <summary><strong>{result.id}</strong> <span>· {label(result.status)} · {result.task_success ? "objective met" : "objective unmet"}</span></summary>
            <p>{result.category} · {measurement(result.latency_ms, " ms")}{result.error_code && ` · ${label(result.error_code)}`}</p>
            <ul>{Object.entries(result.checks).map(([check, passed]) =>
              <li key={check}>{label(check)} · {passed ? "passed" : "failed"}</li>)}</ul>
          </details>)}
        </>}
    </section>
  </div>;
}

export function Observability() {
  const [tab, setTab] = useState<"runs" | "evaluations">("runs");
  const [revision, setRevision] = useState(0);
  return <section className="task-workspace observation-workspace" aria-label="Observability">
    <header className="observation-header"><h1>Observability</h1>
      <button className="secondary" onClick={() => setRevision(value => value + 1)}>Refresh</button>
    </header>
    <nav className="observation-nav" aria-label="Observability views">
      <button aria-pressed={tab === "runs"} onClick={() => setTab("runs")}>Executions</button>
      <button aria-pressed={tab === "evaluations"} onClick={() => setTab("evaluations")}>Evaluations</button>
    </nav>
    {tab === "runs" ? <RunHistory revision={revision}/> : <EvaluationHistory revision={revision}/>}
  </section>;
}
