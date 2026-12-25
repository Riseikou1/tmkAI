export interface Conversation { id: string; title: string; created_at: string; updated_at: string }
export interface Message { id: string; role: "user" | "assistant"; content: string; run_id: string; created_at: string }
export interface Tool { id: string; name: string; status: string; sequence: number; arguments: string; result: Record<string, unknown> | null }
export interface ModelRequest {
  step: number;
  status: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  error_code: string | null;
  finished_at: string | null;
}
export interface Run {
  id: string;
  status: string;
  provider: string;
  model: string;
  error_code: string | null;
  error_message: string | null;
  duration_ms: number | null;
  inference_latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  model_calls: number | null;
  tool_calls: number;
  tools: Tool[];
  requests: ModelRequest[];
}
export interface Detail { conversation: Conversation; messages: Message[]; runs: Run[] }
export interface Capabilities {
  text: boolean;
  tools: boolean;
  structured_outputs: boolean;
  vision: boolean;
  streaming: boolean;
  context_window: number | null;
}
export interface ProviderOption {
  id: string;
  label: string;
  mode: "mock" | "cloud" | "local";
  selected_model: string;
  default_model: string;
  models: Record<string, Capabilities>;
  credential_source: "session" | "environment" | null;
}
export interface Connection {
  status: "ready" | "missing_key" | "unavailable" | "unchecked";
  capabilities: Capabilities;
  message: string | null;
  error_code: string | null;
  models: string[];
}
export interface Settings {
  provider: string;
  model: string;
  endpoint: string;
  capabilities: Capabilities;
  connection: Connection;
  providers: ProviderOption[];
}

const base = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function api<T>(path: string, body?: object, idempotencyKey?: string): Promise<T> {
  const response = await fetch(base + "/api" + path, {
    cache: "no-store",
    ...(body !== undefined ? {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(idempotencyKey ? { "Idempotency-Key": idempotencyKey } : {}) },
      body: JSON.stringify(body),
    } : {}),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The request failed.");
  }
  return response.json();
}
