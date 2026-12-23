export interface Conversation { id: string; title: string; created_at: string; updated_at: string }
export interface Message { id: string; role: "user" | "assistant"; content: string; run_id: string; created_at: string }
export interface Tool { id: string; name: string; status: string; sequence: number; arguments: string; result: Record<string, unknown> | null }
export interface Run { id: string; status: string; provider: string; model: string; error_message: string | null; tools: Tool[] }
export interface Detail { conversation: Conversation; messages: Message[]; runs: Run[] }
export interface Settings { provider: string; model: string; capabilities: { tools: boolean; structured_outputs: boolean }; limits: { steps: number; tool_calls: number; deadline: number } }

const base = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export async function api<T>(path: string, body?: object): Promise<T> {
  const response = await fetch(base + "/api" + path, {
    cache: "no-store",
    ...(body !== undefined ? {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    } : {}),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The request failed.");
  }
  return response.json();
}
