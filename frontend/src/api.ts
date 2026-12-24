import type { Health, MyData, ServerEvent } from "./types";

export async function openSession(): Promise<string> {
  const response = await fetch("/api/sessions", { method: "POST" });
  return (await response.json()).session_id as string;
}

export async function uploadFile(session: string, file: File): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`/api/sessions/${session}/files`, { method: "POST", body: form });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(detail || "The upload failed.");
  }
  return (await response.json()).file_id as string;
}

export async function stop(session: string): Promise<void> {
  await fetch(`/api/sessions/${session}/stop`, { method: "POST" });
}

export async function health(): Promise<Health> {
  const response = await fetch("/api/health");
  return (await response.json()) as Health;
}

/** The reply's data, or an error with the server's own message. */
async function checked(response: Response): Promise<unknown> {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = (body as { detail?: unknown }).detail;
    throw new Error(typeof detail === "string" ? detail : "Something went wrong.");
  }
  return body;
}

const post = (url: string, body: object) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export async function loadMyData(): Promise<MyData> {
  return (await checked(await fetch("/api/my-data"))) as MyData;
}

export async function forgetAnswer(key: string): Promise<void> {
  await checked(await post("/api/my-data/forget", { key }));
}

export async function deleteMyData(): Promise<void> {
  await checked(await post("/api/my-data/delete", { confirm: true }));
}

export function fileUrl(session: string, fileId: string): string {
  return `/api/files/${fileId}?session=${encodeURIComponent(session)}`;
}

/** Parse "event: x\ndata: {...}" blocks from a server-sent event stream. */
export function parseSse(buffer: string): { events: ServerEvent[]; rest: string } {
  const events: ServerEvent[] = [];
  const blocks = buffer.split(/\r?\n\r?\n/);
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let name = "";
    let data = "";
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (!name) continue;
    const payload = data ? (JSON.parse(data) as ServerEvent) : ({} as ServerEvent);
    events.push({ ...payload, type: name as ServerEvent["type"] });
  }
  return { events, rest };
}

/** Send a message and call `onEvent` for each event as it streams in. */
export async function sendMessage(
  session: string,
  text: string,
  fileId: string | null,
  onEvent: (event: ServerEvent) => void,
  newChat = false,
): Promise<void> {
  const response = await fetch(`/api/sessions/${session}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, file_id: fileId, new_chat: newChat }),
  });
  if (!response.ok) await checked(response); // throws with the server's own message
  if (!response.body) return;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSse(buffer);
    buffer = parsed.rest;
    parsed.events.forEach(onEvent);
  }
}
