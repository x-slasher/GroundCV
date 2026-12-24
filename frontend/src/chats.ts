// Saved chats (docs/stages/STAGE-14.md): kept by the GroundCV server on this computer.
import type { ProposedLine, ResultsView } from "./types";

export type Rating = "" | "good" | "wrong";

export interface ChatInfo {
  id: string;
  title: string;
  created: string;
  updated: string;
}

export interface ChatList {
  saving: boolean;
  live: string | null; // the chat of the current job; the others can only be read
  running: boolean;
  chats: ChatInfo[];
}

export interface SavedMessage {
  id: number;
  role: "user" | "assistant" | "file" | "preview" | "quick_replies";
  kind: string;
  text: string;
  data: ({ files?: string[]; file_id?: string; name?: string; options?: string[]; items?: unknown[] } & Record<string, unknown>) | null;
  rating: Rating;
  better: string;
}

export interface SavedChat {
  messages: SavedMessage[];
  post: string; // the job post, "" when the chat had none
}

/** One message as the page shows it. */
export interface Message {
  id: number;
  role: "user" | "assistant" | "progress";
  text: string;
  kind?: string;
  view?: ResultsView;
  items?: ProposedLine[];
  file?: { url: string; name: string; preview?: boolean };
  steps?: string[];
  done?: boolean;
  startedAt?: number;
  savedId?: number; // set when the reply is saved, so it can be marked
  rating?: Rating;
  better?: string;
}

async function ask<T>(url: string, body?: object): Promise<T> {
  const response = await fetch(
    url,
    body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  const got = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof got.detail === "string" ? got.detail : "Something went wrong.");
  return got as T;
}

export const listChats = (search = "") => ask<ChatList>(`/api/chats?q=${encodeURIComponent(search)}`);
export const readChat = (id: string) => ask<SavedChat>(`/api/chats/${id}`);
export const renameChat = (id: string, title: string) => ask(`/api/chats/${id}/rename`, { title });
export const deleteChat = (id: string) => ask(`/api/chats/${id}/delete`, { confirm: true });
export const checkReply = (id: number, rating: Rating, better = "") => ask(`/api/messages/${id}/check`, { rating, better });
export const setSaving = (on: boolean) => ask("/api/saving", { on });

/** Saved messages as page messages, and the quick replies when they came last. */
export function restore(chat: string, { messages: saved }: SavedChat, nextId: () => number): { messages: Message[]; options: string[] } {
  const messages: Message[] = [];
  let options: string[] = [];
  for (const m of saved) {
    const data = m.data;
    if (m.role === "quick_replies") {
      options = data?.options ?? [];
      continue;
    }
    if (m.role === "user") {
      options = [];
      for (const name of data?.files ?? []) messages.push({ id: nextId(), role: "user", text: `Attached ${name}` });
      if (m.text.trim()) messages.push({ id: nextId(), role: "user", text: m.text });
    } else if (m.role === "assistant") {
      messages.push({
        id: nextId(),
        role: "assistant",
        text: m.text,
        kind: m.kind,
        view: m.kind === "results" && data && "score" in data ? (data as unknown as ResultsView) : undefined,
        items: m.kind === "additions" ? (data?.items as ProposedLine[] | undefined) : undefined,
        savedId: m.id,
        rating: m.rating,
        better: m.better,
      });
    } else if (data?.file_id) {
      const file = { url: `/api/chats/${chat}/files/${data.file_id}`, name: data.name ?? "file", preview: m.role === "preview" };
      messages.push({ id: nextId(), role: "assistant", text: "", file });
    }
  }
  return { messages, options };
}

/** Chats under "Today", "Yesterday", "Last 7 days" and "Older", by the day here. */
export function byDate(chats: ChatInfo[], now = new Date()): { title: string; chats: ChatInfo[] }[] {
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const groups = ["Today", "Yesterday", "Last 7 days", "Older"].map((title) => ({ title, chats: [] as ChatInfo[] }));
  for (const chat of chats) {
    const days = Math.round((day(now) - day(new Date(chat.updated))) / 86_400_000);
    groups[days <= 0 ? 0 : days === 1 ? 1 : days <= 7 ? 2 : 3].chats.push(chat);
  }
  return groups.filter((g) => g.chats.length > 0);
}
