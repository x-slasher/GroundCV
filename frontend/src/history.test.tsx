// Stage 14 acceptance tests S14-T13 to T16 (docs/stages/STAGE-14.md).
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatList, SavedMessage } from "./chats";
import type { ServerEvent } from "./types";

const state = vi.hoisted(() => ({
  list: null as unknown as ChatList,
  saved: {} as Record<string, SavedMessage[]>,
  sent: [] as { text: string; newChat: boolean }[],
  calls: [] as unknown[][],
  refuse: false,
}));

vi.mock("./api", () => ({
  openSession: vi.fn(async () => "default"),
  health: vi.fn(async () => ({ ok: true, problems: [] })),
  uploadFile: vi.fn(async () => "f1"),
  stop: vi.fn(async () => {}),
  fileUrl: (s: string, f: string) => `/api/files/${f}?session=${s}`,
  loadMyData: vi.fn(async () => ({ empty: true, cv_name: "", groups: [], answers: [], score_choices: [] })),
  forgetAnswer: vi.fn(),
  deleteMyData: vi.fn(),
  sendMessage: vi.fn(async (_s: string, text: string, _f: string | null, on: (e: ServerEvent) => void, newChat: boolean) => {
    state.sent.push({ text, newChat });
    on({ type: "reply", text: "A new reply.", message_id: 77 });
  }),
}));

vi.mock("./chats", async (original) => {
  const call =
    (name: string) =>
    async (...args: unknown[]) => {
      if (state.refuse) throw new Error("I'm still working on the last step.");
      state.calls.push([name, ...args]);
    };
  return {
    ...(await original<typeof import("./chats")>()),
    listChats: vi.fn(async (search = "") => ({ ...state.list, chats: state.list.chats.filter((c) => c.title.includes(search)) })),
    readChat: vi.fn(async (id: string) => ({ messages: state.saved[id], post: id === "old" ? "the teacher post" : "" })),
    renameChat: call("rename"),
    deleteChat: call("delete"),
    checkReply: call("check"),
    setSaving: call("saving"),
  };
});

import * as api from "./api";
import App from "./App";
import { byDate } from "./chats";
import { MyDataPage } from "./MyDataPage";

const row = (id: number, role: SavedMessage["role"], text = "", data: SavedMessage["data"] = null, kind = ""): SavedMessage => ({
  id, role, kind, text, data, rating: "", better: "",
}); // prettier-ignore
const at = "2026-12-24T08:00:00+00:00";
const chat = (id: string, title: string) => ({ id, title, created: at, updated: at });

beforeEach(() => {
  Object.assign(state, {
    list: { saving: true, live: "new", running: false, chats: [chat("new", "Tester at Acme"), chat("old", "Teacher at Birch")] },
    saved: {
      new: [
        row(1, "user", "the tester post", { files: ["cv.docx"] }),
        row(2, "assistant", "Tester reply."),
        row(3, "quick_replies", "", { options: ["Go ahead"] }),
      ],
      old: [
        row(4, "user", "the teacher post"),
        row(5, "assistant", "", { items: [{ number: 1, kind: "bullet", location: "x", text: "Taught.", old_text: "" }] }, "additions"),
        row(6, "file", "", { file_id: "ff", name: "teacher.docx" }),
        row(7, "quick_replies", "", { options: ["Old option"] }),
      ],
    },
    sent: [],
    calls: [],
    refuse: false,
  });
  window.localStorage.clear();
});
afterEach(cleanup);

const click = (name: string | RegExp) => act(async () => void fireEvent.click(screen.getByRole("button", { name })));
async function open() {
  render(<App />);
  await act(async () => {});
}
async function say(text: string) {
  const box = screen.getByLabelText("Message");
  fireEvent.change(box, { target: { value: text } });
  await act(async () => void fireEvent.keyDown(box, { key: "Enter" }));
}

describe("S14-T13 reload and older chats", () => {
  it("shows the current chat again, and it goes on", async () => {
    await open();
    for (const text of ["Attached cv.docx", "the tester post", "Tester reply."]) expect(screen.getByText(text)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Go ahead" })).toBeTruthy();
    await say("more");
    expect(state.sent).toEqual([{ text: "more", newChat: false }]);
  });

  it("opens an older chat read-only, with its files, and goes back", async () => {
    await open();
    await click("Teacher at Birch");
    expect(screen.getByText("the teacher post")).toBeTruthy();
    expect(screen.queryByText("the tester post")).toBeNull();
    expect(screen.queryByLabelText("Message")).toBeNull();
    expect(screen.queryByRole("button", { name: "Old option" })).toBeNull();
    expect((screen.getByText("Approve all") as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByRole("link", { name: /teacher.docx/ }).getAttribute("href")).toBe("/api/chats/old/files/ff");
    await click("Back to the current chat");
    expect(screen.getByText("the tester post")).toBeTruthy();
    expect(screen.getByLabelText("Message")).toBeTruthy();
  });

  it("waits for a step that was running before the reload, then shows its reply", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    state.list = { ...state.list, running: true };
    await open();
    expect(screen.getByText("Stop")).toBeTruthy();
    expect(screen.getByLabelText("Working on your reply")).toBeTruthy();
    state.list = { ...state.list, running: false };
    state.saved.new = [...state.saved.new, row(9, "assistant", "Finished meanwhile.")];
    await act(async () => void (await vi.advanceTimersByTimeAsync(2100)));
    expect(screen.getByText("Finished meanwhile.")).toBeTruthy();
    expect(screen.queryByText("Stop")).toBeNull();
    vi.useRealTimers();
  });
});

describe("S14-T17 a job again", () => {
  it("starts a new chat with the older chat's job post", async () => {
    await open();
    expect(screen.queryByText("Start this job again")).toBeNull();
    await click("Teacher at Birch");
    await click("Start this job again");
    expect(state.sent).toEqual([{ text: "the teacher post", newChat: true }]);
    expect(screen.getByText("A new reply.")).toBeTruthy();
    expect(screen.queryByText("This is an earlier chat", { exact: false })).toBeNull();
    expect(screen.getByLabelText("Message")).toBeTruthy();
  });
});

describe("S14-T14 new chat", () => {
  it("sends nothing until the first message, which starts the chat", async () => {
    await open();
    await click("New chat");
    expect(screen.getByLabelText("Getting started")).toBeTruthy();
    expect(state.sent).toEqual([]);
    await click(/Tester at Acme/); // a wrong click costs nothing
    expect(screen.getByText("the tester post")).toBeTruthy();
    await click("New chat");
    await say("a new post");
    await say("and an answer");
    expect(state.sent.map((s) => s.newChat)).toEqual([true, false]);
  });
});

describe("S14-T15 rename, delete, good and wrong", () => {
  it("renames and deletes only after asking", async () => {
    await open();
    await click("Rename Tester at Acme");
    fireEvent.change(screen.getByLabelText("Chat name"), { target: { value: "My tester job" } });
    await click("Save");
    expect(state.calls).toEqual([["rename", "new", "My tester job"]]);
    await click("Delete Tester at Acme");
    await click("Keep it");
    expect(state.calls).toHaveLength(1);
    await click("Delete Tester at Acme");
    await click("Yes, delete");
    expect(state.calls[1]).toEqual(["delete", "new"]);
    expect(screen.queryByText("the tester post")).toBeNull();
  });

  it("keeps the chat on screen when the server refuses", async () => {
    await open();
    state.refuse = true;
    await click("Delete Tester at Acme");
    await click("Yes, delete");
    expect(screen.getByRole("alert").textContent).toContain("still working");
    expect(screen.getByText("the tester post")).toBeTruthy();
  });

  it("marks a reply, with a better one if the user writes it", async () => {
    await open();
    await click("Good");
    await click("Wrong");
    fireEvent.change(screen.getByLabelText("What should the reply have been?"), { target: { value: "Ask first." } });
    await click("Save");
    expect(state.calls).toEqual([
      ["check", 2, "good", ""],
      ["check", 2, "wrong", ""],
      ["check", 2, "wrong", "Ask first."],
    ]);
    expect(screen.getByRole("button", { name: "Wrong" }).getAttribute("aria-pressed")).toBe("true");
  });

  it("searches", async () => {
    await open();
    fireEvent.change(screen.getByLabelText("Search your chats"), { target: { value: "Teacher" } });
    const list = within(screen.getByRole("navigation", { name: "Saved chats" }));
    await waitFor(() => expect(list.queryByText("Tester at Acme")).toBeNull());
    expect(list.getByText("Teacher at Birch")).toBeTruthy();
  });

  it("groups by day", () => {
    const now = new Date(2026, 11, 24, 9);
    const on = (day: number) => ({ ...chat(`d${day}`, "x"), updated: new Date(2026, 11, day, 23).toISOString() });
    expect(byDate([on(24), on(23), on(18), on(2)], now).map((g) => g.title)).toEqual(["Today", "Yesterday", "Last 7 days", "Older"]);
  });
});

describe("S14-T16 on My data", () => {
  it("shows the switch and the count, and never says nothing is stored while chats are", async () => {
    render(<MyDataPage />);
    await act(async () => {});
    expect(screen.getByText("Saved chats (2)")).toBeTruthy();
    expect(screen.queryByText(/Nothing is stored/)).toBeNull();
    expect(screen.getByRole("button", { name: "Delete everything" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Download checked replies" }).getAttribute("href")).toBe("/api/checked-replies");
    await act(async () => void fireEvent.click(screen.getByLabelText("Save new chats on this computer")));
    expect(state.calls).toEqual([["saving", false]]);
  });
});

describe("S14-T18 failed sends, saving off, search", () => {
  it("busy new chat keeps new_chat for the next try", async () => {
    await open();
    await click("New chat");
    vi.mocked(api.sendMessage).mockImplementationOnce(async (_s, text, _f, on, n) => { state.sent.push({ text, newChat: !!n }); on({ type: "reply", text: "busy", kind: "busy" } as ServerEvent); });
    await say("post B");
    await say("post B");
    expect(state.sent.map((s) => s.newChat)).toEqual([true, true]);
  });
  it("a dropped stream does not start a second new chat", async () => {
    await open();
    await click("New chat");
    vi.mocked(api.sendMessage).mockImplementationOnce(async (_s, text, _f, on, n) => { state.sent.push({ text, newChat: !!n }); on({ type: "reply", text: "score", message_id: 70 } as ServerEvent); throw new Error("network error"); });
    await say("post B");
    await say("an answer");
    expect(state.sent.map((s) => s.newChat)).toEqual([true, false]);
  });
  it("search typed while running survives the end", async () => {
    await open();
    let end = () => {};
    vi.mocked(api.sendMessage).mockImplementationOnce(() => new Promise<void>((r) => { end = r; }));
    await say("go");
    fireEvent.change(screen.getByLabelText("Search your chats"), { target: { value: "Teacher" } });
    const list = within(screen.getByRole("navigation", { name: "Saved chats" }));
    await waitFor(() => expect(list.queryByText("Tester at Acme")).toBeNull());
    await act(async () => end());
    expect(list.queryByText("Tester at Acme")).toBeNull();
  });
  it("unsaved current chat can be returned to", async () => {
    state.list = { ...state.list, saving: false, live: null, chats: [chat("old", "Teacher at Birch")] };
    await open();
    await say("my unsaved job");
    await click("Teacher at Birch");
    await click("Back to the current chat");
    expect(screen.getByText("my unsaved job")).toBeTruthy();
    await say("more");
    expect(state.sent.at(-1)).toEqual({ text: "more", newChat: false });
  });
  it("reload while running with saving off shows it is working", async () => {
    state.list = { ...state.list, saving: false, live: null, running: true };
    await open();
    expect(screen.queryByText("Stop")).toBeTruthy();
  });
});
