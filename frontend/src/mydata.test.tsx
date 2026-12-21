// Stage 12 acceptance tests S12-T10 to T15 (docs/stages/STAGE-12.md).
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MyData, ServerEvent } from "./types";

const api = vi.hoisted(() => ({
  data: null as unknown,
  fail: null as null | string,
  refuse: null as null | string,
  forgotten: [] as string[],
  deleted: 0,
  loads: 0,
  hold: null as null | Promise<void>,
}));

vi.mock("./api", () => ({
  openSession: vi.fn(async () => "default"),
  health: vi.fn(async () => ({ ok: true, problems: [] })),
  uploadFile: vi.fn(async () => "f1"),
  stop: vi.fn(async () => {}),
  fileUrl: (s: string, f: string) => `/api/files/${f}?session=${s}`,
  sendMessage: vi.fn(async (_s: string, _t: string, _f: string | null, onEvent: (e: ServerEvent) => void) => {
    onEvent({ type: "reply", text: "A reply about your job." });
    onEvent({ type: "quick_replies", options: ["Go ahead"] });
    if (api.hold) await api.hold;
  }),
  loadMyData: vi.fn(async () => {
    api.loads += 1;
    if (api.fail) throw new Error(api.fail);
    return api.data;
  }),
  forgetAnswer: vi.fn(async (key: string) => {
    if (api.refuse) throw new Error(api.refuse);
    api.forgotten.push(key);
    const data = api.data as MyData;
    api.data = { ...data, answers: data.answers.filter((a) => a.key !== key) };
  }),
  deleteMyData: vi.fn(async () => {
    if (api.refuse) throw new Error(api.refuse);
    api.deleted += 1;
    api.data = empty;
  }),
}));

import App from "./App";

const empty: MyData = { empty: true, cv_name: "", groups: [], answers: [], score_choices: [] };
const stored: MyData = {
  empty: false,
  cv_name: "sam_cv.docx",
  groups: [
    { title: "Work experience", entries: [{ text: "Engineer at Acme, 2021 to Present", lines: ["Built APIs."] }] },
    { title: "Skills", entries: [{ text: "Python", lines: [] }] },
  ],
  answers: [
    { key: "kafka", name: "Kafka", status: "yes", detail: "Used it, Acme", words: "yes at Acme" },
    { key: "language:german", name: "German", status: "no", detail: "", words: "no" },
  ],
  score_choices: [{ name: "degree", counted: true }],
};

beforeEach(() => {
  Object.assign(api, { data: stored, fail: null, refuse: null, forgotten: [], deleted: 0, loads: 0, hold: null });
  window.localStorage.clear();
});
afterEach(cleanup);

const click = (name: string | RegExp) => act(async () => void fireEvent.click(screen.getByRole("button", { name })));

async function chat(text: string) {
  render(<App />);
  await act(async () => {});
  const box = screen.getByLabelText("Message");
  fireEvent.change(box, { target: { value: text } });
  await act(async () => void fireEvent.keyDown(box, { key: "Enter" }));
}

async function openScreen() {
  await click("My data");
  return screen.getByRole("region", { name: "My data" });
}

describe("S12-T10 open and close", () => {
  it("shows what is stored and returns to the same conversation and unsent text", async () => {
    await chat("hello");
    fireEvent.change(screen.getByLabelText("Message"), { target: { value: "half a thought" } });
    const page = within(await openScreen());
    for (const text of ["sam_cv.docx", "Engineer at Acme, 2021 to Present", "Built APIs.", "Python", "Kafka", "German"])
      expect(page.getByText(text)).toBeTruthy();
    expect(document.activeElement?.textContent).toBe("My data");
    expect(screen.getByLabelText("Conversation").hidden).toBe(true);
    expect(screen.queryByRole("button", { name: "Go ahead" })).toBeNull();
    await click("Back to chat");
    expect(screen.queryByRole("region", { name: "My data" })).toBeNull();
    expect(screen.getByLabelText("Conversation").hidden).toBe(false);
    expect(screen.getByText("A reply about your job.")).toBeTruthy();
    expect((screen.getByLabelText("Message") as HTMLTextAreaElement).value).toBe("half a thought");
    expect(screen.getByRole("button", { name: "Go ahead" })).toBeTruthy();
  });
});

describe("S12-T11 text, empty and failed", () => {
  it("shows stored text as text only", async () => {
    const evil = "<img src=x onerror=alert(1)><script>alert(2)</script>";
    api.data = {
      ...stored,
      cv_name: evil,
      groups: [{ title: evil, entries: [{ text: evil, lines: [evil] }] }],
      answers: [{ key: "k", name: evil, status: "yes", detail: evil, words: evil }],
    };
    await chat("hello");
    const page = await openScreen();
    expect(page.querySelector("img, script")).toBeNull();
    expect(page.textContent).toContain(evil);
  });

  it("says when nothing is stored, and offers another try when loading fails", async () => {
    api.data = empty;
    await chat("hello");
    await openScreen();
    expect(screen.getByText(/Nothing is stored/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Delete everything" })).toBeNull();
    await click("Back to chat");
    api.fail = "offline";
    await openScreen();
    expect(screen.getByRole("alert").textContent).toContain("could not be loaded");
    expect(screen.queryByText(/Nothing is stored/)).toBeNull();
    api.fail = null;
    api.data = stored;
    await click("Try again");
    expect(screen.getByText("sam_cv.docx")).toBeTruthy();
  });
});

describe("S12-T12 forget", () => {
  it("asks first; Keep sends nothing, Yes sends the stored key and reloads", async () => {
    await chat("hello");
    await openScreen();
    await click("Forget German");
    expect(api.forgotten).toEqual([]);
    await click("Keep German");
    expect(api.forgotten).toEqual([]);
    await click("Forget German");
    await click("Yes, forget German");
    expect(api.forgotten).toEqual(["language:german"]);
    await waitFor(() => expect(screen.queryByText("German")).toBeNull());
    expect(screen.getByText("Kafka")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("German is forgotten");
  });
});

describe("S12-T13 delete everything", () => {
  it("asks first, then clears the page's conversation as well", async () => {
    await chat("my job post text");
    await openScreen();
    await click("Delete everything");
    expect(api.deleted).toBe(0);
    await click("Cancel");
    expect(api.deleted).toBe(0);
    await click("Delete everything");
    await click("Yes, delete everything");
    expect(api.deleted).toBe(1);
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Everything is deleted"));
    expect(screen.getByText(/Nothing is stored/)).toBeTruthy();
    await click("Back to chat");
    expect(screen.queryByText("my job post text")).toBeNull();
    expect(screen.queryByText("A reply about your job.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Go ahead" })).toBeNull();
    expect(screen.getByLabelText("Getting started")).toBeTruthy();
  });
});

describe("S12-T14 while a step is running", () => {
  it("turns the changes off, then on again with fresh data", async () => {
    let release = () => {};
    api.hold = new Promise<void>((r) => (release = r));
    await chat("a job post");
    await openScreen();
    const off = () => (screen.getByRole("button", { name: "Forget Kafka" }) as HTMLButtonElement).disabled;
    expect(off()).toBe(true);
    expect((screen.getByRole("button", { name: "Delete everything" }) as HTMLButtonElement).disabled).toBe(true);
    const before = api.loads;
    await act(async () => release());
    expect(off()).toBe(false);
    expect(api.loads).toBe(before + 1);
  });

  it("shows a refusal from the server and keeps the data and the conversation", async () => {
    api.refuse = "I'm still working on the last step.";
    await chat("hello");
    await openScreen();
    await click("Forget Kafka");
    await click("Yes, forget Kafka");
    expect(screen.getByRole("alert").textContent).toContain("still working");
    await click("Delete everything");
    await click("Yes, delete everything");
    expect(screen.getByRole("alert").textContent).toContain("still working");
    await click("Back to chat");
    expect(screen.getByText("A reply about your job.")).toBeTruthy();
  });
});

describe("S12-T15 keyboard and names", () => {
  it("every control is native and named, also while asking", async () => {
    await chat("hello");
    const page = await openScreen();
    const check = () => {
      const controls = Array.from(page.querySelectorAll("button, a, input, summary, [role=button], [tabindex='0']"));
      expect(controls.length).toBeGreaterThan(3);
      for (const el of controls) {
        expect(["BUTTON", "A", "INPUT", "SUMMARY"]).toContain(el.tagName);
        expect(el.getAttribute("aria-label") || el.textContent?.trim(), el.outerHTML).toBeTruthy();
      }
    };
    check();
    await click("Forget Kafka");
    expect(document.activeElement?.getAttribute("aria-label")).toBe("Keep Kafka");
    check();
    await click("Delete everything");
    expect(document.activeElement?.textContent).toBe("Cancel");
    check();
  });
});
