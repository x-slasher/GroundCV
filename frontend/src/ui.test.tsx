// Stage UI acceptance tests UI-T03 to UI-T10 (docs/stages/STAGE-UI.md).
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ProposedLine, ResultsView, ServerEvent } from "./types";

const api = vi.hoisted(() => ({
  events: [] as ServerEvent[],
  sent: [] as string[],
  hold: null as null | Promise<void>,
}));

vi.mock("./api", () => ({
  openSession: vi.fn(async () => "s1"),
  health: vi.fn(async () => ({ ok: true, problems: [] })),
  uploadFile: vi.fn(async () => "f1"),
  stop: vi.fn(async () => {}),
  fileUrl: (s: string, f: string) => `/api/files/${f}?session=${s}`,
  sendMessage: vi.fn(async (_s: string, text: string, _f: string | null, onEvent: (e: ServerEvent) => void) => {
    api.sent.push(text);
    for (const e of api.events) onEvent(e);
    if (api.hold) await api.hold;
  }),
}));

import App from "./App";
import { ApprovalList } from "./components/ApprovalList";
import { RichText } from "./components/RichText";
import { ScoreCard } from "./components/ScoreCard";

beforeEach(() => {
  api.events = [];
  api.sent = [];
  api.hold = null;
  document.documentElement.removeAttribute("data-theme");
  window.localStorage.clear();
});
afterEach(cleanup);

async function renderApp() {
  render(<App />);
  await waitFor(() => expect(screen.getByLabelText("Message")).toBeTruthy());
  await act(async () => {}); // session and health promises
}

async function type(text: string) {
  const box = screen.getByLabelText("Message");
  fireEvent.change(box, { target: { value: text } });
  await act(async () => {
    fireEvent.keyDown(box, { key: "Enter" });
  });
}

describe("UI-T03 theme toggle", () => {
  it("sets data-theme, keeps it across a re-render and survives a throwing localStorage", async () => {
    await renderApp();
    fireEvent.click(screen.getByLabelText("Switch to dark theme"));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    cleanup();
    await renderApp();
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(screen.getByLabelText("Switch to light theme")).toBeTruthy();
    cleanup();

    const get = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    await renderApp();
    const toggle = screen.getByRole("button", { name: /Switch to (dark|light) theme/ });
    fireEvent.click(toggle);
    expect(document.documentElement.getAttribute("data-theme")).toMatch(/dark|light/);
    get.mockRestore();
    set.mockRestore();
  });
});

describe("UI-T04 empty state", () => {
  it("shows before the first message and goes away after one is sent", async () => {
    await renderApp();
    expect(screen.getByLabelText("Getting started")).toBeTruthy();
    api.events = [{ type: "reply", text: "Please attach your CV." }];
    await type("hello");
    expect(screen.queryByLabelText("Getting started")).toBeNull();
    expect(screen.getByText("Please attach your CV.")).toBeTruthy();
  });
});

describe("UI-T05 progress", () => {
  it("shows one status line while running and a folded list afterwards", async () => {
    await renderApp();
    let release = () => {};
    api.hold = new Promise<void>((r) => (release = r));
    api.events = [
      { type: "progress", text: "Reading your CV" },
      { type: "progress", text: "Reading the job post" },
      { type: "progress", text: "Matching" },
    ];
    await type("a job post");
    const status = screen.getAllByRole("status");
    expect(status).toHaveLength(1);
    expect(status[0].textContent).toContain("Matching");
    expect(status[0].textContent).not.toContain("Reading your CV");
    expect(screen.getByText("Stop")).toBeTruthy();
    await act(async () => release());
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByText("Done: 3 steps")).toBeTruthy();
  });

  it("CHAT-T21: shows moving dots after sending, until the reply is done", async () => {
    await renderApp();
    expect(screen.queryByLabelText("Working on your reply")).toBeNull();
    let release = () => {};
    api.hold = new Promise<void>((r) => (release = r));
    api.events = [];
    await type("count them");
    expect(screen.getByLabelText("Working on your reply")).toBeTruthy();
    expect(screen.getAllByRole("status")).toHaveLength(1);
    await act(async () => release());
    expect(screen.queryByLabelText("Working on your reply")).toBeNull();
  });

  it("CHAT-T18: leaves nothing behind when there was only one step", async () => {
    await renderApp();
    api.events = [
      { type: "progress", text: "Writing the cover letter" },
      { type: "reply", kind: "short", text: "Which company is this for?" },
    ];
    await type("Cover letter");
    expect(screen.getByText("Which company is this for?")).toBeTruthy();
    expect(screen.queryByText(/^Done:/)).toBeNull();
    expect(screen.queryByText("Writing the cover letter")).toBeNull();
  });
});

const view: ResultsView = {
  score: 6.7,
  reason: "Strong backend match, missing streaming.",
  items: [
    { number: 1, group: "matched", requirement_id: "R1", text: "Python", type: "must", category: "skill", status: "matched", evidence: "Built REST APIs in Python", note: "" },
    { number: 4, group: "matched", requirement_id: "R2", text: "PostgreSQL", type: "must", category: "skill", status: "matched", evidence: "Ran PostgreSQL", note: "" },
    { number: 9, group: "partial", requirement_id: "R5", text: "Team leadership", type: "must", category: "soft", status: "partial", evidence: "", note: "Mentoring only." },
    { number: 10, group: "missing", requirement_id: "R4", text: "Kafka", type: "must", category: "skill", status: "missing", evidence: "", note: "" },
    { number: 12, group: "missing", requirement_id: "R6", text: "Terraform", type: "nice", category: "skill", status: "missing", evidence: "", note: "" },
  ],
  other_question: "",
  questions: ["10. Have you used Kafka?"],
  notes: [],
  closing: "",
};

describe("UI-T06 score card", () => {
  it("shows the score, counts, the server's item numbers and must-have flags", () => {
    render(<ScoreCard view={view} />);
    expect(screen.getByText("6.7")).toBeTruthy();
    expect(screen.getByText("/10")).toBeTruthy();
    expect(screen.getByText("Matched (2)")).toBeTruthy();
    expect(screen.getByText("Missing (2)")).toBeTruthy();
    const numbers = Array.from(document.querySelectorAll(".group li")).map((li) => li.getAttribute("value"));
    expect(numbers).toEqual(["1", "4", "9", "10", "12"]);
    const kafka = screen.getByText("Kafka").closest("li")!;
    const terraform = screen.getByText("Terraform").closest("li")!;
    expect(kafka.textContent).toContain("must-have");
    expect(terraform.textContent).not.toContain("must-have");
  });

  it("shows No score for null and folds long groups", () => {
    const many = Array.from({ length: 10 }, (_, i) => ({ ...view.items[0], number: i + 1, text: `Skill ${i + 1}` }));
    render(<ScoreCard view={{ ...view, score: null, items: many }} />);
    expect(screen.getByText("No score")).toBeTruthy();
    const details = document.querySelector(".group-matched details") as HTMLDetailsElement;
    expect(details).toBeTruthy();
    expect(details.open).toBe(false);
  });
});

describe("UI-T07 approval list", () => {
  const items: ProposedLine[] = [
    { number: 1, kind: "bullet", location: "Company B, new bullet", text: "Built order processing on Kafka.", old_text: "" },
    { number: 3, kind: "correction", location: "Company B: change end date", text: "2024", old_text: "Present" },
  ];
  it("sends exactly the chat messages and shows corrections as old and new", () => {
    const onSend = vi.fn();
    render(<ApprovalList items={items} onSend={onSend} />);
    fireEvent.click(screen.getByLabelText("Edit line 3"));
    fireEvent.change(screen.getByLabelText("New text for line 3"), { target: { value: "2023" } });
    fireEvent.click(screen.getByText("Save"));
    expect(onSend).toHaveBeenLastCalledWith("change 3 to 2023");
    fireEvent.click(screen.getByLabelText("Remove line 1"));
    expect(onSend).toHaveBeenLastCalledWith("remove 1");
    fireEvent.click(screen.getByText("Approve all"));
    expect(onSend).toHaveBeenLastCalledWith("approve");
    expect(document.querySelector(".correction del")?.textContent).toBe('"Present"');
    expect(document.querySelector(".correction ins")?.textContent).toBe('"2024"');
  });
});

describe("UI-T08 text is never markup", () => {
  const evil = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
  it("shows HTML in replies, items and proposed lines as plain text", async () => {
    const { container } = render(
      <div>
        <RichText text={`Hello\n- ${evil}\n1. ${evil}`} />
        <ScoreCard view={{ ...view, reason: evil, items: [{ ...view.items[0], text: evil, evidence: evil }] }} />
        <ApprovalList items={[{ number: 1, kind: "bullet", location: evil, text: evil, old_text: "" }]} onSend={() => {}} />
      </div>,
    );
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toContain("<script>alert(2)</script>");

    await renderApp();
    api.events = [{ type: "reply", text: evil }];
    await type("hi");
    expect(document.querySelector("main img")).toBeNull();
    expect(document.querySelector("main script")).toBeNull();
  });
});

describe("UI-T09 keyboard and names", () => {
  it("every control in the results and approval views is native and named", () => {
    const { container } = render(
      <div>
        <ScoreCard view={{ ...view, items: Array.from({ length: 10 }, (_, i) => ({ ...view.items[0], number: i + 1 })) }} />
        <ApprovalList items={[{ number: 1, kind: "bullet", location: "x", text: "y", old_text: "" }]} onSend={() => {}} />
      </div>,
    );
    const controls = container.querySelectorAll("button, a, input, textarea, select, summary, [role=button], [onclick]");
    expect(controls.length).toBeGreaterThan(0);
    for (const el of Array.from(controls)) {
      const native = ["BUTTON", "A", "INPUT", "TEXTAREA", "SELECT", "SUMMARY"].includes(el.tagName);
      expect(native || el.getAttribute("tabindex") !== null).toBe(true);
      const name = el.getAttribute("aria-label") || el.textContent?.trim();
      expect(name, el.outerHTML).toBeTruthy();
    }
  });
});

describe("UI-T10 composer", () => {
  it("Send is disabled when empty; Enter sends and Shift+Enter does not; the file chip can be removed", async () => {
    await renderApp();
    const send = screen.getByText("Send") as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    const box = screen.getByLabelText("Message");
    fireEvent.change(box, { target: { value: "line one" } });
    expect((screen.getByText("Send") as HTMLButtonElement).disabled).toBe(false);
    fireEvent.keyDown(box, { key: "Enter", shiftKey: true });
    expect(api.sent).toEqual([]);
    await act(async () => {
      fireEvent.keyDown(box, { key: "Enter" });
    });
    expect(api.sent).toEqual(["line one"]);

    const file = new File(["x"], "cv.docx");
    fireEvent.change(screen.getByLabelText("Choose a file"), { target: { files: [file] } });
    expect(screen.getByText("cv.docx")).toBeTruthy();
    expect((screen.getByText("Send") as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(screen.getByLabelText("Remove cv.docx"));
    expect(screen.queryByText("cv.docx")).toBeNull();
  });
});

describe("UI-T14 fixes from the owner's review (2026-12-24)", () => {
  const list = (number: number): ServerEvent => ({
    type: "reply",
    kind: "additions",
    data: { items: [{ number, kind: "bullet", location: "Company B", text: `Line ${number}.`, old_text: "" }] } as ServerEvent["data"],
  });
  const approve = () => screen.getAllByText("Approve all") as HTMLButtonElement[];

  it("only the newest list can be approved, and none after the CV is made", async () => {
    await renderApp();
    api.events = [list(1)];
    await type("yes");
    expect(approve().map((b) => b.disabled)).toEqual([false]);
    api.events = [{ type: "reply", text: "That is up to you." }];
    await type("should I?");
    expect(approve().map((b) => b.disabled)).toEqual([false]);
    api.events = [list(2)];
    await type("change it");
    expect(approve().map((b) => b.disabled)).toEqual([true, false]);
    api.events = [
      { type: "preview", file_id: "p1", name: "page1.png" },
      { type: "file", file_id: "f1", name: "cv.docx" },
      { type: "file", file_id: "f2", name: "cv.pdf" },
    ];
    await type("approve");
    expect(approve().map((b) => b.disabled)).toEqual([true, true]);
    const files = document.querySelectorAll(".files");
    expect(files).toHaveLength(1); // the preview and its downloads together
    expect(files[0].querySelectorAll("a.download")).toHaveLength(2);
    expect(files[0].querySelectorAll("img")).toHaveLength(1);
  });

  it("shows a finished reply from its start", async () => {
    const seen: string[] = [];
    Element.prototype.scrollIntoView = function (this: Element) {
      seen.push(this.textContent ?? "");
    };
    await renderApp();
    api.events = [{ type: "reply", kind: "results", data: view as ServerEvent["data"] }, { type: "reply", text: "And one more thing." }];
    await type("a job post");
    expect(seen[seen.length - 1]).toContain(view.reason);
    delete (Element.prototype as Partial<Element>).scrollIntoView;
  });

  it("folds a long pasted text, not a short one", async () => {
    await renderApp();
    await type("short");
    expect(screen.queryByText("Show all")).toBeNull();
    const post = "We are looking for an engineer. ".repeat(40).trim();
    await type(post);
    expect(screen.getByText(post).className).toContain("folded");
    fireEvent.click(screen.getByText("Show all"));
    expect(screen.getByText(post).className).not.toContain("folded");
  });
});
