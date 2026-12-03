import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseSse } from "../api";
import type { ProposedLine, ResultsView } from "../types";
import { ApprovalList } from "./ApprovalList";
import { QuickReplies } from "./QuickReplies";
import { ScoreCard } from "./ScoreCard";

afterEach(cleanup);

const view: ResultsView = {
  score: 6.7,
  reason: "Strong backend match, missing streaming.",
  items: [
    { number: 1, group: "matched", requirement_id: "R1", text: "Python", type: "must", category: "skill", status: "matched", evidence: "Built REST APIs in Python", note: "" },
    { number: 9, group: "partial", requirement_id: "R5", text: "Team leadership", type: "must", category: "soft", status: "partial", evidence: "", note: "Your CV shows mentoring, not leading a team." },
    { number: 10, group: "missing", requirement_id: "R4", text: "Kafka", type: "must", category: "skill", status: "missing", evidence: "", note: "" },
    { number: 13, group: "other", requirement_id: "R7", text: "BSc in Computer Science", type: "must", category: "education", status: "matched", evidence: "", note: "" },
  ],
  other_question: "The job also lists 13. Should I count it?",
  questions: [],
  notes: ["Your CV had tracked changes; I read it as if they were accepted."],
  closing: "Answer any of 9 and 10 in your own words.",
};

describe("ScoreCard", () => {
  it("shows the score, reason and numbered groups", () => {
    render(<ScoreCard view={view} />);
    expect(screen.getByText("6.7")).toBeTruthy();
    expect(screen.getByText(view.reason)).toBeTruthy();
    expect(screen.getByText("Matched (1)")).toBeTruthy();
    expect(screen.getByText("Partial (1)")).toBeTruthy();
    expect(screen.getByText("Missing (1)")).toBeTruthy();
    expect(screen.getByText("Other requirements (1)")).toBeTruthy();
    expect(screen.getByText('"Built REST APIs in Python"')).toBeTruthy();
    expect(screen.getByText("must-have")).toBeTruthy();
    expect(screen.getByText(view.notes[0])).toBeTruthy();
    const kafka = screen.getByText("Kafka").closest("li");
    expect(kafka?.getAttribute("value")).toBe("10");
  });

  it("handles a JD with no score", () => {
    render(<ScoreCard view={{ ...view, score: null, items: [] }} />);
    expect(screen.getByText("No score")).toBeTruthy();
  });
});

describe("QuickReplies", () => {
  it("sends the picked option and renders nothing without options", () => {
    const onPick = vi.fn();
    const { container, rerender } = render(<QuickReplies options={["Approve", "Edit"]} onPick={onPick} />);
    fireEvent.click(screen.getByText("Edit"));
    expect(onPick).toHaveBeenCalledWith("Edit");
    rerender(<QuickReplies options={[]} onPick={onPick} />);
    expect(container.innerHTML).toBe("");
  });

  it("can be disabled while a step runs", () => {
    render(<QuickReplies options={["Approve"]} onPick={() => {}} disabled />);
    expect((screen.getByText("Approve") as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("ApprovalList", () => {
  const items: ProposedLine[] = [
    { number: 1, kind: "bullet", location: "Company B, new bullet", text: "Built order processing on Kafka.", old_text: "" },
    { number: 2, kind: "skill", location: "Skills line: add Kafka", text: "Kafka", old_text: "" },
    { number: 3, kind: "correction", location: "Company B: change end date", text: "2024", old_text: "Present" },
  ];

  it("approves all, removes one and edits one as chat messages", () => {
    const onSend = vi.fn();
    render(<ApprovalList items={items} onSend={onSend} />);
    // Stage UI shows a correction as struck-through old text and new text; same words as before.
    const correction = document.querySelector(".correction");
    expect(correction?.textContent).toBe('"Present" to "2024"');
    expect(correction?.querySelector("del")?.textContent).toBe('"Present"');
    fireEvent.click(screen.getByText("Approve all"));
    expect(onSend).toHaveBeenLastCalledWith("approve");
    fireEvent.click(screen.getAllByText("Remove")[1]);
    expect(onSend).toHaveBeenLastCalledWith("remove 2");
    fireEvent.click(screen.getAllByText("Edit")[0]);
    const box = screen.getByLabelText("New text for line 1");
    fireEvent.change(box, { target: { value: "Processed order events on Kafka." } });
    fireEvent.click(screen.getByText("Save"));
    expect(onSend).toHaveBeenLastCalledWith("change 1 to Processed order events on Kafka.");
  });
});

describe("parseSse", () => {
  it("splits complete events and keeps the rest", () => {
    const { events, rest } = parseSse('event: progress\ndata: {"text": "Reading"}\n\nevent: reply\ndata: {"te');
    expect(events).toEqual([{ text: "Reading", type: "progress" }]);
    expect(rest).toContain("event: reply");
  });
});
