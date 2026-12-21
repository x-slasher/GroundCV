// Stage 13 acceptance tests S13-T11 and T21 (docs/stages/STAGE-13.md).
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ScoreCard } from "./components/ScoreCard";
import type { ResultItem, ResultsView } from "./types";

afterEach(cleanup);

const item = (number: number, group: ResultItem["group"], text: string): ResultItem => ({
  number, group, text, requirement_id: `R${number}`, type: "must", category: "soft", status: "missing", evidence: "", note: "",
});
const view = (items: ResultItem[]): ResultsView => ({
  score: 5, reason: "", items, other_question: "", questions: [], notes: [], closing: "",
});

it("S13-T11: personal qualities have their own group, a plain note and no must-have mark", () => {
  const { container } = render(
    <ScoreCard view={view([item(1, "missing", "Kafka"), item(2, "quality", "Team player"), item(3, "quality", "Curiosity")])} />,
  );
  expect(screen.getByRole("heading", { name: "Personal qualities (2)" })).toBeTruthy();
  expect(screen.getByText(/don't change your score/)).toBeTruthy();
  const group = container.querySelector(".group-quality");
  expect(group?.querySelectorAll("li")).toHaveLength(2);
  expect(group?.querySelector("li")?.getAttribute("value")).toBe("2");
  expect(group?.querySelector(".badge")).toBeNull();
  expect(container.querySelectorAll(".badge")).toHaveLength(1);
});

it("S13-T11: no group and no note when the job post lists none", () => {
  render(<ScoreCard view={view([item(1, "missing", "Kafka")])} />);
  expect(screen.queryByText(/Personal qualities/)).toBeNull();
  expect(screen.queryByText(/don't change your score/)).toBeNull();
});

it("S13-T21: a partial item shows the CV line and what is short; a missing one shows no quote", () => {
  const partial = { ...item(1, "partial", "Networking"), evidence: "Set up Nginx.", note: "Only hinted at." };
  const missing = { ...item(2, "missing", "Kafka"), evidence: "Old line.", note: "" };
  render(<ScoreCard view={view([partial, missing])} />);
  expect(screen.getByText('"Set up Nginx." Only hinted at.')).toBeTruthy();
  expect(screen.queryByText(/Old line/)).toBeNull();
});
