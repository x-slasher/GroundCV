import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { HealthBanner } from "./components/HealthBanner";

afterEach(cleanup);

describe("F38 data folder that is not private", () => {
  it("shows the warning while the app works, and does not say it is broken", () => {
    render(<HealthBanner health={{ ok: true, problems: [], warnings: ["Move the folder."] }} />);
    expect(screen.getByText("Move the folder.")).toBeTruthy();
    expect(screen.queryByText("GroundCV can't work yet")).toBeNull();
  });

  it("shows nothing when all is well, and problems as before", () => {
    const { container, rerender } = render(<HealthBanner health={{ ok: true, problems: [], warnings: [] }} />);
    expect(container.innerHTML).toBe("");
    rerender(<HealthBanner health={{ ok: false, problems: ["No model."] }} />);
    expect(screen.getByText("No model.")).toBeTruthy();
    expect(screen.queryByText("Your data is not private")).toBeNull();
  });
});
