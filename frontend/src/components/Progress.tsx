import { useEffect, useState } from "react";

function elapsed(seconds: number): string {
  if (seconds < 60) return `${seconds} s`;
  return `${Math.floor(seconds / 60)} min ${String(seconds % 60).padStart(2, "0")} s`;
}

/** The steps of one running request: a single live line while it runs, then a folded list. */
export function Progress({ steps, done, startedAt }: { steps: string[]; done: boolean; startedAt: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (done) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [done]);

  if (done) {
    return (
      <details className="progress-done">
        <summary>
          Done: {steps.length} {steps.length === 1 ? "step" : "steps"}
        </summary>
        <ol>
          {steps.map((s, i) => (
            <li key={i}>{s}</li>
          ))}
        </ol>
      </details>
    );
  }
  const seconds = Math.max(0, Math.round((now - startedAt) / 1000));
  return (
    <div className="progress-live" role="status">
      <span className="spinner" aria-hidden="true" />
      <span className="progress-text">{steps[steps.length - 1]}</span>
      <span className="progress-time">{elapsed(seconds)}</span>
    </div>
  );
}
