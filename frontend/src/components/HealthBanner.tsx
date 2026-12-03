import type { Health } from "../types";

export function HealthBanner({ health }: { health: Health | null }) {
  if (!health || health.ok) return null;
  return (
    <div className="health-banner" role="alert">
      <strong>GroundCV can't work yet</strong>
      {health.problems.map((p) => (
        <p key={p}>{p}</p>
      ))}
    </div>
  );
}
