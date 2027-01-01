import type { Health } from "../types";

export function HealthBanner({ health }: { health: Health | null }) {
  const warnings = health?.warnings ?? [];
  if (!health || (health.ok && !warnings.length)) return null;
  return (
    <>
      {!health.ok && (
        <div className="health-banner" role="alert">
          <strong>GroundCV can't work yet</strong>
          {health.problems.map((p) => (
            <p key={p}>{p}</p>
          ))}
        </div>
      )}
      {warnings.length > 0 && (
        <div className="health-banner" role="alert">
          <strong>Your data is not private</strong>
          {warnings.map((w) => (
            <p key={w}>{w}</p>
          ))}
        </div>
      )}
    </>
  );
}
