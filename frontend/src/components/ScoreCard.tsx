import type { ResultItem, ResultsView } from "../types";

const GROUPS: { key: ResultItem["group"]; title: string; open: boolean }[] = [
  { key: "matched", title: "Matched", open: false },
  { key: "partial", title: "Partial", open: true },
  { key: "missing", title: "Missing", open: true },
  { key: "other", title: "Other requirements", open: false },
  { key: "quality", title: "Personal qualities", open: false },
];
const FOLD_AFTER = 8;
const QUALITIES_NOTE = "A CV can't show these, so they don't change your score.";

function detail(item: ResultItem): string {
  const quote = item.evidence && item.group !== "missing" ? `"${item.evidence}"` : "";
  return item.group === "matched" ? quote || item.note : [quote, item.note].filter(Boolean).join(" ");
}

function Ring({ score }: { score: number }) {
  const r = 30;
  const length = 2 * Math.PI * r;
  const filled = Math.max(0, Math.min(10, score)) / 10;
  return (
    <svg className="ring" viewBox="0 0 72 72" aria-hidden="true">
      <circle className="ring-track" cx="36" cy="36" r={r} />
      <circle
        className="ring-fill"
        cx="36"
        cy="36"
        r={r}
        strokeDasharray={`${length * filled} ${length}`}
        transform="rotate(-90 36 36)"
      />
    </svg>
  );
}

function Items({ items, group }: { items: ResultItem[]; group: ResultItem["group"] }) {
  return (
    <ol>
      {items.map((item) => (
        <li key={item.number} value={item.number}>
          <span className="item-text">{item.text}</span>
          {item.type === "must" && group === "missing" && <span className="badge">must-have</span>}
          {detail(item) && <span className="item-detail">{detail(item)}</span>}
        </li>
      ))}
    </ol>
  );
}

/** How much of the job is matched, partial and missing, as one bar. The counts are in the headings. */
function Share({ items }: { items: ResultItem[] }) {
  const parts = (["matched", "partial", "missing"] as const).map((key) => ({
    key,
    count: items.filter((i) => i.group === key).length,
  }));
  if (parts.every((p) => p.count === 0)) return null;
  return (
    <svg className="share" viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true">
      {parts.map(({ key, count }, i) => {
        const all = parts.reduce((sum, p) => sum + p.count, 0);
        const before = parts.slice(0, i).reduce((sum, p) => sum + p.count, 0);
        return <rect key={key} className={`share-${key}`} x={(100 * before) / all} width={(100 * count) / all} height="4" />;
      })}
    </svg>
  );
}

export function ScoreCard({ view }: { view: ResultsView }) {
  return (
    <section className="score-card" aria-label="Your match">
      <div className="score">
        {view.score === null ? (
          <span className="score-value">No score</span>
        ) : (
          <div className="score-dial">
            <Ring score={view.score} />
            <span className="score-value">
              {view.score}
              <small>/10</small>
            </span>
          </div>
        )}
        <div className="reason">
          <p>{view.reason}</p>
          <Share items={view.items} />
        </div>
      </div>
      {GROUPS.map(({ key, title, open }) => {
        const items = view.items.filter((i) => i.group === key);
        if (items.length === 0) return null;
        const heading = `${title} (${items.length})`;
        return (
          <div key={key} className={`group group-${key}`}>
            {items.length > FOLD_AFTER ? (
              <details open={open}>
                <summary>
                  <h3>{heading}</h3>
                </summary>
                <Items items={items} group={key} />
              </details>
            ) : (
              <>
                <h3>{heading}</h3>
                <Items items={items} group={key} />
              </>
            )}
            {key === "quality" && <p className="item-detail">{QUALITIES_NOTE}</p>}
          </div>
        );
      })}
      {(view.other_question || view.questions.length > 0) && (
        <div className="questions">
          {view.other_question && <p className="hint">{view.other_question}</p>}
          {view.questions.map((q) => (
            <p key={q} className="hint">
              {q}
            </p>
          ))}
        </div>
      )}
      {view.notes.map((n) => (
        <p key={n} className="note">
          {n}
        </p>
      ))}
      {view.closing && <p className="closing">{view.closing}</p>}
    </section>
  );
}
