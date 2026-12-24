import { useState } from "react";
import type { ProposedLine } from "../types";

/** The proposed lines with approve, edit and remove; each action becomes a chat message. */
export function ApprovalList({
  items,
  onSend,
  disabled,
}: {
  items: ProposedLine[];
  onSend: (message: string) => void;
  disabled?: boolean;
}) {
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  return (
    <section className="approval" aria-label="Proposed lines">
      <ol className="cards">
        {items.map((item) => (
          <li key={item.number} value={item.number} className="card">
            <div className="card-head">
              <span className="card-number" aria-hidden="true">
                {item.number}
              </span>
              <span className="location">{item.location}</span>
            </div>
            {editing === item.number ? (
              <form
                className="edit"
                onSubmit={(e) => {
                  e.preventDefault();
                  onSend(`change ${item.number} to ${draft}`);
                  setEditing(null);
                }}
              >
                <textarea
                  aria-label={`New text for line ${item.number}`}
                  value={draft}
                  rows={2}
                  onChange={(e) => setDraft(e.target.value)}
                />
                <div className="actions">
                  <button type="submit" className="primary" disabled={disabled || !draft.trim()}>
                    Save
                  </button>
                  <button type="button" onClick={() => setEditing(null)}>
                    Cancel
                  </button>
                </div>
              </form>
            ) : (
              <>
                <p className="line">
                  {item.kind === "correction" ? (
                    <span className="correction">
                      <del>"{item.old_text}"</del> to <ins>"{item.text}"</ins>
                    </span>
                  ) : (
                    <span className="added">"{item.text}"</span>
                  )}
                </p>
                <div className="actions">
                  <button
                    type="button"
                    disabled={disabled}
                    aria-label={`Edit line ${item.number}`}
                    onClick={() => {
                      setDraft(item.text);
                      setEditing(item.number);
                    }}
                  >
                    Edit
                  </button>
                  <button
                    type="button"
                    disabled={disabled}
                    aria-label={`Remove line ${item.number}`}
                    onClick={() => onSend(`remove ${item.number}`)}
                  >
                    Remove
                  </button>
                </div>
              </>
            )}
          </li>
        ))}
      </ol>
      <button type="button" className="primary approve-all" disabled={disabled} onClick={() => onSend("approve")}>
        Approve all
      </button>
    </section>
  );
}
