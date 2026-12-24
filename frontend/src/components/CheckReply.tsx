import { useState } from "react";
import { checkReply, type Rating } from "../chats";

/** Mark a saved reply good or wrong. The marks are only kept here, with the chat. */
export function CheckReply({ id, rating, better }: { id: number; rating: Rating; better: string }) {
  const [mark, setMark] = useState<Rating>(rating);
  const [text, setText] = useState(better);
  const [open, setOpen] = useState(false);
  const [note, setNote] = useState("");

  const save = async (next: Rating, answer = "") => {
    try {
      await checkReply(id, next, answer);
      setMark(next);
      setNote(next === "wrong" && answer ? "Saved. Thank you." : "");
      return true;
    } catch {
      setNote("That could not be saved.");
      return false;
    }
  };

  return (
    <div className="check">
      <button type="button" aria-pressed={mark === "good"} onClick={() => void save(mark === "good" ? "" : "good").then(() => setOpen(false))}>
        Good
      </button>
      <button
        type="button"
        aria-pressed={mark === "wrong"}
        onClick={() => void save(mark === "wrong" ? "" : "wrong", mark === "wrong" ? "" : text).then((ok) => setOpen(ok && mark !== "wrong"))}
      >
        Wrong
      </button>
      {note && <span role="status">{note}</span>}
      {open && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void save("wrong", text).then((ok) => ok && setOpen(false));
          }}
        >
          <textarea aria-label="What should the reply have been?" placeholder="What should the reply have been? (optional)" rows={2} value={text} onChange={(e) => setText(e.target.value)} />
          <button type="submit" disabled={!text.trim()}>
            Save
          </button>
        </form>
      )}
    </div>
  );
}
