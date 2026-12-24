import { useState } from "react";

const LONG = 700;
const MANY_LINES = 10;

/** What the user sent. A pasted job post is folded, so it does not push the answer away. */
export function UserText({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const long = text.length > LONG || text.split("\n").length > MANY_LINES;
  return (
    <>
      <p className={`text${long && !open ? " folded" : ""}`}>{text}</p>
      {long && (
        <button type="button" className="fold" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Show less" : "Show all"}
        </button>
      )}
    </>
  );
}
