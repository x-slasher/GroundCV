/** Three moving dots while the assistant works and there is no progress line to show yet. */
export function Typing() {
  return (
    <div className="bubble assistant typing" role="status" aria-label="Working on your reply">
      <span className="dot" aria-hidden="true" />
      <span className="dot" aria-hidden="true" />
      <span className="dot" aria-hidden="true" />
    </div>
  );
}
