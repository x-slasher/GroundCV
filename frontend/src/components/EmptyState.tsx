/** A CV page with one highlighted new line and a score: what the app does, in one picture. */
function Picture() {
  return (
    <svg className="hero-art" viewBox="0 0 380 420" aria-hidden="true">
      <path className="art-shade" d="M60 40h206l54 54v300H60z" transform="translate(10 12)" />
      <path className="art-paper" d="M60 28h206l54 54v300H60z" />
      <path className="art-fold" d="M266 28l54 54h-54z" />
      <circle className="art-fold" cx="104" cy="82" r="20" />
      <path className="art-title" d="M138 74h88" />
      <path className="art-line" d="M138 94h60M88 138h70M88 162h200M88 182h176M88 256h58M88 280h196M88 300h150M88 336h190M88 356h110" />
      <path className="art-mark" d="M84 217h208" />
      <path className="art-ink" d="M92 217h178" />
      <g transform="translate(300 300)">
        <circle className="art-badge" r="54" />
        <circle className="art-track" r="40" />
        <path className="art-score" d="M0-40A40 40 0 1 1-38 12" />
        <path className="art-tick" d="M-16 1l11 11L17-11" />
      </g>
    </svg>
  );
}

export function EmptyState({ onAttach }: { onAttach: () => void }) {
  return (
    <section className="empty-state" aria-label="Getting started">
      <div className="hero">
        <div>
          <h2>Tailor your CV to a job</h2>
          <ol className="steps">
            <li>
              <strong>Attach your CV</strong>
              <span>A Word file (.docx) or a PDF. Your file is never changed; GroundCV works on a copy.</span>
            </li>
            <li>
              <strong>Paste the job post</strong>
              <span>You get a score out of 10 and a list of what matches and what is missing.</span>
            </li>
            <li>
              <strong>Answer the questions</strong>
              <span>In your own words. Nothing is added to your CV unless you approve it.</span>
            </li>
          </ol>
          <button type="button" className="primary" onClick={onAttach}>
            Attach your CV
          </button>
        </div>
        <Picture />
      </div>
    </section>
  );
}
