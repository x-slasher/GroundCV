export function EmptyState({ onAttach }: { onAttach: () => void }) {
  return (
    <section className="empty-state" aria-label="Getting started">
      <h2>Tailor your CV to a job</h2>
      <ol className="steps">
        <li>
          <strong>Attach your CV</strong>
          <span>A Word file (.docx). Your file is never changed; GroundCV works on a copy.</span>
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
    </section>
  );
}
