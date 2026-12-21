import { useCallback, useEffect, useRef, useState } from "react";
import { deleteMyData, forgetAnswer, loadMyData } from "../api";
import type { MyData as Data, StoredAnswer } from "../types";

const EVERYTHING = "everything";
const STATUS: Record<StoredAnswer["status"], string> = { yes: "Yes", no: "No", skipped: "Skipped" };
const reason = (error: unknown) => (error instanceof Error ? error.message : "Something went wrong.");

/** Everything stored about the user, with buttons to forget one answer or delete it all. */
export function MyData({ running, onClose, onDeleted }: { running: boolean; onClose: () => void; onDeleted: () => void }) {
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  const [asking, setAsking] = useState<string | null>(null); // an answer's key, or EVERYTHING
  const [working, setWorking] = useState(false);
  const [done, setDone] = useState("");
  const [problem, setProblem] = useState("");
  const heading = useRef<HTMLHeadingElement>(null);

  const load = useCallback(async () => {
    try {
      setData(await loadMyData());
      setFailed(false);
    } catch {
      setData(null);
      setFailed(true);
    }
  }, []);

  useEffect(() => heading.current?.focus(), []);
  useEffect(() => void load(), [load, running]); // a finished step may have stored something new

  const change = async (action: () => Promise<void>, message: string) => {
    setWorking(true);
    setDone("");
    setProblem("");
    try {
      await action();
      setDone(message);
      await load();
    } catch (error) {
      setProblem(reason(error));
    } finally {
      setWorking(false);
      setAsking(null);
      heading.current?.focus(); // the button that was used is gone
    }
  };

  const off = running || working;
  return (
    <section className="my-data" aria-labelledby="my-data-title">
      <div className="my-data-head">
        <h2 id="my-data-title" ref={heading} tabIndex={-1}>
          My data
        </h2>
        <button type="button" onClick={onClose}>
          Back to chat
        </button>
      </div>
      <p className="hint">This is what GroundCV has stored about you. It is only on this computer.</p>
      {done && (
        <p className="data-done" role="status">
          {done}
        </p>
      )}
      {problem && (
        <p className="data-problem" role="alert">
          {problem}
        </p>
      )}
      {failed && (
        <div className="data-problem" role="alert">
          <p>Your data could not be loaded.</p>
          <button type="button" onClick={() => void load()}>
            Try again
          </button>
        </div>
      )}
      {data?.empty && <p>Nothing is stored about you.</p>}
      {data && !data.empty && (
        <>
          {running && <p className="hint">You can forget or delete things when the current step is finished.</p>}
          <section className="group">
            <h3>Your answers ({data.answers.length})</h3>
            <p className="hint">GroundCV uses these for later jobs, so it does not ask you again.</p>
            <ul className="data-answers">
              {data.answers.map((answer) => (
                <li key={answer.key} className="card">
                  <p>
                    <strong>{answer.name}</strong> <span className="data-status">{STATUS[answer.status]}</span>
                  </p>
                  {answer.detail && <p>{answer.detail}</p>}
                  {answer.words && <p className="item-detail">You wrote: "{answer.words}"</p>}
                  <div className="actions">
                    {asking === answer.key ? (
                      <>
                        <button
                          type="button"
                          className="stop"
                          disabled={off}
                          aria-label={`Yes, forget ${answer.name}`}
                          onClick={() => void change(() => forgetAnswer(answer.key), `${answer.name} is forgotten.`)}
                        >
                          Yes, forget it
                        </button>
                        <button type="button" autoFocus aria-label={`Keep ${answer.name}`} onClick={() => setAsking(null)}>
                          Keep it
                        </button>
                      </>
                    ) : (
                      <button type="button" disabled={off} aria-label={`Forget ${answer.name}`} onClick={() => setAsking(answer.key)}>
                        Forget
                      </button>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          </section>
          <section className="group">
            <h3>From your CV</h3>
            {data.cv_name && (
              <p className="hint">
                Read from <span>{data.cv_name}</span>. To correct something, say it in the chat.
              </p>
            )}
            {data.groups.map((group) => (
              <details key={group.title} open>
                <summary>
                  <h4>{group.title}</h4>
                </summary>
                <ul>
                  {group.entries.map((entry, i) => (
                    <li key={i}>
                      <span>{entry.text}</span>
                      {entry.lines.length > 0 && (
                        <ul>
                          {entry.lines.map((line, j) => (
                            <li key={j}>{line}</li>
                          ))}
                        </ul>
                      )}
                    </li>
                  ))}
                </ul>
              </details>
            ))}
          </section>
          {data.score_choices.length > 0 && (
            <section className="group">
              <h3>What counts in your score</h3>
              <ul>
                {data.score_choices.map((choice) => (
                  <li key={choice.name}>
                    {choice.name}: {choice.counted ? "counted" : "not counted"}
                  </li>
                ))}
              </ul>
            </section>
          )}
          <section className="group">
            <h3>Delete everything</h3>
            <p className="hint">
              This deletes all of the above, GroundCV's copy of your CV, the current job and this conversation. Your own
              CV file and anything you downloaded stay where they are.
            </p>
            <div className="actions">
              {asking === EVERYTHING ? (
                <>
                  <button
                    type="button"
                    className="stop"
                    disabled={off}
                    onClick={() =>
                      void change(async () => {
                        await deleteMyData();
                        onDeleted();
                      }, "Everything is deleted.")
                    }
                  >
                    Yes, delete everything
                  </button>
                  <button type="button" autoFocus onClick={() => setAsking(null)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" disabled={off} onClick={() => setAsking(EVERYTHING)}>
                  Delete everything
                </button>
              )}
            </div>
          </section>
        </>
      )}
    </section>
  );
}
