import { useEffect, useRef, useState } from "react";
import { MyData } from "./components/MyData";
import { TopBar } from "./components/TopBar";
import { joinTabs } from "./tabs";

/** Closes this tab, which shows the chat again. A tab the browser won't close goes to the chat. */
function backToChat() {
  window.close();
  window.setTimeout(() => {
    if (!window.closed) window.location.assign("/");
  }, 200);
}

/** The "My data" page, in its own tab. The chat tab says when a step is running. */
export function MyDataPage() {
  const [running, setRunning] = useState(false);
  const tabs = useRef<ReturnType<typeof joinTabs> | null>(null);

  useEffect(() => {
    const joined = joinTabs((note) => note.type === "running" && setRunning(note.running));
    tabs.current = joined;
    joined.send({ type: "ask" });
    return joined.leave;
  }, []);

  return (
    <div className="app">
      <TopBar>
        <button type="button" onClick={backToChat}>
          Back to chat
        </button>
      </TopBar>
      <main className="data-page">
        <MyData running={running} onDeleted={() => tabs.current?.send({ type: "deleted" })} />
      </main>
    </div>
  );
}
