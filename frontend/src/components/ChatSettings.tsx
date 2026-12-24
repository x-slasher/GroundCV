import { useState } from "react";
import { setSaving, type ChatList } from "../chats";

/** On "My data": how many chats are saved, the switch, and the marked replies. */
export function ChatSettings({ list, onChange }: { list: ChatList; onChange: () => void }) {
  const [problem, setProblem] = useState("");
  const count = list.chats.length;
  return (
    <section className="group">
      <h3>Saved chats ({count})</h3>
      <p className="hint">
        Chats keep the job post, your messages and the files you got. Delete one from the list next to the chat.
      </p>
      <label className="switch">
        <input
          type="checkbox"
          checked={list.saving}
          onChange={(e) =>
            void setSaving(e.target.checked).then(
              () => {
                setProblem("");
                onChange();
              },
              () => setProblem("That could not be changed."),
            )
          }
        />
        Save new chats on this computer
      </label>
      {problem && <p role="alert">{problem}</p>}
      {count > 0 && (
        <p className="checked-replies">
          <a className="button" href="/api/checked-replies" download>
            Download checked replies
          </a>
          <span className="item-detail">
            The replies you marked good or wrong, with the messages before them. The file can hold text from your CV.
          </span>
        </p>
      )}
    </section>
  );
}
