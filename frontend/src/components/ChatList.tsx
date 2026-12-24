import { useEffect, useState } from "react";
import { byDate, type ChatInfo } from "../chats";

/** The saved chats: search, open, rename and delete. */
export function ChatList({
  chats,
  selected,
  live,
  disabled,
  problem,
  onSearch,
  onOpen,
  onRename,
  onDelete,
}: {
  chats: ChatInfo[];
  selected: string | null;
  live: string | null;
  disabled: boolean;
  problem: string;
  onSearch: (text: string) => void;
  onOpen: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
}) {
  const [search, setSearch] = useState<string | null>(null);
  const [doing, setDoing] = useState<{ id: string; what: "rename" | "delete" } | null>(null);
  const [title, setTitle] = useState("");

  useEffect(() => {
    if (search === null) return;
    const timer = window.setTimeout(() => onSearch(search), 250);
    return () => window.clearTimeout(timer);
  }, [search, onSearch]);

  const item = (chat: ChatInfo) => {
    const active = doing?.id === chat.id ? doing.what : null;
    if (active === "rename")
      return (
        <form
          className="chat-edit"
          onSubmit={(e) => {
            e.preventDefault();
            onRename(chat.id, title);
            setDoing(null);
          }}
        >
          <input aria-label="Chat name" value={title} maxLength={80} autoFocus onChange={(e) => setTitle(e.target.value)} />
          <button type="submit" disabled={!title.trim()}>
            Save
          </button>
          <button type="button" onClick={() => setDoing(null)}>
            Cancel
          </button>
        </form>
      );
    return (
      <>
        <button
          type="button"
          className="chat-open"
          title={chat.title}
          disabled={disabled}
          aria-current={selected === chat.id ? "true" : undefined}
          onClick={() => onOpen(chat.id)}
        >
          <span className="chat-title">{chat.title}</span>
          {live === chat.id && <span className="chat-live">Current</span>}
        </button>
        {active === "delete" ? (
          <div className="chat-edit">
            <p>Delete this chat and its files?</p>
            <button
              type="button"
              className="stop"
              disabled={disabled}
              onClick={() => {
                onDelete(chat.id);
                setDoing(null);
              }}
            >
              Yes, delete
            </button>
            <button type="button" autoFocus onClick={() => setDoing(null)}>
              Keep it
            </button>
          </div>
        ) : (
          selected === chat.id && (
            <div className="chat-actions">
              <button
                type="button"
                aria-label={`Rename ${chat.title}`}
                onClick={() => {
                  setTitle(chat.title);
                  setDoing({ id: chat.id, what: "rename" });
                }}
              >
                Rename
              </button>
              <button
                type="button"
                disabled={disabled}
                aria-label={`Delete ${chat.title}`}
                onClick={() => setDoing({ id: chat.id, what: "delete" })}
              >
                Delete
              </button>
            </div>
          )
        )}
      </>
    );
  };

  return (
    <nav className="chat-list" aria-label="Saved chats">
      <input
        type="search"
        aria-label="Search your chats"
        placeholder="Search your chats"
        value={search ?? ""}
        onChange={(e) => setSearch(e.target.value)}
      />
      {problem && (
        <p className="chat-problem" role="alert">
          {problem}
        </p>
      )}
      {chats.length === 0 && <p className="chat-none">No chat found.</p>}
      {byDate(chats).map((group) => (
        <section key={group.title}>
          <h2>{group.title}</h2>
          <ul>
            {group.chats.map((chat) => (
              <li key={chat.id}>{item(chat)}</li>
            ))}
          </ul>
        </section>
      ))}
    </nav>
  );
}
