import { useCallback, useEffect, useRef, useState } from "react";
import { fileUrl, health as fetchHealth, openSession, sendMessage, stop, uploadFile } from "./api";
import { deleteChat, listChats, readChat, renameChat, restore, type ChatList as Chats, type Message } from "./chats";
import { ApprovalList } from "./components/ApprovalList";
import { ChatList } from "./components/ChatList";
import { CheckReply } from "./components/CheckReply";
import { EmptyState } from "./components/EmptyState";
import { CopyButton, Download, Preview } from "./components/Files";
import { HealthBanner } from "./components/HealthBanner";
import { Progress } from "./components/Progress";
import { QuickReplies } from "./components/QuickReplies";
import { RichText } from "./components/RichText";
import { ScoreCard } from "./components/ScoreCard";
import { TopBar } from "./components/TopBar";
import { Typing } from "./components/Typing";
import { UserText } from "./components/UserText";
import { joinTabs } from "./tabs";
import type { Health, ResultsView, ServerEvent } from "./types";

let nextId = 1;
const PLACEHOLDER = "Paste a job post or type a message";
const NEW_CHAT_PLACEHOLDER = "Paste the new job post here";
const message = (error: unknown) => (error instanceof Error ? error.message : "Something went wrong.");

export default function App() {
  const [session, setSession] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState<File | null>(null);
  const [running, setRunning] = useState(false);
  const [options, setOptions] = useState<string[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [dragging, setDragging] = useState(false);
  const [placeholder, setPlaceholder] = useState(PLACEHOLDER);
  const [chats, setChats] = useState<Chats | null>(null); // null: the saved chats could not be read
  const searchText = useRef("");
  const [reading, setReading] = useState<string | null>(null); // an older chat, shown read-only
  const [kept, setKept] = useState<{ messages: Message[]; options: string[] } | null>(null); // the current chat, not saved
  const [post, setPost] = useState(""); // the job post of the older chat
  const [fresh, setFresh] = useState(false); // the next message starts a new chat
  const [resuming, setResuming] = useState(false); // a step from before a reload is still running
  const [again, setAgain] = useState(""); // a post to send once the new chat is on screen
  const [listOpen, setListOpen] = useState(false); // on a small screen
  const [listProblem, setListProblem] = useState("");
  const bottom = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const textBox = useRef<HTMLTextAreaElement>(null);
  const tabs = useRef<ReturnType<typeof joinTabs> | null>(null);
  const isRunning = useRef(false);

  useEffect(() => {
    openSession()
      .then(setSession)
      .catch(() => setSession(null));
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth({ ok: false, problems: ["The GroundCV server is not responding."] }));
  }, []);

  const refresh = useCallback(async () => {
    try {
      const got = await listChats(searchText.current);
      setChats(got);
      return got;
    } catch {
      setChats(null);
      return null;
    }
  }, []);

  const show = useCallback(async (id: string) => {
    const saved = await readChat(id);
    const got = restore(id, saved, () => nextId++);
    setMessages(got.messages);
    setPost(saved.post);
    return got;
  }, []);

  // After a reload: the current chat is shown again, also while its step is still running.
  useEffect(() => {
    void refresh().then(async (got) => {
      if (got?.running) {
        setRunning(true);
        setResuming(true);
      }
      if (!got?.live) return;
      const saved = await readChat(got.live).catch(() => null);
      if (!saved) return;
      const { messages: old, options: last } = restore(got.live, saved, () => nextId++);
      setMessages((now) => (now.length > 0 ? now : old));
      if (!got.running) setOptions((now) => (now.length > 0 ? now : last));
    });
  }, [refresh]);

  useEffect(() => {
    if (!resuming) return;
    const timer = window.setInterval(async () => {
      const got = await refresh();
      if (!got || got.running) return;
      if (got.live)
        await show(got.live).then(
          (c) => setOptions(c.options),
          () => {},
        );
      setResuming(false);
      setRunning(false);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [resuming, refresh, show]);

  useEffect(() => {
    const smooth = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const behavior = smooth ? "smooth" : "auto";
    // A finished reply is shown from its start: a long one would leave the score above the screen.
    const asked = messages.findLastIndex((m) => m.role === "user");
    const reply = running ? undefined : messages.slice(asked + 1).find((m) => m.role === "assistant");
    const start = reply && document.getElementById(`message-${reply.id}`);
    if (start) start.scrollIntoView?.({ behavior, block: "start" });
    else bottom.current?.scrollIntoView?.({ behavior });
  }, [messages, running]);

  useEffect(() => {
    const joined = joinTabs((note) => {
      if (note.type === "ask") joined.send({ type: "running", running: isRunning.current });
      else if (note.type === "deleted") {
        // The page holds the old CV and job text too.
        setMessages([]);
        setOptions([]);
        setPlaceholder(PLACEHOLDER);
        setReading(null);
        setFresh(false);
        setKept(null);
        void refresh();
      }
    });
    tabs.current = joined;
    const leaving = () => joined.send({ type: "running", running: false });
    window.addEventListener("pagehide", leaving);
    return () => {
      window.removeEventListener("pagehide", leaving);
      joined.leave();
    };
  }, [refresh]);

  useEffect(() => {
    isRunning.current = running;
    tabs.current?.send({ type: "running", running });
  }, [running]);

  useEffect(() => {
    const box = textBox.current;
    if (!box) return;
    box.style.height = "auto";
    box.style.height = `${Math.min(box.scrollHeight, 220)}px`;
  }, [input]);

  const add = (message: Omit<Message, "id">) => setMessages((all) => [...all, { ...message, id: nextId++ }]);

  const finishProgress = () =>
    setMessages((all) => all.map((m) => (m.role === "progress" && !m.done ? { ...m, done: true } : m)));

  const onEvent = useCallback(
    (event: ServerEvent) => {
      if (event.type === "progress") {
        const text = event.text ?? "";
        setMessages((all) => {
          const last = all[all.length - 1];
          if (last?.role === "progress" && !last.done)
            return [...all.slice(0, -1), { ...last, steps: [...(last.steps ?? []), text] }];
          return [...all, { id: nextId++, role: "progress", text: "", steps: [text], done: false, startedAt: Date.now() }];
        });
        return;
      }
      if (event.type === "reply") {
        const data = event.data;
        finishProgress();
        add({
          role: "assistant",
          text: event.text ?? "",
          kind: event.kind,
          view: event.kind === "results" && data && "score" in data ? (data as ResultsView) : undefined,
          items: event.kind === "additions" ? data?.items : undefined,
          savedId: event.message_id ?? undefined,
        });
      } else if (event.type === "quick_replies") setOptions(event.options ?? []);
      else if ((event.type === "file" || event.type === "preview") && event.file_id) {
        finishProgress();
        add({
          role: "assistant",
          text: "",
          file: { url: fileUrl(session ?? "", event.file_id), name: event.name ?? "file", preview: event.type === "preview" },
        });
      }
    },
    [session],
  );

  const send = useCallback(
    async (text: string) => {
      if (!session || running || reading || (!text.trim() && !pending)) return;
      setRunning(true);
      setOptions([]);
      setPlaceholder(PLACEHOLDER);
      let fileId: string | null = null;
      try {
        if (pending) {
          fileId = await uploadFile(session, pending);
          add({ role: "user", text: `Attached ${pending.name}` });
          setPending(null);
        }
        if (text.trim()) add({ role: "user", text });
        setInput("");
        const heard = (event: ServerEvent) => {
          if (event.kind !== "busy") setFresh(false); // the new chat has started
          onEvent(event);
        };
        await sendMessage(session, text, fileId, heard, fresh);
      } catch (error) {
        add({ role: "assistant", text: message(error) });
      } finally {
        finishProgress();
        setRunning(false);
        void refresh();
      }
    },
    [session, running, reading, fresh, pending, onEvent, refresh],
  );

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file && !reading) setPending(file);
  };

  const newChat = () => {
    // Nothing is sent yet: the new chat starts with its first message.
    setMessages([]);
    setOptions([]);
    setReading(null);
    setKept(null);
    setFresh(true);
    setListOpen(false);
    setPlaceholder(NEW_CHAT_PLACEHOLDER);
    window.setTimeout(() => textBox.current?.focus(), 0);
  };

  const live = chats?.live ?? null;
  const openChat = async (id: string) => {
    try {
      const current = { messages, options };
      const got = await show(id);
      if (!live && !reading && !fresh && current.messages.length > 0) setKept(current);
      setReading(id === live ? null : id);
      setOptions(id === live ? got.options : []);
      setFresh(false);
      setListOpen(false);
      setListProblem("");
      setPlaceholder(PLACEHOLDER);
    } catch (error) {
      setListProblem(message(error));
    }
  };

  const backToCurrent = () => {
    if (live) return void openChat(live);
    setMessages(kept?.messages ?? []);
    setOptions(kept?.options ?? []);
    setReading(null);
    setKept(null);
  };

  const changeList = async (action: () => Promise<unknown>) => {
    try {
      await action();
      setListProblem("");
    } catch (error) {
      setListProblem(message(error));
    }
    await refresh();
  };
  const removeChat = (id: string) =>
    changeList(async () => {
      await deleteChat(id);
      if (id === reading || (id === live && !reading)) {
        setMessages([]);
        setOptions([]);
        setReading(null);
      }
    });
  // A new chat with the older chat's post: the CV and the stored answers are used again.
  const jobAgain = () => {
    newChat();
    setAgain(post);
  };
  useEffect(() => {
    if (!again || reading || !fresh) return;
    setAgain("");
    void send(again);
  }, [again, reading, fresh, send]);
  const search = useCallback(
    (text: string) => {
      searchText.current = text;
      void refresh();
    },
    [refresh],
  );
  const hasList = !!chats && (chats.chats.length > 0 || searchText.current !== "");

  // Lines can be approved until a newer list replaces them or the CV is made.
  const openList = messages.findLast((m) => m.items || m.file)?.id;
  // A preview and its downloads are shown together.
  const fileGroup = (index: number) => {
    const end = messages.findIndex((m, i) => i > index && !m.file);
    return messages.slice(index, end === -1 ? undefined : end);
  };

  return (
    <div
      className={`app ${dragging ? "dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false); // not for a move inside
      }}
      onDrop={onDrop}
    >
      <TopBar>
        {hasList && (
          <button type="button" className="list-toggle" aria-expanded={listOpen} onClick={() => setListOpen(!listOpen)}>
            Chats
          </button>
        )}
        {messages.length > 0 && (
          <button type="button" onClick={newChat} disabled={running}>
            New chat
          </button>
        )}
        {/* Its own tab, so a running step and unsent text stay. A second click reuses that tab. */}
        <a className="button" href="/my-data/" target="groundcv-my-data">
          My data
        </a>
      </TopBar>
      <div className={`columns${hasList ? " with-list" : ""}${listOpen ? " list-open" : ""}`}>
        {hasList && (
          <ChatList
            chats={chats.chats}
            selected={reading ?? (fresh ? null : live)}
            live={live}
            disabled={running}
            problem={listProblem}
            onSearch={search}
            onOpen={(id) => void openChat(id)}
            onRename={(id, title) => void changeList(() => renameChat(id, title))}
            onDelete={(id) => void removeChat(id)}
          />
        )}
        <div className="column">
          <HealthBanner health={health} />
          <main className={`chat${messages.length === 0 ? " start" : ""}`} aria-live="polite" aria-label="Conversation">
            {messages.length === 0 && <EmptyState onAttach={() => fileInput.current?.click()} />}
            {messages.map((m, index) =>
              m.file && messages[index - 1]?.file ? null : m.role === "progress" &&
                m.done &&
                (m.steps ?? []).length < 2 ? null : m.role === "progress" ? (
                <div key={m.id} className="bubble progress">
                  <Progress steps={m.steps ?? []} done={!!m.done} startedAt={m.startedAt ?? Date.now()} />
                </div>
              ) : (
                <div
                  key={m.id}
                  id={`message-${m.id}`}
                  className={`bubble ${m.role}${m.view || m.items ? " wide" : ""}${m.file ? " files" : ""}`}
                >
                  {m.view ? (
                    <ScoreCard view={m.view} />
                  ) : m.items ? (
                    <>
                      <p className="lead">Here's what I'll add. Edit or remove any line, then approve.</p>
                      <ApprovalList items={m.items} onSend={send} disabled={running || !!reading || m.id !== openList} />
                    </>
                  ) : m.file ? (
                    <>
                      {fileGroup(index).map(({ id, file }) =>
                        file?.preview ? (
                          <Preview key={id} src={file.url} />
                        ) : (
                          file && <Download key={id} href={file.url} name={file.name} />
                        ),
                      )}
                    </>
                  ) : m.role === "user" ? (
                    <UserText text={m.text} />
                  ) : (
                    <RichText text={m.text} />
                  )}
                  {(m.kind === "email" || m.kind === "cover_letter") && (
                    <CopyButton text={m.text} label={m.kind === "email" ? "Copy email" : "Copy letter"} />
                  )}
                  {m.savedId !== undefined && <CheckReply id={m.savedId} rating={m.rating ?? ""} better={m.better ?? ""} />}
                </div>
              ),
            )}
            {running && !messages.some((m) => m.role === "progress" && !m.done) && <Typing />}
            <div ref={bottom} />
          </main>
          {reading ? (
            <div className="dock">
              <div className="read-only">
                <p>This is an earlier chat. You can read it and download its files.</p>
                {post && (
                  <button type="button" onClick={jobAgain}>
                    Start this job again
                  </button>
                )}
                {(live || kept) && (
                  <button type="button" onClick={backToCurrent}>
                    Back to the current chat
                  </button>
                )}
                <button type="button" className="primary" onClick={newChat}>
                  New chat
                </button>
              </div>
            </div>
          ) : (
            <div className="dock">
              <QuickReplies options={options} onPick={send} disabled={running} />
              <form
                className="composer"
                onSubmit={(e) => {
                  e.preventDefault();
                  void send(input);
                }}
              >
                <input
                  ref={fileInput}
                  type="file"
                  hidden
                  aria-label="Choose a file"
                  onChange={(e) => {
                    setPending(e.target.files?.[0] ?? null);
                    e.target.value = "";
                  }}
                />
                {pending && (
                  <span className="chip">
                    <span className="chip-name">{pending.name}</span>
                    <button
                      type="button"
                      className="chip-remove"
                      aria-label={`Remove ${pending.name}`}
                      onClick={() => setPending(null)}
                    >
                      ×
                    </button>
                  </span>
                )}
                <button type="button" className="attach" onClick={() => fileInput.current?.click()} aria-label="Attach a file">
                  <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
                    <path d="M20 11.5l-8.2 8.2a5 5 0 0 1-7.1-7.1l8.6-8.6a3.4 3.4 0 0 1 4.8 4.8l-8.5 8.5a1.7 1.7 0 0 1-2.4-2.4l7.7-7.7" />
                  </svg>
                  <span>Attach</span>
                </button>
                <textarea
                  ref={textBox}
                  value={input}
                  rows={1}
                  aria-label="Message"
                  placeholder={placeholder}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      void send(input);
                    }
                  }}
                />
                {running ? (
                  <button type="button" className="stop" onClick={() => session && stop(session)}>
                    Stop
                  </button>
                ) : (
                  <button type="submit" className="primary" disabled={!input.trim() && !pending}>
                    Send
                  </button>
                )}
              </form>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
