import { useCallback, useEffect, useRef, useState } from "react";
import { fileUrl, health as fetchHealth, openSession, sendMessage, stop, uploadFile } from "./api";
import { ApprovalList } from "./components/ApprovalList";
import { EmptyState } from "./components/EmptyState";
import { CopyButton, Download, Preview } from "./components/Files";
import { HealthBanner } from "./components/HealthBanner";
import { MyData } from "./components/MyData";
import { Progress } from "./components/Progress";
import { QuickReplies } from "./components/QuickReplies";
import { RichText } from "./components/RichText";
import { ScoreCard } from "./components/ScoreCard";
import { Typing } from "./components/Typing";
import { saveTheme, storedTheme, systemTheme, applyTheme, type Theme } from "./theme";
import type { Health, ProposedLine, ResultsView, ServerEvent } from "./types";

interface Message {
  id: number;
  role: "user" | "assistant" | "progress";
  text: string;
  kind?: string;
  view?: ResultsView;
  items?: ProposedLine[];
  file?: { id: string; name: string; preview?: boolean };
  steps?: string[];
  done?: boolean;
  startedAt?: number;
}

let nextId = 1;
const PLACEHOLDER = "Paste a job post or type a message";
const NEW_JOB_PLACEHOLDER = "Paste the new job post here";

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
  const [showData, setShowData] = useState(false);
  const [theme, setTheme] = useState<Theme>(() => storedTheme() ?? systemTheme());
  const bottom = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const textBox = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    applyTheme(storedTheme());
    openSession().then(setSession).catch(() => setSession(null));
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth({ ok: false, problems: ["The GroundCV server is not responding."] }));
  }, []);

  useEffect(() => {
    const smooth = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    bottom.current?.scrollIntoView?.({ behavior: smooth ? "smooth" : "auto" });
  }, [messages, running]);

  useEffect(() => {
    const box = textBox.current;
    if (!box) return;
    box.style.height = "auto";
    box.style.height = `${Math.min(box.scrollHeight, 220)}px`;
  }, [input]);

  const add = (message: Omit<Message, "id">) => setMessages((all) => [...all, { ...message, id: nextId++ }]);

  const finishProgress = () =>
    setMessages((all) => all.map((m) => (m.role === "progress" && !m.done ? { ...m, done: true } : m)));

  const onEvent = useCallback((event: ServerEvent) => {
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
      });
    } else if (event.type === "quick_replies") setOptions(event.options ?? []);
    else if ((event.type === "file" || event.type === "preview") && event.file_id) {
      finishProgress();
      add({ role: "assistant", text: "", file: { id: event.file_id, name: event.name ?? "file", preview: event.type === "preview" } });
    }
  }, []);

  const send = useCallback(
    async (text: string) => {
      if (!session || running || (!text.trim() && !pending)) return;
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
        await sendMessage(session, text, fileId, onEvent);
      } catch (error) {
        add({ role: "assistant", text: error instanceof Error ? error.message : "Something went wrong." });
      } finally {
        finishProgress();
        setRunning(false);
      }
    },
    [session, running, pending, onEvent],
  );

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) setPending(file);
  };

  const toggleTheme = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    saveTheme(next);
    setTheme(next);
  };

  const newJob = () => {
    // A new job starts when a job post is pasted; this only gets the box ready for it.
    setPlaceholder(NEW_JOB_PLACEHOLDER);
    textBox.current?.focus();
  };

  const onDeleted = () => {
    // The page holds the old CV and job text too.
    setMessages([]);
    setOptions([]);
    setPlaceholder(PLACEHOLDER);
  };

  const url = (id: string) => fileUrl(session ?? "", id);

  return (
    <div
      className={`app ${dragging ? "dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <header className="topbar">
        <div className="brand">
          <h1>GroundCV</h1>
          <p>Everything stays on this computer.</p>
        </div>
        <div className="topbar-actions">
          {!showData && (
            <button type="button" onClick={() => setShowData(true)}>
              My data
            </button>
          )}
          {!showData && messages.length > 0 && (
            <button type="button" onClick={newJob} disabled={running}>
              New job
            </button>
          )}
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          >
            {theme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>
      <HealthBanner health={health} />
      {showData && <MyData running={running} onClose={() => setShowData(false)} onDeleted={onDeleted} />}
      <main className="chat" hidden={showData} aria-live="polite" aria-label="Conversation">
        {messages.length === 0 && <EmptyState onAttach={() => fileInput.current?.click()} />}
        {messages.map((m) =>
          m.role === "progress" && m.done && (m.steps ?? []).length < 2 ? null : m.role === "progress" ? (
            <div key={m.id} className="bubble progress">
              <Progress steps={m.steps ?? []} done={!!m.done} startedAt={m.startedAt ?? Date.now()} />
            </div>
          ) : (
            <div key={m.id} className={`bubble ${m.role}${m.view || m.items ? " wide" : ""}`}>
              {m.view ? (
                <ScoreCard view={m.view} />
              ) : m.items ? (
                <>
                  <p className="lead">Here's what I'll add. Edit or remove any line, then approve.</p>
                  <ApprovalList items={m.items} onSend={send} disabled={running} />
                </>
              ) : m.file ? (
                m.file.preview ? <Preview src={url(m.file.id)} /> : <Download href={url(m.file.id)} name={m.file.name} />
              ) : m.role === "user" ? (
                <p className="text">{m.text}</p>
              ) : (
                <RichText text={m.text} />
              )}
              {(m.kind === "email" || m.kind === "cover_letter") && (
                <CopyButton text={m.text} label={m.kind === "email" ? "Copy email" : "Copy letter"} />
              )}
            </div>
          ),
        )}
        {running && !messages.some((m) => m.role === "progress" && !m.done) && <Typing />}
        <div ref={bottom} />
      </main>
      {!showData && <QuickReplies options={options} onPick={send} disabled={running} />}
      <form
        className="composer"
        hidden={showData}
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
        <div className="composer-box">
          {pending && (
            <span className="chip">
              <span className="chip-name">{pending.name}</span>
              <button type="button" className="chip-remove" aria-label={`Remove ${pending.name}`} onClick={() => setPending(null)}>
                ×
              </button>
            </span>
          )}
          <textarea
            ref={textBox}
            value={input}
            rows={1}
            aria-label="Message"
            placeholder={placeholder}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send(input);
              }
            }}
          />
        </div>
        <button type="button" className="attach" onClick={() => fileInput.current?.click()} aria-label="Attach a file">
          Attach
        </button>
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
  );
}
