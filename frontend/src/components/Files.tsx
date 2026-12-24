import { useEffect, useRef, useState } from "react";

/** Page-1 preview: a framed image that opens larger on click. */
export function Preview({ src }: { src: string }) {
  const [open, setOpen] = useState(false);
  const close = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    close.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
  return (
    <>
      <button type="button" className="preview-frame" onClick={() => setOpen(true)} aria-label="Enlarge the page 1 preview">
        <img className="preview" src={src} alt="Page 1 preview of your tailored CV" />
      </button>
      {open && (
        <div className="lightbox" role="dialog" aria-modal="true" aria-label="Page 1 preview" onClick={() => setOpen(false)}>
          <img src={src} alt="Page 1 preview of your tailored CV, enlarged" onClick={(e) => e.stopPropagation()} />
          <button ref={close} type="button" className="lightbox-close" onClick={() => setOpen(false)}>
            Close
          </button>
        </div>
      )}
    </>
  );
}

function fileType(name: string): string {
  const ext = name.split(".").pop()?.toLowerCase();
  return ext === "pdf" ? "PDF" : ext === "docx" ? "Word" : (ext ?? "").toUpperCase();
}

export function Download({ href, name }: { href: string; name: string }) {
  return (
    <a className="download" href={href} download>
      <span className="download-type">{fileType(name)}</span>
      <span className="download-name">Download {name}</span>
    </a>
  );
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 2000);
    return () => window.clearTimeout(timer);
  }, [copied]);
  return (
    <button
      type="button"
      className="copy"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => setCopied(true), () => setCopied(false));
      }}
    >
      {copied ? "Copied" : label}
    </button>
  );
}
