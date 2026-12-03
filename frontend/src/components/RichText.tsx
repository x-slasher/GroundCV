// Assistant text as paragraphs and simple lists. Everything is inserted as text, never as
// markup, so CV or job post text cannot add elements to the page.

type Block = { kind: "p"; lines: string[] } | { kind: "ul" | "ol"; items: { n?: number; text: string }[] };

const BULLET = /^\s*[-•*]\s+(.*)$/;
const NUMBERED = /^\s*(\d+)[.)]\s+(.*)$/;

export function blocks(text: string): Block[] {
  const out: Block[] = [];
  for (const line of text.split(/\r?\n/)) {
    const last = out[out.length - 1];
    const bullet = BULLET.exec(line);
    const numbered = NUMBERED.exec(line);
    if (bullet) {
      if (last?.kind === "ul") last.items.push({ text: bullet[1] });
      else out.push({ kind: "ul", items: [{ text: bullet[1] }] });
    } else if (numbered) {
      const item = { n: Number(numbered[1]), text: numbered[2] };
      if (last?.kind === "ol") last.items.push(item);
      else out.push({ kind: "ol", items: [item] });
    } else if (!line.trim()) {
      if (last && !(last.kind === "p" && last.lines.length === 0)) out.push({ kind: "p", lines: [] });
    } else if (last?.kind === "p") last.lines.push(line);
    else out.push({ kind: "p", lines: [line] });
  }
  return out.filter((b) => (b.kind === "p" ? b.lines.length > 0 : b.items.length > 0));
}

export function RichText({ text }: { text: string }) {
  return (
    <div className="rich-text">
      {blocks(text).map((block, i) =>
        block.kind === "p" ? (
          <p key={i}>
            {block.lines.map((line, j) => (
              <span key={j}>
                {j > 0 && <br />}
                {line}
              </span>
            ))}
          </p>
        ) : block.kind === "ul" ? (
          <ul key={i}>
            {block.items.map((item, j) => (
              <li key={j}>{item.text}</li>
            ))}
          </ul>
        ) : (
          <ol key={i}>
            {block.items.map((item, j) => (
              <li key={j} value={item.n}>
                {item.text}
              </li>
            ))}
          </ol>
        ),
      )}
    </div>
  );
}
