// Shapes sent by the GroundCV server (conversation/engine.py Event, core/schemas.py).

export interface ResultItem {
  number: number;
  group: "matched" | "partial" | "missing" | "other";
  requirement_id: string;
  text: string;
  type: "must" | "nice";
  category: string;
  status: "matched" | "partial" | "missing";
  evidence: string;
  note: string;
}

export interface ResultsView {
  score: number | null;
  reason: string;
  items: ResultItem[];
  other_question: string;
  questions: string[];
  notes: string[];
  closing: string;
}

export interface ProposedLine {
  number: number;
  kind: string;
  location: string;
  text: string;
  old_text: string;
}

export interface ServerEvent {
  type: "progress" | "reply" | "quick_replies" | "file" | "preview" | "done";
  text?: string;
  kind?: string;
  options?: string[];
  file_id?: string;
  name?: string;
  data?: { items?: ProposedLine[] } & Partial<ResultsView>;
}

export interface Health {
  ok: boolean;
  problems: string[];
}
