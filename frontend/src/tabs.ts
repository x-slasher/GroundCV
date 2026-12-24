// Messages between the chat tab and the "My data" tab. They stay inside this browser and never
// carry CV or job text: only that a step is running, or that everything was deleted.

export type TabNote = { type: "ask" } | { type: "running"; running: boolean } | { type: "deleted" };

/** Listen to the other tabs. Does nothing in a browser without BroadcastChannel; the server
 *  still refuses a change while a step is running. */
export function joinTabs(onNote: (note: TabNote) => void): { send: (note: TabNote) => void; leave: () => void } {
  if (typeof BroadcastChannel === "undefined") return { send: () => {}, leave: () => {} };
  const channel = new BroadcastChannel("groundcv");
  channel.onmessage = (event) => onNote(event.data as TabNote);
  return { send: (note) => channel.postMessage(note), leave: () => channel.close() };
}
