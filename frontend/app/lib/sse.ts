import type { StatusEvent } from "./types";

/** Split a buffer of Server-Sent Events into complete events and the unfinished rest (events end with a blank line). */
export function splitSseChunks(buffer: string): { events: string[]; remainder: string } {
  const chunks = buffer.split("\n\n");
  const remainder = chunks.pop() ?? "";
  return { events: chunks, remainder };
}

/** Read the `data:` line of one event; returns null for an event without data (for example a comment line). */
export function parseSseEvent(raw: string): StatusEvent | null {
  let dataLine = "";
  for (const line of raw.split("\n")) {
    if (line.startsWith("data:")) {
      dataLine = line.slice(5).trim();
    }
  }
  return dataLine ? (JSON.parse(dataLine) as StatusEvent) : null;
}
