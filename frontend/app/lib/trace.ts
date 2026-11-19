// Tracing: from a cited label in a written sentence back to the original abstract sentences it rests on.
// The writer lists unit ids per sentence, but a unit id such as "s1.1" repeats across papers, so a unit is found by the pair
// (paper of the label, unit id), never by the id alone.

import type { OutlineSection, Reference, ResearchReport, SentenceUnit, WriterSentence } from "./types";

export type TextPart = { kind: "text"; text: string } | { kind: "cite"; labels: string[] };

/** Matches one bracket group of labels, for example "[R3]" or "[R6, R2]". Adjacent groups ("[R8][R7]") match one by one. */
const CITATION = /\[(R\d+(?:\s*,\s*R\d+)*)\]/g;

/** Split the text of a sentence into plain text and citation groups, in order. */
export function splitCitations(text: string): TextPart[] {
  const parts: TextPart[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const start = match.index ?? 0;
    if (start > last) {
      parts.push({ kind: "text", text: text.slice(last, start) });
    }
    parts.push({ kind: "cite", labels: match[1].split(",").map((label) => label.trim()) });
    last = start + match[0].length;
  }
  if (last < text.length) {
    parts.push({ kind: "text", text: text.slice(last) });
  }
  return parts;
}

export function referenceOf(report: ResearchReport, label: string): Reference | undefined {
  return report.references.find((reference) => reference.label === label);
}

/** The original abstract sentences that the writer listed for `sentence` and that belong to the paper of `label`. */
export function unitsFor(report: ResearchReport, sentence: WriterSentence, label: string): SentenceUnit[] {
  const reference = referenceOf(report, label);
  if (!reference) {
    return [];
  }
  const listed = new Set(sentence.unit_ids);
  return (report.units ?? [])
    .filter((unit) => unit.paper_id === reference.paper_id && listed.has(unit.unit_id))
    .sort((a, b) => a.sentence_id - b.sentence_id);
}

export type ReportSection = { name: string; definition: string; sentences: WriterSentence[] };

/** The written sentences grouped by section in the order of the outline; a section the outline does not know comes last. */
export function sectionsOf(report: ResearchReport): ReportSection[] {
  const trace = report.writer_trace ?? [];
  const outline: OutlineSection[] = report.outline?.sections ?? [];
  const known = new Set(outline.map((section) => section.name));
  const sections: ReportSection[] = outline.map((section) => ({
    name: section.name,
    definition: section.definition,
    sentences: trace.filter((sentence) => sentence.section === section.name),
  }));
  for (const name of [...new Set(trace.map((sentence) => sentence.section))]) {
    if (!known.has(name)) {
      sections.push({ name, definition: "", sentences: trace.filter((sentence) => sentence.section === name) });
    }
  }
  return sections.filter((section) => section.sentences.length > 0);
}

export type AbstractSegment = { text: string; used: boolean };

/** The abstract cut into segments, marking the ones covered by the given units (their offsets point into the abstract). */
export function highlightAbstract(abstract: string, units: SentenceUnit[]): AbstractSegment[] {
  const spans = units
    .map((unit) => [unit.parent_start, unit.parent_end] as const)
    .filter(([start, end]) => start >= 0 && end <= abstract.length && start < end)
    .sort((a, b) => a[0] - b[0]);
  const segments: AbstractSegment[] = [];
  let cursor = 0;
  for (const [start, end] of spans) {
    if (start < cursor) {
      continue; // overlapping span: already shown
    }
    if (start > cursor) {
      segments.push({ text: abstract.slice(cursor, start), used: false });
    }
    segments.push({ text: abstract.slice(start, end), used: true });
    cursor = end;
  }
  if (cursor < abstract.length) {
    segments.push({ text: abstract.slice(cursor), used: false });
  }
  return segments;
}
