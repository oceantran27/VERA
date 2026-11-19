// Tests of the tracing helpers on a real saved report (tests/fixtures/report_vera_q.json, the report of one benchmark target
// written by the pipeline). No data is made up: every sentence, unit and offset below comes from that report.
import report from "./fixtures/report_vera_q.json";

import { parseSseEvent, splitSseChunks } from "../app/lib/sse";
import { highlightAbstract, referenceOf, sectionsOf, splitCitations, unitsFor } from "../app/lib/trace";
import type { ResearchReport } from "../app/lib/types";

const saved = report as unknown as ResearchReport;

describe("splitCitations", () => {
  it("reads one label, a group of labels and adjacent groups", () => {
    expect(splitCitations("A [R3].")).toEqual([
      { kind: "text", text: "A " },
      { kind: "cite", labels: ["R3"] },
      { kind: "text", text: "." },
    ]);
    expect(splitCitations("X [R6, R2] y")[1]).toEqual({ kind: "cite", labels: ["R6", "R2"] });
    const adjacent = splitCitations("Z [R8][R7]").filter((part) => part.kind === "cite");
    expect(adjacent).toEqual([
      { kind: "cite", labels: ["R8"] },
      { kind: "cite", labels: ["R7"] },
    ]);
  });
});

describe("tracing a citation of the saved report", () => {
  const cited = (saved.writer_trace ?? []).flatMap((sentence) =>
    splitCitations(sentence.text).flatMap((part) => (part.kind === "cite" ? part.labels.map((label) => ({ sentence, label })) : [])),
  );

  it("has citations to trace", () => {
    expect(cited.length).toBeGreaterThan(0);
  });

  it("finds, for each citation, original abstract sentences of the cited paper at their offsets", () => {
    let withUnits = 0;
    for (const { sentence, label } of cited) {
      const reference = referenceOf(saved, label);
      const paper = saved.papers.find((item) => item.id === reference?.paper_id);
      for (const unit of unitsFor(saved, sentence, label)) {
        withUnits += 1;
        expect(unit.paper_id).toBe(reference?.paper_id);
        // the unit is the original sentence: the abstract holds exactly this text at the stored offsets
        expect(paper?.abstract?.slice(unit.parent_start, unit.parent_end)).toBe(unit.text);
      }
    }
    expect(withUnits).toBeGreaterThan(0);
  });

  it("keeps two papers apart when they list the same unit id", () => {
    const shared = (saved.writer_trace ?? []).find((sentence) => new Set(splitCitations(sentence.text).flatMap((part) => (part.kind === "cite" ? part.labels : []))).size > 1);
    expect(shared).toBeDefined();
    const labels = [...new Set(splitCitations(shared!.text).flatMap((part) => (part.kind === "cite" ? part.labels : [])))];
    const papersOfUnits = labels.map((label) => new Set(unitsFor(saved, shared!, label).map((unit) => unit.paper_id)));
    for (const [index, papers] of papersOfUnits.entries()) {
      expect([...papers].every((id) => id === referenceOf(saved, labels[index])?.paper_id)).toBe(true);
    }
  });

  it("highlights exactly the used sentences and keeps the whole abstract", () => {
    const { sentence, label } = cited.find((item) => unitsFor(saved, item.sentence, item.label).length > 0)!;
    const units = unitsFor(saved, sentence, label);
    const abstract = saved.papers.find((item) => item.id === referenceOf(saved, label)?.paper_id)!.abstract!;
    const segments = highlightAbstract(abstract, units);
    expect(segments.map((segment) => segment.text).join("")).toBe(abstract);
    expect(segments.filter((segment) => segment.used).map((segment) => segment.text)).toEqual(units.map((unit) => unit.text));
  });
});

describe("sectionsOf", () => {
  it("lists the sections in the order of the outline and keeps every written sentence", () => {
    const sections = sectionsOf(saved);
    expect(sections.map((section) => section.name)).toEqual((saved.outline?.sections ?? []).map((section) => section.name).filter((name) => sections.some((s) => s.name === name)));
    expect(sections.reduce((total, section) => total + section.sentences.length, 0)).toBe(saved.writer_trace?.length);
  });
});

describe("SSE parsing", () => {
  it("keeps the unfinished event as the remainder and reads the data line", () => {
    const { events, remainder } = splitSseChunks('event: x\ndata: {"event":"done","message":"ok"}\n\nevent: y\ndata: {"ev');
    expect(events).toHaveLength(1);
    expect(remainder).toContain("event: y");
    expect(parseSseEvent(events[0])).toEqual({ event: "done", message: "ok" });
    expect(parseSseEvent(": comment")).toBeNull();
  });
});
