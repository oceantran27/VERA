import React from "react";

import { highlightAbstract, referenceOf, unitsFor } from "../lib/trace";
import type { ResearchReport } from "../lib/types";
import type { Selection } from "./ReportView";

/** What a cited label rests on: the original abstract sentences the writer listed, shown inside the full abstract. */
export default function EvidencePanel({ report, selected }: { report: ResearchReport; selected: Selection | null }) {
  if (!selected) {
    return (
      <div className="rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-5 text-sm leading-6 text-[var(--muted)]">
        <p className="font-semibold text-[var(--text)]">Evidence</p>
        <p className="mt-2">Click a citation such as [R1] in the text to see the original abstract sentences behind it.</p>
      </div>
    );
  }

  const reference = referenceOf(report, selected.label);
  const paper = report.papers.find((item) => item.id === reference?.paper_id);
  const units = unitsFor(report, selected.sentence, selected.label);
  const segments = paper?.abstract ? highlightAbstract(paper.abstract, units) : [];

  return (
    <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-[var(--accent)]">Evidence for [{selected.label}]</p>
      <p className="mt-2 text-sm font-semibold leading-6">{reference?.title ?? "Unknown paper"}</p>
      <p className="text-xs text-[var(--muted)]">
        {reference?.source}
        {reference?.year ? ` · ${reference.year}` : ""}
        {reference?.url ? (
          <>
            {" · "}
            <a href={reference.url} target="_blank" rel="noreferrer" className="font-semibold text-[var(--accent)]">
              Open paper
            </a>
          </>
        ) : null}
      </p>

      <p className="mt-4 rounded-lg bg-[var(--panel)] px-3 py-2 text-sm leading-6">
        <span className="font-semibold">Claim: </span>
        {selected.sentence.text}
      </p>

      {units.length > 0 ? (
        <>
          <p className="mt-4 text-xs font-semibold uppercase tracking-[0.16em] text-[var(--muted)]">Original abstract sentences used</p>
          <ul className="mt-2 space-y-2">
            {units.map((unit) => (
              <li key={unit.unit_id} className="rounded-lg border border-amber-200 bg-[var(--evidence)] px-3 py-2 text-sm leading-6">
                <span className="mr-2 text-xs font-semibold text-amber-900">sentence {unit.sentence_id}</span>
                {unit.text}
              </li>
            ))}
          </ul>
        </>
      ) : (
        <p className="mt-4 text-sm text-[var(--muted)]">The writer listed no sentence of this paper for this claim.</p>
      )}

      {segments.length > 0 ? (
        <details className="mt-4">
          <summary className="cursor-pointer text-xs font-semibold uppercase tracking-[0.16em] text-[var(--muted)]">Full abstract</summary>
          <p className="mt-2 text-sm leading-6 text-[var(--muted)]">
            {segments.map((segment, index) =>
              segment.used ? (
                <mark key={index} className="bg-[var(--evidence)] text-[var(--text)]">
                  {segment.text}
                </mark>
              ) : (
                <span key={index}>{segment.text}</span>
              ),
            )}
          </p>
        </details>
      ) : null}
    </div>
  );
}
