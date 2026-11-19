import React, { useState } from "react";
import ReactMarkdown from "react-markdown";

import { sectionsOf, splitCitations } from "../lib/trace";
import type { ResearchReport, WriterSentence } from "../lib/types";

export type Selection = { sentence: WriterSentence; label: string };

// Colour of the relation of a sentence's group (glossary, "Edge relation"); `single` is a paper without a group.
const RELATION_STYLE: Record<string, string> = {
  alternative: "bg-slate-100 text-slate-700",
  support: "bg-teal-100 text-teal-800",
  conflict: "bg-rose-100 text-rose-800",
  builds_on: "bg-indigo-100 text-indigo-800",
  single: "bg-stone-100 text-stone-600",
};

function Sentence({ sentence, selected, showRelations, onSelect }: { sentence: WriterSentence; selected: Selection | null; showRelations: boolean; onSelect: (value: Selection) => void }) {
  return (
    <span>
      {splitCitations(sentence.text).map((part, index) =>
        part.kind === "text" ? (
          <span key={index}>{part.text}</span>
        ) : (
          <span key={index} className="whitespace-nowrap">
            [
            {part.labels.map((label, position) => {
              const active = selected?.sentence === sentence && selected.label === label;
              return (
                <React.Fragment key={label}>
                  {position > 0 ? ", " : null}
                  <button
                    type="button"
                    aria-label={`Show the evidence of ${label}`}
                    onClick={() => onSelect({ sentence, label })}
                    className={`rounded px-0.5 font-semibold text-[var(--accent)] underline decoration-dotted underline-offset-4 hover:bg-[var(--accent-soft)] ${active ? "bg-[var(--evidence)]" : ""}`}
                  >
                    {label}
                  </button>
                </React.Fragment>
              );
            })}
            ]
          </span>
        ),
      )}
      {showRelations && sentence.relation ? (
        <span className={`ml-1 rounded-full px-1.5 py-0.5 align-middle font-sans text-[10px] font-semibold uppercase tracking-wide ${RELATION_STYLE[sentence.relation] ?? "bg-stone-100 text-stone-600"}`}>
          {sentence.relation.replace("_", " ")}
        </span>
      ) : null}{" "}
    </span>
  );
}

type Props = { report: ResearchReport; selected: Selection | null; onSelect: (value: Selection) => void };

/** The written section: one block per outline section, every `[Rn]` is a button that opens its evidence. */
export default function ReportView({ report, selected, onSelect }: Props) {
  const [showRelations, setShowRelations] = useState(true);
  const sections = sectionsOf(report);

  return (
    <div>
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-2xl font-semibold">Related-work draft</h2>
        {sections.length > 0 ? (
          <label className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-[var(--muted)]">
            <input type="checkbox" checked={showRelations} onChange={(event) => setShowRelations(event.target.checked)} />
            Show relations
          </label>
        ) : null}
      </div>
      {/* A benchmark question can hold a whole abstract: show the first line and fold the rest. */}
      <details className="mt-2 rounded-xl border border-[var(--border)] bg-[var(--panel)] px-4 py-3 text-sm text-[var(--muted)]">
        <summary className="cursor-pointer truncate">{report.question}</summary>
        <p className="mt-2 whitespace-pre-line">{report.question}</p>
      </details>

      {sections.length > 0 ? (
        <div className="prose-report mt-5 space-y-6">
          {sections.map((section) => (
            <section key={section.name}>
              <h3 className="font-sans text-lg font-semibold">{section.name}</h3>
              {section.definition ? <p className="font-sans text-sm italic text-[var(--muted)]">{section.definition}</p> : null}
              <p className="mt-2">
                {section.sentences.map((sentence, index) => (
                  <Sentence key={index} sentence={sentence} selected={selected} showRelations={showRelations} onSelect={onSelect} />
                ))}
              </p>
            </section>
          ))}
        </div>
      ) : (
        // Reports saved before the sentence trace existed have only the Markdown.
        <div className="markdown prose prose-neutral mt-5 max-w-none">
          <ReactMarkdown>{report.related_work_markdown}</ReactMarkdown>
        </div>
      )}

      {report.warnings.length > 0 ? (
        <details className="mt-6 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <summary className="cursor-pointer font-semibold">{report.warnings.length} warning(s)</summary>
          <ul className="mt-2 space-y-1">
            {report.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}
