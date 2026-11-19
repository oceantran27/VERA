import React from "react";

import type { Presentation, PresentationEvidence, PresentationItem } from "../lib/types";

function Evidence({ items }: { items: PresentationEvidence[] }) {
  return (
    <ul className="mt-2 space-y-1">
      {items.map((item, index) => (
        <li key={`${item.unit_id}-${index}`} className="rounded-md bg-[var(--evidence)] px-2 py-1 text-xs leading-5">
          <span className="mr-1 font-semibold text-[var(--accent)]">[{item.label}]</span>
          {item.text}
        </li>
      ))}
    </ul>
  );
}

/** One group of the layer when the smoothing was not run: the lead and the original sentences, unchanged. */
function Group({ item }: { item: PresentationItem }) {
  const sentences = item.branches.length > 0 ? item.branches.flat() : item.evidence;
  return (
    <details className="rounded-xl border border-[var(--border)] bg-white px-3 py-2">
      <summary className="cursor-pointer text-sm font-medium">{item.lead}</summary>
      <Evidence items={sentences} />
    </details>
  );
}

const HEADING = "text-xs font-semibold uppercase tracking-[0.16em] text-[var(--muted)]";

/**
 * The presentation layer of a report from the query-frame arm: the aspects of the question and how the papers cover them,
 * then what the papers share, oppose or approach differently. Every sentence shown is an original abstract sentence; a
 * smoothed text (when the optional step ran) is shown above its sentences and never replaces them.
 */
export default function PresentationPanel({ presentation }: { presentation: Presentation | null | undefined }) {
  if (!presentation) {
    return null;
  }
  const { direct_answer: answer, smoothed, understood, coverage, approaches, common, tradeoffs } = presentation;
  const grouped: Array<[string, PresentationItem[]]> = [
    ["Different approaches", approaches],
    ["Related findings", common],
    ["Opposed findings", tradeoffs],
  ];

  return (
    <div className="space-y-5 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <h2 className="text-lg font-semibold">Overview</h2>

      {answer?.summary ? (
        <div className="rounded-xl border border-[var(--accent)] bg-[var(--accent-soft)] px-4 py-3">
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-[var(--accent)]">Quick answer · automatic summary, no citations</p>
          <p className="mt-2 text-sm leading-6">{answer.summary}</p>
          <p className="mt-2 text-xs text-[var(--muted)]">The evidence is in the sections of the draft; check a claim there before relying on it.</p>
        </div>
      ) : null}

      {understood.length > 0 ? (
        <div>
          <p className={HEADING}>How the question was read</p>
          <div className="mt-2 flex flex-wrap gap-2">
            {understood.map((item) => (
              <span key={item.lead} className="rounded-full bg-[var(--accent-soft)] px-3 py-1 text-xs font-medium text-[var(--accent)]">
                {item.lead}
              </span>
            ))}
          </div>
        </div>
      ) : null}

      {coverage.length > 0 ? (
        <div>
          <p className={HEADING}>Aspect coverage</p>
          <ul className="mt-2 space-y-1 text-sm">
            {coverage.map((item) => (
              <li key={item.lead} className="flex justify-between gap-3">
                <span className={item.evidence.length === 0 ? "text-[var(--muted)]" : ""}>{item.lead}</span>
                <span className="shrink-0 text-xs text-[var(--muted)]">{item.evidence.length} sentences</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {smoothed.length > 0 ? (
        <div>
          <p className={HEADING}>Connected statements (smoothed, with their sentences)</p>
          <div className="mt-2 space-y-2">
            {smoothed.map((item, index) => (
              <details key={index} className="rounded-xl border border-[var(--border)] bg-white px-3 py-2">
                <summary className="cursor-pointer text-sm leading-6">{item.text}</summary>
                <p className="mt-2 text-xs font-semibold uppercase tracking-[0.14em] text-[var(--muted)]">{item.lead}</p>
                <Evidence items={item.evidence} />
              </details>
            ))}
          </div>
        </div>
      ) : (
        grouped
          .filter(([, items]) => items.length > 0)
          .map(([title, items]) => (
            <div key={title}>
              <p className={HEADING}>{title}</p>
              <div className="mt-2 space-y-2">
                {items.map((item, index) => (
                  <Group key={`${item.lead}-${index}`} item={item} />
                ))}
              </div>
            </div>
          ))
      )}
    </div>
  );
}
