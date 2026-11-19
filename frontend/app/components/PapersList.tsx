import React from "react";

import type { ResearchReport } from "../lib/types";

/** The papers behind the labels `[R1]`, `[R2]`, ... of the draft. */
export default function PapersList({ report }: { report: ResearchReport }) {
  return (
    <details className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <summary className="cursor-pointer text-lg font-semibold">
        Papers <span className="text-sm font-normal text-[var(--muted)]">({report.references.length})</span>
      </summary>
      <ul className="mt-3 space-y-2">
        {report.references.map((reference) => (
          <li key={reference.paper_id} className="flex items-start justify-between gap-3 rounded-xl border border-[var(--border)] bg-white px-3 py-2">
            <div>
              <p className="text-sm font-medium">
                <span className="text-[var(--accent)]">[{reference.label}]</span> {reference.title}
              </p>
              <p className="text-xs text-[var(--muted)]">
                {reference.source}
                {reference.year ? ` · ${reference.year}` : ""}
              </p>
            </div>
            {reference.url ? (
              <a href={reference.url} target="_blank" rel="noreferrer" className="shrink-0 text-xs font-semibold text-[var(--accent)]">
                Open
              </a>
            ) : null}
          </li>
        ))}
      </ul>
    </details>
  );
}
