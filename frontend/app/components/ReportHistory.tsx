import React, { FormEvent } from "react";

import type { ReportSearchHit, ReportSummary } from "../lib/types";

type Props = {
  history: ReportSummary[];
  results: ReportSearchHit[];
  query: string;
  onQuery: (value: string) => void;
  onSearch: (event: FormEvent<HTMLFormElement>) => void;
  onOpen: (reportId: string) => void;
};

/** Saved reports: the latest ones, and a semantic search over them (needs the vector store). */
export default function ReportHistory({ history, results, query, onQuery, onSearch, onOpen }: Props) {
  return (
    <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <h2 className="text-lg font-semibold">Saved reports</h2>
      <form onSubmit={onSearch} className="mt-3 flex gap-2">
        <input
          value={query}
          onChange={(event) => onQuery(event.target.value)}
          placeholder="Search saved reports"
          className="min-w-0 flex-1 rounded-full border border-[var(--border)] bg-white px-4 py-2 text-sm outline-none"
        />
        <button type="submit" className="rounded-full border border-[var(--border)] px-4 py-2 text-xs font-semibold uppercase tracking-[0.16em]">
          Search
        </button>
      </form>
      {results.length > 0 ? (
        <div className="mt-3 space-y-2">
          {results.map(({ report: item, score }) => (
            <button
              key={`search-${item.id}`}
              type="button"
              onClick={() => onOpen(item.id)}
              className="block w-full rounded-xl border border-[var(--border)] bg-white px-3 py-2 text-left"
            >
              <p className="line-clamp-2 text-sm font-medium">{item.question}</p>
              <p className="mt-1 text-xs text-[var(--accent)]">
                match {score.toFixed(2)} · {item.paper_count} papers
              </p>
            </button>
          ))}
        </div>
      ) : null}
      <div className="mt-3 space-y-2">
        {history.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => onOpen(item.id)}
            className="block w-full rounded-xl border border-[var(--border)] bg-white px-3 py-2 text-left hover:border-[var(--accent)]"
          >
            <p className="line-clamp-2 text-sm font-medium">{item.question}</p>
            <p className="mt-1 text-xs text-[var(--muted)]">
              {new Date(item.created_at).toLocaleString()} · {item.paper_count} papers
              {item.warning_count > 0 ? ` · ${item.warning_count} warnings` : ""}
            </p>
          </button>
        ))}
        {history.length === 0 ? <p className="text-sm text-[var(--muted)]">No saved reports yet.</p> : null}
      </div>
    </div>
  );
}
