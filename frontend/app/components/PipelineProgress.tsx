import React from "react";

import type { StatusEvent } from "../lib/types";

// The steps of the pipeline in order, with the phase.step numbers of the documentation (glossary, section 2).
const STEPS = [
  { agent: "Search", code: "1", label: "Find papers" },
  { agent: "Segment", code: "2.1", label: "Split abstracts into sentences" },
  { agent: "Frame", code: "2.2", label: "Read the aspects of the question", optional: true },
  { agent: "Cluster", code: "3.1", label: "Group papers into sections" },
  { agent: "Relate", code: "3.2", label: "Find relations between papers" },
  { agent: "Write", code: "4.1", label: "Write with traceable citations" },
  { agent: "Present", code: "4.2", label: "Write the smoothed texts and the direct answer", optional: true },
];

type StepState = "pending" | "running" | "done";

function stateOf(events: StatusEvent[], agent: string): StepState {
  const own = events.filter((item) => item.agent === agent);
  if (own.some((item) => item.event === "agent_completed")) return "done";
  if (own.some((item) => item.event === "agent_started")) return "running";
  return "pending";
}

const BADGE: Record<StepState, string> = {
  pending: "border-[var(--border)] text-[var(--muted)]",
  running: "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]",
  done: "border-transparent bg-[var(--accent)] text-white",
};

export default function PipelineProgress({ events, loading, error }: { events: StatusEvent[]; loading: boolean; error: string | null }) {
  const warnings = events.filter((item) => item.data?.warning === true);
  const steps = STEPS.filter((step) => !step.optional || events.some((item) => item.agent === step.agent));

  return (
    <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Pipeline</h2>
        <span className="text-xs font-semibold uppercase tracking-[0.18em] text-[var(--accent)]">{loading ? "Running" : "Idle"}</span>
      </div>
      <ol className="space-y-2">
        {steps.map((step) => {
          const state = stateOf(events, step.agent);
          const last = [...events].reverse().find((item) => item.agent === step.agent && item.event !== "agent_progress");
          return (
            <li key={step.agent} className="flex gap-3">
              <span className={`mt-0.5 inline-flex h-6 min-w-9 items-center justify-center rounded-full border px-2 text-[11px] font-semibold ${BADGE[state]}`}>
                {step.code}
              </span>
              <div className="min-w-0">
                <p className="text-sm font-medium">{step.label}</p>
                {state !== "pending" && last ? <p className="text-xs leading-5 text-[var(--muted)]">{last.message}</p> : null}
              </div>
            </li>
          );
        })}
      </ol>
      {warnings.length > 0 ? (
        <details className="mt-4 rounded-xl border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <summary className="cursor-pointer font-semibold">{warnings.length} warning(s) during the run</summary>
          <ul className="mt-2 space-y-1">
            {warnings.map((item, index) => (
              <li key={index}>{item.message}</li>
            ))}
          </ul>
        </details>
      ) : null}
      {error ? <p className="mt-4 text-sm text-red-700">{error}</p> : null}
    </div>
  );
}
