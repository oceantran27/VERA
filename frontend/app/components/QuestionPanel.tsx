import React, { FormEvent, ReactNode, useState } from "react";

import type { PublicRuntimeConfig, RuntimeSettings } from "../lib/types";

const FIELD_LABEL = "mb-1 block text-xs font-semibold uppercase tracking-[0.16em] text-[var(--accent)]";
const FIELD_INPUT = "w-full rounded-lg border border-[var(--border)] bg-white px-3 py-2 text-sm";

function Field({ label, children, wide }: { label: string; children: ReactNode; wide?: boolean }) {
  return (
    <label className={wide ? "text-sm md:col-span-2" : "text-sm"}>
      <span className={FIELD_LABEL}>{label}</span>
      {children}
    </label>
  );
}

type Props = {
  question: string;
  onQuestion: (value: string) => void;
  runtime: RuntimeSettings;
  onRuntime: <K extends keyof RuntimeSettings>(key: K, value: RuntimeSettings[K]) => void;
  config: PublicRuntimeConfig | null;
  loading: boolean;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
};

/** The question form and the per-run settings (they apply to one run only). */
export default function QuestionPanel({ question, onQuestion, runtime, onRuntime, config, loading, onSubmit }: Props) {
  const [showSettings, setShowSettings] = useState(false);

  return (
    <form onSubmit={onSubmit} className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <label htmlFor="question" className={FIELD_LABEL}>
        Research question
      </label>
      <textarea
        id="question"
        value={question}
        onChange={(event) => onQuestion(event.target.value)}
        rows={5}
        className="w-full rounded-xl border border-[var(--border)] bg-white px-3 py-2 text-sm leading-6 outline-none focus:border-[var(--accent)]"
      />
      <button
        type="button"
        onClick={() => setShowSettings((current) => !current)}
        className="mt-3 text-xs font-semibold uppercase tracking-[0.16em] text-[var(--accent)]"
      >
        {showSettings ? "Hide run settings" : "Run settings"}
      </button>
      {showSettings ? (
        <div className="mt-3 space-y-3 rounded-xl border border-[var(--border)] bg-[var(--panel)] p-3">
          <div className="grid gap-3 md:grid-cols-2">
            <Field label="Provider">
              <select value={runtime.llm_provider ?? ""} onChange={(event) => onRuntime("llm_provider", event.target.value)} className={FIELD_INPUT}>
                <option value="openai">OpenAI</option>
                <option value="anthropic">Anthropic</option>
                <option value="groq">Groq</option>
                <option value="openrouter">OpenRouter</option>
              </select>
            </Field>
            <Field label="Model">
              <input value={runtime.llm_model ?? ""} onChange={(event) => onRuntime("llm_model", event.target.value)} className={FIELD_INPUT} />
            </Field>
            <Field label="API key">
              <input
                type="password"
                value={runtime.llm_api_key ?? ""}
                onChange={(event) => onRuntime("llm_api_key", event.target.value)}
                placeholder="Optional, this run only"
                className={FIELD_INPUT}
              />
            </Field>
            <Field label="Base URL">
              <input value={runtime.llm_base_url ?? ""} onChange={(event) => onRuntime("llm_base_url", event.target.value)} className={FIELD_INPUT} />
            </Field>
            <Field label="Embedding backend">
              <select value={runtime.embedding_backend ?? "auto"} onChange={(event) => onRuntime("embedding_backend", event.target.value)} className={FIELD_INPUT}>
                <option value="auto">auto</option>
                <option value="remote">remote</option>
                <option value="local">local</option>
              </select>
            </Field>
            <Field label="Embedding model">
              <input value={runtime.embedding_model ?? ""} onChange={(event) => onRuntime("embedding_model", event.target.value)} className={FIELD_INPUT} />
            </Field>
            <Field label="Local embedding model" wide>
              <input value={runtime.local_embedding_model ?? ""} onChange={(event) => onRuntime("local_embedding_model", event.target.value)} className={FIELD_INPUT} />
            </Field>
          </div>
          <p className="text-xs leading-5 text-[var(--muted)]">
            Settings apply to this run only. Server default: {config ? `${config.llm_provider}/${config.llm_model}` : "loading..."}.
          </p>
        </div>
      ) : null}
      <button
        type="submit"
        disabled={loading}
        className="mt-4 w-full rounded-full bg-[var(--accent)] px-5 py-3 text-sm font-semibold uppercase tracking-[0.16em] text-white transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60"
      >
        {loading ? "Running" : "Start research"}
      </button>
    </form>
  );
}
