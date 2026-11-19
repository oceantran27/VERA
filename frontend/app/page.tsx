"use client";

import React, { FormEvent, useEffect, useState } from "react";

import EvidencePanel from "./components/EvidencePanel";
import PapersList from "./components/PapersList";
import PipelineProgress from "./components/PipelineProgress";
import PresentationPanel from "./components/PresentationPanel";
import QuestionPanel from "./components/QuestionPanel";
import ReportHistory from "./components/ReportHistory";
import ReportView, { Selection } from "./components/ReportView";
import { parseSseEvent, splitSseChunks } from "./lib/sse";
import type { PublicRuntimeConfig, ReportSearchHit, ReportSummary, ResearchReport, RuntimeSettings, StatusEvent } from "./lib/types";

const apiBase = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export default function Home() {
  const [question, setQuestion] = useState("What are the recent trends in retrieval-augmented generation for question answering?");
  const [events, setEvents] = useState<StatusEvent[]>([]);
  const [report, setReport] = useState<ResearchReport | null>(null);
  const [selected, setSelected] = useState<Selection | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<ReportSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<ReportSearchHit[]>([]);
  const [config, setConfig] = useState<PublicRuntimeConfig | null>(null);
  const [runtime, setRuntime] = useState<RuntimeSettings>({});

  useEffect(() => {
    void loadHistory();
    void loadConfig();
  }, []);

  async function loadHistory() {
    try {
      const response = await fetch(`${apiBase}/reports`);
      if (response.ok) {
        setHistory((await response.json()) as ReportSummary[]);
      }
    } catch {
      // The history is a convenience: a failed load is not shown.
    }
  }

  async function loadConfig() {
    try {
      const response = await fetch(`${apiBase}/config`);
      if (!response.ok) {
        return;
      }
      const payload = (await response.json()) as PublicRuntimeConfig;
      setConfig(payload);
      setRuntime({
        llm_provider: payload.llm_provider,
        llm_model: payload.llm_model,
        llm_base_url: payload.llm_base_url ?? "",
        llm_temperature: payload.llm_temperature,
        embedding_backend: payload.embedding_backend,
        embedding_model: payload.embedding_model ?? "",
        local_embedding_model: payload.local_embedding_model,
      });
    } catch {
      // The server defaults are only shown as a hint: a failed load is not shown.
    }
  }

  function showReport(next: ResearchReport) {
    setReport(next);
    setSelected(null);
  }

  async function loadReport(reportId: string) {
    try {
      const response = await fetch(`${apiBase}/report/${reportId}`);
      if (!response.ok) {
        throw new Error("Failed to load the saved report.");
      }
      showReport((await response.json()) as ResearchReport);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    }
  }

  /** Start a run and read its status events (SSE) until the final report arrives. */
  async function runResearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setEvents([]);
    setReport(null);
    setSelected(null);
    setError(null);

    try {
      const response = await fetch(`${apiBase}/research`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, runtime }),
      });
      if (!response.ok || !response.body) {
        throw new Error("Failed to start the pipeline.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const { events: rawEvents, remainder } = splitSseChunks(buffer);
        buffer = remainder;

        for (const rawEvent of rawEvents) {
          const parsed = parseSseEvent(rawEvent);
          if (!parsed) {
            continue;
          }
          setEvents((current) => [...current, parsed]);
          if (parsed.event === "done" && parsed.data?.report) {
            showReport(parsed.data.report as ResearchReport);
            void loadHistory();
          }
          if (parsed.event === "error") {
            throw new Error(parsed.message);
          }
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  }

  function updateRuntime<K extends keyof RuntimeSettings>(key: K, value: RuntimeSettings[K]) {
    setRuntime((current) => ({ ...current, [key]: value }));
  }

  async function searchHistory(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!searchQuery.trim()) {
      setSearchResults([]);
      return;
    }
    try {
      const response = await fetch(`${apiBase}/reports/search?query=${encodeURIComponent(searchQuery)}&limit=5`);
      if (!response.ok) {
        throw new Error("Failed to search the saved reports.");
      }
      setSearchResults((await response.json()) as ReportSearchHit[]);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unexpected error");
    }
  }

  return (
    <main className="mx-auto min-h-screen max-w-[88rem] px-5 py-8 md:px-8">
      <header className="mb-6 flex flex-col gap-1">
        <p className="text-sm font-semibold uppercase tracking-[0.3em] text-[var(--accent)]">VERA</p>
        <h1 className="text-2xl font-semibold md:text-3xl">Literature review drafts you can trace back to the abstract</h1>
        <p className="max-w-3xl text-sm leading-6 text-[var(--muted)]">
          Ask a research question. VERA finds papers, groups them, finds how they relate, and writes a related-work section in which every citation opens the original abstract
          sentences it rests on.
        </p>
      </header>

      <div className="grid gap-5 lg:grid-cols-[22rem_minmax(0,1fr)] xl:grid-cols-[22rem_minmax(0,1fr)_24rem]">
        <aside className="space-y-5">
          <QuestionPanel
            question={question}
            onQuestion={setQuestion}
            runtime={runtime}
            onRuntime={updateRuntime}
            config={config}
            loading={loading}
            onSubmit={runResearch}
          />
          <PipelineProgress events={events} loading={loading} error={error} />
          <ReportHistory history={history} results={searchResults} query={searchQuery} onQuery={setSearchQuery} onSearch={searchHistory} onOpen={(id) => void loadReport(id)} />
        </aside>

        <section className="min-w-0 space-y-5">
          {report ? (
            <>
              <PresentationPanel presentation={report.presentation} />
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6">
                <ReportView report={report} selected={selected} onSelect={setSelected} />
              </div>
              <PapersList report={report} />
            </>
          ) : (
            <div className="rounded-2xl border border-dashed border-[var(--border)] bg-[var(--surface)] p-8 text-sm leading-6 text-[var(--muted)]">
              Start a run, or open a saved report, to read the draft here.
            </div>
          )}
        </section>

        <aside className="lg:col-span-2 xl:col-span-1">
          <div className="xl:sticky xl:top-6">{report ? <EvidencePanel report={report} selected={selected} /> : null}</div>
        </aside>
      </div>
    </main>
  );
}
