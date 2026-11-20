// Types of the data the backend sends: SSE status events and the saved report (backend/app/models.py).
// Only the fields the interface reads are listed; every optional field is absent in reports saved before it existed.

export type StatusEvent = {
  event: string;
  message: string;
  report_id?: string | null;
  agent?: string | null;
  data?: Record<string, unknown>;
};

export type RuntimeSettings = {
  llm_provider?: string;
  llm_model?: string;
  llm_api_key?: string;
  llm_base_url?: string;
  llm_temperature?: number;
  embedding_backend?: string;
  embedding_model?: string;
  local_embedding_model?: string;
  semantic_scholar_api_key?: string;
  use_frame?: boolean;
};

export type PublicRuntimeConfig = {
  llm_provider: string;
  llm_model: string;
  llm_base_url?: string | null;
  llm_temperature: number;
  embedding_backend: string;
  embedding_model?: string | null;
  local_embedding_model: string;
  semantic_scholar_api_key_configured: boolean;
};

/** One original abstract sentence: the unit of evidence. `parent_start` and `parent_end` are offsets in the abstract. */
export type SentenceUnit = {
  unit_id: string;
  paper_id: string;
  sentence_id: number;
  parent_start: number;
  parent_end: number;
  text: string;
};

/** One sentence of the written section, with the units it rests on and the relation of its group. */
export type WriterSentence = {
  section: string;
  text: string;
  unit_ids: string[];
  relation?: string | null;
};

export type Paper = {
  id: string;
  title: string;
  abstract?: string | null;
  source: string;
  url?: string | null;
  year?: number | null;
};

export type Reference = {
  label: string;
  paper_id: string;
  title: string;
  source: string;
  year?: number | null;
  url?: string | null;
};

export type OutlineSection = { name: string; definition: string; paper_ids: string[] };

export type PresentationEvidence = { label: string; paper_id: string; unit_id: string; text: string };

export type PresentationItem = {
  lead: string;
  section?: string | null;
  evidence: PresentationEvidence[];
  branches: PresentationEvidence[][];
};

export type SmoothedItem = { lead: string; evidence: PresentationEvidence[]; text: string };

export type Presentation = {
  understood: PresentationItem[];
  coverage: PresentationItem[];
  approaches: PresentationItem[];
  common: PresentationItem[];
  tradeoffs: PresentationItem[];
  section_questions: PresentationItem[];
  smoothed: SmoothedItem[];
  direct_answer?: { summary: string; prompt_version?: string; model?: string } | null;
};

export type ResearchReport = {
  id: string;
  question: string;
  related_work_markdown: string;
  warnings: string[];
  papers: Paper[];
  references: Reference[];
  units?: SentenceUnit[];
  writer_trace?: WriterSentence[];
  outline?: { sections: OutlineSection[] } | null;
  query_frame?: { aspects: Array<{ label: string }> } | null;
  presentation?: Presentation | null;
};

export type ReportSummary = {
  id: string;
  question: string;
  created_at: string;
  paper_count: number;
  warning_count: number;
};

export type ReportSearchHit = { report: ReportSummary; score: number };
