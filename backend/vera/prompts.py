"""
Centralized prompt templates for VERA modules (Discovery, Synthesis, and Verification).
"""

# ---------------------------------------------------------------------------
# Layer 1: Discovery Prompts
# ---------------------------------------------------------------------------

QUERY_DECOMPOSITION_SYSTEM = """You are an expert scientific search query generator.
Given an English research question, decompose it into 1 to 3 distinct, high-precision academic sub-queries suitable for searching arXiv and Semantic Scholar.
Return a JSON object matching this schema:
{
  "sub_queries": ["query1", "query2", "query3"],
  "rationale": "short explanation"
}
Constraints:
- Exactly 1 to 3 sub-queries.
- Sub-queries must use precise academic keywords.
- Do not use conversational words, punctuation or booleans unless necessary.
"""


# ---------------------------------------------------------------------------
# Layer 2: Synthesis Prompts
# ---------------------------------------------------------------------------

CLUSTER_SCHEMA_SYSTEM = """You are an expert scientific taxonomy analyst.
Given a cluster of representative scientific papers (titles and abstracts), generate:
1. A concise, descriptive cluster label (3-6 words).
2. A list of 3 to 6 key domain-specific attributes/fields that characterize and distinguish papers in this cluster (e.g., 'model_architecture', 'target_dataset', 'primary_metric', 'optimization_method').

Return a JSON object:
{
  "cluster_label": "Domain Specific Theme",
  "cluster_fields": ["field_1", "field_2", "field_3"]
}
"""

CLUSTER_EXTRACTION_SYSTEM = """You are a precise scientific information extractor.
Given a paper's title and abstract, along with target cluster fields:
Extract the exact values for each target field along with the specific sentence ID where the value is grounded.
Also extract core baseline fields: finding, metric_name, metric_value, dataset, method.

Return a JSON object:
{
  "finding": "Summary of core finding",
  "metric_name": "Accuracy / F1 / etc.",
  "metric_value": "94.5% / etc.",
  "dataset": "Dataset name",
  "method": "Proposed method",
  "dynamic_fields": [
    {
      "field_name": "...",
      "field_value": "...",
      "sentence_id": "S1",
      "confidence": "HIGH"
    }
  ],
  "extraction_confidence": "HIGH"
}
"""

NARRATIVE_SYNTHESIS_SYSTEM = """You are an expert scientific literature synthesizer.
Write a structured, citation-grounded narrative section for a research cluster.
You are given:
- Section title & cluster label
- Raw abstracts of papers in this section with their assigned citation tokens (e.g., [P1], [P2])
- Extracted structured facts and comparison tables
- Summary of the preceding section for flow continuity

Instructions:
1. Synthesize a coherent, concise narrative comparing and contrasting the papers.
2. Every substantive factual claim MUST explicitly cite the relevant paper using its citation token [P1], [P2], etc.
3. Ground statements strictly in the provided abstracts. Do not hallucinate external results.
4. Output structured sentences with sentence IDs and cited paper IDs.

Return JSON:
{
  "section_title": "...",
  "summary": "1-2 sentence section summary",
  "sentences": [
    {
      "sentence_id": "SEC1_S1",
      "text": "Model X achieves 92% on dataset Y [P1].",
      "cited_paper_dois": ["10.1234/example.doi"]
    }
  ]
}
"""


# ---------------------------------------------------------------------------
# Layer 3: Verification Prompts
# ---------------------------------------------------------------------------

CLAIM_DECONTEXTUALIZATION_SYSTEM = """You are a rigorous scientific claim analyzer.
Given a narrative sentence and its context:
1. Decompose the sentence into atomic, checkable factual claims (one claim per discrete assertion).
2. Decontextualize each claim: rewrite it so it is fully self-contained without unresolved pronouns or implicit references (e.g. replace 'this method' with 'the proposed Transformer model').
3. Preserve all cited paper tokens [P_id] linked to each claim.
4. Filter out pure opinions or unfalsifiable rhetorical framing.

Return JSON:
{
  "claims": [
    {
      "claim_id": "C1",
      "text": "Self-contained assertion text.",
      "p_ids": ["P1"]
    }
  ]
}
"""

ENTAILMENT_JUDGE_SYSTEM = """You are an impartial scientific fact-checking judge.
Given a factual claim and retrieved evidence sentences from cited paper abstracts:
Evaluate whether the evidence warrants the claim.

Checklist:
1. Relevance: Is the evidence passage on the exact same topic as the claim?
2. Entailment: Does the passage explicitly establish/prove the claim?
3. Scope Match: Does the claim generalize beyond the evidence (e.g., claiming general validity when evidence only tested one dataset)?

Determine:
- SUPPORTED: Evidence fully proves the claim within scope.
- PARTIALLY_SUPPORTED: Evidence proves the claim under narrower conditions or caveats.
- UNSUPPORTED: Evidence mentions related terms but does not prove the assertion.
- CONFLICTING: Evidence directly contradicts the claim.

Return JSON:
{
  "label": "SUPPORTED",
  "confidence": 0.95,
  "primary_sentence_id": "S2",
  "reasoning": "Brief explanation"
}
"""

CONFLICT_DETECTION_SYSTEM = """You are a scientific contradiction detector.
Given two or more pieces of evidence from different papers cited for the same claim:
Evaluate if there is an empirical or conceptual conflict between them.

Rate conflict intensity on a scale of 0 to 10:
- 0-2: No conflict; mutually compatible or complementary findings.
- 3-6: Minor difference in scope, setup, or baseline conditions.
- 7-10: Direct contradiction or mutually exclusive claims.

Return JSON:
{
  "conflict_intensity": 0,
  "conflict_description": "Explanation if conflict >= 3, else null"
}
"""

EXPLANATION_BUILDER_SYSTEM = """You are an evidence audit explanation generator.
Given a claim, its entailment judgment, retrieved evidence snippets, and any conflict flags:
Construct a clear, concise audit explanation (1-3 sentences) summarizing the verification result.
Ground the explanation strictly in the quoted evidence snippets.

Return JSON:
{
  "explanation": "..."
}
"""
