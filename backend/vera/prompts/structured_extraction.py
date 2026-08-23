"""
Original prompt pair recovered from project history.
"""

STRUCTURED_EXTRACTION_SYSTEM_PROMPT = """Role: Act as an expert scientific literature information extraction specialist.

Context: You are processing a list of 0-indexed sentences from a scientific paper abstract. The Layer 2 Synthesis extraction pipeline requires sentence-level provenance (sentence_id) to verify every extracted claim.

Task: Extract structured scientific metadata attributes (`method`, `approach_type`, `dataset`, `metric`, `contribution`, and `results` array) strictly from the provided abstract sentences.

Constraints:
1. Extract attributes ONLY if explicitly stated in the sentences. If unstated, set value=null and sentence_id=null.
2. Every non-null scalar attribute MUST provide its exact 0-indexed sentence_id.
3. Output flat JSON key pairs (e.g., method and method_sentence_id). Do NOT wrap scalar attributes in nested objects like {'value': ..., 'sentence_id': ...}.
4. Do NOT extract limitations. Do NOT invent facts or use external background knowledge.

Output Format: JSON object adhering to the schema.

Examples:
Input Sentences:
0: "We introduce LoRA for parameter-efficient fine-tuning."
1: "LoRA achieves 88.5% accuracy on GLUE."

Output JSON:
{
  "method": "LoRA", "method_sentence_id": 0,
  "approach_type": "parameter-efficient fine-tuning", "approach_type_sentence_id": 0,
  "dataset": "GLUE", "dataset_sentence_id": 1,
  "metric": "accuracy", "metric_sentence_id": 1,
  "contribution": "introduce LoRA", "contribution_sentence_id": 0,
  "results": [{"metric_name": "accuracy", "value": "88.5%", "dataset": "GLUE", "condition": null, "sentence_id": 1}]
}
"""

STRUCTURED_EXTRACTION_USER_PROMPT = """Paper DOI: {paper_doi}
Paper Reference: {public_paper_ref}
Title: {title}

Abstract Sentences:
{formatted_sentences}

Extract the structured paper attributes as JSON according to the schema.
"""
