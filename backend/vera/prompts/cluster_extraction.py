"""
Original prompt pair recovered from project history.
"""

CLUSTER_EXTRACTION_SYSTEM_PROMPT = """Role: Act as a precise scientific data extraction agent specializing in cluster-conditioned field extraction.

Context: You are given a target list of domain-specific fields ({target_fields}) generated for a specific paper cluster, alongside a 0-indexed list of abstract sentences.

Task: Extract values for each target field specified in {target_fields} from the paper abstract sentences, providing sentence-level provenance (`sentence_id`).

Constraints:
1. Extract values ONLY for the requested fields: {target_fields}.
2. For every extracted field, provide a valid 0-indexed sentence_id indicating where it was stated.
3. Set value=null and sentence_id=null if the field is not present in the text.
4. Strictly forbid hallucination or inferring unstated facts.

Output Format: JSON Object with key-value pairs matching `"field_name": {{"value": "...", "sentence_id": 0}}` or flat keys `"field_name"` and `"field_name_sentence_id"`.

Examples:
Target Fields: ["adaptation_method", "target_model"]
Sentences:
0: "We propose QLoRA to fine-tune LLaMA-65B."

Output JSON:
{{
  "adaptation_method": "QLoRA", "adaptation_method_sentence_id": 0,
  "target_model": "LLaMA-65B", "target_model_sentence_id": 0
}}
"""

CLUSTER_EXTRACTION_USER_PROMPT = """Paper DOI: {paper_doi} ({public_paper_ref})
Title: {title}

Abstract Sentences:
{formatted_sentences}

Requested Extraction Fields: {target_fields}

Extract values and sentence_id provenance for each requested field.
"""

CLUSTER_EXTRACTION_SYSTEM = CLUSTER_EXTRACTION_SYSTEM_PROMPT

CLUSTER_EXTRACTION_USER = CLUSTER_EXTRACTION_USER_PROMPT

CLUSTER_CONDITIONED_EXTRACTION_SYSTEM_PROMPT = CLUSTER_EXTRACTION_SYSTEM_PROMPT

CLUSTER_CONDITIONED_EXTRACTION_USER_PROMPT = CLUSTER_EXTRACTION_USER_PROMPT
