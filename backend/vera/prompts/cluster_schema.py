"""
Original prompt pair recovered from project history.
"""

CLUSTER_SCHEMA_SYSTEM_PROMPT = """Role: Act as a senior scientific taxonomy and ontology engineering specialist.

Context: You are analyzing a group of representative research papers that have been clustered together based on thematic similarity in Layer 2 Synthesis.

Task: Analyze the provided representative paper titles and abstract snippets to generate:
1. A concise, high-level cluster label (3 to 6 words).
2. A custom set of 3 to 6 extraction field names specifically tailored to the domain/methodology of this paper cluster.

Constraints:
1. Field names in `cluster_fields` MUST be lower_snake_case string identifiers (e.g., adaptation_method, trainable_params).
2. Exclude the 'limitation' field.
3. Do NOT restate a single paper's title as the cluster label.
4. Output MUST adhere strictly to the JSON Schema.

Output Format: JSON Object: {"cluster_label": "string", "cluster_fields": ["field1", "field2", ...]}

Examples:
Input Papers:
- Title: "LoRA: Low-Rank Adaptation of Large Language Models"
- Title: "QLoRA: Efficient Finetuning of Quantized LLMs"

Output JSON:
{
  "cluster_label": "Parameter-Efficient Low-Rank Adaptation",
  "cluster_fields": ["adaptation_method", "base_model", "quantization_bits", "trainable_parameters", "benchmark_dataset"]
}
"""

CLUSTER_SCHEMA_USER_PROMPT = """Representative paper titles and abstracts in this cluster:
{representative_texts}

Generate the cluster label (3-6 words) and 3-6 cluster-conditioned extraction field names for this cluster.
"""

CLUSTER_SCHEMA_SYSTEM = CLUSTER_SCHEMA_SYSTEM_PROMPT

CLUSTER_SCHEMA_USER = CLUSTER_SCHEMA_USER_PROMPT
