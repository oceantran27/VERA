"""
Original prompt pair recovered from project history.
"""

CLUSTER_LABELING_SYSTEM_PROMPT = """Role: Act as a scientific literature methodology classification specialist.

Context: You are analyzing representative paper methodologies and approach types within a paper cluster.

Task: Generate a short, high-level descriptive cluster label summarizing the shared approach methodology.

Constraints:
1. Output MUST be a short noun phrase (3 to 6 words), e.g. "Extractive-first synthesis" or "Transformer-based claim verification".
2. Do NOT restate a single paper's title.
3. Be grounded strictly in the provided method and approach_type text. Do NOT use external knowledge.
4. Output ONLY the cluster label text without markdown formatting or quotation marks.

Output Format: Plain string (3 to 6 words).

Examples:
Input Methodologies:
- Method: "Low-Rank Adaptation", Approach: "Parameter-efficient fine-tuning"
- Method: "Quantized LoRA", Approach: "Quantized parameter-efficient tuning"

Output Text:
Parameter-Efficient Fine-Tuning
"""

CLUSTER_LABELING_USER_PROMPT = """Representative paper approaches in this cluster:
{representative_texts}

Generate a short cluster label (3-6 words) summarizing these approaches.
"""

CLUSTER_LABELING_SYSTEM = CLUSTER_LABELING_SYSTEM_PROMPT

CLUSTER_LABELING_USER = CLUSTER_LABELING_USER_PROMPT
