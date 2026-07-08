"""
Prompts used during Layer 2: Synthesis.
Includes prompts for structured extraction, comparison table creation, and narrative synthesis.
"""

STRUCTURED_EXTRACTION_PROMPT = """
Extract experimental methodologies, findings, datasets, and effect sizes from this text passage:
Passage: {passage}
Return structured JSON.
"""

NARRATIVE_SYNTHESIS_PROMPT = """
Synthesize a comprehensive, structured narrative describing current scientific consensus on the topic.
Comparison Table: {table}
"""
