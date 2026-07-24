"""
Prompts used during Layer 2: Synthesis.
Prompts are stored as plain text files under app/prompts/synthesis/ and loaded dynamically.
"""
from app.infrastructure.llm.prompt_loader import load_prompt

STRUCTURED_EXTRACTION_PROMPT = load_prompt("synthesis/structured_extraction.txt")
NARRATIVE_SYNTHESIS_PROMPT = load_prompt("synthesis/narrative_synthesis.txt")
