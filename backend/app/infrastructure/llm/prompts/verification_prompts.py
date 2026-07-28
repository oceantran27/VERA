"""
Prompts used during Layer 3: Verification.
Prompts are stored as plain text files under app/prompts/verification/ and loaded dynamically.
"""
from app.infrastructure.llm.prompt_loader import load_prompt

CLAIM_SEGMENTATION_PROMPT = load_prompt("verification/claim_segmentation.txt")
ENTAILMENT_JUDGMENT_PROMPT = load_prompt("verification/entailment_judgment.txt")
EXPLANATION_GENERATION_PROMPT = load_prompt("verification/explanation_generation.txt")
