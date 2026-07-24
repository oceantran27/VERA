"""
Prompts used during Layer 1: Discovery.
Prompts are stored as plain text files under app/prompts/discovery/ and loaded dynamically.
"""
from app.infrastructure.llm.prompt_loader import load_prompt

QUERY_DECOMPOSITION_SYSTEM_PROMPT = load_prompt("discovery/query_decomposition_system.txt")
QUERY_DECOMPOSITION_USER_PROMPT = load_prompt("discovery/query_decomposition_user.txt")
RELEVANCE_RANKING_PROMPT = load_prompt("discovery/relevance_ranking.txt")
