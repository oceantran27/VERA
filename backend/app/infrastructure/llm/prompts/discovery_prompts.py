"""
Prompts used during Layer 1: Discovery.
Includes prompts for query decomposition and relevance ranking.
"""

QUERY_DECOMPOSITION_PROMPT = """
Decompose the scientific claim into search queries suitable for scientific engines (Semantic Scholar, arXiv).
Claim: {claim}
Generate 3 distinct search queries in JSON list format.
"""

RELEVANCE_RANKING_PROMPT = """
Determine the relevance of the following paper candidates to the target claim.
Claim: {claim}
Paper Metadata: {metadata}
Output a relevance score between 0 and 1.
"""
