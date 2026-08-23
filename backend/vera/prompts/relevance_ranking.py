"""
Original prompt pair recovered from project history.
"""

RELEVANCE_RANKING_PROMPT = """Determine the relevance of the following paper candidates to the target claim.
Claim: {claim}
Paper Metadata: {metadata}
Output a relevance score between 0 and 1.
"""
