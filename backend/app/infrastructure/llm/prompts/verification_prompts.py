"""
Prompts used during Layer 3: Verification.
Includes prompts for claim segmentation, entailment judging, and explanation generation.
"""

CLAIM_SEGMENTATION_PROMPT = """
Segment and decontextualize the following paragraph into atomic testable scientific assertions (claims):
Text: {text}
"""

ENTAILMENT_JUDGMENT_PROMPT = """
Judge the entailment relation between the claim and the retrieved evidence.
Claim: {claim}
Evidence: {evidence}
Options: SUPPORT | REFUTE | NOT_ENOUGH_INFO
"""

EXPLANATION_GENERATION_PROMPT = """
Generate a clear, objective explanation summarizing why the evidence supports or refutes the target claim.
Claim: {claim}
Verdict: {verdict}
Evidence: {evidence}
"""
