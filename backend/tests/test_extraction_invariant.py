import pytest
from app.models import Paper, RhetoricalType
from app.services.pipeline import ExtractionAgent
from app.utils.sentence_splitter import split_abstract_into_sentences


@pytest.fixture(scope="module")
def extraction_agent():
    return ExtractionAgent()


SAMPLE_ABSTRACTS = [
    (
        "p_scico",
        "We propose GraphAlign, a graph neural network for cross-document coreference resolution. "
        "GraphAlign is evaluated on the SciCo benchmark and achieves 78.3 B-cubed F1, outperforming prior pairwise classifiers. "
        "Our code and models are released for reproducibility."
    ),
    (
        "p_bert",
        "Language model pre-training has shown to be effective for improving many natural language processing tasks. "
        "We introduce BERT, which stands for Bidirectional Encoder Representations from Transformers. "
        "BERT obtains state-of-the-art results on eleven natural language processing tasks, including GLUE."
    ),
    (
        "p_scibert",
        "Obtaining pre-trained models on scientific text requires specialized corpora and tokenizers. "
        "We release SciBERT, a pretrained language model based on BERT trained on 1.14M papers from Semantic Scholar. "
        "SciBERT achieves state-of-the-art results on multiple NLP tasks for scientific text including SciERC."
    ),
]


def test_sentence_splitter_100_percent_substring_fidelity():
    for pid, abstract in SAMPLE_ABSTRACTS:
        sentences = split_abstract_into_sentences(abstract)
        assert len(sentences) >= 2, f"Failed to split abstract {pid}"
        for s in sentences:
            # 1. Direct substring check
            assert s.text in abstract
            # 2. Exact slice indexing check
            assert abstract[s.start_char : s.end_char] == s.text


def test_extraction_agent_grounding_invariants(extraction_agent):
    for pid, abstract in SAMPLE_ABSTRACTS:
        paper = Paper(id=pid, title=f"Title of {pid}", abstract=abstract, source="arxiv")
        claims = extraction_agent(question="irrelevant", paper=paper)

        assert len(claims) >= 2, f"No claims extracted for {pid}"

        for claim in claims:
            # Invariant 1: Claim is an exact substring of paper.abstract (0% rewriting)
            assert claim.text in abstract, f"Claim '{claim.text}' is rewritten/hallucinated!"
            assert claim.paper_id == pid

            # Invariant 2: Rhetorical type is a valid RhetoricalType enum
            assert isinstance(claim.rhetorical_type, RhetoricalType)

            # Invariant 3: Attached entities are exact substrings and strictly contained within this claim
            for entity in claim.entities:
                # Entity span exact match in abstract
                ent_start, ent_end = entity.span
                assert abstract[ent_start:ent_end] == entity.text, (
                    f"Entity span [{ent_start}:{ent_end}] in abstract does not match entity.text '{entity.text}'"
                )

                # Entity is contained within the claim text
                assert entity.text in claim.text, (
                    f"Entity '{entity.text}' attached to claim '{claim.text}' does not appear in the claim text!"
                )
