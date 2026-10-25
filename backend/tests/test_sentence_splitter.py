from app.utils.sentence_splitter import split_abstract_into_sentences


def test_split_abstract_into_sentences_exact_offsets():
    raw_text = (
        "We propose GraphAlign, a graph neural network for cross-document coreference resolution. "
        "GraphAlign is evaluated on the SciCo benchmark e.g. achieving 78.3 B-cubed F1, outperforming prior classifiers. "
        "Our code is available at https://github.com/example."
    )
    sentences = split_abstract_into_sentences(raw_text)
    assert len(sentences) == 3

    for sent in sentences:
        # Guarantee 100% exact substring match
        extracted = raw_text[sent.start_char : sent.end_char]
        assert extracted == sent.text
        assert sent.text in raw_text

    assert sentences[0].text.startswith("We propose GraphAlign")
    assert "e.g." in sentences[1].text  # Check abbreviation was protected
    assert sentences[2].text.startswith("Our code is available")


def test_split_abstract_empty_and_whitespace():
    assert split_abstract_into_sentences("") == []
    assert split_abstract_into_sentences("   \n\t  ") == []
