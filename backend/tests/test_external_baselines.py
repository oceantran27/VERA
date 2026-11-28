"""External baselines of DEC-EVAL-38. The inputs are the real given papers of the OARelatedWork test split (`data/oarw/test/`); the
tests are skipped when it is absent. The calls to the model are paid and are not made here."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import run_benchmark_pipeline as runner
from app.models import Paper
from scripts import external_baselines as eb

DATA = Path("data/oarw/test")
needs_data = pytest.mark.skipif(not (DATA / "papers.json").exists(), reason="OARelatedWork test split not prepared")


def _first_target() -> tuple[str, list[Paper]]:
    raw = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    question = next(iter(raw))
    return question, [Paper(**paper) for paper in raw[question]][: runner.PAPER_LIMIT]


def test_arms_registered() -> None:
    assert set(runner.BASELINE_ARMS) == {"litllm", "grasp-lite", "surveygraph-lite", "surveygraph-short"} <= set(runner.ARMS)


@needs_data
def test_litllm_prompt_has_the_published_layout() -> None:
    question, papers = _first_target()
    prompt = eb.build_litllm_prompt(question, papers)
    assert prompt.startswith("You will be provided with an abstract of a scientific document")
    assert "in maximum 300 words.\n```Abstract: " + question in prompt
    assert prompt.endswith("```")
    for index, paper in enumerate(papers, start=1):
        assert f"[{index}]: {paper.abstract}\n" in prompt


def test_numeric_labels_become_r_labels() -> None:
    text, dropped = eb.numeric_to_r_labels("A [1]. B [2, 3]; C [4-6]; D [25]; E [0, 2].", 6)
    assert text == "A [R1]. B [R2, R3]; C [R4, R5, R6]; D ; E [R2]."
    assert dropped == [25, 0]


@needs_data
def test_converted_text_is_scored_by_the_direct_report() -> None:
    question, papers = _first_target()
    text, dropped = eb.numeric_to_r_labels("First idea [1]. Second idea [2, 3]. Unknown [99].", len(papers))
    report = runner.build_direct_report(question, papers, text, "litllm")
    assert dropped == [99]
    assert [reference.label for reference in report.references][:3] == ["R1", "R2", "R3"]
    assert report.related_work_markdown.count("- [R") == 3


def test_final_version_of_the_writer_json() -> None:
    answer = json.dumps({"comprehensive related work": "long [1]", "compressed version": "short", "final version": "### Related Work\nfinal [2]"})
    assert eb._final_version(answer).endswith("final [2]")
    broken = '{"comprehensive related work": "long [1]", "final version": "cut \\"x\\" [3]", "oops'
    assert eb._final_version(broken) == 'cut "x" [3]'
    with pytest.raises(RuntimeError):
        eb._final_version(None)


@pytest.mark.skipif(not (eb.GRASP_SRC / "GoT.py").exists(), reason="GRASP source not cloned")
def test_grasp_modules_import_and_agent_call_is_wrapped() -> None:
    from app.config import Settings

    modules = eb._load_grasp(Settings(LLM_MODEL="gpt-4o-mini", LLM_API_KEY="not-a-key"))
    assert callable(modules["writer"].Writer) and modules["agent"].agent_call.__name__ == "wrapped"


GRASP_SMOKE = DATA / "grasp-smoke.db"


@pytest.mark.skipif(not GRASP_SMOKE.exists(), reason="grasp-lite smoke run absent")
def test_author_year_citations_of_a_real_grasp_text_become_labels() -> None:
    from app.store import SQLiteReportStore
    from app.utils.sentence_tokenizer import extract_citation_labels

    store = SQLiteReportStore(str(GRASP_SMOKE))
    for summary in store.list_reports(limit=10):
        report = store.get(summary.id)
        body = report.related_work_markdown.split("## References")[0]
        text, unresolved = eb.author_year_to_r_labels(body, report.papers)
        labels = set(extract_citation_labels(text))
        assert unresolved == [] and len(labels) >= 6
        assert all(int(label[1:]) <= len(report.papers) for label in labels)
        assert "(19" not in text and "(20" not in text  # no author-year parenthesis is left


def test_latex_of_the_mekg_writer_becomes_text_with_r_labels() -> None:
    latex = (
        r"\section{Methods}\label{sec:m}" + "\n"
        r"A \textbf{fast} model \cite{R1,R3} reaches 5\% gain \citep{R2, R99}." + "\n\n\n\n"
        r"\begin{table}\begin{tabular}{ll}a & b\end{tabular}\end{table}" + "\n"
        r"Last \cite{R1}."
    )
    text, dropped = eb.latex_to_text(latex, {"R1", "R2", "R3"})
    assert text == "A fast model [R1][R3] reaches 5% gain [R2].\n\nLast [R1]."
    assert dropped == ["R99"]


def test_chat_agent_wrapper_sets_temperature_zero_and_counts() -> None:
    class Agent:
        def remote_chat(self, text_content, temperature=0.5):
            return f"Error: boom" if text_content == "bad" else f"t={temperature}"

    stats = {"calls": 0, "failed": 0}
    eb._wrap_chat_agent(Agent, stats)
    assert Agent().remote_chat("good", temperature=0.7) == "t=0"
    assert Agent().remote_chat("bad", temperature=0.3).startswith("Error:")
    assert stats == {"calls": 2, "failed": 1}


def test_surveygraph_modules_import_and_chat_agent_is_wrapped() -> None:
    if not (eb.SURVEYGRAPH_SRC / "mekg").exists():
        pytest.skip("SurveyGraph clone absent")
    settings = type("S", (), {"llm_model": "gpt-4o-mini", "api_keys": ["test-key-not-used"], "llm_base_url": None})()
    sg = eb._load_surveygraph(settings)
    assert sg["ChatAgent"].remote_chat.__name__ == "wrapped"
    assert callable(sg["RelationDiscoverer"]._analyze_pair_with_llm) and callable(sg["HybridOutlineGenerator"].generate)


def test_usage_of_the_repositories_own_calls_is_recorded_and_priced() -> None:
    import asyncio

    mark = eb.external_usage_mark()
    # SurveyGraph: the agent's own `token_monitor` hook
    class Agent:
        def __init__(self, token_monitor=None):
            self.token_monitor = token_monitor

        def remote_chat(self, text_content, temperature=0.5):
            self.token_monitor.add_token(model="gpt-4o-mini", input_tokens=1000, output_tokens=200)
            return "ok"

    eb._wrap_chat_agent(Agent, {"calls": 0, "failed": 0})
    assert Agent().remote_chat("x") == "ok"

    # GRASP: the OpenAI client of the repository, instrumented once however many calls pass through it
    class Usage:
        prompt_tokens, completion_tokens = 500, 100

    class Completions:
        async def create(self, **kwargs):
            return type("Response", (), {"usage": Usage()})()

    client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    eb._count_openai_client(client)
    eb._count_openai_client(client)
    asyncio.run(client.chat.completions.create(model="gpt-4o-mini"))

    usage = eb.external_usage_since(mark)
    assert (usage["calls"], usage["prompt_tokens"], usage["completion_tokens"]) == (2, 1500, 300)
    assert usage["cost"] > 0 and "unpriced_models" not in usage

    mark = eb.external_usage_mark()
    eb.record_external_usage("not-a-priced-model", 10, 5)
    unknown = eb.external_usage_since(mark)
    assert unknown["calls"] == 1 and unknown["cost"] == 0.0 and unknown["unpriced_models"] == ["not-a-priced-model"]


def test_fenced_table_of_the_writer_leaves_no_fence() -> None:
    latex = "Before [R1].\n\n```latex\n" + r"\begin{table}[h]" + "\n" + r"\begin{tabular}{l}a\end{tabular}" + "\n" + r"\end{table}" + "\n```\n\nAfter " + r"\cite{R2}."
    text, _ = eb.latex_to_text(latex, {"R1", "R2"})
    assert text == "Before [R1].\n\nAfter [R2]."


def test_escaping_of_the_repository_keeps_citations() -> None:
    """The repository's own `_escape_latex_special_chars` turns every `\cite` into `__PROTECTED_<n>__`; the adapter's copy restores it."""
    if not (eb.SURVEYGRAPH_SRC / "mekg").exists():
        pytest.skip("SurveyGraph clone absent")
    settings = type("S", (), {"llm_model": "gpt-4o-mini", "api_keys": ["test-key-not-used"], "llm_base_url": None})()
    generator = eb._load_surveygraph(settings)["MEKGContentGenerator"]
    latex = r"Hu and Liu \cite{R1} built a lexicon; SentiWS \cite{R2,R3} adds weights. A word like tool_code stays escaped."
    escaped = generator._escape_latex_special_chars(None, latex)
    assert r"\cite{R1}" in escaped and r"\cite{R2,R3}" in escaped and "PROTECTED" not in escaped and r"tool\_code" in escaped
    text, dropped = eb.latex_to_text(escaped, {"R1", "R2", "R3"})
    assert text.startswith("Hu and Liu [R1] built") and "[R2][R3]" in text and dropped == []


@needs_data
def test_every_prompt_the_writer_sends_is_english() -> None:
    """The prompts of the writer are recorded as the model would receive them (a recording agent in place of the paid call), for real given papers
    and a real hybrid-style outline of sections with and without papers; none of them holds a Chinese character."""
    import re

    if not (eb.SURVEYGRAPH_SRC / "mekg").exists():
        pytest.skip("SurveyGraph clone absent")
    settings = type("S", (), {"llm_model": "gpt-4o-mini", "api_keys": ["test-key-not-used"], "llm_base_url": None})()
    sg = eb._load_surveygraph(settings)
    _, papers = _first_target()
    infos = [sg["PaperInfo"].from_dict({"id": f"R{k}", "title": paper.title, "abstract": paper.abstract, "year": paper.year, "bib_name": f"R{k}"})
             for k, paper in enumerate(papers, start=1)]
    sent: list[str] = []

    class Recorder:
        def remote_chat(self, prompt, temperature=0.5):
            sent.append(prompt)
            return "ok"

    generator = sg["MEKGContentGenerator"](chat_agent=Recorder(), iter_span=10, max_workers=1)
    Section = sg["OutlineSection"]
    leaf = Section(number="1.1", title="Leaf", description="a leaf", level=2, subsections=[])
    mid = Section(number="1.2", title="Mid", description="a middle", level=2, subsections=[Section(number="1.2.1", title="A", description="a", level=3), Section(number="1.2.2", title="B", description="b", level=3)])
    top = Section(number="1", title="Top", description="a top section", level=1, subsections=[leaf, mid])
    outline = sg["SurveyOutline"](title="T", topic=_first_target()[0], sections=[top])
    papers_map = {info.paper_id: info for info in infos}
    top.paper_ids = [info.paper_id for info in infos]
    generator._generate_section_content(top, outline, papers_map, {})
    generator._generate_introduction_with_llm(top, outline, papers_map)
    generator._generate_conclusion_with_llm(top, outline, papers_map)
    generator._generate_section_with_llm(leaf, outline)
    assert len(sent) >= 8 and not [prompt[:60] for prompt in sent if re.search(r"[一-鿿]", prompt)]
    assert any(prompt.startswith("Write a short introduction (1-2 sentences)") for prompt in sent)
    assert any("(This is the beginning of the section)" in prompt and "No obvious relations" in prompt for prompt in sent)


def _recording_writer_setup():
    """The real SurveyGraph classes with a recording agent in place of the paid call, and the real given papers of the first target."""
    if not (eb.SURVEYGRAPH_SRC / "mekg").exists():
        pytest.skip("SurveyGraph clone absent")
    settings = type("S", (), {"llm_model": "gpt-4o-mini", "api_keys": ["test-key-not-used"], "llm_base_url": None})()
    sg = eb._load_surveygraph(settings)
    question, papers = _first_target()
    infos = [sg["PaperInfo"].from_dict({"id": f"R{k}", "title": paper.title, "abstract": paper.abstract, "year": paper.year, "bib_name": f"R{k}"})
             for k, paper in enumerate(papers, start=1)]
    return sg, question, papers, infos


@needs_data
def test_short_writer_has_no_comparative_analysis_and_states_the_length() -> None:
    sg, question, papers, infos = _recording_writer_setup()
    sent: list[str] = []

    class Recorder:
        def remote_chat(self, prompt, temperature=0.5):
            sent.append(prompt)
            return "ok"

    short = eb._short_generator(sg["MEKGContentGenerator"])
    assert short.__mro__[1] is sg["MEKGContentGenerator"] and "{length_words}" not in sg["MEKGContentGenerator"].CONTENT_GENERATION_PROMPT
    writer = short(chat_agent=Recorder(), iter_span=10, max_workers=1)
    writer._generate_content_for_papers(papers=infos[:12], section_title="1 S", section_desc="d", topic=question, relations_map={})
    # 12 papers, batches of 10 and 2: one prompt each, no comparative prompt (the long writer sends a third one for 5 or more papers)
    assert len(sent) == 2 and all("Write a short" not in prompt and "deeply critical" not in prompt for prompt in sent)
    assert "- Length: about 400 words" in sent[0] and "- Length: about 80 words" in sent[1]
    long_sent: list[str] = []
    Recorder.remote_chat = lambda self, prompt, temperature=0.5: long_sent.append(prompt) or "ok"
    sg["MEKGContentGenerator"](chat_agent=Recorder(), iter_span=10, max_workers=1)._generate_content_for_papers(
        papers=infos[:12], section_title="1 S", section_desc="d", topic=question, relations_map={})
    assert len(long_sent) == 3 and not any("Length: about" in prompt for prompt in long_sent)


@needs_data
def test_each_mounted_paper_gets_one_leaf_node() -> None:
    sg, question, papers, infos = _recording_writer_setup()
    Section = sg["OutlineSection"]
    leaf = Section(number="1.1", title="Lexicon construction", description="how lexicons are built", level=2, subsections=[])
    child_a = Section(number="1.2.1", title="Zero pronouns", description="zero pronoun resolution", level=3)
    child_b = Section(number="1.2.2", title="Centering", description="centering theory", level=3)
    mid = Section(number="1.2", title="Resolution", description="anaphora resolution", level=2, subsections=[child_a, child_b])
    top = Section(number="1", title="Top", description="the whole", level=1, subsections=[leaf, mid])
    outline = sg["SurveyOutline"](title="T", topic=question, sections=[top])
    keys = [info.paper_id for info in infos]
    for node in (top, leaf, mid, child_a, child_b):  # the mounting puts a paper on a section and on its subsections
        node.paper_ids = list(keys)
    chosen = eb._node_of_each_paper(outline, [{"paper_id": info.paper_id, "title": info.title, "abstract": info.abstract} for info in infos])
    assert set(chosen) == set(keys) and all(not node.subsections for node in chosen.values())


def test_bare_labels_become_bracketed_labels_only_for_given_papers() -> None:
    keys = {f"R{k}" for k in range(1, 13)}
    text, count = eb.bare_labels_to_brackets("The work by R3, which [R4] extended, and R10's model; R13 and R2D2 and UR3 stay; [R1][R2] stay; R12.", keys)
    assert text == "The work by [R3], which [R4] extended, and [R10]'s model; R13 and R2D2 and UR3 stay; [R1][R2] stay; [R12]." and count == 3
    converted, _ = eb.latex_to_text(r"A \textbf{R5} study by R6 \cite{R6}.", keys)
    assert converted == "A [R5] study by [R6] [R6]."
