"""External baselines of DEC-EVAL-38 and DEC-EVAL-39 (design.md sections 8 and 9): `litllm`, `grasp-lite` and `surveygraph-lite`.

Both return plain text with `[Rk]` labels, `k` being the order number of the given paper; `run_benchmark_pipeline.py` turns that text
into a `ResearchReport` with `build_direct_report`. A baseline prompt is used as published and is not tuned.
"""

from __future__ import annotations

import asyncio
import importlib.machinery
import json
import os
import re
import unicodedata
import sys
import threading
import types
from pathlib import Path
from typing import Any

from app.config import Settings
from app.models import Paper

# --- Usage of the calls the repositories make themselves (DEC-EVAL-37) ---------------------------------------------------------
# `litllm` calls the model through `complete_text`, which DSPy's call history counts (`app.llm.llm_usage_since`). The calls of GRASP
# (its own OpenAI client) and of SurveyGraph (its own `ChatAgent`) do not go through it, so the two wrappers below record the tokens the
# provider reports for every answered call, and the runner adds them to the per-target usage row. A call that raised (rate limit, 5xx) has no
# usage and is not counted; the provider bill is the check.
_usage_lock = threading.Lock()
_usage_by_model: dict[str, dict[str, int]] = {}


def record_external_usage(model: str | None, prompt_tokens: int, completion_tokens: int) -> None:
    with _usage_lock:
        row = _usage_by_model.setdefault(str(model or ""), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        row["calls"] += 1
        row["prompt_tokens"] += int(prompt_tokens or 0)
        row["completion_tokens"] += int(completion_tokens or 0)


def external_usage_mark() -> dict[str, dict[str, int]]:
    with _usage_lock:
        return {model: dict(row) for model, row in _usage_by_model.items()}


def external_usage_since(mark: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Calls, tokens and cost (USD, litellm price table of the model) of the repositories' own calls since `mark`. A model without a price gives
    cost 0 for its calls and is listed in `unpriced_models`, so a zero is never read as a free run."""
    import litellm

    totals: dict[str, Any] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    unpriced: list[str] = []
    for model, row in external_usage_mark().items():
        before = mark.get(model, {})
        delta = {key: row[key] - before.get(key, 0) for key in row}
        if not delta["calls"]:
            continue
        for key, value in delta.items():
            totals[key] += value
        try:
            prompt_cost, completion_cost = litellm.cost_per_token(model=model, prompt_tokens=delta["prompt_tokens"], completion_tokens=delta["completion_tokens"])
            totals["cost"] += prompt_cost + completion_cost
        except Exception:  # litellm raises for a model that is not in its price table
            unpriced.append(model)
    if unpriced:
        totals["unpriced_models"] = unpriced
    return totals


def _count_openai_client(client: Any) -> None:
    """Make `client.chat.completions.create` record the usage of each answer (once per client)."""
    if not hasattr(client, "chat"):
        return
    create = client.chat.completions.create
    if getattr(create, "counts_usage", False):
        return

    async def counted(*args: Any, **kwargs: Any) -> Any:
        response = await create(*args, **kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            record_external_usage(kwargs.get("model"), usage.prompt_tokens, usage.completion_tokens)
        return response

    counted.counts_usage = True  # type: ignore[attr-defined]
    client.chat.completions.create = counted


class _SurveyGraphTokenMonitor:
    """The `token_monitor` hook of SurveyGraph's `ChatAgent`: it calls `add_token` with the usage of each answer."""

    def add_token(self, model: str, input_tokens: int, output_tokens: int, **_: Any) -> None:
        record_external_usage(model, input_tokens, output_tokens)


# --- LitLLM (shubhamagarwal92/LitLLM, resources/prompts.json key `vanilla_template`, verbatim) ---------------------------------
LITLLM_MAX_WORDS = 300  # `max_tokens` default of the repository's app.py, which the template states as a number of words
LITLLM_VANILLA_TEMPLATE = (
    "You will be provided with an abstract of a scientific document and other references papers in triple quotes. Your task is to write "
    "the related work section of the document using only the provided abstracts and other references papers. Please write the related "
    "work section creating a cohesive storyline by doing a critical analysis of prior work comparing the strengths and weaknesses while "
    "also motivating the proposed approach. You should cite the other related documents as [#] whenever you are referring it in the "
    "related work. Do not write it as Reference #. Do not cite abstract. Do not include any extra notes or newline characters at the "
    "end. Do not copy the abstracts of reference papers directly but compare and contrast to the main work concisely. Do not provide the "
    "output in bullet points. Do not provide references at the end. Please cite all the provided reference papers. Provide the output "
    "in maximum {max_tokens} words."
)


def build_litllm_prompt(question: str, papers: list[Paper], max_words: int = LITLLM_MAX_WORDS) -> str:
    """The user message of `app.py` (`format_abstracts_as_references` and `format_prompt`): the question stands for the abstract of
    the target document and each given paper is `[k]: abstract`. The app's generic system message is not sent (one user message)."""
    cite_text = "".join(f"[{index}]: {paper.abstract}\n" for index, paper in enumerate(papers, start=1))
    return f"{LITLLM_VANILLA_TEMPLATE.format(max_tokens=max_words)}\n```Abstract: {question} \n {cite_text}```"


_NUMERIC_GROUP = re.compile(r"\[(\s*\d+\s*(?:[,;]\s*\d+\s*|[-–]\s*\d+\s*)*)\]")


def numeric_to_r_labels(text: str, paper_count: int) -> tuple[str, list[int]]:
    """`[1, 3]` and `[2-4]` become `[R1, R3]` and `[R2, R3, R4]`; a number outside 1..paper_count is dropped and returned."""
    dropped: list[int] = []

    def convert(match: re.Match) -> str:
        numbers: list[int] = []
        for part in re.split(r"[,;]", match.group(1)):
            bounds = [int(value) for value in re.findall(r"\d+", part)]
            if len(bounds) == 2 and bounds[0] <= bounds[1] <= bounds[0] + 100:
                numbers.extend(range(bounds[0], bounds[1] + 1))
            else:
                numbers.extend(bounds)
        kept = [number for number in numbers if 1 <= number <= paper_count]
        dropped.extend(number for number in numbers if not 1 <= number <= paper_count)
        return "[" + ", ".join(f"R{number}" for number in kept) + "]" if kept else ""

    return _NUMERIC_GROUP.sub(convert, text), dropped


_NAME = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_NARRATIVE = re.compile(rf"({_NAME})(?:,? (?:and|&) {_NAME}|,? et al\.?)?,?\s*$")  # the names before "(2003)"
_PAREN_YEAR = re.compile(r"\(([^()]*?\d{4}[a-z]?[^()]*?)\)")
_BARE_YEAR = re.compile(r"^(\d{4})[a-z]?$")
_NAME_YEAR = re.compile(rf"(?:^|\s)({_NAME})(?:,? (?:and|&) {_NAME}|,? et al\.?)?,?\s+(\d{{4}})[a-z]?\s*$")


def _fold(name: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", name) if not unicodedata.combining(ch)).lower()


def author_year_to_r_labels(text: str, papers: list[Paper]) -> tuple[str, list[str]]:
    """GRASP's writer chooses numeric or author-year citations from its source text. An author-year citation is matched to the given
    paper by the surname of the first author and the year: `Turney and Littman (2003)` becomes `Turney and Littman [R2]` and
    `(Remus et al., 2010; Wilson, 2008)` becomes `[R6, R7]`. A citation that matches no paper or more than one is left as written
    and returned."""
    index: dict[tuple[str, int], list[int]] = {}
    for k, paper in enumerate(papers, start=1):
        if paper.authors and paper.year is not None and paper.authors[0].split():
            index.setdefault((_fold(paper.authors[0].split()[-1]), paper.year), []).append(k)
    unresolved: list[str] = []

    def lookup(surname: str, year: str) -> int | None:
        found = index.get((_fold(surname), int(year)), [])
        if len(found) != 1:
            unresolved.append(f"{surname} {year}")
            return None
        return found[0]

    def convert(match: re.Match) -> str:
        content = match.group(1).strip()
        bare = _BARE_YEAR.match(content)
        if bare:  # "Surname (2003)": the name stands before the parenthesis
            name = _NARRATIVE.search(text[: match.start()])
            k = lookup(name.group(1), bare.group(1)) if name else None
            if name is None:
                unresolved.append(content)
            return f"[R{k}]" if k else match.group(0)
        ks: list[int] = []
        for part in content.split(";"):
            found = _NAME_YEAR.search(part.strip())
            k = lookup(found.group(1), found.group(2)) if found else None
            if found is None:
                unresolved.append(part.strip())
            if k and k not in ks:
                ks.append(k)
        return "[" + ", ".join(f"R{k}" for k in ks) + "]" if ks else match.group(0)

    return _PAREN_YEAR.sub(convert, text), unresolved


# --- GRASP (LVenum/related_work_generation) ------------------------------------------------------------------------------------
GRASP_SRC = Path(os.environ.get("GRASP_SRC") or Path(__file__).resolve().parents[2] / "cloned_repos" / "GRASP" / "src")
GRASP_CONCURRENCY = 16  # simultaneous calls; the repository sends every pairwise relation call at once
_grasp: dict[str, Any] = {}


def _stub_unused_providers() -> None:
    """`agent.py` and `GoT.py` import the Gemini and Anthropic clients and `datasets` at the top. Only the OpenAI client is used here,
    so a missing package is replaced by an empty module that carries the names the import lines ask for."""
    class Unused(Exception):
        pass

    def stub(name: str, **attrs: Any) -> None:
        try:
            __import__(name)
            return
        except ImportError:
            pass
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)  # `transformers` probes optional packages with find_spec
        module.__dict__.update(attrs)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)

    stub("anthropic", AsyncAnthropic=object, RateLimitError=Unused, InternalServerError=Unused, APITimeoutError=Unused)
    stub("google")
    stub("google.api_core")
    stub("google.api_core.exceptions", InternalServerError=Unused, ResourceExhausted=Unused, ServiceUnavailable=Unused)
    stub("google.genai", Client=object)
    stub("google.genai.types")
    stub("datasets")


def _load_grasp(settings: Settings) -> dict[str, Any]:
    """Import the repository's modules once, give them the API key of `settings` and wrap `agent.agent_call` (see `_wrap_agent_call`)."""
    if _grasp:
        return _grasp
    if not (GRASP_SRC / "GoT.py").exists():
        raise RuntimeError(f"GRASP source not found at {GRASP_SRC} (clone LVenum/related_work_generation there or set GRASP_SRC).")
    if "gpt" not in settings.llm_model.lower() or not settings.api_keys:
        raise RuntimeError("grasp-lite uses the repository's own OpenAI client: LLM_MODEL must be a gpt model and LLM_API_KEY set.")
    os.environ.setdefault("OPENAI_API_KEY", settings.api_keys[0])
    _stub_unused_providers()
    sys.path.insert(0, str(GRASP_SRC))
    try:
        import agent, GoT, ACPN, prompts, writer  # noqa: E401  (modules of the repository)
    finally:
        sys.path.remove(str(GRASP_SRC))
    _grasp.update(agent=agent, GoT=GoT, ACPN=ACPN, prompts=prompts, writer=writer, calls=0)
    _wrap_agent_call(agent)
    return _grasp


def _wrap_agent_call(agent: Any) -> None:
    """`GoT.py` and `ACPN.py` call `agent.agent_call` through the module. The wrapper (1) sets temperature 0 where the repository leaves
    the API default, as `DEC-MODEL-05` requires, (2) limits simultaneous calls and (3) counts them. The repository files are not edited."""
    original = agent.agent_call
    gate: dict[str, asyncio.Semaphore] = {}

    async def wrapped(*args: Any, temperature: float | None = None, **kwargs: Any) -> Any:
        semaphore = gate.setdefault("s", asyncio.Semaphore(GRASP_CONCURRENCY))
        async with semaphore:
            if args:
                _count_openai_client(args[0])
            _grasp["calls"] += 1
            return await original(*args, temperature=0 if temperature is None else temperature, **kwargs)

    agent.agent_call = wrapped


def _propagate_metadata(graph: Any, meta_of: dict[str, dict]) -> Any:
    """`propagate_metadata_to_all_nodes` of `run.py` (not importable: `run.py` imports files the repository does not contain):
    every node of a paper's chain starts with `|||paper_id:..; author:<surname>; year:..|||`."""
    nodes_of: dict[str, set] = {}
    for u, v, data in graph.edges(data=True):
        if data.get("kind") == "seq" and data.get("paper"):
            nodes_of.setdefault(str(data["paper"]), set()).update((u, v))
    for paper_id, nodes in nodes_of.items():
        meta = meta_of.get(paper_id, {})
        authors = meta.get("authors") or []
        prefix = f"|||paper_id:{paper_id}; author:{authors[0].split()[-1] if authors else 'Unknown'}; year:{meta.get('year', 'Unknown')}||| "
        for node in nodes:
            text = graph.nodes[node].get("text", "")
            if not text.startswith("|||"):
                graph.nodes[node]["text"] = prefix + text
    return graph


def _final_version(answer: str | None) -> str:
    """The `final version` of the writer's JSON, with the regex fallback of `run.py` and its `comprehensive` fallback."""
    if not answer:
        raise RuntimeError("the GRASP writer returned no answer")
    try:
        versions = json.loads(answer)
        return (versions.get("final version") or versions.get("comprehensive related work") or "").strip()
    except json.JSONDecodeError:
        def field(name: str) -> str:
            match = re.search(rf'"{re.escape(name)}"\s*:\s*"((?:[^"\\]|\\.|\\n)*)"', answer, re.DOTALL)
            return match.group(1).replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\").strip() if match else ""
        return field("final version") or field("comprehensive related work")


async def run_grasp_lite(settings: Settings, question: str, papers: list[Paper]) -> tuple[str, dict[str, Any]]:
    """GRASP on the given papers: GoT, pruned GoT, ACPN, one writer call. Returns the text with `[Rk]` labels and diagnostics."""
    grasp = _load_grasp(settings)
    grasp["calls"] = 0
    # One paper = one section `Abstract`. Its id is its order number k, which is also its citation key.
    ref_meta = [
        {"ref_id": str(k), "k": k, "title": paper.title, "authors": paper.authors, **({"year": paper.year} if paper.year is not None else {})}
        for k, paper in enumerate(papers, start=1)
    ]
    meta_of = {item["ref_id"]: item for item in ref_meta}
    refs = {item["ref_id"]: "|||" + str(item) + "|||" + json.dumps({"Abstract": paper.abstract}) for item, paper in zip(ref_meta, papers)}
    source = {"Abstract": question}

    model = settings.llm_model
    writer = grasp["writer"].Writer(llm_model=model, use_transformer=False, use_got=True, stop_papers=[])  # as `run.py` with `--edge llm`
    got, acpn = writer.GoT, writer.ACPN

    graph = _propagate_metadata(await got.get_graph(list(refs.items()), {}, {}), meta_of)
    pruned, method = got.prune_graph(graph)
    relations = await acpn.build_acpn(refs, {}, graph)  # built on the unpruned graph, as in `run.py`
    answer = await writer.draft_related_work(citing_topic=got.overall_topic, got=pruned, acpn=relations, length="", citation_info=ref_meta, source=source)

    text = _final_version(answer)
    if not text:
        raise RuntimeError("the GRASP writer's final version is empty")
    text = re.sub(r"^\s*#+\s*Related Work\s*\n", "", text, count=1, flags=re.IGNORECASE)
    text, dropped = numeric_to_r_labels(text, len(papers))
    text, unresolved = author_year_to_r_labels(text, papers)
    return text, {
        "grasp_prune_method": method,
        "grasp_llm_calls": grasp["calls"],
        "grasp_nodes": graph.number_of_nodes(),
        "grasp_nodes_pruned": pruned.number_of_nodes(),
        "dropped_labels": dropped,
        "author_year_unresolved": unresolved,
    }


# --- SurveyGraph (MUSE-AI-Lab/SurveyGraph, design.md section 9) ------------------------------------------------------------------
SURVEYGRAPH_SRC = Path(os.environ.get("SURVEYGRAPH_SRC") or Path(__file__).resolve().parents[2] / "cloned_repos" / "SurveyGraph")
SURVEYGRAPH_CONCURRENCY = 16  # simultaneous calls; the repository's defaults are 50 to 200 workers
_sg: dict[str, Any] = {}
_SG_PACKAGES = {  # packages whose `__init__` imports the whole survey pipeline, PDF, LaTeX and llama-index code this path does not use
    "src.models": "src/models", "mekg": "mekg", "mekg.src": "mekg/src", "mekg.src.survey": "mekg/src/survey", "mekg.src.builders": "mekg/src/builders",
}
_SECTION_COMMAND = re.compile(r"\\(?:sub)*section\*?\{[^{}]*\}\s*(?:\\label\{[^{}]*\})?")
_ENVIRONMENT = re.compile(r"\\begin\{(table\*?|tabular\*?|figure\*?|center)\}.*?\\end\{\1\}", re.DOTALL)
_CITE = re.compile(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
_WRAPPER_COMMAND = re.compile(r"\\(?:textbf|textit|emph|texttt|underline)\{([^{}]*)\}")


def _escape_latex_special_chars(self: Any, content: str) -> str:
    """`MEKGContentGenerator._escape_latex_special_chars` of the repository with one change. The repository hides every LaTeX command (`\\cite{R1}`,
    `\\begin{table}`) behind the placeholder `__PROTECTED_<n>__` and then escapes every underscore in a word, the placeholder's included, so the
    placeholder is never restored: each citation of the writer's text becomes `__PROTECTED_<n>__`. Here the placeholder holds no underscore
    (a NUL-delimited token); every other step is the repository's own."""
    protected: list[str] = []

    def protect(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"\x00{len(protected) - 1}\x00"

    content = re.sub(r"\\[a-zA-Z]+(?:\[[^\]]*\])?\{[^}]*\}", protect, content)
    content = re.sub(r"\$\$[^$]+\$\$", protect, content)
    content = re.sub(r"\$[^$]+\$", protect, content)
    content = re.sub(r"\\begin\{[^}]+\}.*?\\end\{[^}]+\}", protect, content, flags=re.DOTALL)
    content = re.sub(r"\\[_&%#${}]", protect, content)

    def escape_xml_tag(match: re.Match) -> str:
        return r"\texttt{<" + match.group(0)[1:-1].replace("_", r"\_") + r">}"

    content = re.sub(r"<[a-zA-Z_][a-zA-Z0-9_-]*>", escape_xml_tag, content)
    content = re.sub(r"</[a-zA-Z_][a-zA-Z0-9_-]*>", escape_xml_tag, content)
    content = re.sub(r"(?<!\\)<(?![a-zA-Z_/])", r"\\textless{}", content)
    content = re.sub(r"(?<![a-zA-Z0-9_-])>(?!})", r"\\textgreater{}", content)
    content = re.sub(r"\b[a-zA-Z0-9]*_[a-zA-Z0-9_]*\b", lambda match: match.group(0).replace("_", r"\_"), content)
    for index, original in enumerate(protected):
        content = content.replace(f"\x00{index}\x00", original)
    return content


_BARE_LABEL = re.compile(r"(?<![\w\[])(R\d+)(?![\w\]])")


def bare_labels_to_brackets(text: str, valid_keys: set[str]) -> tuple[str, int]:
    """A label the writer names a paper by without a `\\cite` (`the work by R3 introduced`) becomes `[R3]`: the writer's prompt gives each paper
    the key `bib_name` = `R<k>`, so the bare key is its citation of that paper (as `[1]` becomes `[R1]` for `litllm` and author-year becomes a label
    for `grasp-lite`). Only a key of `valid_keys` (the given papers) is converted, and a label already in brackets, a longer token (`R2D2`, `UR3`)
    and a key outside the list are left as they are. Returns the text and the number of labels converted."""
    count = 0

    def convert(match: re.Match) -> str:
        nonlocal count
        if match.group(1) not in valid_keys:
            return match.group(0)
        count += 1
        return f"[{match.group(1)}]"

    return _BARE_LABEL.sub(convert, text), count


def latex_to_text(text: str, valid_keys: set[str]) -> tuple[str, list[str]]:
    """Plain text from the LaTeX the MEKG writer returns: tables and section commands removed, `\\cite{R1,R2}` turned into `[R1][R2]`.
    A key that is not one of `valid_keys` is dropped and returned, so a citation outside the given papers never reaches the report."""
    dropped: list[str] = []

    def cite(match: re.Match) -> str:
        keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
        kept = list(dict.fromkeys(k for k in keys if k in valid_keys))
        dropped.extend(k for k in keys if k not in valid_keys)
        return "".join(f"[{k}]" for k in kept)

    text = _ENVIRONMENT.sub("", text)
    text = re.sub(r"^[ \t]*```(?:latex|tex)?[ \t]*$", "", text, flags=re.MULTILINE)  # the writer fences its table; the table is gone, the fence is not text
    text = _SECTION_COMMAND.sub("", text)
    text = _CITE.sub(cite, text)
    for _ in range(3):  # nested wrappers
        text = _WRAPPER_COMMAND.sub(r"\1", text)
    for source, target in (("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\#", "#"), ("\\$", "$"), ("~", " ")):
        text = text.replace(source, target)
    text = re.sub(r"\\label\{[^{}]*\}", "", text)
    text, _ = bare_labels_to_brackets(text, valid_keys)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip(), dropped


def _stub_loguru() -> None:
    """The repository logs with `loguru`; when it is absent a silent logger takes its place (nothing is read from the log)."""
    try:
        import loguru  # noqa: F401
        return
    except ImportError:
        pass

    class _Silent:
        def __getattr__(self, _name: str) -> Any:
            return lambda *args, **kwargs: None

    module = types.ModuleType("loguru")
    module.__spec__ = importlib.machinery.ModuleSpec("loguru", None)
    module.logger = _Silent()
    sys.modules["loguru"] = module


def _stub_hdbscan() -> None:
    """The bottom-up clustering of the outline asks for the `hdbscan` package; when it is absent the same algorithm of scikit-learn
    (`sklearn.cluster.HDBSCAN`, which VERA already has) is used, without the `prediction_data` argument that only the package knows."""
    try:
        import hdbscan  # noqa: F401
        return
    except ImportError:
        pass
    from sklearn.cluster import HDBSCAN as SklearnHDBSCAN

    def HDBSCAN(*args: Any, prediction_data: bool = False, **kwargs: Any) -> Any:
        return SklearnHDBSCAN(*args, **kwargs)

    module = types.ModuleType("hdbscan")
    module.__spec__ = importlib.machinery.ModuleSpec("hdbscan", None)
    module.HDBSCAN = HDBSCAN
    sys.modules["hdbscan"] = module


def _stub_llama_index_embedding() -> None:
    """`EmbedAgent` embeds locally through llama-index's `HuggingFaceEmbedding`, a thin wrapper of `sentence-transformers` (normalised vectors).
    When llama-index is absent the wrapper is replaced by the same model through `sentence-transformers`, which VERA already uses; the model is
    the repository's `DEFAULT_EMBED_ONLINE_MODEL` (`BAAI/bge-base-en-v1.5`)."""
    try:
        import llama_index.embeddings.huggingface  # noqa: F401
        return
    except ImportError:
        pass

    class HuggingFaceEmbedding:
        def __init__(self, model_name: str, **_: Any) -> None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)

        def get_text_embedding(self, text: str) -> list[float]:
            return self._model.encode(text, normalize_embeddings=True).tolist()

        def get_text_embedding_batch(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
            return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=show_progress).tolist()

    for name in ("llama_index", "llama_index.embeddings", "llama_index.embeddings.huggingface"):
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        module.__path__ = []
        sys.modules[name] = module
    sys.modules["llama_index.embeddings.huggingface"].HuggingFaceEmbedding = HuggingFaceEmbedding


def _wrap_chat_agent(chat_agent_class: Any, stats: dict[str, int]) -> None:
    """DEC-MODEL-05: temperature 0 on every call (the repository passes 0.3 to 0.7), at most `SURVEYGRAPH_CONCURRENCY` calls at once for the
    blocking methods, and a count of calls and failed calls. The repository swallows a failed call (`except: pass`, or an `Error: ...` string
    returned as the answer); the count makes it visible in `writer_diagnostics`. No repository file is edited."""
    gate = threading.BoundedSemaphore(SURVEYGRAPH_CONCURRENCY)
    lock = threading.Lock()

    def count(failed: bool) -> None:
        with lock:
            stats["calls"] += 1
            stats["failed"] += failed

    def blocking(function: Any) -> Any:
        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            kwargs["temperature"] = 0
            with gate:
                try:
                    answer = function(self, *args, **kwargs)
                except Exception:
                    count(True)
                    raise
            count(isinstance(answer, str) and answer.startswith("Error:"))
            return answer
        return wrapped

    def asynchronous(function: Any) -> Any:
        async def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            kwargs["temperature"] = 0
            try:
                answer = await function(self, *args, **kwargs)
            except Exception:
                count(True)
                raise
            count(isinstance(answer, str) and answer.startswith("Error:"))
            return answer
        return wrapped

    if "__init__" in vars(chat_agent_class):  # every agent reports its token usage (see `record_external_usage`)
        original_init = chat_agent_class.__init__
        monitor = _SurveyGraphTokenMonitor()

        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            if getattr(self, "token_monitor", None) is None:
                self.token_monitor = monitor

        chat_agent_class.__init__ = init
    for name in ("remote_chat", "remote_chat_no_retry"):
        if hasattr(chat_agent_class, name):
            setattr(chat_agent_class, name, blocking(getattr(chat_agent_class, name)))
    if hasattr(chat_agent_class, "async_remote_chat"):
        chat_agent_class.async_remote_chat = asynchronous(chat_agent_class.async_remote_chat)


_CJK = re.compile(r"[一-鿿]")
_english_source: dict[str, str] = {}  # method name -> source after the translation, the input of `_short_generator` (`inspect` cannot read compiled code)


def _compile_method(module: Any, name: str, source: str) -> Any:
    """Compile the source of a method in the repository module (inside a class body: the prompt lines sit at column 0, so it cannot be dedented)."""
    namespace: dict[str, Any] = {}
    exec(compile("class Holder:\n" + source, f"<rewritten {name}>", "exec"), module.__dict__, namespace)
    return getattr(namespace["Holder"], name)


def _use_english_prompts(generator: Any) -> None:
    """Replace the Chinese writer prompts of `MEKGContentGenerator` by their English translation (`scripts/surveygraph_prompts.py`, DEC-EVAL-39).
    The three class constants are replaced by value. The four prompts written as f-strings inside methods, and the two Chinese data strings placed
    inside a prompt, are replaced in the method's own source, which is compiled again in the repository module: the logic of each method is the
    repository's, only the text between the quotes changes. A source that no longer has exactly the expected Chinese text raises, so a changed
    repository never runs with a half-translated prompt. No repository file is edited."""
    import ast
    import inspect

    from scripts import surveygraph_prompts as english

    for name in ("CONTENT_GENERATION_PROMPT", "COMPARATIVE_ANALYSIS_PROMPT", "SECTION_INTRO_PROMPT"):
        if not _CJK.search(getattr(generator, name)):
            raise RuntimeError(f"{name} of the SurveyGraph writer is not the Chinese text the translation was written for")
        setattr(generator, name, ast.literal_eval('"""' + getattr(english, name) + '"""'))

    module = sys.modules[generator.__module__]
    literal = re.compile(r'(prompt = f""")(.*?)(""")', re.DOTALL)
    for name in sorted(set(english.METHOD_PROMPTS) | set(english.DATA_STRINGS)):
        source = inspect.getsource(getattr(generator, name))  # indented as a method: compiled inside a class body below (the prompt lines sit at column 0, so it cannot be dedented)
        if name in english.METHOD_PROMPTS:
            found = literal.findall(source)
            if len(found) != 1 or not _CJK.search(found[0][1]):
                raise RuntimeError(f"{name} of the SurveyGraph writer no longer holds one Chinese f-string prompt")
            source = literal.sub(lambda match: match.group(1) + english.METHOD_PROMPTS[name][1] + match.group(3), source, count=1)
        if name in english.DATA_STRINGS:
            chinese, translated, _ = english.DATA_STRINGS[name]
            if source.count(chinese) != 1:
                raise RuntimeError(f"{name} of the SurveyGraph writer no longer holds the string {chinese!r} once")
            source = source.replace(chinese, translated)
        _english_source[name] = source
        setattr(generator, name, _compile_method(module, name, source))


def _load_surveygraph(settings: Settings) -> dict[str, Any]:
    """Import the pieces of the repository this arm uses. The package `__init__` files that pull in the whole pipeline are replaced by empty
    packages (the submodules are still the repository's own files), the repository reads its provider settings from the environment, and
    `ChatAgent` is wrapped (see `_wrap_chat_agent`)."""
    if _sg:
        return _sg
    if not (SURVEYGRAPH_SRC / "mekg").exists():
        raise RuntimeError(f"SurveyGraph source not found at {SURVEYGRAPH_SRC} (clone MUSE-AI-Lab/SurveyGraph there or set SURVEYGRAPH_SRC).")
    if "gpt" not in settings.llm_model.lower() or not settings.api_keys:
        raise RuntimeError("surveygraph-lite calls an OpenAI-compatible chat endpoint: LLM_MODEL must be a gpt model and LLM_API_KEY set.")
    base = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
    for name, value in {
        "REMOTE_URL": f"{base}/chat/completions", "TOKEN": settings.api_keys[0], "DEFAULT_CHATAGENT_MODEL": settings.llm_model,
        "ADVANCED_CHATAGENT_MODEL": settings.llm_model, "EVAL_TEXT_MODEL": settings.llm_model, "CHAT_AGENT_WORKERS": str(SURVEYGRAPH_CONCURRENCY),
        "MOUNT_PAPERS_WORKERS": str(SURVEYGRAPH_CONCURRENCY), "CONTENT_GEN_WORKERS": str(SURVEYGRAPH_CONCURRENCY),
    }.items():
        os.environ[name] = value  # the example config of the repository (DashScope models) would otherwise supply them
    _stub_loguru()
    _stub_llama_index_embedding()
    _stub_hdbscan()
    for name, relative in _SG_PACKAGES.items():
        module = types.ModuleType(name)
        module.__path__ = [str(SURVEYGRAPH_SRC / relative)]
        module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = module
    sys.path.insert(0, str(SURVEYGRAPH_SRC))  # kept: the modules import each other lazily
    from src.models.LLM.ChatAgent import ChatAgent
    from src.modules.outline.hybrid_outline_generator import HybridOutlineGenerator
    from mekg.src.builders.paper_collector import RelationDiscoverer
    from mekg.src.survey.content_generator import MEKGContentGenerator, PaperInfo
    from mekg.src.survey.outline_generator import MEKGOutlineGenerator, OutlineSection, SurveyOutline

    stats = {"calls": 0, "failed": 0}
    _wrap_chat_agent(ChatAgent, stats)
    MEKGContentGenerator._escape_latex_special_chars = _escape_latex_special_chars
    _use_english_prompts(MEKGContentGenerator)
    _sg.update(
        ChatAgent=ChatAgent, HybridOutlineGenerator=HybridOutlineGenerator, RelationDiscoverer=RelationDiscoverer,
        MEKGContentGenerator=MEKGContentGenerator, PaperInfo=PaperInfo, MEKGOutlineGenerator=MEKGOutlineGenerator,
        OutlineSection=OutlineSection, SurveyOutline=SurveyOutline, stats=stats,
    )
    return _sg


def _short_generator(generator: Any) -> Any:
    """The writer class of `surveygraph-short` (DEC-EVAL-39): `MEKGContentGenerator` with the comparative analysis of `_generate_content_for_papers`
    switched off and a target length of `WORDS_PER_PAPER` words for each paper of a batch added to the writer prompt. Nothing else of the writer
    changes. A subclass, so the long variant of the same process is untouched; a source that no longer has the expected text raises."""
    from scripts import surveygraph_prompts as english

    name = "_generate_content_for_papers"
    source = _english_source[name]
    format_call = "prompt = self.CONTENT_GENERATION_PROMPT.format(\n"
    for old, new in (
        ("if len(papers) >= 5:", "if False:  # the comparative analysis and its table are off in surveygraph-short"),
        (format_call, format_call + f"                length_words={english.WORDS_PER_PAPER} * len(batch_papers),\n"),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"{name} of the SurveyGraph writer no longer holds {old!r} once")
        source = source.replace(old, new)
    prompt = generator.CONTENT_GENERATION_PROMPT
    if prompt.count(english.LENGTH_ANCHOR) != 1:
        raise RuntimeError("the writer prompt no longer holds the format-requirements bullet the length line follows")
    prompt = prompt.replace(english.LENGTH_ANCHOR, english.LENGTH_ANCHOR + "\n" + english.LENGTH_LINE)
    module = sys.modules[generator.__module__]
    return type("MEKGContentGeneratorShort", (generator,), {name: _compile_method(module, name, source), "CONTENT_GENERATION_PROMPT": prompt})


_bge: dict[str, Any] = {}


def _node_of_each_paper(outline: Any, paper_dicts: list[dict]) -> dict[str, Any]:
    """One node of the outline for each paper that is mounted on at least one: among the nodes that hold it (the leaves when it is on a leaf, else
    all of them), the node whose title and description are nearest to the paper's title and abstract by cosine of `BAAI/bge-base-en-v1.5`, the
    embedding model of the repository. The mounting step puts a paper on a section and on its subsections, so the long variant writes it again in each."""
    import numpy as np

    holders: dict[str, list[Any]] = {}
    for node in _walk_sections(outline.sections):
        for paper_id in node.paper_ids:
            holders.setdefault(paper_id, []).append(node)
    if not holders:
        return {}
    if "model" not in _bge:
        from sentence_transformers import SentenceTransformer
        _bge["model"] = SentenceTransformer("BAAI/bge-base-en-v1.5")
    model = _bge["model"]
    nodes = {node.number: node for held in holders.values() for node in held}
    node_vectors = dict(zip(nodes, model.encode([f"{node.title}. {node.description}" for node in nodes.values()], normalize_embeddings=True)))
    texts = {item["paper_id"]: f"{item['title']}. {item['abstract'][:500]}" for item in paper_dicts}
    chosen = {}
    for paper_id, held in holders.items():
        candidates = [node for node in held if not node.subsections] or held
        vector = model.encode(texts[paper_id], normalize_embeddings=True)
        chosen[paper_id] = max(candidates, key=lambda node: float(np.dot(vector, node_vectors[node.number])))
    return chosen


def _to_survey_outline(sg: dict[str, Any], hybrid: Any, topic: str) -> Any:
    """Hybrid outline to `SurveyOutline`, the conversion of `MEKGSurveyPipeline._generate_outline` (copied: the pipeline module cannot be imported)."""
    OutlineSection = sg["OutlineSection"]

    def convert(section: Any, number: str, level: int) -> Any:
        children = [convert(child, f"{number}.{j}", level + 1) for j, child in enumerate(getattr(section, "subsections", []) or [], 1)] if level < 3 else []
        return OutlineSection(number=number, title=section.title, description=section.description, level=level, subsections=children)

    return sg["SurveyOutline"](
        title=hybrid.title, topic=topic, sections=[convert(section, str(i), 1) for i, section in enumerate(hybrid.sections, 1)],
        metadata=getattr(hybrid, "metadata", {}) or {},
    )


def _walk_sections(sections: list[Any]) -> list[Any]:
    return [node for section in sections for node in [section, *_walk_sections(section.subsections)]]


def _surveygraph_sync(sg: dict[str, Any], question: str, papers: list[Paper], short: bool = False) -> tuple[str, dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor

    stats = sg["stats"]
    stats["calls"] = stats["failed"] = 0
    keys = [f"R{k}" for k in range(1, len(papers) + 1)]
    paper_dicts = [
        {"id": key, "paper_id": key, "bib_name": key, "title": paper.title, "abstract": paper.abstract, "year": paper.year, "authors": paper.authors,
         "citations": 0, "referenced_works": [], "category": "", "subcategory": ""}
        for key, paper in zip(keys, papers)
    ]
    paper_map = {item["paper_id"]: item for item in paper_dicts}
    chat_agent = sg["ChatAgent"]()

    # Relations: the repository's LLM pair prompt on every pair (its candidate selection needs citations and a topic-specific classifier).
    discoverer = sg["RelationDiscoverer"](use_llm=True, max_workers=SURVEYGRAPH_CONCURRENCY)
    pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    with ThreadPoolExecutor(max_workers=SURVEYGRAPH_CONCURRENCY) as pool:
        found = list(pool.map(lambda pair: discoverer._analyze_pair_with_llm(paper_map[pair[0]], paper_map[pair[1]]), pairs))
    relations = discoverer._merge_relations([edge for edges in found for edge in edges])
    relation_calls, relation_failed = stats["calls"], stats["failed"]
    mekg_data = {
        "topic": question, "papers_count": len(paper_dicts), "relations_count": len(relations), "categories": {}, "papers": paper_dicts,
        "relations": [{"source": r.source_id, "target": r.target_id, "type": r.relation_type, "confidence": r.confidence} for r in relations],
    }

    # Outline: hybrid (top-down skeleton plus bottom-up clusters), critic loop, LLM mounting of every paper, as in the published pipeline.
    outline_source = "hybrid"
    outline_generator = sg["MEKGOutlineGenerator"](chat_agent=chat_agent, enable_critic=True, skip_mount=False)
    try:
        hybrid = sg["HybridOutlineGenerator"](chat_agent=chat_agent, enable_bottom_up=True, enable_merge=True, max_papers_for_clustering=len(paper_dicts))
        outline = _to_survey_outline(sg, hybrid.generate(topic=question, papers=paper_dicts), question)
        outline = outline_generator._critic_and_refine(outline, question)
        outline_generator._mount_papers_to_sections(outline, mekg_data)
    except Exception as error:  # the pipeline's own fallback
        outline_source = f"fallback ({type(error).__name__})"
        outline = outline_generator.generate_from_mekg_data(mekg_data=mekg_data, topic=question)

    # Writer: the MEKG content generator, one call chain per top-level section that holds mounted papers (no introduction, conclusion or abstract).
    generator = (_short_generator(sg["MEKGContentGenerator"]) if short else sg["MEKGContentGenerator"])(
        chat_agent=chat_agent, iter_span=10, max_workers=SURVEYGRAPH_CONCURRENCY)
    papers_map = generator._prepare_papers_map(mekg_data)
    relations_map = generator._prepare_relations_map(mekg_data)
    parts, sections_report = [], []
    if short:
        # surveygraph-short: each paper is written once, in the node it is nearest to, and each node that holds papers is written directly with the
        # content step of the writer: no section or subsection introduction, no text for a node without papers, no inheritance from a parent node.
        node_of = _node_of_each_paper(outline, paper_dicts)
        for node in _walk_sections(outline.sections):
            held = [key for key in keys if key in node_of and node_of[key] is node]
            sections_report.append({"title": node.title, "number": node.number, "assigned_papers": len(held)})
            if held:
                parts.append(generator._generate_content_for_papers(
                    papers=[papers_map[key] for key in held], section_title=f"{node.number} {node.title}", section_desc=node.description,
                    topic=outline.topic, relations_map=relations_map))
    else:
        for section in outline.sections:
            mounted = {pid for node in _walk_sections([section]) for pid in node.paper_ids if pid in papers_map}
            sections_report.append({"title": section.title, "mounted_papers": len(mounted)})
            if mounted:
                parts.append(generator._generate_section_content(section, outline, papers_map, relations_map))
    text, dropped = latex_to_text("\n\n".join(parts), set(keys))
    if not text:
        raise RuntimeError("the SurveyGraph writer produced no text (no section holds a mounted paper)")
    mounted_all = {pid for node in _walk_sections(outline.sections) for pid in node.paper_ids}
    return text, {
        "surveygraph_llm_calls": stats["calls"], "surveygraph_failed_calls": stats["failed"], "surveygraph_relation_calls": relation_calls,
        "surveygraph_relation_failed_calls": relation_failed, "surveygraph_relations": len(relations), "surveygraph_outline": outline_source,
        "surveygraph_sections": sections_report, "surveygraph_unmounted_papers": len(keys) - len(mounted_all & set(keys)), "dropped_cite_keys": dropped,
    }


async def run_surveygraph_short(settings: Settings, question: str, papers: list[Paper]) -> tuple[str, dict[str, Any]]:
    """`surveygraph-short` (DEC-EVAL-39): the same relations, outline and mounting, written with one node for each paper, no survey scaffolding
    and a target length of 40 words a paper. Returns the text with `[Rk]` labels and diagnostics."""
    sg = _load_surveygraph(settings)
    return await asyncio.to_thread(_surveygraph_sync, sg, question, papers, True)


async def run_surveygraph_lite(settings: Settings, question: str, papers: list[Paper]) -> tuple[str, dict[str, Any]]:
    """SurveyGraph on the given papers: LLM relations on every pair, hybrid outline with critic and mounting, MEKG writer per section.
    Returns the text with `[Rk]` labels and diagnostics."""
    sg = _load_surveygraph(settings)
    return await asyncio.to_thread(_surveygraph_sync, sg, question, papers)
