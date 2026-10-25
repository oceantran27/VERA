from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import RhetoricalType, RolesDraft, SentenceUnit

# Bump when the prompt below changes: it invalidates cached roles (DEC-ARCH-23, DEC-ARCH-25).
ROLES_PROMPT_VERSION = "v2"
ROLES_ATTEMPTS = 2
FALLBACK_ROLE = RhetoricalType.OTHER

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

ROLES_PROMPT = """### 1. ROLE (Persona)
You are an expert computational linguist and academic discourse analyst specializing in rhetorical role labeling and functional discourse structure of computer science research abstracts (grounded in the CSAbstruct taxonomy, Cohan et al., EMNLP 2019).

### 2. TASK
Assign exactly ONE rhetorical role to each sentence unit listed under UNITS below.
- The units are grouped under their parent sentences [s1], [s2], ... in the original abstract narrative.
- Read and analyze the entire abstract sequence before labeling to judge each unit within its global discourse progression.
- <<ASK>>

### 3. CONTEXT
You serve as the rhetorical evidence classifier for VERA, an evidence-grounded scientific literature synthesis system.
- Downstream synthesis engines (Coverage Grid and Sectioned Writer) strictly depend on these roles to organize evidence (e.g., distinguishing problem motivation, explicit research aims, technical algorithms, and empirical metrics).
- Mislabeling an empirical finding as a METHOD or confusing a prior baseline limitation with an OBJECTIVE corrupts the synthesis grid and produces hallucinated research gaps.

### 4. INSTRUCTIONS (Do's & Don'ts - Grounded in Scientific Discourse Literature)

CLOSED LABEL DEFINITIONS (CSAbstruct Taxonomy):
- BACKGROUND: Prior literature, problem domain motivation, existing limitations, domain challenges, or context of why the problem matters.
- OBJECTIVE: What THIS paper specifically aims, hypothesizes, or claims to do; core research questions or high-level contributions (e.g., "In this work, we propose...", "Our goal is...").
- METHOD: Technical implementation and execution: algorithms, neural architectures, data collection/annotation protocols, mathematical formulations, system pipelines, and experimental setups.
- RESULT: Empirical findings, quantitative evaluations, comparative metrics against baselines, qualitative discoveries, and deductions/conclusions drawn from experiments or ablation studies.
- OTHER: Meta-discourse (paper organization: "Section 2 outlines..."), source code/dataset availability statements, licensing, ethical considerations, or future work directions.

DO'S:
1. [Discourse Narrative Progression]: Follow the natural academic narrative flow (Background -> Objective -> Method -> Result -> Other). Let both local lexical cues and global narrative position guide classification.
2. [Discourse Connective Anchoring]: Use transition connectives to recognize rhetorical shifts:
   - Adversative/Contrastive connectives ("However", "In contrast", "Despite") following Background typically signal a transition to OBJECTIVE.
   - Purposive/Intent connectives ("In order to", "To address this", "We aim to") signal OBJECTIVE or METHOD.
   - Evidential/Resultative connectives ("Experiments show", "thereby achieving", "which demonstrates") signal RESULT.
3. [Disambiguate Objective vs. Method (Teufel & Moens)]:
   - If a unit states WHAT the authors set out to do or introduces the high-level proposed artifact/claim without algorithmic mechanics -> OBJECTIVE (e.g., "We propose TinyBERT for mobile devices").
   - If a unit specifies HOW the artifact works mechanically, mathematically, or procedurally -> METHOD (e.g., "TinyBERT uses layer-to-layer distillation").
4. [Ablation & Sensitivity Findings as RESULT (CSAbstruct Guidelines)]:
   - Classify empirical deductions from ablation studies or parameter analyses as RESULT (e.g., "Ablations reveal that positional embeddings are redundant"). Only the procedural trial setup itself is METHOD (e.g., "We ablate modules across 5 seeds").
5. [Dominant Role for Fallback Compound Units (Lan et al. 2024)]:
   - If a unit is an unsplit compound sentence (decomposition fallback) containing multiple clauses (e.g., introducing a technique and mentioning its outcome), assign the dominant rhetorical thrust of the main predicate.
6. [Strict ID & Case Retention]: Map roles strictly to verbatim unit IDs (e.g., "s1.1") and use exact uppercase label strings.

DON'TS:
1. [NO Out-of-Vocabulary Labels]: NEVER output labels outside the five closed categories (do not use "CONCLUSION", "APPROACH", "EXPERIMENT", "SUMMARY", etc.).
2. [NO Missing or Extraneous IDs]: Label ALL requested unit IDs and NEVER invent IDs absent from the input.
3. [NO Multi-Label Output]: Assign strictly ONE label per unit.
4. [NO Meta-Discourse Misclassification]: NEVER label descriptions of paper structure (e.g., "A literature review is given in Section 2") or code release links (e.g., "Code is available at...") as METHOD or RESULT; classify them strictly as OTHER.
5. [NO Baseline Confusion]: NEVER classify descriptions of prior systems' limitations as OBJECTIVE; if it describes what previous work does or lacks, it is BACKGROUND.

### 5. CHAIN OF THOUGHT (CoT Reasoning & Self-Verification)
Before outputting the JSON, conduct a concise 3-step analysis:
1. Discourse Flow Analysis: Trace the narrative arc (Context -> Problem -> Proposed Solution -> Implementation -> Findings -> Metadata).
2. Boundary Disambiguation: For borderline units (Objective vs Method, Method vs Result, Meta-discourse), explicitly verify against the operational definitions above.
3. Verification & Compliance Check: Confirm that every unit ID specified in <<ASK>> is assigned exactly one valid uppercase role from the closed set.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON object conforming to this schema:
{"roles": {"s1.1": "BACKGROUND", "s2.1": "OBJECTIVE", "s2.2": "METHOD", "s3.1": "RESULT"}}
Use only the five labels above, spelled exactly as written.

### 7. EXAMPLES

Example 1: Standard Academic Abstract Flow
Units:
[s1]
  s1.1: Evaluating large language models is computationally expensive.
[s2]
  s2.1: We propose TinyEval, a lightweight evaluation harness.
  s2.2: TinyEval uses adaptive sampling to select critical test cases.
[s3]
  s3.1: Experiments demonstrate that TinyEval reduces evaluation latency by 45%.
  s3.2: Code and benchmarks are available at https://github.com/example/tinyeval.
Analysis:
- s1.1 frames the computational challenge in existing work -> BACKGROUND.
- s2.1 introduces the authors' primary contribution/proposal -> OBJECTIVE.
- s2.2 specifies the algorithmic sampling mechanism -> METHOD.
- s3.1 reports quantitative benchmark findings and speedup -> RESULT.
- s3.2 states artifact availability -> OTHER.
JSON:
{"roles": {"s1.1": "BACKGROUND", "s2.1": "OBJECTIVE", "s2.2": "METHOD", "s3.1": "RESULT", "s3.2": "OTHER"}}

Example 2: Borderline Cases (Ablation Deductions & Meta-Discourse)
Units:
[s1]
  s1.1: We conduct an extensive ablation study showing that positional embeddings are redundant in deep layers.
[s2]
  s2.1: Section 2 summarizes related work on sparse attention.
Analysis:
- s1.1 reports an ablation study finding/deduction ("positional embeddings are redundant") -> RESULT.
- s2.1 describes the structural outline of the paper -> OTHER.
JSON:
{"roles": {"s1.1": "RESULT", "s2.1": "OTHER"}}

Example 3: Compound Fallback Unit (Resolving Multi-Clause Tension)
Units:
[s1]
  s1.1: We introduce FastAlign and show that it outperforms baseline models by 12% across three tasks.
Analysis:
- s1.1 is an unsplit compound unit combining a proposal and an evaluation result. The primary rhetorical thrust introduces the new system -> METHOD.
JSON:
{"roles": {"s1.1": "METHOD"}}

### 8. STOP CONDITION
After the brief analysis, output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, polite remarks, or explanations outside the JSON object.

### UNITS
<<UNITS>>
"""

_LABELS = {role.value for role in RhetoricalType}


class RolesResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input with `role` set
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


def _build_prompt(units: list[SentenceUnit], ask_ids: list[str]) -> str:
    lines: list[str] = []
    current: Optional[int] = None
    for unit in units:
        if unit.sentence_id != current:
            current = unit.sentence_id
            lines.append(f"[s{current}]")
        lines.append(f"  {unit.unit_id}: {unit.text}")
    if len(ask_ids) == len(units):
        ask = "Label every unit."
    else:
        ask = f"Label ONLY these units: {', '.join(ask_ids)}."
    return ROLES_PROMPT.replace("<<ASK>>", ask).replace("<<UNITS>>", "\n".join(lines))


def _parse_answer(raw: str, wanted: set[str]) -> dict[str, RhetoricalType]:
    """Keep valid labels of wanted ids; unknown ids and labels outside the five are dropped, a repeated id keeps its first label."""
    draft = parse_json_payload(raw, RolesDraft)
    roles: dict[str, RhetoricalType] = {}
    for unit_id, label in draft.roles.items():
        label = label.strip().upper()
        if unit_id in wanted and label in _LABELS and unit_id not in roles:
            roles[unit_id] = RhetoricalType(label)
    return roles


# --- Cache ---

_CACHE_LOCK = threading.Lock()


def _roles_cache_key(model: str, units: list[SentenceUnit]) -> str:
    payload = json.dumps([[u.unit_id, u.text] for u in units], ensure_ascii=False)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return hashlib.sha1(f"{ROLES_PROMPT_VERSION}|{model}|{digest}".encode("utf-8")).hexdigest()


def _load_cached(path: Optional[str], key: str) -> Optional[dict[str, RhetoricalType]]:
    if not path or not os.path.exists(path):
        return None
    with _CACHE_LOCK, open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return {unit_id: RhetoricalType(label) for unit_id, label in record["roles"].items()} if record else None


def _store_cached(path: Optional[str], key: str, model: str, roles: dict[str, RhetoricalType]) -> None:
    if not path:
        return
    target = Path(path)
    with _CACHE_LOCK:
        cache: dict = {}
        if target.exists():
            try:
                cache = json.loads(target.read_text(encoding="utf-8"))
            except ValueError:  # corrupt cache file: start a fresh one
                cache = {}
        cache[key] = {
            "model": model,
            "prompt_version": ROLES_PROMPT_VERSION,
            "roles": {unit_id: role.value for unit_id, role in roles.items()},
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)


# --- Entry point ---


def _diagnostics(units: list[SentenceUnit], defaulted: int) -> dict:
    total = len(units)
    per_role = {role.value: sum(u.role == role for u in units) for role in RhetoricalType}
    fallback_units = sum(u.fallback for u in units)
    return {
        "unit_count": total,
        "defaulted_units": defaulted,
        "units_per_role": per_role,
        "gate_fallback_unit_rate": round(fallback_units / total, 3) if total else 0.0,
    }


def assign_roles(
    paper_id: str,
    units: list[SentenceUnit],
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> RolesResult:
    """Assign one CSAbstruct role to every sentence unit of one abstract (DEC-ARCH-23, design §2.2).

    One LLM call over all units; the second attempt asks only for the ids still missing. A unit that has no valid
    label after `ROLES_ATTEMPTS` attempts becomes OTHER with a warning. Synchronous: callers run it in a thread.
    """
    if not units:
        return RolesResult(diagnostics=_diagnostics([], 0))

    model = settings.roles_model or settings.llm_model
    warnings: list[str] = []
    key = _roles_cache_key(model, units)
    try:
        cached = _load_cached(settings.roles_cache_path, key)
    except (OSError, ValueError, KeyError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Sentence-role cache unreadable, regenerating: {exc}")
    roles: dict[str, RhetoricalType] = {}
    last_error: Optional[Exception] = None
    from_cache = cached is not None and all(u.unit_id in cached for u in units)
    if from_cache:
        roles = cached
    else:
        if llm is None:
            call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

            def llm(prompt: str) -> str:
                return complete_text(call_settings, prompt)

        for _ in range(ROLES_ATTEMPTS):
            missing = [u.unit_id for u in units if u.unit_id not in roles]
            if not missing:
                break
            try:
                roles.update(_parse_answer(llm(_build_prompt(units, missing)), set(missing)))
            except Exception as exc:  # bad JSON / schema / transient LLM error: counts as an attempt
                last_error = exc

    defaulted = [u.unit_id for u in units if u.unit_id not in roles]
    if defaulted:
        reason = f" ({last_error})" if last_error is not None else ""
        warnings.append(
            f"Sentence roles for paper {paper_id}: no valid label for {', '.join(defaulted)}, "
            f"using {FALLBACK_ROLE.value}{reason}."
        )

    labeled = [
        unit.model_copy(update={"role": roles.get(unit.unit_id, FALLBACK_ROLE), "paper_id": paper_id})
        for unit in units
    ]
    result = RolesResult(units=labeled, warnings=warnings, diagnostics=_diagnostics(labeled, len(defaulted)))
    if not defaulted and not from_cache:
        try:
            _store_cached(settings.roles_cache_path, key, model, roles)
        except OSError as exc:
            result.warnings.append(f"Sentence-role cache not written: {exc}")
    return result
