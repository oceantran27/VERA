from __future__ import annotations

import json
import re
from typing import Callable, Optional, Union

from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.llm import complete_text
from app.models import RhetoricalType, SentenceUnit

# Version label of the prompt below (DEC-ARCH-23, DEC-ARCH-25); nothing is cached, so it keys nothing.
ROLES_PROMPT_VERSION = "v7"
ROLES_ATTEMPTS = 2
FALLBACK_ROLE = RhetoricalType.OTHER

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

ROLES_PROMPT = """### 1. ROLE
You are a Scientific Discourse Annotator specializing in rhetorical role labeling and functional sentence classification of academic research abstracts.

### 2. TASK
Assign exactly ONE rhetorical role to each unit in the JSON list under INPUT below.
- Read and analyze the entire abstract sequence before labeling to judge each unit within its global discourse progression.
- <<ASK>>

### 3. CONTEXT
- Input: An academic research abstract decomposed into proposition-level units, structured as a JSON list of objects: [{"id": <integer>, "text": "<sentence unit text>"}].
- Input Structure: Units are indexed sequentially (id: 1..N) following the original narrative flow.
- Scope: Every unit represents a distinct communicative assertion (e.g., framing background, announcing the objective, detailing methods, or reporting empirical findings).

### 4. INSTRUCTIONS (Do's & Don'ts)

CLOSED LABEL DEFINITIONS:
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
3. [Disambiguate Objective vs. Method]:
   - If a unit states WHAT the authors set out to do or introduces the high-level proposed artifact/claim without algorithmic mechanics -> OBJECTIVE (e.g., "We propose TinyBERT for mobile devices").
   - If a unit specifies HOW the artifact works mechanically, mathematically, or procedurally -> METHOD (e.g., "TinyBERT uses layer-to-layer distillation").
4. [Ablation & Sensitivity Findings as RESULT]:
   - Classify empirical deductions from ablation studies or parameter analyses as RESULT (e.g., "Ablations reveal that positional embeddings are redundant"). Only the procedural trial setup itself is METHOD (e.g., "We ablate modules across 5 seeds").
5. [Dominant Role for Multi-Clause Units]:
   - If a unit is an unsplit sentence containing multiple clauses (e.g., introducing a technique and mentioning its outcome), assign the dominant rhetorical thrust of the main predicate.
6. [Strict Number & Full Label Name]: Assign each unit its integer number and the exact full label name from the closed set: BACKGROUND, OBJECTIVE, METHOD, RESULT, OTHER.

DON'TS:
1. [NO Abbreviated Labels]: NEVER output abbreviated codes (such as B, O, M, R, X). Write out the full label name explicitly.
2. [NO Out-of-Vocabulary Labels]: NEVER output label names outside the closed set (do not use "CONCLUSION", "APPROACH", "EXPERIMENT", "SUMMARY", etc.).
3. [NO Missing or Extraneous Numbers]: Label ALL requested unit numbers (from 1 to N) and NEVER invent numbers absent from the input.
4. [NO Multi-Label Output]: Assign strictly ONE label per unit.
5. [NO Meta-Discourse Misclassification]: NEVER label descriptions of paper structure (e.g., "A literature review is given in Section 2") or code release links (e.g., "Code is available at...") as METHOD or RESULT; classify them strictly as OTHER.
6. [NO Baseline Confusion]: NEVER classify descriptions of prior systems' limitations as OBJECTIVE; if it describes what previous work does or lacks, it is BACKGROUND.

### 5. REASONING
Decide silently, in this order:
1. Discourse Flow: trace the narrative arc (Context -> Problem -> Proposed Solution -> Implementation -> Findings -> Metadata).
2. Boundary Disambiguation: for borderline units (Objective vs Method, Method vs Result, Meta-discourse), verify against the operational definitions above.
3. Compliance: every requested unit number gets exactly one full label from the closed set.
Do NOT write any analysis, comment or explanation: output only the JSON list.

### 6. OUTPUT FORMAT
Output ONLY a JSON list of objects:
[
  {"id": 1, "role": "BACKGROUND"},
  {"id": 2, "role": "OBJECTIVE"},
  {"id": 3, "role": "METHOD"},
  {"id": 4, "role": "RESULT"}
]
Closed label set: BACKGROUND, OBJECTIVE, METHOD, RESULT, OTHER.
Write out the full label name for every unit. Do NOT abbreviate.

### 7. EXAMPLES

Example 1: Standard Academic Abstract Flow
INPUT:
[
  {"id": 1, "text": "Evaluating large language models is computationally expensive."},
  {"id": 2, "text": "We propose TinyEval, a lightweight evaluation harness."},
  {"id": 3, "text": "TinyEval uses adaptive sampling to select critical test cases."},
  {"id": 4, "text": "Experiments demonstrate that TinyEval reduces evaluation latency by 45%."},
  {"id": 5, "text": "Code and benchmarks are available at https://github.com/example/tinyeval."}
]
Output:
[
  {"id": 1, "role": "BACKGROUND"},
  {"id": 2, "role": "OBJECTIVE"},
  {"id": 3, "role": "METHOD"},
  {"id": 4, "role": "RESULT"},
  {"id": 5, "role": "OTHER"}
]

Example 2: Borderline Cases (Ablation Deductions & Meta-Discourse)
INPUT:
[
  {"id": 1, "text": "We conduct an extensive ablation study showing that positional embeddings are redundant in deep layers."},
  {"id": 2, "text": "Section 2 summarizes related work on sparse attention."}
]
Output:
[
  {"id": 1, "role": "RESULT"},
  {"id": 2, "role": "OTHER"}
]

Example 3: Unsplit Multi-Clause Unit (Resolving Multi-Clause Tension)
INPUT:
[
  {"id": 1, "text": "We introduce FastAlign and show that it outperforms baseline models by 12% across three tasks."}
]
Output:
[
  {"id": 1, "role": "METHOD"}
]

### 8. STOP CONDITION
Output only the JSON list, then stop. Do not include markdown fences, commentary, polite remarks, or explanations.

### INPUT
<<INPUT>>
"""

_ROLE_BY_NAME = {r.value.upper(): r for r in RhetoricalType}


class _UnitRole(BaseModel):
    id: Union[int, str]
    role: str


class RolesResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input with `role` set
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


def _build_prompt(units: list[SentenceUnit], ask_ids: set[str]) -> tuple[str, dict[int, str]]:
    id_map = {number: unit.unit_id for number, unit in enumerate(units, start=1)}
    num_map = {unit_id: number for number, unit_id in id_map.items()}
    input_payload = [{"id": number, "text": unit.text} for number, unit in zip(id_map.keys(), units)]
    if len(ask_ids) == len(units):
        ask = "Label every unit."
    else:
        missing_nums = sorted(num_map[uid] for uid in ask_ids if uid in num_map)
        ask = f"Label ONLY these units: {', '.join(str(n) for n in missing_nums)}."
    input_json = json.dumps(input_payload, indent=2, ensure_ascii=False)
    prompt = ROLES_PROMPT.replace("<<ASK>>", ask).replace("<<INPUT>>", input_json)
    return prompt, id_map


def _parse_answer(raw: str, wanted: set[str], id_map: dict[int, str]) -> dict[str, RhetoricalType]:
    """Parse JSON list of {"id": <number>, "role": "<FULL_LABEL>"} items, mapping numbers to unit_ids.
    Other items, unknown numbers, and invalid roles are ignored. Repeated numbers keep their first role."""
    roles: dict[str, RhetoricalType] = {}
    text = raw.strip()
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

    payload = None
    start_list = text.find("[")
    end_list = text.rfind("]")
    start_obj = text.find("{")
    end_obj = text.rfind("}")

    if start_list != -1 and end_list != -1 and (start_obj == -1 or start_list < start_obj):
        json_str = text[start_list : end_list + 1]
    elif start_obj != -1 and end_obj != -1:
        json_str = text[start_obj : end_obj + 1]
    else:
        json_str = text

    try:
        payload = json.loads(json_str, strict=False)
    except Exception:
        try:
            import json_repair

            payload = json_repair.loads(json_str)
        except Exception:
            payload = None

    items: list[dict] = []
    if isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        for val in payload.values():
            if isinstance(val, list):
                items = [x for x in val if isinstance(x, dict)]
                break
        if not items:
            items = [{"id": k, "role": v} for k, v in payload.items() if isinstance(v, str)]

    for item in items:
        try:
            unit_role = _UnitRole.model_validate(item)
            num = int(str(unit_role.id).strip())
        except (ValidationError, ValueError, TypeError):
            continue
        if num in id_map:
            unit_id = id_map[num]
            if unit_id in wanted and unit_id not in roles:
                role_key = unit_role.role.strip().upper()
                if role_key in _ROLE_BY_NAME:
                    roles[unit_id] = _ROLE_BY_NAME[role_key]

    if not roles and raw:
        pattern = re.compile(
            r'["\']?(?:id["\']?\s*:\s*)?\[?(\d+)\]?["\']?\s*[,:]\s*["\']?(BACKGROUND|OBJECTIVE|METHOD|RESULT|OTHER)["\']?',
            re.IGNORECASE,
        )
        for num_str, role_str in pattern.findall(raw):
            try:
                num = int(num_str)
            except ValueError:
                continue
            if num in id_map:
                unit_id = id_map[num]
                if unit_id in wanted and unit_id not in roles:
                    role_key = role_str.strip().upper()
                    if role_key in _ROLE_BY_NAME:
                        roles[unit_id] = _ROLE_BY_NAME[role_key]

    return roles


# --- Entry point ---


def _diagnostics(units: list[SentenceUnit], defaulted: int) -> dict:
    total = len(units)
    per_role = {role.value: sum(u.role == role for u in units) for role in RhetoricalType}
    return {
        "unit_count": total,
        "defaulted_units": defaulted,
        "units_per_role": per_role,
    }


def assign_roles(
    paper_id: str,
    units: list[SentenceUnit],
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> RolesResult:
    """Assign one CSAbstruct role to every sentence unit of one abstract (DEC-ARCH-23, design §2.2).

    One LLM call over all units, answered as a JSON list of {"id": number, "role": "FULL_ROLE"}; the second attempt
    asks only for the numbers still missing. A unit that has no valid role after `ROLES_ATTEMPTS` attempts becomes
    OTHER with a warning. Synchronous: callers run it in a thread.
    """
    if not units:
        return RolesResult(diagnostics=_diagnostics([], 0))

    model = settings.roles_model or settings.llm_model
    warnings: list[str] = []
    roles: dict[str, RhetoricalType] = {}
    last_error: Optional[Exception] = None
    if llm is None:
        call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    for _ in range(ROLES_ATTEMPTS):
        missing = {u.unit_id for u in units if u.unit_id not in roles}
        if not missing:
            break
        prompt, id_map = _build_prompt(units, missing)
        try:
            roles.update(_parse_answer(llm(prompt), missing, id_map))
        except Exception as exc:  # transient LLM error: counts as an attempt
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
    return result
