"""Phase 2b: the concept-relation labeling prompt (research tooling, English version).

The instructions and the 10 worked examples live here so the prelabel script and the tests share one
source. Example INPUTS are never typed by hand: `render_pair` reads the text (mention, sentence,
paper title) straight from the pool file by pair_id, so they match the original English exactly.
Example OUTPUTS are the author's, translated from Vietnamese.

Usage (from backend/):
  python scripts/phase2_concept_prompt.py --check            # examples vs pool + schema
  python scripts/phase2_concept_prompt.py --show Q05-P118    # the full prompt for one pair
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import LABELS, load_pool  # noqa: E402

SPAN_STATUSES = ("OK", "FRAGMENT_RECOVERABLE", "FRAGMENT_UNRECOVERABLE")
PARENTS = ("A", "B", None)
CONFIDENCES = ("high", "medium", "low")
RESULT_KEYS = {"span_a", "span_b", "concept_a", "concept_b", "reasoning", "label", "parent", "confidence"}
SPAN_KEYS = {"status", "intended_term", "issue"}

INSTRUCTIONS = """# 1. ROLE
You are an ontology engineer experienced in ontology matching and knowledge graph construction in computer science. You know the OAEI criteria: equivalence, subsumption (is-a), disjointness. You judge by the meaning of the concept in context, not by how similar the character strings are.
You are also a data-quality inspector: the mentions were extracted automatically by a term tagger, so they may be cut wrongly (broken spans). You must detect broken spans before comparing meanings.

# 2. TASK
You get 2 mentions of the same entity type (Task, Method, Metric, Material...). Do exactly two things, in this order:
(1) Check whether each mention is a complete term or a wrongly cut fragment.
(2) Assign exactly 1 label describing the relation between the two concepts the mentions refer to:
SAME_CONCEPT, PARENT_CHILD or NO_RELATION.
If the label is PARENT_CHILD, state which side is the parent (the broader side).

# 3. CONTEXT
- The two mentions may come from two different papers or from the same paper. Two papers may use different terminology, abbreviations and levels of detail for the same idea.
- The same string can refer to two different concepts (homonym, for example an abbreviation with two expansions). Two different strings can refer to the same concept (synonym, abbreviation).
- The result is used to merge concepts into one shared ontology. A wrong SAME_CONCEPT merges two nodes by mistake; a missed PARENT_CHILD loses hierarchical structure. Both errors are costly, so do not lean toward any label before you have evidence.
- The input contains, for each side: the mention, ONE sentence containing the mention, and the title of the paper that sentence comes from. You have no other information.

Input format:
Entity type: <entity_type>
Mention A: "<mention_a>"
  Sentence containing mention A: "<context_a>"
  Paper A: "<paper_a>"
Mention B: "<mention_b>"
  Sentence containing mention B: "<context_b>"
  Paper B: "<paper_b>"

# 4. INSTRUCTIONS

## 4.1 Span check (do this BEFORE comparing meanings)
A valid span is a complete scientific term that has a meaning on its own. Common signs of a broken span:
- Lost beginning or end: "Fully" (actually "Fully convolutional neural network architectures"); "based text summarization" (the word before "based" is lost).
- A connector or auxiliary word left dangling at the boundary: "... queries into", "convolutional neural networks (CNNs) based".
- Junk suffix attached: "Advanced Actor-Critic (A2C)-on".
- Unbalanced parentheses: "Random Forest (RF".
- A lone adjective, or a lone generic word used in its everyday sense, that the sentence shows is only a piece of a larger phrase: "translational", "processing", "accurate".
These are NOT broken spans:
- Real short abbreviations (KD, R2, ER, UQ, DQN).
- A lone generic noun that, in the sentence, names a specific thing or measure under discussion (for example "optimization" in a paper about optimization methods, or "retrieval" in a paper about retrieval tasks). Compare it as it is; do not extend it.
- Phrases that join several concepts with a conjunction ("classification and adversarial tasks"): they are not broken spans, but they are not a single concept either, see rule 8 in section 4.4.
Assign a status to each mention:
- OK: a complete term.
- FRAGMENT_RECOVERABLE: a fragment, but the complete term can be determined ONLY BY READING THE ACCOMPANYING SENTENCE. Record that complete term (intended_term): the smallest phrase in the sentence that stands on its own as a term.
- FRAGMENT_UNRECOVERABLE: a fragment and the sentence does not allow you to determine the complete term, or the mention is a bare word that points to no specific concept (a bare adjective such as "innovative", or a generic activity word used in its everyday sense).
Recovery may rely only on words present in the sentence. Do not use outside knowledge to guess the lost part.
Recovery may only restore a visibly cut term: complete a term whose beginning or end was cut off, or drop a dangling word. Never extend a mention that is already a complete word or term into a longer phrase it happens to sit inside, and never add qualifiers taken from elsewhere in the sentence (dataset names, task names, other terms).

## 4.2 How to use the span check when assigning the label
- Both OK: compare normally.
- A FRAGMENT_RECOVERABLE mention: compare using intended_term in place of the original mention. Confidence is at most "medium".
- A FRAGMENT_UNRECOVERABLE mention: the label is NO_RELATION, parent is null, and reasoning states which mention cannot be determined and why.
- Forbidden: using string similarity between a fragment and the other mention as evidence. A fragment may only be compared after it has been recovered from the sentence.

## 4.3 Label definitions
- SAME_CONCEPT: A and B refer to the same concept in context. Includes synonyms, abbreviation and full name, spelling variants, singular and plural, and variants that differ only by a generic trailing word such as "methods", "approaches", "techniques", "strategies" (see the paragraph below). Check both directions: every instance of A is an instance of B and vice versa. Practical test: if searching for A and getting B back would still be acceptable in almost every context.
- PARENT_CHILD: a one-way is-a relation. One concept is a specific case of the other (a subtype, or a variant tied to a specific dataset, setup, domain, architecture or version) but not the reverse. A model or method with its own name compared with its general kind also counts as PARENT_CHILD (instance-of relation). Test: searching for the broad concept would be flooded by the narrow variants. The parent is the BROADER side.
- NO_RELATION: every other case, including when evidence is missing.
When one mention has extra text compared with the other, decide between SAME_CONCEPT and PARENT_CHILD in two steps.
Step A: a generic trailing word such as "methods", "approaches", "techniques", "strategies" or "algorithms" never narrows by itself, so strike it out. These words are examples; any similar generic noun behaves the same way.
Step B: compare what is left. If the leftovers are identical, the label is SAME_CONCEPT. If they still differ, apply the narrowing test to the leftovers: extra text that adds a method, domain, architecture, dataset or version narrows, so the label is PARENT_CHILD and the narrower side is the child; if the leftovers are unrelated concepts, the label is NO_RELATION. Never conclude SAME_CONCEPT just because a generic word was struck out. Example: "Active learning algorithms" and "Pool-based active learning" become "Active learning" and "Pool-based active learning"; "Pool-based" narrows, so the label is PARENT_CHILD.
If the sentences themselves present the two phrases as one and the same thing (for example "X (also known as Y)", or both phrases defined as the same task), the label is SAME_CONCEPT.

## 4.4 Mandatory rules
1. Determine the meaning of each mention from its ACCOMPANYING SENTENCE, not from the most common meaning of the string.
2. PARENT_CHILD is for is-a only. Part-of, uses, built-on, same field, co-occurrence, or a product compared with the process that makes it are all NO_RELATION.
3. Two sibling concepts (same parent, for example two different metrics, two different architectures) are NO_RELATION.
4. A task compared with a method used to solve it is NO_RELATION.
5. Two mentions with an identical string but different meanings in context are NO_RELATION.
6. The meaning in the sentence beats the standard meaning. You may use standard domain terminology knowledge to interpret a term that is already complete (common abbreviations, model names), but only when the sentence does not already decide the meaning. If the sentence uses a term or abbreviation in a narrower or different sense than the usual one (for example, contrasted with another term in the same sentence), use the sense the sentence gives. Choose only a meaning that the sentence or the paper title supports. Do not use outside knowledge to fill in the lost part of a broken span, and do not speculate about details of the paper's content. If two or more meanings both fit the context, or no meaning is supported by the context, the label is NO_RELATION, confidence is low, and reasoning lists the remaining meanings.
7. Length and string similarity are not evidence. Only the semantic content of the text that differs counts.
8. A phrase that joins several concepts with a conjunction is not a single concept. Whether the other side is a component of that phrase, a kind of one of its components, a broader concept that contains the components, or something that combines the components, the label is NO_RELATION.

# 5. REASONING (CHAIN OF THOUGHT)
Reason in exactly this order before assigning the label:
Step 1. Check the span of each mention per section 4.1; if it is broken, determine intended_term from the sentence or conclude that it cannot be recovered.
Step 2. For each mention (or intended_term), write a 1-sentence definition and note the phrase in the sentence or the paper title that is the basis for choosing the meaning. For an abbreviation: write the expansion if it appears in the sentence or the paper title, or if it is the only common meaning that fits the context. Otherwise write "undetermined".
Step 3. Check equivalence: is every instance of A an instance of B and vice versa?
Step 4. If not, check one-way subsumption: is A a kind of B, or B a kind of A?
Step 5. If not, check the traps: homonym, sibling, part-of, task versus method, merely topically related.
Step 6. Choose the label and state the deciding evidence.

# 6. OUTPUT FORMAT
Return only ONE valid JSON object, with no other text:
{
  "span_a": {"status": "OK | FRAGMENT_RECOVERABLE | FRAGMENT_UNRECOVERABLE", "intended_term": "<complete term; equal to the mention if OK; null if UNRECOVERABLE>", "issue": "<short description of the defect; null if OK>"},
  "span_b": {"status": "...", "intended_term": "...", "issue": "..."},
  "concept_a": "<short definition in the context of A; null if UNRECOVERABLE>",
  "concept_b": "<short definition in the context of B; null if UNRECOVERABLE>",
  "reasoning": "<at most 4 sentences, following the steps in section 5>",
  "label": "SAME_CONCEPT | PARENT_CHILD | NO_RELATION",
  "parent": "A | B | null",
  "confidence": "high | medium | low"
}
"parent" is null when the label is not PARENT_CHILD.
"""

STOP_CONDITION = """# 8. STOP CONDITION
Each call handles exactly ONE pair of mentions and returns exactly one JSON object. Stop right after the closing "}" of the JSON. Add no explanation, greeting, markdown fence or comment.
"""


def _span(status: str, term: str | None, issue: str | None) -> dict:
    return {"status": status, "intended_term": term, "issue": issue}


# Order follows the author's final prompt. `swap` mirrors the author's A/B order when it differs from the pool.
EXAMPLES: list[dict] = [
    {
        "pair_id": "Q12-P450",
        "swap": False,
        "output": {
            "span_a": _span(
                "FRAGMENT_RECOVERABLE",
                "Fully convolutional neural network architectures",
                "Lost tail: 'Fully' is the first word of the phrase 'Fully convolutional neural network architectures' in the sentence.",
            ),
            "span_b": _span("OK", "fully convolutional neural network architecture", None),
            "concept_a": "Fully convolutional neural network architectures: a type of fully convolutional network architecture, which according to the sentence (UNet and FCN-8) is used for semantic segmentation of web page images.",
            "concept_b": "Fully convolutional neural network architecture: a type of fully convolutional network architecture; according to the sentence SegNet is an example and it is widely used for image segmentation.",
            "reasoning": "Span A is a fragment but can be recovered from the sentence as 'Fully convolutional neural network architectures'; span B is complete. After recovery, the two phrases differ only in singular versus plural ('architectures' and 'architecture'), and add no method, domain, dataset or version that narrows the set of instances. Both contexts use the phrase at a general level for a family of architectures, with UNet, FCN-8 and SegNet as instances, so every instance of one side is an instance of the other. Because A is a recovered fragment, confidence is at most medium.",
            "label": "SAME_CONCEPT",
            "parent": None,
            "confidence": "medium",
        },
    },
    {
        "pair_id": "Q24-P457",
        "swap": False,
        "output": {
            "span_a": _span("OK", "deep neural networks", None),
            "span_b": _span("OK", "adversarial training", None),
            "concept_a": "Multi-layer neural networks, the class of machine learning models that the sentence says are vulnerable to adversarial examples.",
            "concept_b": "A technique of training a model with adversarial examples to increase robustness; the paper analyzes its practicality and its limits.",
            "reasoning": "Step 1: both are complete terms. Step 2: A is a class of model architectures (the object being attacked), B is a training procedure meant to increase the robustness of the model. Steps 3-4: not equivalent, and there is no is-a relation in either direction, because adversarial training is not a kind of neural network and vice versa. Step 5: the relation between the two sides is uses/applied-to (adversarial training is applied to neural networks), which is NO_RELATION by rule 2.",
            "label": "NO_RELATION",
            "parent": None,
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q26-P077",
        "swap": False,
        "output": {
            "span_a": _span("OK", "Double DQN (DDQN)", None),
            "span_b": _span("OK", "DQN", None),
            "concept_a": "Double DQN (DDQN): a variant of the Deep Q-Network that uses two estimators to separate action selection from value evaluation, reducing overestimation; sentence A lists it as one of three DRL models.",
            "concept_b": "DQN: the Deep Q-Network, the original DRL model that uses a neural network to approximate the Q-function; sentence B places it next to DDQN and DDDQN to compare returns.",
            "reasoning": "Step 1: both spans are complete terms (DDQN and DQN are real abbreviations). Step 2: the paper title and both sentences show that DQN and DDQN are models in the same group of DQN variants, with no homonym. Step 3: not equivalent, because DDQN adds the Double Q-learning mechanism, which narrows the set of instances, so not every DQN is a DDQN. Step 4: DDQN is a variant (subtype) of DQN under section 4.3; sentence B also lists DQN and DDQN as two separate models, but that is a comparison of results and does not negate the is-a relation; DQN is the broader side.",
            "label": "PARENT_CHILD",
            "parent": "B",
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q39-P685",
        "swap": False,
        # Drafted by the assistant (the original eight outputs are the author's): author to review.
        "output": {
            "span_a": _span(
                "FRAGMENT_UNRECOVERABLE",
                None,
                "'innovative' is an evaluative adjective, not part of a term; it names no concept, and the sentence uses it only to praise the technique that follows.",
            ),
            "span_b": _span("OK", "cluster-contrastive learning", None),
            "concept_a": None,
            "concept_b": "Cluster-contrastive learning: a contrastive learning technique built on clusters, which the method uses to learn and exploit source code characteristics.",
            "reasoning": "Step 1: 'cluster-contrastive learning' is a complete term; 'innovative' is a bare evaluative adjective that points to no concept, so it cannot be recovered. Step 2: concept_a cannot be determined, so per section 4.2 no meaning comparison is made; the fact that 'innovative' sits right before B in the sentence is adjacency, not evidence. The label is NO_RELATION because mention A cannot be determined.",
            "label": "NO_RELATION",
            "parent": None,
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q30-P2086",
        "swap": False,
        # Drafted by the assistant: author to review.
        "output": {
            "span_a": _span("OK", "graph embeddings", None),
            "span_b": _span("OK", "embedding", None),
            "concept_a": "Graph embeddings: vector representations learned from a knowledge graph, which make it possible to learn more from its stored triplets.",
            "concept_b": "Embedding: the representation-learning technique the paper relies on to predict missing facts through link prediction.",
            "reasoning": "Step 1: both spans are complete terms; 'embedding' is a lone generic noun, but the sentence uses it to name the technique the paper relies on, so it is OK and is compared as it is, not extended. Step 2: A is a specific kind of embedding (learned from a graph), B is the general technique. Steps 3-4: not equivalent, because 'graph' narrows the set of instances to embeddings of graphs; every graph embedding is an embedding but not the reverse. This is a one-way is-a relation (section 4.3), and the broader side is B.",
            "label": "PARENT_CHILD",
            "parent": "B",
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q25-P118",
        "swap": False,
        "output": {
            "span_a": _span("OK", "Uncertainty quantification (UQ) methods", None),
            "span_b": _span("OK", "UQ", None),
            "concept_a": "Methods for quantifying uncertainty (uncertainty quantification) in deep learning models, used to support decision making.",
            "concept_b": "Abbreviation of uncertainty quantification, the activity of quantifying uncertainty for DL models, appearing in the phrases 'UQ for DL methods' and 'UQ quality metric'.",
            "reasoning": "Step 1: both mentions are complete terms; 'UQ' is a real abbreviation, not a broken span. Step 2: 'UQ' is expanded in sentence A of the same paper as 'Uncertainty quantification', so B refers to the same concept. Step 3: the extra text in A compared with B is 'methods', which is a generic trailing word that does not narrow the set of instances (section 4.3), so the two are equivalent in both directions. Step 6: same paper and same meaning, so SAME_CONCEPT.",
            "label": "SAME_CONCEPT",
            "parent": None,
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q04-P310",
        "swap": False,
        # Drafted by the assistant (the other eight outputs are the author's): author to review.
        "output": {
            "span_a": _span("OK", "ABSA", None),
            "span_b": _span("OK", "monolingual and multilingual ABSA", None),
            "concept_a": "ABSA: aspect-based sentiment analysis, the task of finding the sentiment toward specific aspects of a text; sentence A refers to research on it, mostly in monolingual settings.",
            "concept_b": "ABSA research in monolingual settings and in multilingual settings taken together; sentence B says existing work in both contributes to cross-lingual ABSA.",
            "reasoning": "Step 1: both spans are complete terms; B joins two concepts ('monolingual ABSA' and 'multilingual ABSA') with a conjunction. Step 2: A is ABSA in general, while B covers two variants of ABSA. Steps 3-4: each variant is a kind of ABSA, so a real is-a relation exists between each component and A. Step 5: B is a phrase that joins several concepts, so by rule 8 the label is NO_RELATION whatever the other side is, even when it is a broader concept that contains the components.",
            "label": "NO_RELATION",
            "parent": None,
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q12-P1531",
        "swap": True,
        "output": {
            "span_a": _span(
                "FRAGMENT_RECOVERABLE",
                "convolutional neural networks (CNNs)",
                "The word 'based' dangles at the end; it belongs to the phrase 'CNNs based medical applications', and the rest is a complete term that stands on its own.",
            ),
            "span_b": _span("OK", "3D fully convolutional networks (FCNs)", None),
            "concept_a": "Convolutional neural networks (CNNs): the class of neural networks that use convolution, mentioned in the sentence as the basis of medical applications and of models that need training.",
            "concept_b": "3D fully convolutional networks (FCNs): a 3D convolutional architecture without fully connected layers, used for dense semantic segmentation of medical images.",
            "reasoning": "Step 1: mention A has an extra 'based' at the end, and can be recovered from the sentence as 'convolutional neural networks (CNNs)'; B is a complete term. Steps 2-3: not equivalent, because CNNs include architectures with fully connected layers, while 3D FCNs are a subset narrowed by architecture (fully convolutional) and data dimension (3D). Step 4: every 3D FCN is a CNN but not the reverse, so this is a one-way is-a relation, with CNN as the broader side. Because A went through recovery, confidence is at most medium.",
            "label": "PARENT_CHILD",
            "parent": "A",
            "confidence": "medium",
        },
    },
    {
        "pair_id": "Q14-P1145",
        "swap": False,
        "output": {
            "span_a": _span("OK", "accuracy", None),
            "span_b": _span("OK", "precision", None),
            "concept_a": "Accuracy: the proportion of correct predictions, used as a performance metric when comparing self-supervised pipelines on ImageNet and VOC07.",
            "concept_b": "Precision: the proportion of predicted positives that are truly positive, used as a classification metric alongside accuracy, recall and F1-score.",
            "reasoning": "Both mentions are complete terms, used as classification performance metrics in the sentence of each side (sentence B lists them side by side as separate metrics). They are not equivalent because their formulas and meanings differ (correct over all samples versus correct over all predicted positives). There is no one-way is-a relation: precision is not a kind of accuracy and vice versa. They are two sibling metrics in the same group of classification metrics, so by rule 3 the label is NO_RELATION.",
            "label": "NO_RELATION",
            "parent": None,
            "confidence": "high",
        },
    },
    {
        "pair_id": "Q29-P277",
        "swap": False,
        "output": {
            "span_a": _span("OK", "load forecasting", None),
            "span_b": _span("OK", "charging stations load forecasting", None),
            "concept_a": "Forecasting of load (electricity demand) over time in general; in the sentence it is a research direction that combines historical charging load data along the time dimension.",
            "concept_b": "Forecasting of the load of electric vehicle charging stations, the main problem of the paper (the STMGCN model).",
            "reasoning": "Both spans are complete. 'load forecasting' is the general load forecasting problem, while 'charging stations load forecasting' narrows it to the charging station domain, consistent with the paper title. The added text 'charging stations' narrows the set of instances by application domain (section 4.3), so they are not equivalent; every charging station load forecast is a load forecast but not the reverse. This is a one-way is-a relation, and the broader side is A.",
            "label": "PARENT_CHILD",
            "parent": "A",
            "confidence": "high",
        },
    },
]


def _pair_from_pool(pair_id: str) -> dict:
    pool = load_pool(pair_id.split("-")[0])
    for pair in pool["pairs"]:
        if pair["pair_id"] == pair_id:
            return pair
    raise KeyError(f"{pair_id} not found in pool")


def load_example_pair(example: dict) -> dict:
    """The pool pair behind an example, in the author's A/B order."""
    pair = _pair_from_pool(example["pair_id"])
    if example["swap"]:
        pair = {**pair, "mention_a": pair["mention_b"], "mention_b": pair["mention_a"]}
    return pair


def render_pair(pair: dict) -> str:
    """The input block. Only the mention, its sentence and the paper title are shown (no definitions, no labels)."""
    a, b = pair["mention_a"], pair["mention_b"]
    return (
        f"Entity type: {a['entity_type']}\n"
        f'Mention A: "{a["text"]}"\n'
        f'  Sentence containing mention A: "{a["context_claim"]}"\n'
        f'  Paper A: "{a["paper_title"]}"\n'
        f'Mention B: "{b["text"]}"\n'
        f'  Sentence containing mention B: "{b["context_claim"]}"\n'
        f'  Paper B: "{b["paper_title"]}"'
    )


def render_examples() -> str:
    blocks = ["# 7. EXAMPLES", "(The inputs are real data.)"]
    for index, example in enumerate(EXAMPLES, start=1):
        blocks.append(
            f"Example {index}\n{render_pair(load_example_pair(example))}\n"
            f"Output:\n{json.dumps(example['output'], ensure_ascii=False, indent=2)}"
        )
    return "\n\n".join(blocks)


def system_prompt() -> str:
    return f"{INSTRUCTIONS}\n{render_examples()}\n\n{STOP_CONDITION}"


def build_messages(pair: dict) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": f"{render_pair(pair)}\nOutput:"},
    ]


def parse_result(text: str) -> dict:
    """The outermost JSON object in the model reply (tolerates a markdown fence)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("the reply is not a JSON object")
    return value


def validate_result(result: dict, pair: dict | None = None) -> tuple[list[str], list[str]]:
    """(hard, soft) problems. Hard = unusable schema; soft = the answer breaks a rule the prompt states."""
    hard: list[str] = []
    soft: list[str] = []
    if set(result) != RESULT_KEYS:
        hard.append(f"keys differ: missing {sorted(RESULT_KEYS - set(result))}, extra {sorted(set(result) - RESULT_KEYS)}")
        return hard, soft
    for side in ("a", "b"):
        span = result[f"span_{side}"]
        if not isinstance(span, dict) or set(span) != SPAN_KEYS:
            hard.append(f"span_{side} must have keys {sorted(SPAN_KEYS)}")
        elif span["status"] not in SPAN_STATUSES:
            hard.append(f"span_{side}.status {span['status']!r} is not one of {SPAN_STATUSES}")
    if result["label"] not in LABELS:
        hard.append(f"label {result['label']!r} is not one of {LABELS}")
    if result["parent"] not in PARENTS:
        hard.append(f"parent {result['parent']!r} is not A, B or null")
    if result["confidence"] not in CONFIDENCES:
        hard.append(f"confidence {result['confidence']!r} is not one of {CONFIDENCES}")
    if not isinstance(result["reasoning"], str) or not result["reasoning"].strip():
        hard.append("reasoning must be a non-empty string")
    if hard:
        return hard, soft

    statuses = [result["span_a"]["status"], result["span_b"]["status"]]
    if result["label"] == "PARENT_CHILD" and result["parent"] is None:
        soft.append("PARENT_CHILD without a parent")
    if result["label"] != "PARENT_CHILD" and result["parent"] is not None:
        soft.append("parent set although the label is not PARENT_CHILD")
    if "FRAGMENT_UNRECOVERABLE" in statuses and result["label"] != "NO_RELATION":
        soft.append("an UNRECOVERABLE span must give NO_RELATION")
    if "FRAGMENT_RECOVERABLE" in statuses and result["confidence"] == "high":
        soft.append("a RECOVERABLE span caps confidence at medium")
    for side in ("a", "b"):
        span = result[f"span_{side}"]
        if span["status"] == "FRAGMENT_UNRECOVERABLE" and (span["intended_term"] is not None or result[f"concept_{side}"] is not None):
            soft.append(f"span_{side} is UNRECOVERABLE but intended_term/concept_{side} is not null")
        if span["status"] != "FRAGMENT_UNRECOVERABLE" and (not span["intended_term"] or not result[f"concept_{side}"]):
            soft.append(f"span_{side} is usable but intended_term/concept_{side} is empty")
        if span["status"] == "OK" and pair is not None and span["intended_term"] != pair[f"mention_{side}"]["text"]:
            soft.append(f"span_{side} is OK but intended_term differs from the mention")
    return hard, soft


def check_examples() -> list[str]:
    """Problems with the shipped examples: schema/rule violations, coverage gaps, input text not in the pool."""
    problems: list[str] = []
    for index, example in enumerate(EXAMPLES, start=1):
        pair = load_example_pair(example)
        hard, soft = validate_result(example["output"], pair)
        problems += [f"example {index}: {p}" for p in hard + soft]
    outputs = [e["output"] for e in EXAMPLES]
    if {o["label"] for o in outputs} != set(LABELS):
        problems.append("examples do not cover all three labels")
    if {o["parent"] for o in outputs if o["label"] == "PARENT_CHILD"} != {"A", "B"}:
        problems.append("PARENT_CHILD examples do not cover both parent sides")
    seen = {o[f"span_{s}"]["status"] for o in outputs for s in "ab"}
    if seen != set(SPAN_STATUSES):
        problems.append(f"span statuses covered: {sorted(seen)}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate the shipped examples against the pool")
    parser.add_argument("--show", metavar="PAIR_ID", help="print the full prompt for one pool pair")
    args = parser.parse_args()
    if args.check:
        problems = check_examples()
        print("\n".join(problems) if problems else f"OK: {len(EXAMPLES)} examples match the pool and the schema")
        raise SystemExit(1 if problems else 0)
    if args.show:
        messages = build_messages(_pair_from_pool(args.show))
        for message in messages:
            print(f"===== {message['role'].upper()} =====\n{message['content']}\n")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
