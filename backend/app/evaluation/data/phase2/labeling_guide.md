# Labeling guide (Phase 2b)

Judge the CONCEPTS the two mentions denote in their source sentences. Do not use popularity.

- SAME_CONCEPT: same concept, different wording (plural/singular, acronym vs full name,
  "X model" vs "X embedding"). Test: if searching for one would be fine returning the other
  in nearly all contexts, it is the same concept. Traps: "artificial neural networks" vs
  "neural networks" is the SAME concept, not a hierarchy.
- PARENT_CHILD: one mention is a strictly narrower variant of the other (tied to a specific
  dataset, setup, domain, subtype or checkpoint). Put A or B in my_parent = the BROADER one.
  Test: searching the broad concept would be flooded by the narrow variants.
- NO_RELATION: everything else - siblings at the same level (two different normalization
  methods), a task vs a method/representation used for it, an artifact vs the process that
  produces it, two different metrics, or simply the same topic. If unsure, use NO_RELATION and
  say why in note.
- Optional: write "sibling" in note when the two are siblings under a shared parent.
- Broken spans: the entity tagger sometimes yields fragments that are not terms ("of", "fusion of",
  ") and semi-supervised (CI"). Always write "bad-span" in note, so the extraction noise can be
  counted and those pairs can be excluded in a second report. If no concept can be recovered from
  the fragment (e.g. "of"), label NO_RELATION. If the intended concept is clear from the sentence
  (e.g. "Exact" for "Exact Match", "queries into" for "queries"), label by that concept as usual
  (decided 16/10/2026). Short real acronyms (KD, R2, ER) are valid terms.
- Order of the files: label gold_blind.csv completely first, then open gold_rest.csv.
