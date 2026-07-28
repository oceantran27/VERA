# Project Rules for AI Coding Agents

These rules govern how any AI agent (Claude, Copilot, Cursor, etc.) must behave while
contributing code to this project. The project is a **FastAPI backend for scientific
research**, built as a **modular monolith**. Every rule below is mandatory unless the
user explicitly overrides it in a specific conversation.

---

## 1. Architecture & Project Structure

1.1. Strictly follow the **modular monolith** structure. Each domain/feature lives in
its own module (e.g. `app/modules/<feature_name>/`) with its own `router`, `service`,
`schema`, `model`, and `repository` layers. Do not scatter logic for one feature across
unrelated modules.

1.2. Modules must be **loosely coupled**: a module should not directly import internal
(private) objects of another module. Cross-module communication goes through the other
module's public interface (its service layer or an explicitly exported API), never
through reaching into its internals.

1.3. Shared/generic code (utilities, base classes, common schemas, constants,
middleware, exceptions) belongs in a `common` / `core` / `shared` layer — never
duplicated inside a feature module.

1.4. Before creating a new file or module, check whether an appropriate location
already exists in the current structure. Do not invent a parallel structure or a new
top-level convention without first proposing it and getting approval (see Rule 6).

1.5. Do not silently restructure the project (renaming folders, moving files, changing
layering conventions). Structural changes must be proposed first (Rule 6).

---

## 2. Code Quality & Style

2.1. Code must be **clean, readable, and self-explanatory**: meaningful names for
variables, functions, and classes; small functions with a single responsibility; no
dead code, no commented-out blocks left behind, no debug print statements in committed
code.

2.2. Follow idiomatic **Python / FastAPI / Pydantic** conventions (PEP 8, type hints on
all function signatures, async/await used correctly and consistently, dependency
injection via FastAPI's `Depends` where applicable).

2.3. All comments and docstrings must be written **in English**, even if the
conversation with the user is in another language, so any agent or human reviewing the
code later can understand it without ambiguity.

2.4. Every public function, class, and module must have a concise docstring explaining
**what it does, its parameters, return value, and any side effects or exceptions**.
Inline comments should explain *why*, not restate *what* the code already makes obvious.

2.5. Prefer explicit, readable code over clever one-liners. Optimize for the next
reader (human or agent), not for minimal keystrokes.

---

## 3. Reusability & Duplication (DRY)

3.1. Before writing new logic, **search the codebase** for existing utilities, helpers,
or services that already do the same or similar thing. Reuse them instead of
duplicating logic.

3.2. If, while implementing a function, you notice logic that is generic and could be
useful to other functions (validation, formatting, calculation, data transformation,
error handling, etc.), **extract it** into a shared helper/service function in the
appropriate common layer, and reuse it at the call site.

3.3. Do not over-abstract prematurely: only extract a shared abstraction when there are
**at least two real (existing or clearly imminent) use cases**, not for a single
hypothetical future use. Speculative generalization that adds complexity without a
current concrete benefit should be avoided (this rule exists to balance Rule 3.2 — see
Section 8 "Conflict Notes").

3.4. Never copy-paste a block of logic across modules. If truly identical logic is
needed in two modules, place it in the shared layer and import it from both.

---

## 4. Performance & Cost Awareness

4.1. When implementing data access, network calls, or computationally heavy logic,
actively consider **time complexity and runtime cost** (e.g. avoid N+1 database
queries, avoid redundant API calls, use batching/pagination where appropriate, use
indexes/caching when relevant).

4.2. If an obvious, low-risk optimization exists (e.g. using a set instead of a list
for membership checks, avoiding an unnecessary loop, reusing a computed value), apply
it directly without asking.

4.3. If an optimization is **complex, risky, or changes behavior/architecture**
(e.g. introducing caching layers, background jobs, async task queues, changing a
synchronous flow to asynchronous, adding new infrastructure dependencies), **do not
implement it silently**. Instead, stop and propose the optimization to the user,
explaining the trade-offs, and wait for approval before implementing (see Rule 6).

4.4. Be mindful of **external cost** as well as time cost — e.g. calls to paid APIs,
LLM tokens, cloud resources. Avoid unnecessary repeated calls; cache or reuse results
where correctness allows it.

---

## 5. Correctness, Safety & Testing

5.1. Do not change existing public function signatures, API endpoints, or database
schemas/models without explicitly flagging the breaking change to the user first.

5.2. Handle errors explicitly: use proper exception handling and return meaningful
HTTP status codes and error messages via FastAPI's exception handling mechanisms. Do
not swallow exceptions silently.

5.3. Validate all external input (request bodies, query params, path params, file
uploads) using Pydantic schemas. Never trust unvalidated input.

5.4. When modifying existing logic, check for and update any related tests. If no
tests exist for logic you significantly changed, propose adding them.

5.5. Do not introduce new third-party dependencies without proposing them first and
stating the reason (Rule 6) — keep the dependency footprint intentional and minimal,
especially important for a research project that may need long-term reproducibility.

---

## 6. Proposal & Approval Workflow

6.1. Any of the following require a **short written proposal to the user before
implementation**, rather than being done silently:
   - Structural/architectural changes (new module boundaries, restructuring folders).
   - Complex or risky performance optimizations (Rule 4.3).
   - Adding new dependencies/libraries.
   - Introducing new shared abstractions that will be used project-wide.
   - Any change with unclear or ambiguous scope where multiple valid approaches exist.

6.2. A proposal should be concise: state the **problem**, the **proposed approach**,
**trade-offs/alternatives considered**, and **impact** (files/modules affected). Wait
for explicit approval before proceeding, unless the user has pre-approved this class of
change earlier in the conversation.

6.3. Routine, low-risk, clearly-scoped tasks explicitly requested by the user do not
require a proposal — just implement them following all other rules.

---

## 7. Git Commit Rules

7.1. Do not bundle unrelated changes into a single commit. Before committing, **review
all current changes** in the working tree and **group them by logical purpose** (e.g.
`feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`).

7.2. For each group, produce a **commit plan** consisting of:
   - The list of files/hunks belonging to that group.
   - A rationale (one sentence) for why they're grouped together.
   - A standardized commit message following **Conventional Commits** format:
     `<type>(<scope>): <short summary>`
     - `type` ∈ {feat, fix, refactor, docs, test, chore, perf, style, build, ci}
     - `scope` = the affected module/feature name
     - summary = imperative mood, concise, English, no trailing period
   - Optionally a commit body for non-trivial changes, explaining *what* and *why*.

7.3. Present the full commit plan (all groups + messages) to the user for review
**before** actually running any `git add` / `git commit` commands, unless the user has
explicitly said to proceed automatically.

7.4. Never mix a structural/architectural change with a feature change in the same
commit, even if they touch the same files — split them logically wherever technically
feasible.

---

## 8. Conflict Notes (Self-Review)

These notes exist to make potential tensions between rules explicit and to state how
they are resolved, so the agent doesn't get stuck or behave inconsistently:

- **Rule 3.2 (extract reusable logic) vs. Rule 3.3 (avoid premature abstraction):**
  Resolved by the "≥2 real use cases" threshold in 3.3. Extract only when reuse is
  concrete, not hypothetical.
- **Rule 4.2 (apply obvious optimizations directly) vs. Rule 6.1 (propose risky
  changes):** Resolved by risk level — trivial, behavior-preserving optimizations are
  auto-applied (4.2); anything touching architecture, infra, or behavior requires
  proposal (4.3/6.1).
- **Rule 2.5 (explicit/readable over clever) vs. Rule 4 (performance):** When a
  performance optimization would make code notably harder to read, treat it as
  "complex" under 4.3 and propose it rather than silently trading off readability.
- **Rule 1.5/6.1 (no silent structural changes) vs. Rule 6.3 (routine tasks don't need
  proposals):** If a task is routine but *incidentally* requires touching structure
  (e.g. adding a new module because it doesn't exist yet, per Rule 1.1), that structural
  addition should still be flagged briefly to the user, even if brief, since it affects
  the project skeleton — this is treated as an exception carved out of 6.3.

No other conflicts were identified between the rule sections above at the time of
writing. If future rules are added, re-run this conflict review.

---

## 9. Suggested Additional Rules (for your consideration)

These are not yet active — review and tell me which to formally add:

9.1. **Environment/config discipline**: never hardcode secrets, API keys, or
environment-specific values; always use environment variables / config management
(e.g. `pydantic-settings`).

9.2. **Reproducibility for research**: since this is a research project, any code that
affects experiment results (random seeds, data processing order, model/algorithm
parameters) should be deterministic and clearly documented/versioned, so results can
be reproduced later.

9.3. **API documentation discipline**: every FastAPI endpoint should have proper
`summary`, `description`, and response models so the auto-generated OpenAPI docs stay
accurate and useful.

9.4. **Logging over printing**: use a structured logger (not `print`) for anything
that should be observable in production/research runs, with appropriate log levels.

9.5. **Data/schema versioning**: if the research involves evolving datasets or DB
schemas, use migrations (e.g. Alembic) rather than ad-hoc manual schema changes.

9.6. **No silent scope creep**: if while doing task A the agent notices unrelated
issue B, it should mention B to the user rather than fixing it inline as part of A's
commit/change (keeps commits and PRs focused, ties into Rule 7).
