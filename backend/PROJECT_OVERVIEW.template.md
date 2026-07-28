# [Project Name] — Project Overview

> This file is the project's high-level "brain" for AI agents. Place it at the repository root. Suggested names: `PROJECT_OVERVIEW.md` or `.agent/PROJECT_OVERVIEW.md`.
> Updated: `YYYY-MM-DD` — Last updated by: `@username`

---

## 1. One-Minute Summary (TL;DR)

- **What this project does:** (1–2 sentences that an outsider can understand immediately)
- **Who it is for:** (end users / internal team / API for other developers...)
- **Current status:** `MVP` / `Beta` / `Production` / `Major refactor in progress`
- **The most important thing the agent must remember:** (one non-negotiable constraint or principle, e.g. "never access the database directly from the frontend")

---

## 2. Goals & Problem Statement

- **Problem:** What difficulty did users or the team face before this project existed?
- **Solution:** How does the project solve that problem?
- **Out of scope:** What the project intentionally does *not* do, so the agent does not expand the scope on its own
- **Primary target users/personas:**

---

## 3. Tech Stack

| Layer | Technology | Version | Notes |
|---|---|---|---|
| Frontend | | | |
| Backend | | | |
| Database | | | |
| Cache / Queue | | | |
| Auth | | | |
| Infrastructure / Hosting | | | |
| CI/CD | | | |
| Testing | | | |
| Monitoring / Logging | | | |

**Package manager:** `npm` / `pnpm` / `yarn` / `poetry` / ...
**Required language and version:** (e.g. Node >= 20, Python 3.11)
**Style / lint conventions:** (ESLint config, Prettier, Black, ...)

---

## 4. High-Level Architecture

> Describe the system in words and include a Mermaid or ASCII diagram showing the main flow between major components.

```text
[Client] → [API Gateway] → [Backend Service] → [Database]
                         ↘ [Queue] → [Worker]
```

- **Architecture style:** Monolith / Microservices / Modular monolith / Serverless...
- **Main patterns:** MVC / Clean Architecture / DDD / Hexagonal...
- **Communication between services:** REST / GraphQL / gRPC / Message queue...
- **Important architectural decisions (brief ADRs):**
  - Why was X chosen instead of Y? Include this when a decision is easy to misunderstand or dispute.

---

## 5. Project Directory Structure

```text
project-root/
├── apps/               # ...
│   ├── web/            # ...
│   └── api/            # ...
├── packages/           # shared libraries, if this is a monorepo
├── docs/
│   └── modules/        # contains Module Overview files; see Template 2
├── scripts/
└── ...
```

**File and folder naming conventions:** (e.g. kebab-case for files, PascalCase for components)
**Files or folders that must NOT be edited manually / are auto-generated:** (e.g. `*.gen.ts`, `prisma/client`)

---

## 6. Main Modules / Domains

> Each module should have its own detailed file based on Template 2. Link those files here.

| Module | Short description | Status | Detailed link |
|---|---|---|---|
| `auth` | Authentication and authorization | ✅ Done | [docs/modules/auth.md](docs/modules/auth.md) |
| `billing` | Payments and subscriptions | 🚧 In progress | [docs/modules/billing.md](docs/modules/billing.md) |
| `notification` | Email and push notifications | 📋 Planned | — |

---

## 7. Core Data Flows

> List the 2–5 most important end-to-end business flows across the system, rather than flows limited to a single module.

### Flow: [Flow name, e.g. "User account registration"]

```text
User → Frontend Form → POST /api/register → validate → hash password
     → save User → send verification email → return token
```

- **Entry point:** (specific route/file)
- **Related modules:** auth, notification
- **Related data models:** `User`, `VerificationToken`

*(Repeat for other flows.)*

---

## 8. High-Level Data / Domain Model

> Include a high-level ER diagram or a list of the main entities and their relationships. Put field-level details in the relevant Module Overview.

```text
User (1) ── (N) Order ── (N) OrderItem ── (1) Product
```

| Entity | Description | Owning module |
|---|---|---|
| User | | auth |
| Order | | order |

---

## 9. Progress Tracking

### ✅ Completed
- [ ] Feature A
- [ ] Feature B

### 🚧 In progress
- [ ] Feature C — describe current progress and any blocker

### 📋 Planned but not started
- [ ] Feature D
- [ ] Feature E

### ❌ Considered but intentionally not implemented
- Feature F — reason: ...

---

## 10. General Conventions & Constraints

- **Coding conventions:** (naming, error-handling patterns, API response format...)
- **Git workflow:** (branch naming, commit conventions, pull request rules)
- **Security:** (items that must never be committed or logged, such as secrets or PII)
- **Performance constraints:** (if any, e.g. API responses must be under 300 ms)
- **Common pitfalls / lessons learned:** (known footguns that have caused bugs)

---

## 11. Environments & Operations

| Environment | URL | Notes |
|---|---|---|
| Local | | `.env.example` |
| Staging | | |
| Production | | |

**Commands for running the project locally:**

```bash
# setup
# run development server
# run tests
# build
```

---

## 12. Related Documentation

- Design / Figma:
- API docs (Swagger / Postman):
- Product specification / PRD:
- Related repositories, if this is a multi-repo project:

---

## 13. Notes for AI Agents

> Provide specific behavioral instructions for agents working on this project.

- Before modifying code, **always read** the relevant Module Overview in `docs/modules/`.
- When adding a new module, **create** an overview file using Template 2 and update the table in section 6.
- Do not change the selected architecture or tech stack without asking the user first.
- After completing a major task, update section 9 (Progress Tracking).
