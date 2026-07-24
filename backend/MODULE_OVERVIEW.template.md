# Module: [Module Name] — Overview

> Place this file at `docs/modules/[module-name].md`. Remember to link it in the module table in `PROJECT_OVERVIEW.md` (section 6).
> Updated: `YYYY-MM-DD` — Last updated by: `@username`

---

## 1. One-Minute Summary (TL;DR)

- **What this module does:** (1–2 sentences)
- **Why it exists / the problem it solves:**
- **Status:** ✅ Done / 🚧 In progress / 📋 Planned / 🧊 Deprecated
- **Importance / risk if modified incorrectly:** (e.g. core module; mistakes may affect payments)

---

## 2. Scope & Responsibilities

- **This module is responsible for:**
  - ...
- **This module is NOT responsible for:** (to prevent agents from creating overlapping logic across modules)
  - ...
- **Dependencies:** `auth`, `shared/ui`, ...
- **Used by:** `checkout`, `admin-dashboard`, ...

---

## 3. Location in the Project Structure

```text
src/modules/[module-name]/
├── controllers/ (or routes/)
├── services/
├── repositories/
├── models/ (or schema/)
├── dto/
├── tests/
└── index.ts
```

- **Entry-point file or directory:**
- **Module-specific configuration file, if any:**

---

## 4. Internal Architecture & Patterns

- **Applied patterns:** (e.g. Service Layer + Repository Pattern)
- **Internal flow diagram:**

```text
Controller → Service → Repository → Database
     ↑                      ↓
   DTO / Validation     External API
```

- **Libraries or packages specific to this module:** (only those that differ from the project's general stack)

---

## 5. Public API / Interface

> This is the "contract" exposed to other modules or agents. It is especially important because agents must not break this interface.

### REST Endpoints, if any

| Method | Path | Description | Auth required |
|---|---|---|---|
| POST | `/api/v1/xxx` | | ✅ |
| GET | `/api/v1/xxx/:id` | | ✅ |

### Functions / Services Exported Externally, for internal modules

```ts
// example
export function createOrder(input: CreateOrderInput): Promise<Order>
export function getOrderById(id: string): Promise<Order | null>
```

### Events Emitted / Consumed, for event-driven systems

| Event | Type | Payload | Consumers |
|---|---|---|---|
| `order.created` | emit | `{orderId, userId}` | `notification`, `billing` |

---

## 6. Detailed Data Model

> Document field-level details for the entities owned by this module. This is separate from the high-level ER diagram in the Project Overview.

### Entity: `Order`

| Field | Type | Required | Notes |
|---|---|---|---|
| id | uuid | ✅ | |
| userId | uuid | ✅ | FK → User |
| status | enum | ✅ | `pending`, `paid`, `cancelled` |
| createdAt | datetime | ✅ | |

**Related migration:** `migrations/2024xxxx_create_orders.ts`

---

## 7. Detailed Business Flows

### Flow: [Flow name]

1. Step 1: ...
2. Step 2: ...
3. Step 3: ...

**Edge cases to handle:**
- Case X → handle with Y
- Error Z → explain the retry or rollback behavior

**Important business rules that must not be violated:**
- Rule 1: ...
- Rule 2: ...

---

## 8. Progress Tracking

### ✅ Completed
- [ ] Functionality A

### 🚧 In progress
- [ ] Functionality B — specify where work stopped, which file is affected, and any blocker

### 📋 Planned but not started
- [ ] Functionality C — priority: high / medium / low

### 🐛 Known Issues / Technical Debt
- Known issue not yet fixed: ...

---

## 9. Testing

- **Available test types:** unit / integration / end-to-end
- **Test location:** `src/modules/[module-name]/tests/`
- **Command for running this module's tests:**

```bash
npm run test -- modules/[module-name]
```

- **Current / target coverage:**

---

## 10. Module-Specific Conventions

- Module-specific naming conventions, if different from project-wide conventions:
- Module-specific error handling, such as custom exception classes or error codes:
- Module-specific validation rules:

---

## 11. Notes for AI Agents Working on This Module

- Before making changes, carefully read section 5 (Public API / Interface). **Do not change any signature** unless you have confirmed that no other code depends on it.
- When adding a field to the data model, update both the migration and section 6 of this file.
- After completing a task, update section 8 (Progress Tracking) in this file **and** the module table in `PROJECT_OVERVIEW.md`.
- Other special considerations:
