# Architectural Guidelines

These rules govern how modules and classes are structured and how they interact with each other. Every pull request is reviewed against these guidelines.

Severity levels:
- 🔴 CRITICAL   — must be fixed before merge
- ⚠️  WARNING    — should be fixed, will be flagged
- 💡 SUGGESTION  — recommended improvement

---

## Layered Architecture
- [🔴 CRITICAL]   Controllers must never contain business logic (including DTO mapping, data transformation, and business decisions). Business logic belongs exclusively in the Service layer.
- [🔴 CRITICAL]   Controllers must never inject or call the Repository layer directly. All database access must go through the Service layer.
- [⚠️  WARNING]   Service layer must own all business logic. No business decisions should exist in Repository or Controller layers.
- [⚠️  WARNING]   Repository layer must handle database operations only. No business logic or HTTP concerns inside Repository classes.

---

## REST Design
- [🔴 CRITICAL]   All REST endpoints must be versioned under `/api/v1/`.
- [🔴 CRITICAL]   GET endpoints must never modify data or trigger state-changing side effects.
- [⚠️  WARNING]   POST endpoints must return `201 Created` for successful resource creation.
- [⚠️  WARNING]   PUT and PATCH endpoints must return `200 OK` with the updated resource or `204 No Content`.
- [⚠️  WARNING]   DELETE endpoints must return `204 No Content`.
- [⚠️  WARNING]   All API responses must use ResponseEntity with an explicit HTTP status code. Never return a raw object directly from a controller method.

---
