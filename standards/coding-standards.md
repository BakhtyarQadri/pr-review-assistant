# Coding Standards

These rules define how code must be written in this project. Every pull request is reviewed against these standards.

Severity levels:
- 🔴 CRITICAL   — must be fixed before merge
- ⚠️  WARNING    — should be fixed, will be flagged
- 💡 SUGGESTION  — recommended improvement

---

## Naming Conventions

- [🔴 CRITICAL]   Class names must follow `PascalCase`.
- [🔴 CRITICAL]   Controller classes must end with `Controller`.
- [🔴 CRITICAL]   Service classes must end with `Service`.
- [🔴 CRITICAL]   Repository interfaces must end with `Repository`.
- [⚠️  WARNING]   Variables and method names must follow `camelCase`.
- [⚠️  WARNING]   Constants must use `UPPER_SNAKE_CASE`.
- [⚠️  WARNING]   Variable and method names must not be abbreviated (e.g. use `user` not `usr`, use `message` not `msg`, use `temporary` not `tmp`).

---

## Code Style

- [🔴 CRITICAL]   Never use `System.out.println()` for any output. Always use `SLF4J` logger.
- [🔴 CRITICAL]   Never use field injection (@Autowired on fields). Always use constructor injection for all dependencies.
- [⚠️  WARNING]   Every method must have a single responsibility. If a method does more than one thing (handles unrelated concerns), split it.
- [💡 SUGGESTION] No commented-out code in committed files. Delete unused code rather than commenting it out.

---
