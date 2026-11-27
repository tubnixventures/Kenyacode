# Software Architecture & API Design Notes

A well-structured service separates request parsing, validation, domain logic, and persistence.
When designing a REST API:
- Use consistent resource nouns and HTTP status codes.
- Validate inputs at the boundary before mutating state.
- Return structured JSON error messages with actionable context.
- Keep database queries parameterized to prevent injection vulnerabilities.
- Write atomic file updates by flushing to a temporary file before renaming.
