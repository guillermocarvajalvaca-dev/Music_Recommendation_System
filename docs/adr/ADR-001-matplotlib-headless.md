# ADR-001 — Matplotlib Headless Backend in Test Environment

| Field        | Value                                      |
|--------------|--------------------------------------------|
| Status       | Accepted                                   |
| Date         | 2026-05-03                                 |
| Author       | Guillermo Carvajal Vaca                    |
| Affects      | src/eda.py, conftest.py, pyproject.toml    |
| ISO 25010    | Maintainability > Testability              |

## Context

src/eda.py produces eight figures using matplotlib and seaborn. In the
unit-test environment (Windows, PowerShell, no active display server),
importing pyplot or calling any figure-rendering function raises a backend
error unless a non-interactive backend is explicitly set before the first
import.

## Decision

1. conftest.py calls matplotlib.use('Agg') before any test module is
   imported. The Agg backend renders to in-memory buffers with no display
   dependency, satisfying the headless constraint.
2. src/eda.py is excluded from pytest coverage measurement via
   [tool.coverage.run] omit in pyproject.toml. Coverage for this module
   is validated by the notebook Restart & Run All execution, which runs in
   a Jupyter environment with an active display context.

## Consequences

- Unit-test suite runs without a display server on any OS.
- src/eda.py does not contribute to the 80% coverage gate.
- Full EDA coverage is validated end-to-end by notebook execution, not by
  isolated unit tests. This is documented in the final execution checklist
  (Manual v4.0 Section 11.3, item 7).
- Any future test that imports pyplot must be added after conftest.py
  has set the Agg backend, or must call matplotlib.use('Agg') itself.