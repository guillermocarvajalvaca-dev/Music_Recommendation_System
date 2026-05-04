# ADR-002 — GNN Training Loop Excluded from Unit-Test Coverage

| Field        | Value                                         |
|--------------|-----------------------------------------------|
| Status       | Accepted                                      |
| Date         | 2026-05-03                                    |
| Author       | Guillermo Carvajal Vaca                       |
| Affects      | src/gnn/training.py, pyproject.toml           |
| ISO 25010    | Maintainability > Testability, Portability    |

## Context

src/gnn/training.py implements the BCEWithLogitsLoss skip-gram training
loop for SongEmbeddingModel. The loop is designed to run on Colab Pro
(T4/A100 GPU) and is guarded in the notebook by a Colab-only cell that
prevents execution in the local environment. Running the full training loop
locally would block the development machine for an extended period and
produce a checkpoint that cannot be deterministically validated without
a fixed GPU seed across hardware.

## Decision

1. src/gnn/training.py is excluded from pytest coverage measurement via
   [tool.coverage.run] omit in pyproject.toml.
2. The hybrid pipeline guard in the notebook (if IN_COLAB:) enforces
   this boundary at runtime.
3. Coverage for this module is validated by Colab Pro end-to-end execution,
   confirmed by the presence of outputs/models/song_embedding_best.pt
   after training completes.

## Consequences

- Local pytest suite completes in under 15 seconds without GPU dependency.
- src/gnn/training.py does not contribute to the 80% coverage gate.
- The checkpoint produced by Colab training is downloaded locally and
  committed to outputs/models/ before the final git push.
- Any refactor of the training loop must be validated by a full Colab run,
  not by unit tests alone.