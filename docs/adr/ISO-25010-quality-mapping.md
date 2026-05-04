# ISO 25010 Quality Mapping — Music Recommendation System

| Field   | Value                              |
|---------|------------------------------------|
| Date    | 2026-05-03                         |
| Author  | Guillermo Carvajal Vaca            |
| Manual  | Operational Manual v4.0 Section 11 |

## Overview

ISO/IEC 25010 defines eight product quality characteristics. This document
maps each characteristic to the concrete mechanisms implemented in this
project, providing traceability between architectural decisions and quality
evidence.

---

## 1. Functional Suitability

*The degree to which the product provides functions that meet stated needs.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Functional completeness | All three recommendation paradigms specified in the rubric are implemented: Co-Clustering (src/coclustering.py), Content-Based TF-IDF (src/content_based.py), Graph Node2Vec (src/gnn/). A popularity baseline is added as a non-personalised reference. |
| Functional correctness | Appendix C test vectors (TC-01 through TC-09) are validated by the notebook end-to-end execution. Unit tests verify schema gates, output types, ranking order, and boundary conditions across 126 test cases. |
| Functional appropriateness | The unified evaluation framework (precision@30, recall@30, F1@30, RMSE, NDCG@30) matches the instructor specification verbatim (Manual v4.0 Section 2). |

---

## 2. Reliability

*The degree to which a system performs specified functions under stated conditions.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Fault tolerance | Every public function is wrapped with the with_error_context decorator, which captures ValueError and Exception, logs structured context, and re-raises with a RuntimeError wrapper. No silent failures. |
| Recoverability | The notebook hybrid pipeline guard (if IN_COLAB) prevents training from running in a state where GPU resources are unavailable, avoiding partial checkpoint corruption. |
| Availability | SEED=42 propagated through src/utils/seeding.py ensures deterministic behaviour across runs, making the system reliably reproducible. |

---

## 3. Performance Efficiency

*Performance relative to the amount of resources used.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Time behaviour | Co-Clustering GridSearchCV is bounded by a 3x3x3 grid (27 combinations, 3-fold CV = 81 fits). GNN training is delegated to Colab Pro GPU (T4/A100) via the hybrid pipeline guard, keeping local execution fast. |
| Resource utilisation | The dataset (139 MB + 82 MB) is read once via pandas and filtered in-place. No full matrix materialisation for the ~2M-row pre-filter dataset. TF-IDF and cosine similarity operate on the deduplicated song corpus only. |
| Capacity | User filter (>=90 interactions) and song filter (>=120 users) reduce the working set to a manageable size for in-memory Surprise and scikit-learn operations. |

---

## 4. Maintainability

*Degree of effectiveness with which a system can be modified.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Modularity | Business logic is isolated in src/ modules; the notebook contains only orchestration and narrative. Each module has a single responsibility aligned to the pipeline stage it covers. |
| Reusability | src/metrics.py is consumed by coclustering.py, content_based.py, and gnn/recommend.py without duplication. src/config.py is the single source of truth for all hyperparameters. |
| Analysability | Radon cyclomatic complexity: Average A (2.70). All functions have docstrings with Args/Returns/Raises. Inline comments explain WHY, not WHAT. |
| Modifiability | Hyperparameters (TOP_K, THRESHOLD, USER_PLAYS_THRESHOLD, COCLUSTERING_GRID, N2V_*) are centralised in src/config.py. Changing a threshold requires editing one constant, not hunting through module code. |
| Testability | 126 unit tests across 12 test modules. Coverage 89.24% over testable modules. ADR-documented exclusions for environment-constrained modules (ADR-001, ADR-002, ADR-003). |

---

## 5. Security

*Degree to which a product protects information and data.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Integrity | Bandit static analysis: 0 medium, 0 high severity issues. Raw dataset in final-project-recsys/ is read-only; no transformation writes back to the source directory. |
| Confidentiality | No credentials, API keys, or personally identifiable information are present in the codebase. The .gitignore excludes raw dataset files from version control. |

---

## 6. Compatibility

*Degree to which a product can exchange information with other products.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Interoperability | The hybrid pipeline (src/config.py Colab/local resolver) enables seamless execution on Windows/PyCharm locally and Google Colab Pro without code changes. |
| Co-existence | All dependencies are pinned in requirements.txt via pip freeze. NumPy is pinned to <2 to maintain compatibility with scikit-surprise Cython extensions compiled against NumPy 1.x (documented fix applied 2026-05-03). |

---

## 7. Usability

*Degree to which a product can be used by specified users to achieve goals.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Learnability | README.md provides a structured quickstart, architecture overview, and reproducibility protocol. The notebook contains formal English narrative in every Observaciones e ideas block. |
| Operability | A single command (Restart & Run All) reproduces all outputs. Quality gate logs are archived under outputs/quality_gates/ for auditability. |

---

## 8. Portability

*Degree to which a system can be transferred to different environments.*

| Sub-characteristic | Evidence |
|--------------------|----------|
| Adaptability | src/config.py detects Colab vs local at import time and resolves DATA_DIR accordingly. No absolute paths exist in the notebook. |
| Installability | requirements.txt produced by pip freeze enables deterministic environment reconstruction with pip install -r requirements.txt. |