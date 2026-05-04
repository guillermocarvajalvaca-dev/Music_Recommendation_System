# Music Recommendation System

> **UCB MSc Data Science & Applied AI -- Deep Learning Course**
> Guillermo Carvajal Vaca | v1.0.0 | 2026

![Python](https://img.shields.io/badge/Python-3.11.9-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-ee4c2c?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)
![Ruff](https://img.shields.io/badge/Ruff-passing-brightgreen)
![Mypy](https://img.shields.io/badge/Mypy_strict-passing-brightgreen)
![Coverage](https://img.shields.io/badge/Coverage-89%25-brightgreen)

End-to-end music recommendation system built on the **Million Song Dataset (Taste Profile Subset)**. Implements and evaluates three recommendation paradigms under a unified ranking framework: `precision@30`, `recall@30`, `F1@30`, `RMSE`, and `NDCG@30`.

---

## Table of Contents

- [Results](#results)
- [Architecture](#architecture)
- [Repository Structure](#repository-structure)
- [Quickstart](#quickstart)
- [Reproducibility](#reproducibility)
- [Quality Gates](#quality-gates)
- [Dataset](#dataset)
- [Citation](#citation)
- [License](#license)

---

## Results

Empirical evaluation on the Million Song Dataset Taste Profile Subset after cold-start filtering (users >= 90 interactions, songs >= 120 users, play_count <= 5).

| Model | RMSE | Precision@30 | Recall@30 | F1@30 | NDCG@30 |
|---|---:|---:|---:|---:|---:|
| Popularity Baseline | n/a | n/a | n/a | n/a | n/a |
| Co-Clustering (base) | 1.0399 | 0.1416 | 0.5859 | 0.2280 | 0.8480 |
| Co-Clustering (tuned) | 1.0373 | 0.1418 | 0.5821 | 0.2281 | 0.8492 |
| Content-Based (TF-IDF) | n/a | n/a | n/a | n/a | n/a |
| Graph (Node2Vec / Skip-Gram) | n/a | n/a | n/a | n/a | n/a |

RMSE is not applicable to Content-Based and Graph models as they do not produce play_count estimates. Their ranking quality is evaluated qualitatively through top-K recommendation lists and the GNN loss curve.

**Proposed production architecture:** hybrid cascade -- Graph embeddings for warm users, TF-IDF content-based for item cold-start, Popularity baseline for fully cold users.

---

## Architecture

The notebook orchestrates; all business logic lives in `src/`. This separation ensures the codebase is independently testable, type-safe, and quality-gate compliant without executing the full notebook pipeline.

| Design decision | Rationale |
|---|---|
| Single source of truth in `config.py` | All hyperparameters and paths defined once, imported everywhere |
| Defensive schema gates in `data_loader.py` | Column validation before any transformation |
| `src/utils/seeding.py` | Seed=42 propagated across Python, NumPy, and PyTorch at import time |
| Hybrid pipeline guard (GUARD 4) | GNN training executes on Colab Pro GPU only; checkpoint loaded locally |
| Colab symlink (GUARD 2) | Spaces in Google Drive path break Python import system; `/content/music_recsys` symlink resolves this transparently |

---

## Repository Structure

```
Music_Recommendation_System/
|-- final-project-recsys/        # Immutable raw dataset (not committed)
|   |-- count_data.csv           # User-song-play_count interactions (139 MB)
|   +-- song_data.csv            # Song metadata (82 MB)
|-- notebooks/
|   +-- Music_Recommendation_System.ipynb   # Final deliverable
|-- src/
|   |-- config.py                # Central hyperparameters, paths, seeds
|   |-- data_loader.py           # Defensive CSV ingestion, merge, label encoding
|   |-- preprocess.py            # Cold-start filters, surprise Dataset, train/test split
|   |-- eda.py                   # 8 EDA figures and summary statistics
|   |-- metrics.py               # precision@k, recall@k, F1@k, NDCG@k
|   |-- coclustering.py          # Co-Clustering + GridSearchCV + ranking_songs
|   |-- content_based.py         # NLTK pipeline + TF-IDF + cosine similarity
|   |-- popularity.py            # Non-personalised popularity baseline
|   +-- gnn/
|       |-- graph_builder.py     # Song-song co-occurrence graph + vocabulary
|       |-- walks.py             # Node2Vec random walks + skip-gram pairs
|       |-- model.py             # Two-tower SongEmbeddingModel (PyTorch)
|       |-- training.py          # BCEWithLogitsLoss training loop + checkpoint
|       +-- recommend.py         # Cosine similarity inference
|-- outputs/
|   |-- figures/                 # EDA plots, GNN loss curve
|   |-- metrics/                 # Serialized evaluation results (JSON)
|   |-- models/                  # PyTorch checkpoint (song_embedding_best.pt)
|   +-- quality_gates/           # Ruff, Mypy, Radon, Bandit, pip-audit, pytest logs
|-- docs/
|   |-- MUSIC_RECSYS_OPERATIONAL_MANUAL_v4.md
|   +-- adr/                     # Architecture Decision Records (ADR-001 to ADR-003)
|-- tests/                       # 126 unit tests, 89.24% coverage
|-- mypy.ini
|-- pyproject.toml
|-- requirements.txt
|-- LICENSE
+-- README.md
```

---

## Quickstart

### Prerequisites

- Windows 10/11 with PowerShell 5.1+
- Python 3.11 installed and available as `py -3.11`
- Git installed
- Google Colab Pro account (for GNN training only)

### 1. Clone the repository

```powershell
git clone <repo-url>
cd Music_Recommendation_System
```

### 2. Create and activate the virtual environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install pinned dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add the dataset files

Place `count_data.csv` and `song_data.csv` inside `final-project-recsys/`. These files are excluded from version control due to size. Source: http://millionsongdataset.com/

### 5. Run the notebook locally

Open `notebooks/Music_Recommendation_System.ipynb` in PyCharm or Jupyter and run all cells in order. Cells 1-11 and 14-15 execute locally without GPU.

### 6. GNN training (Google Colab Pro -- GPU required)

Cell 12 (GUARD 4) detects the environment automatically:
- If `outputs/models/song_embedding_best.pt` exists: loads checkpoint and skips training.
- If running on Colab with GPU: trains the skip-gram model on A100/T4.
- If running locally without checkpoint: prints instructions and skips gracefully.

To train from scratch:
1. Upload the project folder to Google Drive under `Maestria Ciencia de Datos/DEEP_LEARNING/PROJECTO_03/`.
2. Open the notebook in Google Colab Pro and set `Runtime -> Change runtime type -> GPU (A100)`.
3. Add a setup cell before Cell 1 and run it once:

```python
!pip install "scikit-surprise" -q
!pip install "numpy==1.26.4" -q --force-reinstall
!pip install networkx nltk -q
import os; os.kill(os.getpid(), 9)
```

4. After the kernel restarts, run all cells. Training completes automatically.
5. Download `outputs/models/song_embedding_best.pt` to `outputs/models/` locally.

---

## Reproducibility

| Parameter | Value |
|---|---|
| Python version | 3.11.9 (local) / 3.12.13 (Colab) |
| Dependencies | Pinned in `requirements.txt` via `pip freeze` |
| Global seed | 42 (Python, NumPy, PyTorch CPU and CUDA) |
| Train/test split | `test_size=0.4`, `random_state=42` |
| User filter | `play_count >= 90` interactions |
| Song filter | played by `>= 120` distinct users |
| Play count cap | `play_count <= 5` |
| Evaluation cutoff | `k=30`, `threshold=1.5` |
| GNN training device | CUDA (Colab Pro A100) |
| GNN checkpoint | `outputs/models/song_embedding_best.pt` |

---

## Quality Gates

8 quality layers pass on the final submission state. Logs archived under `outputs/quality_gates/`.

| Layer | Tool | Threshold | Result |
|---|---|---|---|
| Style and lint | Ruff | 0 errors | Passed |
| Type safety | Mypy --strict | 0 errors / 18 files | Passed |
| Cyclomatic complexity | Radon | Average < 5.0 | A (2.70) |
| Security | Bandit | 0 medium/high severity | Passed |
| Dependency audit | pip-audit | 0 CVEs | Passed |
| Unit tests | pytest | 126 passed / 0 failed | Passed |
| Test coverage | pytest-cov | >= 80% | 89.24% |
| ISO 25010 + ADRs | docs/adr/ | 3 ADRs documented | Passed |

To reproduce all gates locally:

```powershell
ruff check src
mypy src --strict
radon cc src -a
bandit -r src -ll
pip-audit -r requirements.txt
pytest tests/ --cov=src --cov-report=term-missing
```

---

## Dataset

**Million Song Dataset -- Taste Profile Subset**
Source: http://millionsongdataset.com/

| File | Size | Rows | Description |
|---|---|---|---|
| `count_data.csv` | 139 MB | ~2,000,000 | User-song interaction play counts |
| `song_data.csv` | 82 MB | ~1,000,000 | Song metadata (title, artist, year) |

Files are excluded from version control. Place manually in `final-project-recsys/`.

Post-filtering dataset statistics:

| Metric | Value |
|---|---|
| Unique users | 3,476 |
| Unique songs | 624 |
| Unique artists | 250 |
| Total interactions | 142,991 |
| Matrix sparsity | 93.41% |

---

## Citation

If you use this codebase or reference this work, please cite the dataset:

```
Thierry Bertin-Mahieux, Daniel P.W. Ellis, Brian Whitman, and Paul Lamere.
The Million Song Dataset. In Proceedings of the 12th International Society
for Music Information Retrieval Conference (ISMIR 2011).
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for full terms.

Academic use only. Dataset subject to Million Song Dataset terms of use.
