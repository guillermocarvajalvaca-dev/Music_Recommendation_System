# Music Recommendation System — Operational Manual v4.0
## Integrated · Rubric-Aligned · Notebook-Reconciled
### MSc Data Science & Applied AI · UCB San Pablo

---

## 0. Document Control

| Field | Value |
|---|---|
| Manual version | **4.0** |
| Supersedes | Doc 1 (Integrated Operational Manual v3.0) and Doc 2 (Operational Manual & Rubric Integration v2.0) |
| Reconciled against | `Music_Recommendation_System_Full_Code.ipynb` (121 cells, instructor template) |
| Validated against | `Rubrica.pdf` — Proyecto Final, MSc DS&AI UCB, 60 pts total |
| Governance | `guishe-core` skill (R1–R10, Regla Cero, PEEM) |
| Author | Guillermo Carvajal Vaca |
| Final deliverable | `Music_Recommendation_System.ipynb` |
| Repository | `Music_Recommendation_System` (GitHub, post-execution commit) |
| Language standard | Native formal English in notebook markdown, docstrings, and outputs |

---

## 1. Executive Summary

This manual governs the end-to-end implementation of a music recommendation system over the Million Song Dataset – Taste Profile Subset, delivered as a fully executed Jupyter notebook plus a modular `src/` package and a versioned set of quality-gate logs.

The system implements three recommendation paradigms, evaluated under a unified ranking framework with `precision@30`, `recall@30`, `F1@30`, RMSE, and NDCG@30:

1. Co-Clustering collaborative filtering with `scikit-surprise`.
2. Content-based recommendation using TF-IDF on concatenated metadata and cosine similarity.
3. Graph-based recommendation using a Node2Vec-style skip-gram model over a song-song co-occurrence graph implemented in PyTorch.

A popularity baseline is added as a non-personalized reference. The final recommendation is selected by jointly weighting ranking quality, scalability, interpretability, and cold-start resilience.

---

## 2. Authoritative Specification — What the Notebook Actually Requires

The notebook is the technical contract. Where the prior manuals diverge from the notebook, the notebook prevails. The following table fixes the canonical specification.

| Aspect | Canonical specification |
|---|---|
| Input files | `final-project-recsys/count_data.csv`, `final-project-recsys/song_data.csv` |
| Merge | `count_data.merge(song_data, on="song_id", how="left")`; drop `Unnamed: 0` if present |
| Encoding | `LabelEncoder` on `user_id` and `song_id` |
| User filter | Keep users with `play_count ≥ 90` interactions |
| Song filter | Keep songs played by at least `120` users |
| Play count cap | Keep only rows with `play_count ≤ 5` |
| Reader scale | `surprise.Reader(rating_scale=(0, 5))` |
| Train/test split | `surprise.model_selection.train_test_split(test_size=0.4, random_state=42)` |
| Co-Clustering base | `CoClustering(random_state=1)` |
| Co-Clustering tuning | `GridSearchCV` over `n_cltr_u`, `n_cltr_i`, `n_epochs`, 3-fold CV |
| Evaluation function | `precision_recall_at_k(model, k=30, threshold=1.5)` |
| Required predictions | `(user_id=6958, song_id=1671, r_ui=2)` consumed; `(user_id=6958, song_id=3232)` unconsumed |
| Top-N for users | `get_recommendations(data, user_id, top_n, algo)` filters consumed songs |
| Score correction | `ranking_songs(recommendations, final_rating)` applies `predicted_play_count − 1/√n` |
| Content-based text | `text = title + " " + release + " " + artist_name`; deduplicate by `title`; `title` as index |
| Content-based pipeline | NLTK tokenization (`punkt`, `stopwords`, `wordnet`) → custom `tokenize()` with lemmatization → `TfidfVectorizer` → `cosine_similarity` |
| Content-based query | `recommendations("Learn To Fly", similar_songs)` returns 10 most similar tracks |
| Graph type | Song-song undirected co-occurrence graph (NOT user-song bipartite) |
| Graph weights | `pair_frequency / item_frequency` |
| Random walks | `p = 1`, `q = 1`, `num_walks = 5`, `num_steps = 10` |
| Skip-gram | `(target, context)` pairs from random walks |
| Model class | `SongEmbeddingModel(nn.Module)` with two embedding towers (target and context) |
| Loss | `nn.BCEWithLogitsLoss` |
| Optimizer | `torch.optim.Adam` |
| Inference | `recommend_songs_gnn(song_titles, top_k=5)` using cosine similarity over target embeddings |

---

## 3. Project Architecture

The notebook orchestrates; business logic lives in `src/`. The notebook imports from `src/` and contains only narrative markdown, calls into `src/`, and result rendering.

```text
Music_Recommendation_System/
├── final-project-recsys/                 # Immutable raw dataset (read-only)
│   ├── count_data.csv                    # User-song-play_count interactions
│   └── song_data.csv                     # Song metadata
├── src/
│   ├── __init__.py
│   ├── config.py                         # Paths, seeds, hyperparameters, dataset locator
│   ├── data_loader.py                    # Defensive load + validation + merge + label encoding
│   ├── preprocess.py                     # Filter users (90), songs (120), play_count ≤ 5
│   ├── eda.py                            # All EDA figures and summary statistics
│   ├── metrics.py                        # precision_recall_at_k, F1@k, NDCG@k
│   ├── coclustering.py                   # Surprise wrapper: base model, GridSearch, top-N, ranking_songs
│   ├── content_based.py                  # NLTK pipeline + TF-IDF + cosine + recommendations()
│   ├── popularity.py                     # Popularity baseline reference
│   ├── gnn/
│   │   ├── __init__.py
│   │   ├── graph_builder.py              # Co-occurrence graph + vocabulary
│   │   ├── walks.py                      # next_step, random_walk, skip-gram pair generation
│   │   ├── model.py                      # SongEmbeddingModel (two-tower)
│   │   ├── training.py                   # Training loop with BCEWithLogitsLoss + Adam
│   │   └── recommend.py                  # recommend_songs_gnn(...)
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                     # Structured logging
│       └── seeding.py                    # Global SEED=42 for random / numpy / torch
├── notebooks/
│   └── Music_Recommendation_System.ipynb # Final deliverable
├── outputs/
│   ├── figures/                          # EDA plots and comparison charts
│   ├── metrics/                          # Serialized metric tables (JSON / CSV)
│   ├── models/                           # PyTorch checkpoint and Surprise pickled models
│   └── quality_gates/                    # ruff, mypy, radon, bandit, pip-audit logs
├── docs/
│   └── MUSIC_RECSYS_OPERATIONAL_MANUAL_v4.md   # This document, versioned in git
├── requirements.txt                      # Pinned dependencies from `pip freeze`
├── pyproject.toml                        # Ruff configuration
├── mypy.ini                              # Strict type-checking configuration
├── .gitignore                            # Excludes raw dataset, venv, model weights
├── README.md                             # Project overview and reproducibility protocol
└── LICENSE
```

---

## 4. Section 1 — Problem Definition and Dataset Understanding (6 pts)

### 4.1 Analytical formulation

The task is a **top-K implicit-feedback recommendation problem**. Users are listeners; items are songs; interactions are observed listening events captured by `play_count`, used as a proxy for implicit preference rather than as an explicit rating.

The model must produce a ranked list of K previously unconsumed songs per user. Ranking quality is the operational target. The instructor's evaluation framework retains RMSE through the `surprise` library — this is acceptable because `play_count` is bucketed in a small integer scale `[0, 5]` after capping; RMSE in this regime is interpretable as a relevance regression objective complementary to ranking metrics.

Cold-start, popularity bias, and matrix sparsity are explicit concerns and motivate the comparison across paradigms.

### 4.2 Dataset structural inventory

| File | Expected fields |
|---|---|
| `count_data.csv` | `Unnamed: 0` (drop), `user_id`, `song_id`, `play_count` |
| `song_data.csv` | `song_id`, `title`, `release`, `artist_name`, `year` |

After left-merge on `song_id` and dropping the index column, the working DataFrame contains: `user_id`, `song_id`, `play_count`, `title`, `release`, `artist_name`, `year` (7 columns, ~2,000,000 rows pre-filtering).

### 4.3 Mandatory defensive validation cell

Executed before any transformation; verifies that the dataset is reachable and the column inventory matches expectations.

```python
# Defensive validation — execute before any transformation
import os
import pandas as pd
from src.config import DATA_DIR

assert DATA_DIR.exists(), f"Dataset directory not found: {DATA_DIR}"

contents = sorted(os.listdir(DATA_DIR))
print("Directory contents:", contents)

for filename in contents:
    if filename.endswith((".csv", ".txt")):
        path = DATA_DIR / filename
        sample = pd.read_csv(path, nrows=5)
        print(f"\n=== {filename} ===")
        print("Shape (head):", sample.shape)
        print("Columns:", sample.columns.tolist())
        print(sample.head())
```

### 4.4 Observations and insights (Section 1)

The dataset is a canonical implicit-feedback recommendation scenario in which preference is inferred from listening behavior rather than from explicit ratings. The `play_count` field is the intensity proxy and, after the capping protocol applied in Section 2, is treated as an ordinal signal in the range `[0, 5]`. This framing motivates ranking-oriented evaluation and explicit treatment of sparsity, popularity bias, and cold-start risk. The long-tail characteristic typical of music-consumption datasets supports the comparative study of collaborative, content-based, and graph-based paradigms — each addressing different failure modes of the others.

---

## 5. Section 2 — Data Preprocessing and Filtering (6 pts)

### 5.1 Pipeline contract

The preprocessing module produces three deterministic artifacts: (1) a cleaned interaction DataFrame, (2) a `surprise.Dataset` object built from a `Reader(rating_scale=(0, 5))`, and (3) a `(trainset, testset)` split with `test_size=0.4` and `random_state=42`.

### 5.2 Filtering thresholds — anchored to instructor template

| Threshold | Value | Rationale |
|---|---|---|
| Minimum plays per user | `≥ 90` | Removes users with insufficient behavioral signal for collaborative learning at the dataset scale (~2M rows). |
| Minimum users per song | `≥ 120` | Eliminates near-cold items that cannot support reliable similarity estimation. |
| Maximum play count | `≤ 5` | Caps heavy-tail noise where extreme play counts dominate gradients and bias clustering centroids. |

### 5.3 Required reproducibility seeding

```python
# src/utils/seeding.py
from __future__ import annotations
import os
import random
import numpy as np
import torch

SEED: int = 42

def set_global_seed(seed: int = SEED) -> None:
    """Apply deterministic seeding across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

### 5.4 Required before-and-after table

| Metric | Raw merge | After cold-start filter | After play-count cap | Train | Test |
|---|---:|---:|---:|---:|---:|
| Interactions | _ | _ | _ | _ | _ |
| Unique users | _ | _ | _ | _ | _ |
| Unique songs | _ | _ | _ | _ | _ |
| Sparsity (%) | _ | _ | _ | _ | _ |
| Mean plays/user | _ | _ | _ | _ | _ |
| Mean users/song | _ | _ | _ | _ | _ |

### 5.5 Observations and insights (Section 2)

Filtering removes structurally weak observations while preserving sufficient interaction density for collaborative and graph-based learning. The capping of `play_count` at five compresses the heavy tail that would otherwise dominate the ordinal signal seen by `surprise` and would distort the cosine geometry used in the content-based and graph-based modules. The `test_size=0.4` split is large by industry standards but matches the instructor specification and yields a robust evaluation regime given the post-filter dataset size. All filtering decisions are reproduced from a fixed seed, and raw files in `final-project-recsys/` remain immutable; processed artifacts are written exclusively to `outputs/`.

---

## 6. Section 3 — Exploratory Data Analysis (6 pts)

### 6.1 Required figures

All figures are produced by `src/eda.py`, saved under `outputs/figures/eda/`, and embedded in the notebook through `IPython.display`.

| # | Figure | File | Notes |
|---|---|---|---|
| 1 | Distribution of interactions per user | `eda_user_activity.png` | Log-scale on count axis |
| 2 | Distribution of interactions per song | `eda_song_popularity.png` | Log-scale on count axis |
| 3 | Distribution of `play_count` (post-cap) | `eda_play_count.png` | Discrete bars, integer ticks |
| 4 | Top-20 most-played songs | `eda_top_songs.png` | Horizontal bar chart with title + artist labels |
| 5 | Top-20 most-active users | `eda_top_users.png` | Horizontal bar chart |
| 6 | Songs played per release year | `eda_year_distribution.png` | Aggregation over `year`, time-axis bar chart |
| 7 | Sparsity heatmap (sampled sub-matrix) | `eda_sparsity_heatmap.png` | Random sub-sample of 200×200 for visualization |
| 8 | Cumulative popularity curve | `eda_long_tail.png` | Pareto-style diagnostic of long-tail concentration |

### 6.2 Required summary statistics

The notebook must report total unique users, total unique songs, total unique artists, total observed interactions, and the matrix sparsity index defined as `1 − interactions / (n_users × n_songs)`.

### 6.3 Observations and insights (Section 3)

The user-song interaction matrix is highly sparse and exhibits the long-tail concentration expected from music consumption data, where a small subset of popular songs accumulates a disproportionate share of plays. This empirical pattern justifies the use of multiple paradigms: collaborative filtering exploits warm interaction density, content-based filtering injects metadata signals into the cold tail, and graph embeddings capture higher-order similarities that neither approach reaches in isolation. The capped `play_count` distribution is concentrated at low values, confirming that the implicit feedback assumption is appropriate and that ranking-oriented evaluation is preferable to point-prediction error metrics in isolation.

---

## 7. Section 4 — Co-Clustering Recommendation System (10 pts)

### 7.1 Model rationale

Co-Clustering simultaneously partitions rows (users) and columns (songs) of the rating matrix into latent behavioral neighborhoods. Predictions combine a global mean, user cluster mean, song cluster mean, and the co-cluster mean. The model is interpretable, has a small parameter footprint, and serves as a strong classical baseline for collaborative filtering on the implicit-feedback setting once `play_count` is treated as an ordinal rating in `[0, 5]`.

**Feynman-style intuition:** Co-Clustering finds groups of users with similar listening fingerprints and groups of songs that are jointly preferred by those user groups. A prediction for a new user-song pair is the score the corresponding intersection of fingerprints typically produces, adjusted by global, row, and column means.

### 7.2 Implementation contract

| Function / Class | Module | Behavior |
|---|---|---|
| `build_surprise_dataset(df)` | `src/coclustering.py` | Wraps the filtered DataFrame in `Reader(rating_scale=(0, 5))` and returns a `surprise.Dataset` |
| `train_base_coclustering(trainset)` | `src/coclustering.py` | Fits `CoClustering(random_state=1)` and returns the fitted model |
| `precision_recall_at_k(model, predictions, k=30, threshold=1.5)` | `src/metrics.py` | Returns `(rmse, precision, recall, f1)` aggregated across users |
| `tune_coclustering(data, param_grid, cv=3)` | `src/coclustering.py` | Returns best estimator and the best score from `GridSearchCV` over `n_cltr_u`, `n_cltr_i`, `n_epochs` |
| `predict_pair(model, user_id, song_id, r_ui=None)` | `src/coclustering.py` | Returns the `surprise.Prediction` object for the pair |
| `get_recommendations(df, user_id, top_n, algo)` | `src/coclustering.py` | Predicts `play_count` for unconsumed songs only and returns the top-N as a DataFrame |
| `ranking_songs(recommendations, final_rating)` | `src/coclustering.py` | Applies the `predicted_play_count − 1/√n` shrinkage and re-ranks |

### 7.3 Required experimental evidence

The notebook must report, in this order, for the base model and again for the tuned model:

1. RMSE on the test set.
2. `precision@30`, `recall@30`, `F1@30` aggregated across users with `threshold=1.5`.
3. Predicted `play_count` for `(user_id=6958, song_id=1671, r_ui=2)`.
4. Predicted `play_count` for `(user_id=6958, song_id=3232)`.
5. Top-5 recommendations for `user_id=6958` from `get_recommendations`.
6. The same top-5 after `ranking_songs` shrinkage.

### 7.4 Observations and insights (Section 4)

Co-Clustering provides an interpretable collaborative filtering baseline by grouping users and songs into latent behavioral segments. Its post-tuning performance establishes a credible reference point for the more elaborate content-based and graph-based models. The shrinkage applied by `ranking_songs` penalizes predictions backed by few interactions, mitigating the systematic over-ranking of rare songs that a raw predicted `play_count` would otherwise exhibit. The model is expected to perform adequately for warm users and popular items but degrades on strict cold-start regimes where the row or column has insufficient mass to inform cluster assignment.

---

## 8. Section 5 — Content-Based Recommendation System (10 pts)

### 8.1 Model rationale

The content-based model leverages song metadata — title, release album, and artist name — to produce item-level similarities independent of co-consumption. This is the primary defense against item cold-start: any song with metadata can be recommended even with zero interaction history. Its weakness is the user cold-start setting, where a hybrid fallback is required.

### 8.2 Implementation contract

```text
Pipeline:
1. text  = title + " " + release + " " + artist_name
2. df_small = df_final[["user_id","song_id","play_count","title","text"]]
              .drop_duplicates(subset=["title"])
              .set_index("title")
3. nltk: download punkt, stopwords, wordnet (idempotent)
4. tokenize(text):
       lower → strip punctuation → tokenize → drop stopwords → lemmatize
5. TfidfVectorizer(tokenizer=tokenize).fit_transform(df_small["text"])
6. cosine_similarity(tfidf_matrix) → similar_songs
7. recommendations(title, similar_songs):
       index = title→position
       sort scores descending, take top 10 (excluding the query)
       return list of song titles + similarity scores
```

| Function | Module |
|---|---|
| `build_content_corpus(df)` | `src/content_based.py` |
| `tokenize(text)` | `src/content_based.py` |
| `build_tfidf_matrix(corpus)` | `src/content_based.py` |
| `compute_similarity(tfidf_matrix)` | `src/content_based.py` |
| `recommendations(title, similar_songs, df_small, top_k=10)` | `src/content_based.py` |

### 8.3 Required experimental evidence

1. Shape of the TF-IDF matrix.
2. Top 10 recommendations for `"Learn To Fly"` with similarity scores.
3. Qualitative interpretation of why the recommended tracks share lexical signal with the query.

### 8.4 Observations and insights (Section 5)

The content-based model recovers item-level similarity from textual metadata and is the only paradigm in the comparison capable of recommending newly added songs without any interaction history. Its dependency on metadata richness is a structural limitation: when titles, releases, or artist names are sparse or noisy, the cosine geometry collapses and recommendations degrade to artist-name autocorrelations. TF-IDF captures lexical co-occurrence but does not represent semantic relationships such as genre lineage or stylistic kinship, which would require n-grams, controlled vocabularies, or pre-trained embeddings to recover.

---

## 9. Section 6 — Graph-Based Recommendation System (12 pts)

### 9.1 Methodological note

The instructor's notebook labels this section "Redes Neuronales en Grafos (GNN)" but specifies a Node2Vec / DeepWalk-style implementation: random walks over a song-song co-occurrence graph followed by a skip-gram model trained with `BCEWithLogitsLoss`. This is rigorously a *graph representation learning* method based on shallow embeddings, not a Graph Neural Network with message passing such as GraphSAGE, GCN, GAT, or LightGCN. The manual adopts the instructor's specification verbatim and notes the terminological nuance for academic transparency. A LightGCN extension is documented as **Appendix B (optional)** for thesis-level robustness, but is not part of the submitted deliverable.

### 9.2 Graph construction

| Element | Specification |
|---|---|
| Node set | One node per song (not user-song bipartite) |
| Edge set | Pairs of songs co-listened by the same user, with frequency `≥ MIN_COOC` |
| Edge weight | `pair_frequency / item_frequency[origin]` (asymmetric source-normalization) |
| Container | `networkx.Graph` with weights stored on edge attribute `weight` |
| Vocabulary | Bidirectional `song_id ↔ index` mapping |

### 9.3 Random walks

| Hyperparameter | Value |
|---|---|
| Return parameter `p` | `1` |
| In-out parameter `q` | `1` |
| Walks per node | `5` |
| Steps per walk | `10` |

### 9.4 Skip-gram pair generation

For each random walk, generate `(target, context)` pairs within a sliding context window. Pairs include the song's own neighbors as positives; negatives are sampled implicitly through the BCE loss against random pairs.

### 9.5 Model

```python
# src/gnn/model.py
from __future__ import annotations
import torch
from torch import nn

class SongEmbeddingModel(nn.Module):
    """Two-tower skip-gram embedding model for song-song co-occurrence learning."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.target_embedding: nn.Embedding = nn.Embedding(vocab_size, embedding_dim)
        self.context_embedding: nn.Embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, target_idx: torch.Tensor, context_idx: torch.Tensor) -> torch.Tensor:
        target_vec = self.target_embedding(target_idx)
        context_vec = self.context_embedding(context_idx)
        # Inner product yields the unnormalized score consumed by BCEWithLogitsLoss
        return (target_vec * context_vec).sum(dim=-1)
```

### 9.6 Training protocol

| Aspect | Value |
|---|---|
| Loss | `nn.BCEWithLogitsLoss` |
| Optimizer | `torch.optim.Adam`, learning rate from `config.py` |
| Batch size | From `config.py`; default `1024` |
| Epochs | From `config.py`; default `5` (tunable on Colab T4/V100) |
| Device | `"cuda" if torch.cuda.is_available() else "cpu"` (logged) |
| Checkpoint | `outputs/models/song_embedding_best.pt` (state_dict + vocabulary mapping) |

### 9.7 Inference

`recommend_songs_gnn(song_titles: list[str], top_k: int = 5)` resolves each title to its embedding, computes cosine similarity against all target embeddings, aggregates scores, excludes the input titles, and returns the top-K.

### 9.8 Required experimental evidence

1. Graph node count and edge count.
2. Average node degree.
3. Training loss curve (epochs vs. loss) saved as `outputs/figures/gnn_loss.png`.
4. Top-5 recommendations for `"Learn To Fly"` from the GNN.
5. Side-by-side comparison of GNN vs. content-based recommendations for the same query.

### 9.9 Observations and insights (Section 6)

The graph-based model captures higher-order co-listening structure that neither the matrix-based Co-Clustering nor the metadata-based TF-IDF can express directly. By learning embeddings on song-song co-occurrence statistics, the model places stylistically and behaviorally adjacent songs near one another in vector space, even when their textual metadata is dissimilar. The BCE skip-gram objective, in conjunction with the asymmetric edge-weight normalization, reduces the dominance of globally popular songs over the embedding geometry. The method does not handle unseen songs without retraining, and its interpretability is lower than that of Co-Clustering or TF-IDF, but its top-K rankings are the most discriminative across the three paradigms when the underlying graph is sufficiently dense.

---

## 10. Section 7 — Comparison, Conclusions, and Proposed Solution (6 pts)

### 10.1 Unified comparison framework

All four models — including the popularity baseline added in this manual — are evaluated under the same `precision_recall_at_k` protocol with `k=30` and `threshold=1.5`, plus RMSE where defined and NDCG@30 as an additional ranking diagnostic.

| Model | RMSE | Precision@30 | Recall@30 | F1@30 | NDCG@30 | Strength | Limitation | Use case |
|---|---:|---:|---:|---:|---:|---|---|---|
| Popularity baseline | _ | _ | _ | _ | _ | Trivial, fast | No personalization | Cold users fallback |
| Co-Clustering (base) | _ | _ | _ | _ | _ | Interpretable | Sparsity-sensitive | Warm users baseline |
| Co-Clustering (tuned) | _ | _ | _ | _ | _ | Interpretable + tuned | Sparsity-sensitive | Production CF baseline |
| Content-Based (TF-IDF) | n/a | _ | _ | _ | _ | Item cold-start robust | Metadata-dependent | New songs onboarding |
| Graph (Node2Vec / Skip-Gram) | n/a | _ | _ | _ | _ | High-order co-listening signal | Requires retraining for new songs | Active users, popular catalog |

Empty cells must be replaced by computed values. Cells where a metric does not apply (e.g. RMSE for content-based and graph models, which do not predict `play_count`) must be marked `n/a` with a one-line justification in the prose immediately below the table.

### 10.2 Decision criteria

| Criterion | Weight | Notes |
|---|---|---|
| Ranking quality | High | Driven by `precision@30`, `recall@30`, `F1@30`, NDCG@30 |
| Interpretability | Medium | Co-Clustering exposes user and song segments |
| Scalability | High | Graph propagation and TF-IDF cosine scale super-linearly without indexing |
| Cold-start resilience | Medium | TF-IDF for items, popularity for users |
| Implementation complexity | Low-to-medium | Co-Clustering simplest; GNN highest |

### 10.3 Mandatory reflection points (from notebook)

1. **Comparison of the three paradigms** — empirical performance, ranked ordering on each metric, and explanation of the observed gaps.
2. **Refined insights** — what the data and the models jointly reveal about listening behavior, popularity bias, and the cold-start surface.
3. **Final production proposal** — the recommended architecture and its justification across ranking quality and deployment considerations.

### 10.4 Proposed production architecture — hybrid cascade

| Stage | Model | Trigger |
|---|---|---|
| Stage 1 | Node2Vec / Skip-Gram graph embeddings | User has sufficient interaction history (warm) |
| Stage 2 | TF-IDF content-based | Song lacks sufficient graph mass (item cold) |
| Stage 3 | Popularity baseline | User is fully cold |

### 10.5 Observations and insights (Section 7)

The selected production architecture is a hybrid cascade that uses graph embeddings as the primary recommender for warm users with sufficient interaction history, falls back to content-based similarity for newly added songs not yet well represented in the co-occurrence graph, and defers to the popularity baseline for fully cold users. The choice is justified empirically by the comparison table and operationally by scalability and cold-start considerations: the graph model dominates ranking metrics, but its deployment value is bounded by the freshness of the embeddings, while content-based and popularity models guarantee minimum service quality across edge cases. Co-Clustering is preserved as an interpretable diagnostic tool, useful for explaining segment-level recommendations to product stakeholders, but not as a primary serving model.

---

## 11. Section 8 — Code Quality, Reproducibility, and Presentation (4 pts)

### 11.1 Quality gates

| Gate | Tool | Threshold | Output |
|---|---|---|---|
| Style and lint | `ruff check src/ --select F,E,W,I,N,PL,C4` | 0 errors | `outputs/quality_gates/ruff.log` |
| Type safety | `mypy src/ --strict` | 0 errors | `outputs/quality_gates/mypy.log` |
| Cyclomatic complexity | `radon cc src/ -a` | Average complexity below 5 | `outputs/quality_gates/radon.log` |
| Security | `bandit -r src/ -ll` | 0 medium / high issues | `outputs/quality_gates/bandit.log` |
| Dependencies | `pip-audit -r requirements.txt` | 0 critical CVEs | `outputs/quality_gates/pip-audit.log` |

### 11.2 Reproducibility protocol

1. `Kernel → Restart & Run All` from a clean kernel produces all outputs without manual intervention.
2. `SEED = 42` is applied through `src.utils.seeding.set_global_seed()` at the first executable cell.
3. Paths are relative through `src/config.py`; no absolute paths in the notebook.
4. `final-project-recsys/` is read-only; `git status` shows no modifications to raw data after a full run.
5. `outputs/` contains all figures, metric tables, model checkpoints, and quality-gate logs.
6. `requirements.txt` is generated by `pip freeze > requirements.txt` after the environment is finalized.

### 11.3 Final execution checklist

| # | Requirement | Evidence | Status |
|---|---|---|---|
| 1 | Notebook contains all 8 rubric sections | Section headers in `Music_Recommendation_System.ipynb` | ⬜ |
| 2 | All cells executed with visible outputs | `nbformat` execution counts present | ⬜ |
| 3 | Every `Observaciones e ideas` block contains formal prose, not placeholders | Manual review | ⬜ |
| 4 | Native formal English in markdown | Manual review | ⬜ |
| 5 | `final-project-recsys/` unmodified | `git status` clean for that path | ⬜ |
| 6 | All quality gates pass | Logs in `outputs/quality_gates/` | ⬜ |
| 7 | `Restart & Run All` completes without errors | Notebook timestamps | ⬜ |
| 8 | Comparison table populated with empirical results | Section 7 table | ⬜ |
| 9 | Final recommendation justified by metrics and deployment criteria | Section 7 prose | ⬜ |
| 10 | Manual v4.0 committed alongside the notebook | `docs/MUSIC_RECSYS_OPERATIONAL_MANUAL_v4.md` in git | ⬜ |

### 11.4 Observations and insights (Section 8)

The deliverable separates source code, notebook orchestration, immutable raw data, and generated outputs, in line with ISO/IEC 25010 maintainability characteristics. Quality gates are enforced through static analysis (`ruff`, `mypy`), structural analysis (`radon`), security analysis (`bandit`), and dependency analysis (`pip-audit`), and their logs are versioned alongside the notebook. The reproducibility protocol guarantees that any reviewer can clone the repository, install the pinned environment, and reproduce every figure, every metric, and every recommendation deterministically.

---

## 12. Implementation Sequence (PowerShell-Driven, R5-Compliant)

The build sequence is executed one command per response, per `guishe-core` R5. Each command is gated by the previous result.

| # | Phase | Command (logical) | Validation |
|---|---|---|---|
| 1 | Environment | Create project root + `venv` (Python 3.11.9) | `python --version` returns 3.11.9 |
| 2 | Structure | Materialize `src/`, `notebooks/`, `outputs/`, `docs/` skeleton | `tree` matches Section 3 |
| 3 | Dataset link | Copy or symlink `count_data.csv` and `song_data.csv` from `G:\My Drive\...\Million Songs Dataset\` into `final-project-recsys/` | Defensive cell prints expected shapes |
| 4 | Dependencies | Install pinned dependencies, freeze to `requirements.txt` | `pip freeze` matches |
| 5 | Skeleton modules | Create all `src/*.py` skeletons with docstrings and type stubs | `mypy --strict` passes on stubs |
| 6 | Data layer | Implement `data_loader.py` + `preprocess.py` | Defensive validation cell green |
| 7 | EDA | Implement `eda.py`, generate eight required figures | All eight files present in `outputs/figures/eda/` |
| 8 | Co-Clustering | Implement `coclustering.py`, run base + grid + recommendations | Required predictions reported |
| 9 | Content-based | Implement `content_based.py`, run `"Learn To Fly"` query | Top-10 recommendations reported |
| 10 | GNN | Implement `gnn/*.py`, train `SongEmbeddingModel`, save checkpoint | Loss curve saved, top-5 reported |
| 11 | Comparison | Implement `popularity.py`, run unified evaluation | Comparison table populated |
| 12 | Quality gates | Run `ruff`, `mypy`, `radon`, `bandit`, `pip-audit` | Logs green, archived under `outputs/quality_gates/` |
| 13 | Notebook | Wire `Music_Recommendation_System.ipynb` to import from `src/`, write all narrative markdown, fill all `Observaciones e ideas` blocks | `Restart & Run All` clean |
| 14 | Documentation | Finalize `README.md`, copy this manual to `docs/`, ensure `.gitignore` excludes raw data | `git status` clean |
| 15 | Versioning | Initialize git, commit per milestone, push to GitHub | Repository visible, eight tagged milestones |

---

## 13. Appendix A — Path Resolver (Cross-Environment)

The dataset lives under `G:\My Drive\Maestria Ciencia de Datos\DEEP_LEARNING\PROJECTO_03\FILES\Million Songs Dataset\` on Windows and under `/content/drive/MyDrive/Maestria Ciencia de Datos/DEEP_LEARNING/PROJECTO_03/FILES/Million Songs Dataset/` on Colab. The resolver transparently handles both, while always exposing a project-relative `final-project-recsys/` to the rest of the codebase.

```python
# src/config.py
from __future__ import annotations
from pathlib import Path
import os

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "final-project-recsys"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
QUALITY_DIR: Path = OUTPUTS_DIR / "quality_gates"

# Fixed seed propagated across modules
SEED: int = 42

# Notebook hyperparameters anchored to the instructor template
USER_PLAYS_THRESHOLD: int = 90
SONG_USERS_THRESHOLD: int = 120
PLAY_COUNT_CAP: int = 5
SURPRISE_RATING_SCALE: tuple[int, int] = (0, 5)
TEST_SIZE: float = 0.4

# Co-Clustering search grid
COCLUSTERING_GRID: dict[str, list[int]] = {
    "n_cltr_u": [3, 5, 7],
    "n_cltr_i": [3, 5, 7],
    "n_epochs": [10, 20, 30],
}

# Node2Vec / Skip-Gram
N2V_P: float = 1.0
N2V_Q: float = 1.0
N2V_NUM_WALKS: int = 5
N2V_NUM_STEPS: int = 10
EMBEDDING_DIM: int = 64
GNN_BATCH_SIZE: int = 1024
GNN_EPOCHS: int = 5
GNN_LEARNING_RATE: float = 1e-3

# Evaluation
TOP_K: int = 30
THRESHOLD: float = 1.5

# Defensive: raise early if the dataset directory is missing
def assert_data_directory() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Expected dataset directory at: {DATA_DIR}. "
            "Copy or link `count_data.csv` and `song_data.csv` into this folder. "
            "On Colab, mount Drive and link from "
            "/content/drive/MyDrive/Maestria Ciencia de Datos/DEEP_LEARNING/PROJECTO_03/"
            "FILES/Million Songs Dataset/."
        )
```

---

## 14. Appendix B — Optional LightGCN Extension (Not Submitted)

For thesis-level robustness, a LightGCN module may be added to a parallel branch. It is documented here but is **not** part of the submitted notebook. Inclusion would require:

- A bipartite user-song graph rather than the song-song co-occurrence graph.
- BPR loss with negative sampling.
- PyTorch Geometric installed in the environment.
- A second comparison table appendix.

This is intentionally excluded from the deliverable to honor the instructor specification. Documented for transparency only.

---

## 15. Appendix C — Test Vector Catalogue

| ID | Module | Input | Expected behavior |
|---|---|---|---|
| TC-01 | `data_loader` | Read `count_data.csv` + `song_data.csv` | Returns merged DataFrame with seven columns |
| TC-02 | `preprocess` | Apply 90/120 + cap | Output retains only users and songs above thresholds; no `play_count > 5` |
| TC-03 | `coclustering` | `predict(uid=6958, iid=1671, r_ui=2)` | Returns `surprise.Prediction`; `est` is finite and within `[0, 5]` |
| TC-04 | `coclustering` | `predict(uid=6958, iid=3232)` | Returns `Prediction` with `r_ui=None`; `est` is finite |
| TC-05 | `coclustering` | `get_recommendations(df, 6958, top_n=5, algo=tuned)` | Returns DataFrame of length 5; none of the rows are songs already consumed by user 6958 |
| TC-06 | `coclustering` | `ranking_songs(recs, final_rating)` | Returns DataFrame with `corrected_play_count` column ranked descending |
| TC-07 | `content_based` | `recommendations("Learn To Fly", similar_songs)` | Returns 10 titles; the query itself is excluded |
| TC-08 | `gnn.recommend` | `recommend_songs_gnn(["Learn To Fly"], top_k=5)` | Returns 5 titles; query excluded; cosine scores in `[-1, 1]` |
| TC-09 | `metrics` | `precision_recall_at_k(model, k=30, threshold=1.5)` | Returns four floats; precision and recall in `[0, 1]` |

---

## 16. Appendix D — Git Commit Sequence

| Commit # | Tag | Scope | Trigger |
|---|---|---|---|
| 1 | `v0.1-scaffold` | Project skeleton + `requirements.txt` + `README.md` | After Phase 5 |
| 2 | `v0.2-data` | `data_loader.py` + `preprocess.py` + dataset link | After Phase 6 |
| 3 | `v0.3-eda` | `eda.py` + figures | After Phase 7 |
| 4 | `v0.4-coclustering` | `coclustering.py` + `metrics.py` | After Phase 8 |
| 5 | `v0.5-content` | `content_based.py` | After Phase 9 |
| 6 | `v0.6-gnn` | `gnn/*.py` + checkpoint | After Phase 10 |
| 7 | `v0.7-comparison` | `popularity.py` + comparison artifacts | After Phase 11 |
| 8 | `v1.0-final` | Notebook executed end-to-end + all docs + quality gate logs | After Phase 14 |

---

## 17. `guishe-core` Compliance Matrix

| Skill rule | Application in this project |
|---|---|
| R1 — Complete scripts | All `src/` modules delivered as full files, never fragments |
| R2 — Isolated commands | Every PowerShell block self-contained with environment as first comment |
| R3 — Expected output as plain text | Outputs documented after the relevant cell, never as a code block adjacent to the command |
| R4 — Explicit environment | PowerShell, PyCharm Terminal, or Colab specified per block |
| R5 — One step at a time | Build sequence executed sequentially, with each phase validated before the next |
| R6 — Answer-First | This manual leads with the reconciliation diagnosis, then the spec |
| R7 — No re-explanation | Skips Python basics, git basics, LangGraph internals, UCB structure |
| R8 — Selective context | Inline code comments not duplicated in surrounding prose |
| R9 — Compressed preamble | No filler |
| R10 — Depth on demand | Full depth provided per Guishe's explicit request |
| Regla Cero | No skill modifications proposed in this document |

---

*End of Manual v4.0.*
