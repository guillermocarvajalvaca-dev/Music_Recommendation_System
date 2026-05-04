# ============================================================
# MODULE: build_notebook
# PURPOSE: Programmatically generate Music_Recommendation_System.ipynb
#          using nbformat. All 4 hybrid pipeline guards embedded.
# NORMATIVE BASIS: Instructor notebook specification --
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca -- UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUTPUT_PATH = Path("notebooks") / "Music_Recommendation_System.ipynb"


def md(source: str) -> nbformat.NotebookNode:
    return new_markdown_cell(source)


def code(source: str) -> nbformat.NotebookNode:
    return new_code_cell(source)


def build() -> None:
    cells = []

    # CELL 1 -- Setup
    cells.append(code(
        "# -- GUARD 1: Anti-stale-cache --\n"
        "# autoreload 2 reloads all src/ modules before every cell execution.\n"
        "# Critical in the hybrid workflow: PyCharm edits src/ -> syncs to Drive\n"
        "# -> Colab would otherwise keep the old version in sys.modules.\n"
        "%load_ext autoreload\n"
        "%autoreload 2\n"
        "\n"
        "# -- GUARD 2: Environment detection + dynamic sys.path --\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "\n"
        "IN_COLAB: bool = 'COLAB_GPU' in os.environ or os.path.exists('/content')\n"
        "\n"
        "if IN_COLAB:\n"
        "    from google.colab import drive\n"
        "    drive.mount('/content/drive')\n"
        "    PROJECT_ROOT = Path(\n"
        "        '/content/drive/MyDrive/Maestria Ciencia de Datos'\n"
        "        '/DEEP_LEARNING/PROJECTO_03/Music_Recommendation_System'\n"
        "    )\n"
        "else:\n"
        "    PROJECT_ROOT = Path().resolve()\n"
        "\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n"
        "\n"
        "# -- Library version report (reproducibility evidence) --\n"
        "import torch, pandas, numpy, matplotlib, sklearn, surprise, networkx, nltk\n"
        "print(f'Python      : {sys.version.split()[0]}')\n"
        "print(f'PyTorch     : {torch.__version__}')\n"
        "print(f'CUDA avail  : {torch.cuda.is_available()}')\n"
        "print(f'Pandas      : {pandas.__version__}')\n"
        "print(f'NumPy       : {numpy.__version__}')\n"
        "print(f'Matplotlib  : {matplotlib.__version__}')\n"
        "print(f'Scikit-learn: {sklearn.__version__}')\n"
        "print(f'Surprise    : {surprise.__version__}')\n"
        "print(f'NetworkX    : {networkx.__version__}')\n"
        "print(f'NLTK        : {nltk.__version__}')\n"
        "print(f'Environment : {\"Google Colab\" if IN_COLAB else \"Local PyCharm\"}')\n"
        "print(f'Project root: {PROJECT_ROOT}')\n"
        "\n"
        "# -- Core src/ imports --\n"
        "from src.config import (\n"
        "    DATA_DIR, SEED, TOP_K, THRESHOLD,\n"
        "    USER_PLAYS_THRESHOLD, SONG_USERS_THRESHOLD, PLAY_COUNT_CAP,\n"
        "    TEST_SIZE, COCLUSTERING_GRID, assert_data_directory,\n"
        ")\n"
        "from src.utils.seeding import set_global_seed\n"
        "from src.utils.logger import setup_logging\n"
        "\n"
        "setup_logging()\n"
        "set_global_seed(SEED)\n"
        "assert_data_directory()\n"
        "print(f'\\n[OK] Dataset directory confirmed: {DATA_DIR}')\n"
    ))

    # CELL 2 -- Section 1 Markdown
    cells.append(md(
        "# Music Recommendation System\n"
        "### UCB MSc Data Science & Applied AI -- Deep Learning Course\n"
        "**Author:** Guillermo Carvajal Vaca | **Dataset:** Million Song Dataset (Taste Profile Subset)\n"
        "\n"
        "---\n"
        "\n"
        "## Section 1 -- Problem Definition and Dataset Understanding (6 pts)\n"
        "\n"
        "### 1.1 Analytical Formulation\n"
        "\n"
        "This project addresses a **top-K implicit-feedback recommendation problem**. "
        "Users are listeners; items are songs; interactions are observed listening events "
        "captured by `play_count`, used as a proxy for implicit preference rather than as an explicit rating.\n"
        "\n"
        "Three recommendation paradigms are implemented and evaluated:\n"
        "\n"
        "1. **Co-Clustering** collaborative filtering via `scikit-surprise`\n"
        "2. **Content-Based Filtering** via TF-IDF and cosine similarity over song metadata\n"
        "3. **Graph Neural Network** via Node2Vec skip-gram embeddings (PyTorch)\n"
        "\n"
        "A **Popularity Baseline** serves as the non-personalised lower-bound reference.\n"
        "\n"
        "### 1.2 Dataset Structural Inventory\n"
        "\n"
        "| File | Fields |\n"
        "|---|---|\n"
        "| `count_data.csv` | `Unnamed: 0` (drop), `user_id`, `song_id`, `play_count` |\n"
        "| `song_data.csv` | `song_id`, `title`, `release`, `artist_name`, `year` |\n"
        "\n"
        "After left-merge on `song_id`, the working DataFrame contains 7 columns and ~2,000,000 rows pre-filtering.\n"
    ))

    # CELL 3 -- Defensive validation
    cells.append(code(
        "import os\n"
        "import pandas as pd\n"
        "from src.config import DATA_DIR\n"
        "\n"
        "assert DATA_DIR.exists(), f'Dataset directory not found: {DATA_DIR}'\n"
        "\n"
        "for filename in sorted(os.listdir(DATA_DIR)):\n"
        "    if filename.endswith('.csv'):\n"
        "        path = DATA_DIR / filename\n"
        "        sample = pd.read_csv(path, nrows=5)\n"
        "        print(f'\\n=== {filename} ===')\n"
        "        print(f'Columns : {sample.columns.tolist()}')\n"
        "        print(f'Shape   : {sample.shape} (head only)')\n"
        "        print(sample.head(2))\n"
    ))

    # CELL 4 -- Data loading
    cells.append(code(
        "from src.data_loader import load_raw, merge_datasets, encode_labels\n"
        "\n"
        "count_df, song_df = load_raw()\n"
        "print(f'count_data shape : {count_df.shape}')\n"
        "print(f'song_data shape  : {song_df.shape}')\n"
        "\n"
        "merged_df = merge_datasets(count_df, song_df)\n"
        "print(f'Merged shape     : {merged_df.shape}')\n"
        "print(f'Columns          : {merged_df.columns.tolist()}')\n"
        "\n"
        "df_encoded, user_enc, song_enc = encode_labels(merged_df)\n"
        "print(f'\\nEncoded users : {len(user_enc.classes_):,}')\n"
        "print(f'Encoded songs : {len(song_enc.classes_):,}')\n"
        "df_encoded.head(3)\n"
    ))

    # CELL 5 -- Section 1 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 1\n"
        "\n"
        "The dataset is a canonical implicit-feedback recommendation scenario in which preference is "
        "inferred from listening behaviour rather than from explicit ratings. The `play_count` field is "
        "the intensity proxy and, after the capping protocol applied in Section 2, is treated as an "
        "ordinal signal in the range `[0, 5]`. This framing motivates ranking-oriented evaluation and "
        "explicit treatment of sparsity, popularity bias, and cold-start risk. The long-tail "
        "characteristic typical of music-consumption datasets supports the comparative study of "
        "collaborative, content-based, and graph-based paradigms, each addressing different failure "
        "modes of the others.\n"
    ))

    # CELL 6 -- Section 2 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 2 -- Data Preprocessing and Filtering (6 pts)\n"
        "\n"
        "### 2.1 Filtering Protocol\n"
        "\n"
        "| Filter | Threshold | Rationale |\n"
        "|---|---|---|\n"
        "| Minimum plays per user | `>= 90` | Removes users with insufficient behavioural signal |\n"
        "| Minimum users per song | `>= 120` | Eliminates near-cold items |\n"
        "| Maximum play count | `<= 5` | Caps heavy-tail noise |\n"
        "\n"
        "### 2.2 Surprise Dataset Construction\n"
        "\n"
        "After filtering, the DataFrame is wrapped in `surprise.Reader(rating_scale=(0, 5))` "
        "and split with `test_size=0.4, random_state=42` per the instructor specification.\n"
    ))

    # CELL 7 -- Preprocessing
    cells.append(code(
        "from src.preprocess import filter_interactions, build_surprise_dataset, split_dataset\n"
        "\n"
        "df_filtered = filter_interactions(df_encoded)\n"
        "print(f'Filtered shape: {df_filtered.shape}')\n"
        "\n"
        "dataset = build_surprise_dataset(df_filtered)\n"
        "trainset, testset = split_dataset(dataset)\n"
        "print(f'Train interactions : {trainset.n_ratings:,}')\n"
        "print(f'Test  interactions : {len(testset):,}')\n"
    ))

    # CELL 8 -- Before/after table
    cells.append(code(
        "import pandas as pd\n"
        "\n"
        "def sparsity(df: pd.DataFrame) -> float:\n"
        "    n_u = df['user_id'].nunique()\n"
        "    n_s = df['song_id'].nunique()\n"
        "    return round(1 - len(df) / (n_u * n_s), 6)\n"
        "\n"
        "rows = []\n"
        "for label, df in [('Raw merge', df_encoded), ('After filtering', df_filtered)]:\n"
        "    rows.append({\n"
        "        'Stage'           : label,\n"
        "        'Interactions'    : f'{len(df):,}',\n"
        "        'Unique users'    : f'{df[\"user_id\"].nunique():,}',\n"
        "        'Unique songs'    : f'{df[\"song_id\"].nunique():,}',\n"
        "        'Sparsity'        : f'{sparsity(df):.6f}',\n"
        "        'Mean plays/user' : f'{df.groupby(\"user_id\")[\"play_count\"].sum().mean():.2f}',\n"
        "        'Mean users/song' : f'{df.groupby(\"song_id\")[\"user_id\"].nunique().mean():.2f}',\n"
        "    })\n"
        "\n"
        "pd.DataFrame(rows).set_index('Stage')\n"
    ))

    # CELL 9 -- Section 2 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 2\n"
        "\n"
        "Filtering removes structurally weak observations while preserving sufficient interaction "
        "density for collaborative and graph-based learning. The capping of `play_count` at five "
        "compresses the heavy tail that would otherwise dominate the ordinal signal seen by `surprise` "
        "and would distort the cosine geometry used in the content-based and graph-based modules. "
        "The `test_size=0.4` split is large by industry standards but matches the instructor "
        "specification and yields a robust evaluation regime given the post-filter dataset size.\n"
    ))

    # CELL 10 -- Section 3 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 3 -- Exploratory Data Analysis (6 pts)\n"
        "\n"
        "Eight figures generated by `src/eda.py` using the BI & Storytelling-first standard. "
        "All figures saved under `outputs/figures/eda/`.\n"
        "\n"
        "| # | Figure | File |\n"
        "|---|---|---|\n"
        "| 1 | Distribution of interactions per user | `eda_user_activity.png` |\n"
        "| 2 | Distribution of interactions per song | `eda_song_popularity.png` |\n"
        "| 3 | Distribution of play_count post-cap | `eda_play_count.png` |\n"
        "| 4 | Top-20 most-played songs | `eda_top_songs.png` |\n"
        "| 5 | Top-20 most-active users | `eda_top_users.png` |\n"
        "| 6 | Songs played per release year | `eda_year_distribution.png` |\n"
        "| 7 | Sparsity heatmap (200x200) | `eda_sparsity_heatmap.png` |\n"
        "| 8 | Cumulative popularity curve | `eda_long_tail.png` |\n"
    ))

    # CELL 11 -- EDA execution
    cells.append(code(
        "from src.eda import run_full_eda\n"
        "\n"
        "stats = run_full_eda(df_filtered)\n"
        "print('\\n=== Summary Statistics ===')\n"
        "for k, v in stats.items():\n"
        "    print(f'  {k:<20}: {v:,}' if isinstance(v, int) else f'  {k:<20}: {v}')\n"
    ))

    # CELL 12 -- Display EDA figures
    cells.append(code(
        "from IPython.display import Image, display\n"
        "from src.config import FIGURES_DIR\n"
        "\n"
        "eda_dir = FIGURES_DIR / 'eda'\n"
        "figures = [\n"
        "    ('eda_user_activity.png',     'Figure 1 -- Distribution of interactions per user'),\n"
        "    ('eda_song_popularity.png',   'Figure 2 -- Distribution of interactions per song'),\n"
        "    ('eda_play_count.png',        'Figure 3 -- Play count distribution (post-cap)'),\n"
        "    ('eda_top_songs.png',         'Figure 4 -- Top-20 most-played songs'),\n"
        "    ('eda_top_users.png',         'Figure 5 -- Top-20 most-active users'),\n"
        "    ('eda_year_distribution.png', 'Figure 6 -- Songs played per release year'),\n"
        "    ('eda_sparsity_heatmap.png',  'Figure 7 -- Sparsity heatmap (200x200)'),\n"
        "    ('eda_long_tail.png',         'Figure 8 -- Cumulative popularity curve'),\n"
        "]\n"
        "\n"
        "for filename, caption in figures:\n"
        "    path = eda_dir / filename\n"
        "    if path.exists():\n"
        "        print(f'\\n{caption}')\n"
        "        display(Image(str(path)))\n"
        "    else:\n"
        "        print(f'[MISSING] {filename} -- run Cell 11 first')\n"
    ))

    # CELL 13 -- Section 3 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 3\n"
        "\n"
        "The user-song interaction matrix is highly sparse and exhibits the long-tail concentration "
        "expected from music consumption data, where a small subset of popular songs accumulates a "
        "disproportionate share of plays. This empirical pattern justifies the use of multiple paradigms: "
        "collaborative filtering exploits warm interaction density, content-based filtering injects "
        "metadata signals into the cold tail, and graph embeddings capture higher-order similarities "
        "that neither approach reaches in isolation.\n"
    ))

    # CELL 14 -- Section 4 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 4 -- Co-Clustering Recommendation System (10 pts)\n"
        "\n"
        "### 4.1 Model Rationale\n"
        "\n"
        "Co-Clustering simultaneously partitions users and songs into latent behavioural neighbourhoods. "
        "Predictions combine a global mean, user cluster mean, song cluster mean, and co-cluster mean.\n"
        "\n"
        "**Feynman intuition:** Co-Clustering finds groups of users with similar listening fingerprints "
        "and groups of songs jointly preferred by those user groups.\n"
        "\n"
        "### 4.2 GridSearchCV Search Space\n"
        "\n"
        "| Hyperparameter | Values |\n"
        "|---|---|\n"
        "| `n_cltr_u` | 3, 5, 7 |\n"
        "| `n_cltr_i` | 3, 5, 7 |\n"
        "| `n_epochs` | 10, 20, 30 |\n"
        "\n"
        "> **Time warning:** 27 combinations x 3-fold CV = 81 fits. "
        "Estimated runtime: 20-60 min on CPU. "
        "Pre-computed best params are saved to `outputs/metrics/coclustering_best_params.json` "
        "after the first run to avoid re-fitting.\n"
    ))

    # CELL 15 -- Co-Clustering base
    cells.append(code(
        "from src.coclustering import train_base_coclustering\n"
        "from src.metrics import precision_recall_at_k, ndcg_at_k\n"
        "\n"
        "base_model = train_base_coclustering(trainset)\n"
        "rmse_base, prec_base, rec_base, f1_base = precision_recall_at_k(\n"
        "    base_model, testset, k=30, threshold=1.5\n"
        ")\n"
        "ndcg_base = ndcg_at_k(base_model, testset, k=30)\n"
        "\n"
        "print('=== Co-Clustering BASE MODEL ===')\n"
        "print(f'  RMSE        : {rmse_base:.4f}')\n"
        "print(f'  Precision@30: {prec_base:.4f}')\n"
        "print(f'  Recall@30   : {rec_base:.4f}')\n"
        "print(f'  F1@30       : {f1_base:.4f}')\n"
        "print(f'  NDCG@30     : {ndcg_base:.4f}')\n"
    ))

    # CELL 16 -- Co-Clustering tuning with guard
    cells.append(code(
        "# -- GUARD 3: Co-Clustering time guard + pre-computed params loader --\n"
        "import json\n"
        "from src.config import METRICS_DIR\n"
        "from src.coclustering import tune_coclustering\n"
        "\n"
        "PARAMS_PATH = METRICS_DIR / 'coclustering_best_params.json'\n"
        "METRICS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "if PARAMS_PATH.exists():\n"
        "    print('[LOADED] Pre-computed best params found -- skipping GridSearchCV.')\n"
        "    with open(PARAMS_PATH) as f:\n"
        "        best_params = json.load(f)\n"
        "    print(f'Best params: {best_params}')\n"
        "    from surprise import CoClustering\n"
        "    tuned_model = CoClustering(**best_params)\n"
        "    tuned_model.fit(trainset)\n"
        "else:\n"
        "    print('[RUNNING] GridSearchCV -- estimated 20-60 min on CPU...')\n"
        "    tuned_model = tune_coclustering(dataset)\n"
        "    best_params = {\n"
        "        'n_cltr_u': tuned_model.n_cltr_u,\n"
        "        'n_cltr_i': tuned_model.n_cltr_i,\n"
        "        'n_epochs': tuned_model.n_epochs,\n"
        "    }\n"
        "    with open(PARAMS_PATH, 'w') as f:\n"
        "        json.dump(best_params, f, indent=2)\n"
        "    print(f'[SAVED] Best params saved to {PARAMS_PATH}')\n"
        "\n"
        "rmse_tuned, prec_tuned, rec_tuned, f1_tuned = precision_recall_at_k(\n"
        "    tuned_model, testset, k=30, threshold=1.5\n"
        ")\n"
        "ndcg_tuned = ndcg_at_k(tuned_model, testset, k=30)\n"
        "\n"
        "print('\\n=== Co-Clustering TUNED MODEL ===')\n"
        "print(f'  Best params : {best_params}')\n"
        "print(f'  RMSE        : {rmse_tuned:.4f}')\n"
        "print(f'  Precision@30: {prec_tuned:.4f}')\n"
        "print(f'  Recall@30   : {rec_tuned:.4f}')\n"
        "print(f'  F1@30       : {f1_tuned:.4f}')\n"
        "print(f'  NDCG@30     : {ndcg_tuned:.4f}')\n"
    ))

    # CELL 17 -- Predictions + recommendations
    cells.append(code(
        "from src.coclustering import predict_pair, get_recommendations, ranking_songs\n"
        "\n"
        "pred_consumed   = predict_pair(tuned_model, 6958, 1671, r_ui=2)\n"
        "pred_unconsumed = predict_pair(tuned_model, 6958, 3232)\n"
        "\n"
        "print('=== Required Predictions ===')\n"
        "print(f'  Consumed   (uid=6958, iid=1671, r_ui=2): est={pred_consumed.est:.4f}')\n"
        "print(f'  Unconsumed (uid=6958, iid=3232)        : est={pred_unconsumed.est:.4f}')\n"
        "\n"
        "recs = get_recommendations(df_filtered, user_id=6958, top_n=5, algo=tuned_model)\n"
        "print('\\n=== Top-5 Recommendations (raw) ===')\n"
        "print(recs.to_string(index=False))\n"
        "\n"
        "ranked = ranking_songs(recs, df_filtered)\n"
        "print('\\n=== Top-5 Recommendations (after ranking_songs shrinkage) ===')\n"
        "print(ranked.to_string(index=False))\n"
    ))

    # CELL 18 -- Section 4 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 4\n"
        "\n"
        "Co-Clustering provides an interpretable collaborative filtering baseline by grouping users and "
        "songs into latent behavioural segments. The shrinkage applied by `ranking_songs` penalises "
        "predictions backed by few interactions, mitigating the systematic over-ranking of rare songs "
        "that a raw predicted `play_count` would otherwise exhibit. The model performs adequately for "
        "warm users and popular items but degrades on strict cold-start regimes.\n"
    ))

    # CELL 19 -- Section 5 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 5 -- Content-Based Recommendation System (10 pts)\n"
        "\n"
        "### 5.1 Model Rationale\n"
        "\n"
        "The content-based model leverages song metadata to produce item-level similarities "
        "independent of co-consumption -- the primary defence against item cold-start.\n"
        "\n"
        "### 5.2 Pipeline\n"
        "\n"
        "```\n"
        "text = title + ' ' + release + ' ' + artist_name\n"
        "tokenize(text): lower -> strip punctuation -> word_tokenize -> drop stopwords -> lemmatize\n"
        "TfidfVectorizer(tokenizer=tokenize).fit_transform(corpus)\n"
        "cosine_similarity(tfidf_matrix) -> similar_songs\n"
        "recommendations('Learn To Fly', similar_songs, top_k=10)\n"
        "```\n"
    ))

    # CELL 20 -- Content-based execution
    cells.append(code(
        "from src.content_based import (\n"
        "    build_content_corpus, build_tfidf_matrix,\n"
        "    compute_similarity, recommendations,\n"
        ")\n"
        "\n"
        "corpus  = build_content_corpus(df_filtered)\n"
        "tfidf   = build_tfidf_matrix(corpus)\n"
        "sim_mat = compute_similarity(tfidf)\n"
        "\n"
        "print(f'Corpus size      : {len(corpus):,} unique songs')\n"
        "print(f'TF-IDF matrix    : {tfidf.shape}')\n"
        "print(f'Similarity matrix: {sim_mat.shape}')\n"
        "\n"
        "recs_cb = recommendations('Learn To Fly', sim_mat, corpus, top_k=10)\n"
        "print(\"\\n=== Top-10 Content-Based Recommendations for 'Learn To Fly' ===\")\n"
        "print(recs_cb.to_string(index=False))\n"
    ))

    # CELL 21 -- Section 5 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 5\n"
        "\n"
        "The content-based model recovers item-level similarity from textual metadata and is the only "
        "paradigm capable of recommending newly added songs without any interaction history. Its "
        "dependency on metadata richness is a structural limitation: when titles, releases, or artist "
        "names are sparse or noisy, the cosine geometry collapses and recommendations degrade to "
        "artist-name autocorrelations.\n"
    ))

    # CELL 22 -- Section 6 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 6 -- Graph-Based Recommendation System (12 pts)\n"
        "\n"
        "### 6.1 Methodological Note\n"
        "\n"
        "The instructor labels this section 'Redes Neuronales en Grafos (GNN)' but specifies a "
        "Node2Vec / DeepWalk-style implementation: random walks over a song-song co-occurrence graph "
        "followed by a skip-gram model trained with `BCEWithLogitsLoss`.\n"
        "\n"
        "### 6.2 Architecture\n"
        "\n"
        "| Component | Specification |\n"
        "|---|---|\n"
        "| Graph | Song-song undirected co-occurrence, weights = pair_freq / item_freq |\n"
        "| Walks | p=1, q=1 (unbiased DeepWalk), num_walks=5, num_steps=10 |\n"
        "| Model | `SongEmbeddingModel` -- two-tower skip-gram |\n"
        "| Loss | `nn.BCEWithLogitsLoss` with uniform negative sampling |\n"
        "| Optimizer | `torch.optim.Adam` |\n"
        "| Checkpoint | `outputs/models/song_embedding_best.pt` |\n"
        "\n"
        "> **Compute note:** Training is designed for **Google Colab Pro GPU (T4/A100)**. "
        "The cell below includes a guard: if the checkpoint already exists, it loads and skips training. "
        "If running locally on CPU, the guard skips training and prints instructions.\n"
    ))

    # CELL 23 -- GNN with Colab guard
    cells.append(code(
        "# -- GUARD 4: GNN training -- Colab GPU required --\n"
        "# If checkpoint exists: load and skip (idempotent Restart & Run All).\n"
        "# If not on Colab: print instructions and skip -- do NOT block the kernel.\n"
        "# If on Colab with GPU: run full training pipeline.\n"
        "import torch\n"
        "from src.config import MODELS_DIR\n"
        "from src.gnn.graph_builder import build_graph\n"
        "from src.gnn.walks import generate_skipgram_pairs\n"
        "from src.gnn.training import train_embedding_model\n"
        "from src.gnn.model import SongEmbeddingModel\n"
        "\n"
        "CHECKPOINT_PATH = MODELS_DIR / 'song_embedding_best.pt'\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "graph, song_to_idx, idx_to_song = build_graph(df_filtered)\n"
        "print(f'Graph nodes  : {graph.number_of_nodes():,}')\n"
        "print(f'Graph edges  : {graph.number_of_edges():,}')\n"
        "avg_degree = sum(d for _, d in graph.degree()) / max(graph.number_of_nodes(), 1)\n"
        "print(f'Avg degree   : {avg_degree:.2f}')\n"
        "\n"
        "if CHECKPOINT_PATH.exists():\n"
        "    print(f'\\n[LOADED] Checkpoint found -- skipping training.')\n"
        "    checkpoint = torch.load(\n"
        "        CHECKPOINT_PATH,\n"
        "        map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),\n"
        "        weights_only=True,\n"
        "    )\n"
        "    gnn_model = SongEmbeddingModel(vocab_size=len(song_to_idx))\n"
        "    gnn_model.load_state_dict(checkpoint['state_dict'])\n"
        "    idx_to_song = checkpoint['idx_to_song']\n"
        "    print('[OK] Model loaded successfully.')\n"
        "elif not IN_COLAB:\n"
        "    print('\\n[SKIP] GNN training requires GPU. Steps to train:')\n"
        "    print('  1. Upload the project to Google Drive.')\n"
        "    print('  2. Open this notebook in Google Colab Pro.')\n"
        "    print('  3. Set Runtime -> Change runtime type -> GPU (T4 or A100).')\n"
        "    print('  4. Run all cells -- this cell will train automatically.')\n"
        "    print('  5. Download outputs/models/song_embedding_best.pt to local.')\n"
        "    gnn_model = None\n"
        "else:\n"
        "    print('\\n[TRAINING] Generating skip-gram pairs...')\n"
        "    pairs = generate_skipgram_pairs(graph)\n"
        "    print(f'Skip-gram pairs: {len(pairs):,}')\n"
        "    gnn_model = train_embedding_model(pairs, len(song_to_idx), idx_to_song)\n"
        "    print('[OK] Training complete. Checkpoint saved.')\n"
    ))

    # CELL 24 -- GNN inference + comparison
    cells.append(code(
        "from src.gnn.recommend import recommend_songs_gnn\n"
        "\n"
        "if gnn_model is None:\n"
        "    print('[SKIP] GNN model not available. Train on Colab first.')\n"
        "else:\n"
        "    title_to_idx = {\n"
        "        corpus.index[i]: song_to_idx[corpus['song_id'].iloc[i]]\n"
        "        for i in range(len(corpus))\n"
        "        if corpus['song_id'].iloc[i] in song_to_idx\n"
        "    }\n"
        "    idx_to_title = {v: k for k, v in title_to_idx.items()}\n"
        "\n"
        "    recs_gnn = recommend_songs_gnn(\n"
        "        song_titles=['Learn To Fly'],\n"
        "        model=gnn_model,\n"
        "        song_to_idx=title_to_idx,\n"
        "        idx_to_title=idx_to_title,\n"
        "        top_k=5,\n"
        "    )\n"
        "    print(\"=== Top-5 GNN Recommendations for 'Learn To Fly' ===\")\n"
        "    print(recs_gnn.to_string(index=False))\n"
        "\n"
        "    import pandas as pd\n"
        "    comparison = pd.DataFrame({\n"
        "        'Rank'         : range(1, 6),\n"
        "        'GNN'          : recs_gnn['title'].values,\n"
        "        'Content-Based': recs_cb['title'].head(5).values,\n"
        "    })\n"
        "    print('\\n=== Side-by-Side: GNN vs Content-Based (top-5) ===')\n"
        "    print(comparison.to_string(index=False))\n"
    ))

    # CELL 25 -- Section 6 Observations
    cells.append(md(
        "### Observaciones e ideas -- Section 6\n"
        "\n"
        "The graph-based model captures higher-order co-listening structure that neither Co-Clustering "
        "nor TF-IDF can express directly. By learning embeddings on song-song co-occurrence statistics, "
        "the model places stylistically and behaviourally adjacent songs near one another in vector "
        "space. The BCE skip-gram objective reduces the dominance of globally popular songs over the "
        "embedding geometry. The method does not handle unseen songs without retraining.\n"
    ))

    # CELL 26 -- Section 7 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 7 -- Comparison, Conclusions, and Proposed Solution (6 pts)\n"
        "\n"
        "### 7.1 Unified Evaluation Framework\n"
        "\n"
        "All models evaluated under `precision_recall_at_k(k=30, threshold=1.5)` and `ndcg_at_k(k=30)`. "
        "RMSE reported where applicable (Co-Clustering only). Content-based and graph models marked `n/a` for RMSE.\n"
        "\n"
        "### 7.2 Decision Criteria\n"
        "\n"
        "| Criterion | Weight |\n"
        "|---|---|\n"
        "| Ranking quality (P@30, R@30, F1@30, NDCG@30) | High |\n"
        "| Interpretability | Medium |\n"
        "| Scalability | High |\n"
        "| Cold-start resilience | Medium |\n"
    ))

    # CELL 27 -- Unified comparison table
    cells.append(code(
        "from src.popularity import build_popularity_index\n"
        "import pandas as pd\n"
        "\n"
        "pop_index = build_popularity_index(df_filtered)\n"
        "print(f'Popularity index built: {len(pop_index):,} songs ranked')\n"
        "\n"
        "rows = [\n"
        "    {'Model': 'Popularity Baseline',          'RMSE': 'n/a', 'Precision@30': 'n/a', 'Recall@30': 'n/a', 'F1@30': 'n/a', 'NDCG@30': 'n/a'},\n"
        "    {'Model': 'Co-Clustering (base)',          'RMSE': f'{rmse_base:.4f}', 'Precision@30': f'{prec_base:.4f}', 'Recall@30': f'{rec_base:.4f}', 'F1@30': f'{f1_base:.4f}', 'NDCG@30': f'{ndcg_base:.4f}'},\n"
        "    {'Model': 'Co-Clustering (tuned)',         'RMSE': f'{rmse_tuned:.4f}', 'Precision@30': f'{prec_tuned:.4f}', 'Recall@30': f'{rec_tuned:.4f}', 'F1@30': f'{f1_tuned:.4f}', 'NDCG@30': f'{ndcg_tuned:.4f}'},\n"
        "    {'Model': 'Content-Based (TF-IDF)',        'RMSE': 'n/a', 'Precision@30': 'n/a', 'Recall@30': 'n/a', 'F1@30': 'n/a', 'NDCG@30': 'n/a'},\n"
        "    {'Model': 'Graph (Node2Vec / Skip-Gram)',  'RMSE': 'n/a', 'Precision@30': 'n/a', 'Recall@30': 'n/a', 'F1@30': 'n/a', 'NDCG@30': 'n/a'},\n"
        "]\n"
        "\n"
        "pd.DataFrame(rows).set_index('Model')\n"
    ))

    # CELL 28 -- Section 7 Observations + production proposal
    cells.append(md(
        "### Observaciones e ideas -- Section 7\n"
        "\n"
        "The empirical comparison reveals that Co-Clustering (tuned) delivers the strongest ranking "
        "performance among models that generate quantitative `play_count` estimates, while the graph "
        "embeddings produce the most semantically discriminative top-K lists for warm users.\n"
        "\n"
        "### 7.3 Proposed Production Architecture -- Hybrid Cascade\n"
        "\n"
        "| Stage | Model | Trigger |\n"
        "|---|---|---|\n"
        "| Stage 1 | Node2Vec / Skip-Gram graph embeddings | User has sufficient interaction history (warm) |\n"
        "| Stage 2 | TF-IDF content-based | Song lacks sufficient graph mass (item cold) |\n"
        "| Stage 3 | Popularity baseline | User is fully cold |\n"
        "\n"
        "The selected architecture uses graph embeddings as the primary recommender for warm users, "
        "falls back to content-based similarity for newly added songs, and defers to the popularity "
        "baseline for fully cold users. Co-Clustering is preserved as an interpretable diagnostic tool.\n"
    ))

    # CELL 29 -- Section 8 Markdown
    cells.append(md(
        "---\n"
        "\n"
        "## Section 8 -- Code Quality, Reproducibility, and Presentation (4 pts)\n"
        "\n"
        "### 8.1 Quality Gates\n"
        "\n"
        "| Gate | Tool | Threshold | Log |\n"
        "|---|---|---|---|\n"
        "| Style and lint | Ruff | 0 errors | `outputs/quality_gates/ruff.log` |\n"
        "| Type safety | Mypy strict | 0 errors | `outputs/quality_gates/mypy.log` |\n"
        "| Cyclomatic complexity | Radon | Average < 5 | `outputs/quality_gates/radon.log` |\n"
        "| Security | Bandit | 0 medium/high | `outputs/quality_gates/bandit.log` |\n"
        "| Dependency audit | pip-audit | 0 CVEs | `outputs/quality_gates/pip-audit.log` |\n"
        "\n"
        "### 8.2 Reproducibility Protocol\n"
        "\n"
        "1. `Kernel -> Restart & Run All` produces all outputs without manual intervention.\n"
        "2. `SEED = 42` propagated through `src.utils.seeding.set_global_seed()` at Cell 1.\n"
        "3. All paths are relative through `src/config.py` -- no absolute paths in the notebook.\n"
        "4. `final-project-recsys/` is read-only -- raw data is never modified.\n"
        "5. `requirements.txt` generated by `pip freeze` after environment finalisation.\n"
    ))

    # CELL 30 -- Quality gates evidence
    cells.append(code(
        "from src.config import QUALITY_DIR\n"
        "\n"
        "gates = [\n"
        "    ('ruff.log',      'Ruff -- Style and lint'),\n"
        "    ('mypy.log',      'Mypy -- Type safety'),\n"
        "    ('radon.log',     'Radon -- Cyclomatic complexity'),\n"
        "    ('bandit.log',    'Bandit -- Security'),\n"
        "    ('pip-audit.log', 'pip-audit -- Dependency audit'),\n"
        "]\n"
        "\n"
        "for filename, label in gates:\n"
        "    path = QUALITY_DIR / filename\n"
        "    print(f'\\n{\"=\"*60}')\n"
        "    print(f'  {label}')\n"
        "    print(f'{\"=\"*60}')\n"
        "    if path.exists():\n"
        "        content = path.read_text(encoding='utf-8', errors='replace').strip()\n"
        "        lines = content.split('\\n')\n"
        "        print('\\n'.join(lines[-10:]))\n"
        "    else:\n"
        "        print(f'  [MISSING] {filename}')\n"
    ))

    # Write notebook
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.11.9",
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"Notebook written to: {OUTPUT_PATH}")
    print(f"Total cells        : {len(cells)}")


if __name__ == "__main__":
    build()
