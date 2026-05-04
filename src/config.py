# ============================================================
# MODULE: config
# PURPOSE: Centralised paths, seeds, hyperparameters, and BI
#          palette for the Music Recommendation System. Single
#          source of truth consumed by all src/ modules.
#          Supports both local PyCharm and Google Colab Pro
#          execution via runtime environment detection.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.2.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# --- Environment detection — drives all path resolution below ---
# Colab sets COLAB_GPU in environ; /content always exists when mounted.
# This flag is the single decision point for local vs cloud execution.
_IN_COLAB: bool = "COLAB_GPU" in os.environ or os.path.exists("/content")

# --- Project root resolver (Appendix A — manual v4.0) ---
# Local: anchor to this file's location (always correct regardless of CWD).
# Colab: project lives in Drive at the canonical UCB path — must match
#        the folder structure uploaded from the local Windows machine.
PROJECT_ROOT: Path
if _IN_COLAB:
    PROJECT_ROOT = Path(
        "/content/drive/MyDrive/Maestria Ciencia de Datos"
        "/DEEP_LEARNING/PROJECTO_03/Music_Recommendation_System"
    )
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Derived paths — all relative to PROJECT_ROOT ---
DATA_DIR: Path = PROJECT_ROOT / "final-project-recsys"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
QUALITY_DIR: Path = OUTPUTS_DIR / "quality_gates"

# --- Global seed: propagated to Python, NumPy, and PyTorch via seeding.py ---
SEED: int = 42

# --- Filtering thresholds anchored to instructor template (Section 2) ---
USER_PLAYS_THRESHOLD: int = 90       # Drop users with fewer than 90 interactions
SONG_USERS_THRESHOLD: int = 120      # Drop songs heard by fewer than 120 users
PLAY_COUNT_CAP: int = 5              # Clip heavy-tail noise above this value
SURPRISE_RATING_SCALE: tuple[int, int] = (0, 5)
TEST_SIZE: float = 0.4               # Large split per instructor spec

# --- Co-Clustering GridSearchCV search space ---
COCLUSTERING_GRID: dict[str, list[int]] = {
    "n_cltr_u": [3, 5, 7],
    "n_cltr_i": [3, 5, 7],
    "n_epochs": [10, 20, 30],
}

# --- Node2Vec / Skip-Gram hyperparameters (p=q=1 → unbiased DeepWalk) ---
N2V_P: float = 1.0
N2V_Q: float = 1.0
N2V_NUM_WALKS: int = 5
N2V_NUM_STEPS: int = 10
EMBEDDING_DIM: int = 64
GNN_BATCH_SIZE: int = 1024
GNN_EPOCHS: int = 5
GNN_LEARNING_RATE: float = 1e-3

# --- Evaluation protocol anchored to instructor template ---
TOP_K: int = 30
THRESHOLD: float = 1.5              # Minimum estimated play_count to count as relevant

# --- BI & Storytelling palette — imported by eda.py, never hardcoded ---
# Colors carry semantic meaning: activity=blue, popularity=orange, structure=teal
PALETTE: dict[str, str] = {
    "user_activity":   "#1565C0",   # User interaction distribution — primary blue
    "song_popularity": "#E65100",   # Song popularity distribution — contrast orange
    "play_count":      "#2E7D32",   # Play count bars — positive green (signal present)
    "top_songs":       "#6A1B9A",   # Top songs — purple (curated / ranked)
    "top_users":       "#BF360C",   # Top users — deep orange (high activity)
    "year_dist":       "#00695C",   # Year distribution — teal (temporal / structural)
    "sparsity":        "#1565C0",   # Sparsity heatmap — blue scale
    "long_tail":       "#C62828",   # Long-tail curve — red (concentration risk)
    "threshold_line":  "#757575",   # Reference / threshold lines — neutral grey
    "grid":            "#EEEEEE",   # Grid lines
    "background":      "#FAFAFA",   # Figure and axes background
}

# --- BI plot configuration constants ---
PLOT_DPI: int = 150
PLOT_FIGSIZE_WIDE: tuple[int, int] = (12, 5)
PLOT_FIGSIZE_SQUARE: tuple[int, int] = (10, 7)
PLOT_FIGSIZE_TALL: tuple[int, int] = (12, 8)

# --- Long-tail Pareto threshold — extracted as constant to avoid PLR2004 ---
PARETO_THRESHOLD: float = 0.80      # 80% cumulative share cutoff for long-tail analysis


def assert_data_directory() -> None:
    """
    Raise early if the dataset directory is missing.

    Raises:
        FileNotFoundError: If DATA_DIR does not exist at runtime, signalling
            that the raw CSV files have not been copied into final-project-recsys/.
            On Colab: mount Drive and verify the project path is correct.
    """
    if not DATA_DIR.exists():
        # Log before raising so the error appears in any configured handler
        logger.error("[CONFIG] Dataset directory not found: %s", DATA_DIR)
        raise FileNotFoundError(
            f"Expected dataset directory at: {DATA_DIR}. "
            "Local: copy count_data.csv and song_data.csv into final-project-recsys/. "
            "Colab: mount Drive and verify PROJECT_ROOT path in src/config.py."
        )
