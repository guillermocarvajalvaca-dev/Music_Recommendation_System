# ============================================================
# MODULE: eda
# PURPOSE: Generate the eight required EDA figures and summary
#          statistics consumed by the notebook orchestrator.
#          Applies BI & Storytelling-first standard (Biblia
#          Operativa Proyecto 2 v3.0, Movimiento VIII):
#          parametrised titles, semantic palette from config,
#          _setup_style() fallback, _save() with integrity assert.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.1.3
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

# --- local ---
from src.config import (
    FIGURES_DIR,
    PALETTE,
    PARETO_THRESHOLD,
    PLOT_DPI,
    PLOT_FIGSIZE_SQUARE,
    PLOT_FIGSIZE_TALL,
    PLOT_FIGSIZE_WIDE,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

EDA_DIR = FIGURES_DIR / "eda"


def with_error_context(func: F) -> F:
    """
    Decorator: capture full error context without exposing internals.

    Args:
        func: The function to wrap with structured error logging.

    Returns:
        Wrapped function with error logging on ValueError and Exception.
    """
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except ValueError as e:
            logger.error("[VALIDATION_ERROR] %s: %s", func.__name__, e)
            raise
        except Exception as e:
            logger.critical(
                "[CRITICAL] %s -> %s: %s", func.__name__, type(e).__name__, e
            )
            raise RuntimeError(f"Unexpected failure in {func.__name__}") from e
    return wrapper  # type: ignore[return-value]


def _setup_style() -> None:
    """
    Apply whitegrid style with fallback for seaborn version compatibility.

    Older seaborn versions raise ValueError on 'seaborn-v0_8-whitegrid';
    the fallback ensures consistent rendering across environments.
    """
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except (OSError, ValueError):
        sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.facecolor": PALETTE["background"],
        "axes.facecolor":   PALETTE["background"],
        "grid.color":       PALETTE["grid"],
    })


def _save(fig: Figure, filename: str) -> None:
    """
    Persist a matplotlib figure to the EDA output directory with integrity check.

    Args:
        fig:      matplotlib Figure to save.
        filename: Target filename including extension (e.g. 'eda_user_activity.png').

    Raises:
        AssertionError: If the file was not written or has zero bytes after save.
    """
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    path = EDA_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)
    # Catch silent I/O failures before the notebook reports success
    assert path.exists() and path.stat().st_size > 0, (
        f"Plot file was not written correctly: {path}"
    )
    logger.info("[EDA] Saved: %s", path)


@with_error_context
def plot_user_activity(df: pd.DataFrame) -> None:
    """
    Figure 1 — Storytelling-first: what share of users are highly active?

    Args:
        df: Filtered interaction DataFrame with user_id and play_count columns.

    Raises:
        ValueError: If user_id column is absent from df.
    """
    if "user_id" not in df.columns:
        raise ValueError("user_id column required for user activity plot.")

    counts = df.groupby("user_id")["play_count"].count()
    # np.asarray resolves Series[int] vs float operator ambiguity under strict mypy
    counts_arr = np.asarray(counts)
    q90 = float(np.quantile(counts_arr, 0.9))
    heavy_users = int((counts_arr >= q90).sum())
    pct_heavy = 100.0 * heavy_users / len(counts_arr)

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    ax.hist(counts_arr, bins=50, color=PALETTE["user_activity"], edgecolor="white")
    ax.set_yscale("log")
    ax.set_title(
        f"Top {pct_heavy:.0f}% of users concentrate the majority of interactions",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Interactions per user")
    ax.set_ylabel("Number of users (log scale)")
    _save(fig, "eda_user_activity.png")


@with_error_context
def plot_song_popularity(df: pd.DataFrame) -> None:
    """
    Figure 2 — Storytelling-first: how concentrated is song popularity?

    Args:
        df: Filtered interaction DataFrame with song_id and play_count columns.

    Raises:
        ValueError: If song_id column is absent from df.
    """
    if "song_id" not in df.columns:
        raise ValueError("song_id column required for song popularity plot.")

    counts = df.groupby("song_id")["play_count"].count()
    # np.asarray resolves Series[int] vs float operator ambiguity under strict mypy
    counts_arr = np.asarray(counts)
    median_val = float(np.median(counts_arr))
    cold_songs = int((counts_arr < median_val).sum())
    pct_cold = 100.0 * cold_songs / len(counts_arr)

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    ax.hist(counts_arr, bins=50, color=PALETTE["song_popularity"], edgecolor="white")
    ax.set_yscale("log")
    ax.set_title(
        f"{pct_cold:.0f}% of songs receive fewer interactions than the median"
        " — long-tail concentration confirmed",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Interactions per song")
    ax.set_ylabel("Number of songs (log scale)")
    _save(fig, "eda_song_popularity.png")


@with_error_context
def plot_play_count_distribution(df: pd.DataFrame) -> None:
    """
    Figure 3 — Storytelling-first: where does play_count mass concentrate post-cap?

    Args:
        df: Filtered interaction DataFrame with play_count column capped at 5.

    Raises:
        ValueError: If play_count column is absent from df.
    """
    if "play_count" not in df.columns:
        raise ValueError("play_count column required for play count distribution plot.")

    counts = df["play_count"].value_counts().sort_index()
    dominant_val = int(counts.idxmax())
    dominant_pct = 100.0 * int(counts.max()) / int(counts.sum())

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    # np.asarray resolves ndarray|ExtensionArray union-attr under strict mypy
    ax.bar(
        np.asarray(counts.index),
        np.asarray(counts),
        color=PALETTE["play_count"],
        edgecolor="white",
    )
    ax.set_title(
        f"Play count = {dominant_val} accounts for {dominant_pct:.0f}% of all"
        " interactions — implicit feedback signal is sparse",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Play count (capped at 5)")
    ax.set_ylabel("Frequency")
    ax.set_xticks(np.asarray(counts.index))
    _save(fig, "eda_play_count.png")


@with_error_context
def plot_top_songs(df: pd.DataFrame) -> None:
    """
    Figure 4 — Storytelling-first: which songs dominate aggregate play volume?

    Args:
        df: Filtered interaction DataFrame with song_id, play_count, title,
            and artist_name columns.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"song_id", "play_count", "title", "artist_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for top songs plot: {missing}")

    top = (
        df.groupby(["song_id", "title", "artist_name"])["play_count"]
        .sum()
        .reset_index()
        .sort_values("play_count", ascending=False)
        .head(20)
    )
    top1_pct = 100.0 * top["play_count"].iloc[0] / df["play_count"].sum()
    labels = top["title"] + " — " + top["artist_name"]

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_TALL)
    ax.barh(labels[::-1], top["play_count"][::-1], color=PALETTE["top_songs"])
    ax.set_title(
        f"The most-played song accounts for {top1_pct:.1f}% of total play volume"
        " — popularity bias is extreme",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Total play count")
    _save(fig, "eda_top_songs.png")


@with_error_context
def plot_top_users(df: pd.DataFrame) -> None:
    """
    Figure 5 — Storytelling-first: how much volume do power users generate?

    Args:
        df: Filtered interaction DataFrame with user_id and play_count columns.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"user_id", "play_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for top users plot: {missing}")

    top = (
        df.groupby("user_id")["play_count"]
        .sum()
        .reset_index()
        .sort_values("play_count", ascending=False)
        .head(20)
    )
    top20_pct = 100.0 * top["play_count"].sum() / df["play_count"].sum()

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_SQUARE)
    ax.barh(
        top["user_id"].astype(str)[::-1],
        top["play_count"][::-1],
        color=PALETTE["top_users"],
    )
    ax.set_title(
        f"Top 20 users generate {top20_pct:.1f}% of total play volume"
        " — power-user skew is structurally significant",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Total play count")
    _save(fig, "eda_top_users.png")


@with_error_context
def plot_year_distribution(df: pd.DataFrame) -> None:
    """
    Figure 6 — Storytelling-first: which decade dominates the catalog?

    Args:
        df: Filtered interaction DataFrame with year column.

    Raises:
        ValueError: If year column is absent from df.
    """
    if "year" not in df.columns:
        raise ValueError("year column required for year distribution plot.")

    year_counts = (
        df[df["year"] > 0]
        .groupby("year")["song_id"]
        .nunique()
        .sort_index()
    )
    peak_year = int(year_counts.idxmax())
    peak_count = int(year_counts.max())

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    # np.asarray resolves ndarray|ExtensionArray union-attr under strict mypy
    ax.bar(
        np.asarray(year_counts.index),
        np.asarray(year_counts),
        color=PALETTE["year_dist"],
        edgecolor="white",
    )
    ax.set_title(
        f"{peak_year} is the peak release year with {peak_count:,} unique songs"
        " — catalog skews toward the 2000s",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Number of unique songs")
    _save(fig, "eda_year_distribution.png")


@with_error_context
def plot_sparsity_heatmap(df: pd.DataFrame, sample_size: int = 200) -> None:
    """
    Figure 7 — Storytelling-first: how sparse is the user-song interaction matrix?

    Args:
        df:          Filtered interaction DataFrame with user_id and song_id columns.
        sample_size: Number of users and songs to sample for the sub-matrix.
                     Defaults to 200 per instructor spec.

    Raises:
        ValueError: If df has fewer rows than sample_size.
    """
    if len(df) < sample_size:
        raise ValueError(
            f"DataFrame has fewer than {sample_size} rows — reduce sample_size."
        )

    sampled_users = np.random.choice(
        df["user_id"].unique(), size=sample_size, replace=False
    )
    sampled_songs = np.random.choice(
        df["song_id"].unique(), size=sample_size, replace=False
    )
    sub = df[
        df["user_id"].isin(sampled_users) & df["song_id"].isin(sampled_songs)
    ]
    matrix = pd.pivot_table(
        sub, values="play_count",
        index="user_id", columns="song_id", fill_value=0,
    )
    matrix_arr = np.asarray(matrix)
    observed = int((matrix_arr > 0).sum())
    total_cells = matrix_arr.shape[0] * matrix_arr.shape[1]
    density_pct = 100.0 * observed / total_cells

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_SQUARE)
    ax.imshow(matrix_arr, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_title(
        f"Only {density_pct:.1f}% of cells are observed in the sampled"
        f" {sample_size}x{sample_size} sub-matrix — extreme sparsity confirmed",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Song index (sampled)")
    ax.set_ylabel("User index (sampled)")
    _save(fig, "eda_sparsity_heatmap.png")


@with_error_context
def plot_long_tail(df: pd.DataFrame) -> None:
    """
    Figure 8 — Storytelling-first: what share of songs accounts for 80% of plays?

    Args:
        df: Filtered interaction DataFrame with song_id and play_count columns.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"song_id", "play_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for long-tail plot: {missing}")

    song_plays = (
        df.groupby("song_id")["play_count"]
        .sum()
        .sort_values(ascending=False)
        .reset_index(drop=True)
    )
    cumulative = song_plays.cumsum() / song_plays.sum()
    # PARETO_THRESHOLD from config avoids PLR2004 magic value violation
    cumulative_arr = np.asarray(cumulative)
    songs_at_threshold = int((cumulative_arr <= PARETO_THRESHOLD).sum())
    pct_songs = 100.0 * songs_at_threshold / len(cumulative_arr)
    pct_label = int(PARETO_THRESHOLD * 100)

    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE_WIDE)
    ax.plot(
        range(1, len(cumulative_arr) + 1),
        cumulative_arr,
        color=PALETTE["long_tail"],
        linewidth=1.5,
    )
    ax.axhline(
        PARETO_THRESHOLD,
        color=PALETTE["threshold_line"],
        linestyle="--",
        linewidth=0.8,
        label=f"{pct_label}% threshold",
    )
    ax.set_title(
        f"{pct_songs:.1f}% of songs account for {pct_label}% of all plays"
        " — recommendation must address the long tail",
        fontsize=14, fontweight="bold", loc="left",
    )
    ax.set_xlabel("Number of songs (ranked by popularity)")
    ax.set_ylabel("Cumulative share of total plays")
    ax.legend()
    _save(fig, "eda_long_tail.png")


@with_error_context
def compute_summary_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute the six summary statistics required by the notebook.

    Args:
        df: Filtered interaction DataFrame with user_id, song_id,
            artist_name, and play_count columns.

    Returns:
        Dictionary with keys: n_users, n_songs, n_artists, n_interactions,
        sparsity. All values are Python scalars for direct notebook display.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"user_id", "song_id", "artist_name", "play_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for summary statistics: {missing}")

    n_users = df["user_id"].nunique()
    n_songs = df["song_id"].nunique()
    n_artists = df["artist_name"].nunique()
    n_interactions = len(df)
    sparsity = 1 - n_interactions / (n_users * n_songs)

    stats: dict[str, Any] = {
        "n_users": n_users,
        "n_songs": n_songs,
        "n_artists": n_artists,
        "n_interactions": n_interactions,
        "sparsity": round(sparsity, 6),
    }
    logger.info("[EDA] Summary statistics: %s", stats)
    return stats


@with_error_context
def run_full_eda(df: pd.DataFrame) -> dict[str, Any]:
    """
    Execute all eight EDA figures and compute summary statistics in one call.

    Args:
        df: Filtered interaction DataFrame passed to all individual EDA functions.

    Returns:
        Summary statistics dictionary from compute_summary_statistics.

    Raises:
        RuntimeError: Propagated from with_error_context on unexpected failure.
    """
    plot_user_activity(df)
    plot_song_popularity(df)
    plot_play_count_distribution(df)
    plot_top_songs(df)
    plot_top_users(df)
    plot_year_distribution(df)
    plot_sparsity_heatmap(df)
    plot_long_tail(df)
    stats = compute_summary_statistics(df)
    logger.info("[EDA] Full EDA complete — 8 figures saved to %s", EDA_DIR)
    return stats
