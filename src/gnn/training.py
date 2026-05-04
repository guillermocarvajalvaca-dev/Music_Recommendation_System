# ============================================================
# MODULE: gnn/training
# PURPOSE: Training loop for SongEmbeddingModel using
#          BCEWithLogitsLoss and Adam optimiser. Saves best
#          checkpoint to outputs/models/. Anchored to spec.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.2
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import random
from functools import wraps
from typing import Any, Callable, TypeVar, cast

# --- third-party ---
import matplotlib.pyplot as plt
import torch
from torch import nn

# --- local ---
from src.config import (
    FIGURES_DIR,
    GNN_BATCH_SIZE,
    GNN_EPOCHS,
    GNN_LEARNING_RATE,
    MODELS_DIR,
)
from src.gnn.model import SongEmbeddingModel

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

CHECKPOINT_PATH = MODELS_DIR / "song_embedding_best.pt"
LOSS_CURVE_PATH = FIGURES_DIR / "gnn_loss.png"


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


def _save_loss_curve(epoch_losses: list[float]) -> None:
    """
    Persist the training loss curve to the figures directory.

    Args:
        epoch_losses: List of mean epoch losses recorded during training.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        range(1, len(epoch_losses) + 1), epoch_losses, marker="o", color="steelblue"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title("GNN Training Loss Curve")
    fig.savefig(LOSS_CURVE_PATH, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("[TRAINING] Loss curve saved to %s", LOSS_CURVE_PATH)


@with_error_context
def train_embedding_model(  # noqa: PLR0913
    pairs: list[tuple[int, int]],
    vocab_size: int,
    idx_to_song: dict[int, int],
    epochs: int = GNN_EPOCHS,
    batch_size: int = GNN_BATCH_SIZE,
    lr: float = GNN_LEARNING_RATE,
) -> SongEmbeddingModel:
    """
    Train SongEmbeddingModel on skip-gram pairs using BCEWithLogitsLoss.

    Positive pairs are drawn from the random walk generator; negatives are
    sampled uniformly at random from the vocabulary within each batch to
    provide the contrastive signal required by the BCE objective.

    Args:
        pairs:       List of (target_idx, context_idx) positive pairs from walks.
        vocab_size:  Number of unique songs in the vocabulary.
        idx_to_song: Reverse vocabulary mapping saved alongside the checkpoint.
        epochs:      Number of full passes over the positive pairs.
                     Defaults to config.GNN_EPOCHS.
        batch_size:  Number of positive + negative pairs per gradient step.
                     Defaults to config.GNN_BATCH_SIZE.
        lr:          Adam learning rate. Defaults to config.GNN_LEARNING_RATE.

    Returns:
        Trained SongEmbeddingModel with best checkpoint loaded from disk.

    Raises:
        ValueError: If pairs list is empty or vocab_size is zero.
    """
    if not pairs:
        raise ValueError(
            "Skip-gram pairs list is empty — run generate_skipgram_pairs first."
        )
    if vocab_size == 0:
        raise ValueError("vocab_size is zero — graph vocabulary is empty.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "[TRAINING] Device: %s | vocab: %d | pairs: %d", device, vocab_size, len(pairs)
    )

    model = SongEmbeddingModel(vocab_size=vocab_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_losses: list[float] = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # Shuffle positive pairs each epoch to reduce gradient correlation
        random.shuffle(pairs)
        batch_losses: list[float] = []

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            targets = torch.tensor(
                [t for t, _ in batch], dtype=torch.long, device=device
            )
            contexts = torch.tensor(
                [c for _, c in batch], dtype=torch.long, device=device
            )
            pos_labels = torch.ones(len(batch), dtype=torch.float, device=device)

            # Sample same-size negatives uniformly to balance the BCE signal
            neg_contexts = torch.randint(0, vocab_size, (len(batch),), device=device)
            neg_labels = torch.zeros(len(batch), dtype=torch.float, device=device)

            all_targets = torch.cat([targets, targets])
            all_contexts = torch.cat([contexts, neg_contexts])
            all_labels = torch.cat([pos_labels, neg_labels])

            optimizer.zero_grad()
            scores = model(all_targets, all_contexts)
            loss = criterion(scores, all_labels)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        epoch_loss = sum(batch_losses) / len(batch_losses)
        epoch_losses.append(epoch_loss)
        logger.info("[TRAINING] Epoch %d/%d — loss: %.6f", epoch, epochs, epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            # Save state_dict and vocabulary together for portable inference
            torch.save(
                {"state_dict": model.state_dict(), "idx_to_song": idx_to_song},
                CHECKPOINT_PATH,
            )
            logger.info("[TRAINING] Checkpoint saved — loss: %.6f", best_loss)

    _save_loss_curve(epoch_losses)
    checkpoint = cast(
        dict[str, Any],
        torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True,
        ),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model
