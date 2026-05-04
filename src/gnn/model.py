# ============================================================
# MODULE: gnn/model
# PURPOSE: Two-tower skip-gram embedding model for song-song
#          co-occurrence learning. Implements SongEmbeddingModel
#          anchored to instructor spec: BCEWithLogitsLoss + Adam.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.2
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging

# --- third-party ---
import torch
from torch import nn

# --- local ---
from src.config import EMBEDDING_DIM

logger = logging.getLogger(__name__)


class SongEmbeddingModel(nn.Module):
    """
    Two-tower skip-gram embedding model for song-song co-occurrence learning.

    Maintains separate target and context embedding tables so the model
    can learn asymmetric directional relationships from the random walk
    pairs, even though the underlying graph is undirected.

    Args:
        vocab_size:    Number of unique songs in the co-occurrence vocabulary.
        embedding_dim: Dimensionality of the embedding vectors.
                       Defaults to config.EMBEDDING_DIM.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        # Separate towers allow the model to distinguish source from context role
        self.target_embedding: nn.Embedding = nn.Embedding(vocab_size, embedding_dim)
        self.context_embedding: nn.Embedding = nn.Embedding(vocab_size, embedding_dim)
        logger.info(
            "[MODEL] SongEmbeddingModel initialised — vocab: %d | dim: %d",
            vocab_size,
            embedding_dim,
        )

    def forward(
        self,
        target_idx: torch.Tensor,
        context_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute unnormalised similarity scores for (target, context) pairs.

        Args:
            target_idx:  Integer tensor of target song indices, shape (batch,).
            context_idx: Integer tensor of context song indices, shape (batch,).

        Returns:
            Float tensor of inner-product scores, shape (batch,). These raw
            logits are consumed directly by BCEWithLogitsLoss — no sigmoid applied.

        Raises:
            RuntimeError: If index values exceed the vocabulary size.
        """
        target_vec = self.target_embedding(target_idx)
        context_vec = self.context_embedding(context_idx)
        # Element-wise product summed across embedding dim yields the dot product
        score: torch.Tensor = (target_vec * context_vec).sum(dim=-1)
        return score
