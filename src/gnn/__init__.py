# ============================================================
# MODULE: gnn/__init__
# PURPOSE: Public API surface for the gnn sub-package.
#          Exposes graph building, walk generation, model,
#          training, and inference to the notebook orchestrator.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- local ---
from src.gnn.graph_builder import build_graph
from src.gnn.model import SongEmbeddingModel
from src.gnn.recommend import recommend_songs_gnn
from src.gnn.training import train_embedding_model
from src.gnn.walks import generate_skipgram_pairs, random_walk

__all__: list[str] = [
    "build_graph",
    "SongEmbeddingModel",
    "recommend_songs_gnn",
    "train_embedding_model",
    "generate_skipgram_pairs",
    "random_walk",
]
