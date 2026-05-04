# ============================================================
# MODULE: utils/seeding
# PURPOSE: Deterministic seeding across Python, NumPy, and
#          PyTorch to guarantee full reproducibility.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import os
import random

# --- third-party ---
import numpy as np
import torch

from src.config import SEED

logger = logging.getLogger(__name__)


def set_global_seed(seed: int = SEED) -> None:
    """
    Apply deterministic seeding across all stochastic backends.

    Args:
        seed: Integer seed propagated to Python hash, stdlib random,
              NumPy, and PyTorch (CPU + GPU). Defaults to config.SEED.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # Seed all visible GPUs for multi-device determinism
        torch.cuda.manual_seed_all(seed)
    logger.info("[SEEDING] Global seed set to %d", seed)
