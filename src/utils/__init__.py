# ============================================================
# MODULE: utils/__init__
# PURPOSE: Public API surface for the utils sub-package.
#          Exposes seeding and logging helpers to all src/ modules.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- local ---
from src.utils.logger import setup_logging
from src.utils.seeding import set_global_seed

__all__: list[str] = [
    "setup_logging",
    "set_global_seed",
]
