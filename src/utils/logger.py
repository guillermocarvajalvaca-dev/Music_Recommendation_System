# ============================================================
# MODULE: utils/logger
# PURPOSE: Structured logging configuration consumed by all
#          src/ modules. Single-point handler setup.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure root logger with a standardised format and stream handler.

    Args:
        level: Logging threshold applied to the root logger.
               Defaults to INFO for production runs.
    """
    fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))

    root = logging.getLogger()
    # Avoid duplicate handlers on repeated calls (e.g. notebook re-runs)
    if not root.handlers:
        root.addHandler(handler)
    root.setLevel(level)
