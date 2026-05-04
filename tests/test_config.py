# ============================================================
# MODULE:  tests/test_config.py
# PURPOSE: Unit tests for src/config.py — paths, palette, constants
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.1.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config as cfg


class TestProjectRoot:
    def test_project_root_is_path(self) -> None:
        assert isinstance(cfg.PROJECT_ROOT, Path)

    def test_project_root_exists(self) -> None:
        assert cfg.PROJECT_ROOT.exists()

    def test_data_dir_defined(self) -> None:
        # DATA_DIR must be a Path — existence not required (dataset optional in CI)
        assert isinstance(cfg.DATA_DIR, Path)


class TestPalette:
    def test_palette_is_dict(self) -> None:
        assert isinstance(cfg.PALETTE, dict)

    def test_palette_not_empty(self) -> None:
        assert len(cfg.PALETTE) > 0

    def test_palette_values_are_strings(self) -> None:
        # All colour values must be hex strings or named colours (str)
        for key, value in cfg.PALETTE.items():
            assert isinstance(value, str), f"PALETTE[{key!r}] is not a str"


class TestConstants:
    def test_pareto_threshold_range(self) -> None:
        # PARETO_THRESHOLD must be a float in (0.0, 1.0]
        assert isinstance(cfg.PARETO_THRESHOLD, float)
        assert 0.0 < cfg.PARETO_THRESHOLD <= 1.0

    def test_seed_is_int(self) -> None:
        # Canonical constant name per manual Appendix A: SEED (not RANDOM_SEED)
        assert isinstance(cfg.SEED, int)

    def test_top_k_positive(self) -> None:
        # TOP_K drives recommendation list length — must be >= 1
        assert isinstance(cfg.TOP_K, int)
        assert cfg.TOP_K >= 1