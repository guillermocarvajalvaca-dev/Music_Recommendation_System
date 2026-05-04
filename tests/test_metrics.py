# ============================================================
# MODULE:  tests/test_metrics.py
# PURPOSE: Unit tests for src/metrics.py — precision_recall_at_k, ndcg_at_k
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.metrics as m


# ---------------------------------------------------------------------------
# Helpers — build synthetic testset and mock AlgoBase
# Both metrics call model.test(testset) internally; we mock that call
# to return controlled Prediction-like objects without a real Surprise model
# ---------------------------------------------------------------------------

def _make_prediction(uid: str, iid: str, r_ui: float, est: float) -> MagicMock:
    """Return a MagicMock that quacks like a surprise.Prediction namedtuple."""
    pred = MagicMock()
    pred.uid   = uid
    pred.iid   = iid
    pred.r_ui  = r_ui
    pred.est   = est
    return pred


def _mock_model(predictions: list[MagicMock]) -> MagicMock:
    """Return a mock AlgoBase whose .test() returns the given prediction list."""
    model = MagicMock()
    model.test.return_value = predictions
    return model


# ---------------------------------------------------------------------------
# precision_recall_at_k
# Signature: (model, testset, k, threshold) -> (rmse, precision, recall, f1)
# ---------------------------------------------------------------------------

class TestPrecisionRecallAtK:
    def test_returns_four_floats(self) -> None:
        preds = [_make_prediction("u1", "s1", r_ui=2.0, est=3.0)]
        model = _mock_model(preds)
        result = m.precision_recall_at_k(model, [("u1", "s1", 2.0)], k=1, threshold=1.5)
        assert isinstance(result, tuple) and len(result) == 4
        assert all(isinstance(v, float) for v in result)

    def test_precision_recall_f1_in_unit_interval(self) -> None:
        # Perfect scenario: est >= threshold and r_ui >= threshold for every prediction
        preds = [
            _make_prediction("u1", "s1", r_ui=2.0, est=3.0),
            _make_prediction("u1", "s2", r_ui=2.0, est=3.0),
            _make_prediction("u2", "s1", r_ui=2.0, est=3.0),
        ]
        model = _mock_model(preds)
        testset = [("u1", "s1", 2.0), ("u1", "s2", 2.0), ("u2", "s1", 2.0)]
        _, precision, recall, f1 = m.precision_recall_at_k(
            model, testset, k=5, threshold=1.5
        )
        assert 0.0 <= precision <= 1.0
        assert 0.0 <= recall    <= 1.0
        assert 0.0 <= f1        <= 1.0

    def test_rmse_is_non_negative(self) -> None:
        preds = [_make_prediction("u1", "s1", r_ui=2.0, est=3.0)]
        model = _mock_model(preds)
        rmse, _, _, _ = m.precision_recall_at_k(
            model, [("u1", "s1", 2.0)], k=1, threshold=1.5
        )
        assert rmse >= 0.0

    def test_perfect_predictions_yield_zero_rmse(self) -> None:
        # est == r_ui for every prediction -> RMSE must be exactly 0.0
        preds = [
            _make_prediction("u1", "s1", r_ui=3.0, est=3.0),
            _make_prediction("u2", "s2", r_ui=2.0, est=2.0),
        ]
        model = _mock_model(preds)
        testset = [("u1", "s1", 3.0), ("u2", "s2", 2.0)]
        rmse, _, _, _ = m.precision_recall_at_k(
            model, testset, k=5, threshold=1.5
        )
        assert rmse == pytest.approx(0.0)

    def test_raises_on_empty_testset(self) -> None:
        model = _mock_model([])
        with pytest.raises(ValueError):
            m.precision_recall_at_k(model, [], k=30, threshold=1.5)

    def test_f1_zero_when_no_relevant_items(self) -> None:
        # est < threshold for all predictions — precision and recall both 0 — F1 must be 0
        preds = [_make_prediction("u1", "s1", r_ui=1.0, est=1.0)]
        model = _mock_model(preds)
        _, _, _, f1 = m.precision_recall_at_k(
            model, [("u1", "s1", 1.0)], k=5, threshold=1.5
        )
        assert f1 == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ndcg_at_k
# Signature: (model, testset, k) -> float in [0, 1]
# ---------------------------------------------------------------------------

class TestNdcgAtK:
    def test_returns_float(self) -> None:
        preds = [_make_prediction("u1", "s1", r_ui=3.0, est=3.0)]
        model = _mock_model(preds)
        result = m.ndcg_at_k(model, [("u1", "s1", 3.0)], k=5)
        assert isinstance(result, float)

    def test_ndcg_bounded_in_unit_interval(self) -> None:
        preds = [
            _make_prediction("u1", "s1", r_ui=3.0, est=2.0),
            _make_prediction("u1", "s2", r_ui=1.0, est=3.0),
            _make_prediction("u2", "s1", r_ui=2.0, est=2.0),
        ]
        model = _mock_model(preds)
        testset = [("u1", "s1", 3.0), ("u1", "s2", 1.0), ("u2", "s1", 2.0)]
        score = m.ndcg_at_k(model, testset, k=5)
        assert 0.0 <= score <= 1.0

    def test_perfect_ranking_yields_one(self) -> None:
        # est ranks items in exact descending order of r_ui -> NDCG == 1.0
        preds = [
            _make_prediction("u1", "s1", r_ui=3.0, est=3.0),
            _make_prediction("u1", "s2", r_ui=2.0, est=2.0),
            _make_prediction("u1", "s3", r_ui=1.0, est=1.0),
        ]
        model = _mock_model(preds)
        testset = [("u1", "s1", 3.0), ("u1", "s2", 2.0), ("u1", "s3", 1.0)]
        score = m.ndcg_at_k(model, testset, k=3)
        assert score == pytest.approx(1.0)

    def test_raises_on_empty_testset(self) -> None:
        model = _mock_model([])
        with pytest.raises(ValueError):
            m.ndcg_at_k(model, [], k=30)