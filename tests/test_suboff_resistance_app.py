"""Tests for :class:`tensorlbm.apps.suboff_resistance_app.SuboffResistanceApp`.

This tests the new "fourth category" application: direct simulation (not AI/ML).
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorlbm.apps.base import DataProduct, TrainingResult
from tensorlbm.apps.suboff_resistance_app import SuboffResistanceApp, SuboffResistanceConfig


@pytest.fixture
def app():
    return SuboffResistanceApp()


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def test_identity():
    app = SuboffResistanceApp()
    assert app.name == "suboff_resistance"
    assert app.family == "suboff_resistance"
    assert app.version == "1.0"


def test_is_aifour_s_application():
    from tensorlbm.apps.base import AI4SApplication

    assert issubclass(SuboffResistanceApp, AI4SApplication)


# ---------------------------------------------------------------------------
# produce_data
# ---------------------------------------------------------------------------


def test_produce_data_dict(app):
    cfg = {
        "hull_type": "bare_hull",
        "speed_knots": 5.92,
        "nx": 64,
        "ny": 64,
        "nz": 64,
    }
    product = app.produce_data(cfg)
    assert isinstance(product, DataProduct)
    assert product.field_name == "resistance"
    assert product.shape == (1,)
    assert product.dtype == "float64"
    assert product.units == "N"
    assert product.metadata["hull_type"] == "bare_hull"
    assert product.metadata["speed_knots"] == 5.92


def test_produce_data_config(app):
    cfg = SuboffResistanceConfig(hull_type="full", speed_knots=11.85)
    product = app.produce_data(cfg)
    assert isinstance(product, DataProduct)
    assert product.metadata["hull_type"] == "full"
    assert product.metadata["speed_knots"] == 11.85


# ---------------------------------------------------------------------------
# build_model / make_dataset / train (no-ops)
# ---------------------------------------------------------------------------


def test_build_model_is_noop(app):
    result = app.build_model({})
    assert result is None


def test_make_dataset_is_noop(app):
    result = app.make_dataset(None)
    assert result is None


def test_train_is_noop(app):
    result = app.train(None, None, {})
    assert isinstance(result, TrainingResult)
    assert result.model_path == ""
    assert result.metrics == {}


# ---------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------


def test_infer_returns_prediction(app):
    cfg = SuboffResistanceConfig(hull_type="bare_hull", speed_knots=5.92)
    prediction = app.infer(None, cfg)
    assert hasattr(prediction, "output")
    assert hasattr(prediction, "metadata")
    assert prediction.metadata["hull_type"] == "bare_hull"
    assert prediction.metadata["speed_knots"] == 5.92


def test_infer_with_dict(app):
    cfg = {"hull_type": "full", "speed_knots": 11.85}
    prediction = app.infer(None, cfg)
    assert prediction.metadata["hull_type"] == "full"
    assert prediction.metadata["speed_knots"] == 11.85


# ---------------------------------------------------------------------------
# run (full-stack)
# ---------------------------------------------------------------------------


def test_run_full_stack(app, tmp_path):
    db_path = tmp_path / "platform.db"
    produce_cfg = {
        "hull_type": "bare_hull",
        "speed_knots": 5.92,
        "nx": 64,
        "ny": 64,
        "nz": 64,
    }
    train_cfg = {}
    
    report = app.run(db_path, produce_cfg, train_cfg)
    
    assert report.name == "suboff_resistance"
    assert report.family == "suboff_resistance"
    assert report.data_asset_id == "suboff_resistance:resistance"
    assert report.dataset_asset_id == "suboff_resistance:dataset"
    assert report.job_id.startswith("job_")
    assert report.model_id > 0
    assert report.metrics == {}
