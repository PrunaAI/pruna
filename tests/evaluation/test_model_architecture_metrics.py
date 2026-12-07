from typing import Any

import pytest

from pruna import SmashConfig
from pruna.engine.pruna_model import PrunaModel
from pruna.evaluation.metrics.metric_model_architecture import TotalMACsMetric, TotalParamsMetric
from pruna.engine.utils import move_to_device

@pytest.mark.parametrize(
    "model_fixture, device",
    [
        pytest.param("shufflenet", "cpu", marks=pytest.mark.cpu),
        pytest.param("flux_tiny_random", "cuda", marks=pytest.mark.cuda),
    ],
    indirect=["model_fixture"],
)
def test_total_macs_metric(model_fixture: tuple[Any, SmashConfig], device: str) -> None:
    """Test the total MACs metric."""
    model, smash_config = model_fixture
    macs_metric = TotalMACsMetric(device=device)
    pruna_model = PrunaModel(model, smash_config=smash_config)
    move_to_device(pruna_model, device)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    macs_results = macs_metric.compute(pruna_model, test_dl)
    assert macs_results.result > 0
    assert macs_results.higher_is_better is TotalMACsMetric.higher_is_better
    assert macs_results.metric_units == TotalMACsMetric.metric_units


@pytest.mark.parametrize(
    "model_fixture, device",
    [
        pytest.param("noref_resnet_18", "cpu", marks=pytest.mark.cpu),
        pytest.param("flux_tiny_random", "cuda", marks=pytest.mark.cuda),
    ],
    indirect=["model_fixture"],
)
def test_total_params_metric(model_fixture: tuple[Any, SmashConfig], device: str) -> None:
    """Test the total parameters metric."""
    model, smash_config = model_fixture
    params_metric = TotalParamsMetric(device=device)
    pruna_model = PrunaModel(model, smash_config=smash_config)
    move_to_device(pruna_model, device)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    params_results = params_metric.compute(pruna_model, test_dl)
    assert params_results.result > 0
    assert params_results.higher_is_better is TotalParamsMetric.higher_is_better
    assert params_results.metric_units == TotalParamsMetric.metric_units
