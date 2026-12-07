from typing import Any

import pytest
import torch

from ..common import construct_device_map_manually
from pruna import SmashConfig
from pruna.engine.pruna_model import PrunaModel
from pruna.engine.utils import move_to_device, get_device, get_device_map
from pruna.evaluation.metrics.metric_elapsed_time import LatencyMetric, ThroughputMetric, TotalTimeMetric, LATENCY, THROUGHPUT, TOTAL_TIME
from pruna.evaluation.evaluation_agent import EvaluationAgent

@pytest.mark.parametrize(
    "model_fixture, device",
    [
        pytest.param("flux_tiny_random", "cuda", marks=pytest.mark.cuda),
        pytest.param("shufflenet", "cpu", marks=pytest.mark.cpu),
    ],
    indirect=["model_fixture"],
)
def test_latency_metric(model_fixture: tuple[Any, SmashConfig], device: str) -> None:
    """Test the latency metric."""
    model, smash_config = model_fixture
    metric = LatencyMetric(n_iterations=5, n_warmup_iterations=5, device=device)
    pruna_model = PrunaModel(model, smash_config=smash_config)
    move_to_device(pruna_model, device)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    results = metric.compute(pruna_model, test_dl)
    assert results.result > 0  # Assuming latency should be positive
    assert results.higher_is_better is False
    assert results.metric_units == "ms/num_iterations"


@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs ≥2 GPUs to build a split model")
@pytest.mark.parametrize(
    "model_fixture",
    [
        "sd_tiny_random",
    ],
    indirect=["model_fixture"],
)
def test_latency_metric_distributed(model_fixture: tuple[Any, SmashConfig]):
    """Test the latency metric."""
    model, smash_config = model_fixture
    device_map = construct_device_map_manually(model)
    move_to_device(model, "accelerate", device_map=device_map)

    metric = LatencyMetric(n_iterations=5, n_warmup_iterations=5, device="accelerate")
    pruna_model = PrunaModel(model, smash_config=smash_config)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    results = metric.compute(pruna_model, test_dl)

    assert get_device(model) == "accelerate"
    assert get_device_map(model) == device_map
    assert results.result > 0  # Assuming latency should be positive

@pytest.mark.multi_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs ≥2 GPUs to build a split model")
@pytest.mark.parametrize(
    "model_fixture",
    [
        "sd_tiny_random",
    ],
    indirect=["model_fixture"],
)
def test_latency_metric_distributed_agent(model_fixture: tuple[Any, SmashConfig]):
    """Test the latency metric."""
    model, smash_config = model_fixture
    device_map = construct_device_map_manually(model)
    move_to_device(model, "accelerate", device_map=device_map)

    request = [LATENCY]

    eval_agent = EvaluationAgent(request=request, datamodule=smash_config.data, device="accelerate")
    eval_agent.task.metrics[0].n_iterations = 5
    eval_agent.task.metrics[0].n_warmup_iterations = 5
    results =eval_agent.evaluate(model)

    assert get_device(model) == "accelerate"
    assert get_device_map(model) == device_map
    assert results[0].result > 0

@pytest.mark.parametrize(
    "model_fixture, device",
    [
        pytest.param("flux_tiny_random", "cuda", marks=pytest.mark.cuda),
        pytest.param("resnet_18", "cpu", marks=pytest.mark.cpu),
    ],
    indirect=["model_fixture"],
)
def test_throughput_metric(model_fixture: tuple[Any, SmashConfig], device: str) -> None:
    """Test the throughput metric."""
    model, smash_config = model_fixture
    metric = ThroughputMetric(n_iterations=5, n_warmup_iterations=5, device=device)
    pruna_model = PrunaModel(model, smash_config=smash_config)
    move_to_device(pruna_model, device)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    results = metric.compute(pruna_model, test_dl)
    assert results.result > 0  # Assuming throughput should be positive
    assert results.higher_is_better is True
    assert results.metric_units == "num_iterations/ms"

@pytest.mark.parametrize(
    "model_fixture, device",
    [
        pytest.param("flux_tiny_random", "cuda", marks=pytest.mark.cuda),
        pytest.param("resnet_18", "cpu", marks=pytest.mark.cpu),
    ],
    indirect=["model_fixture"],
)
def test_total_time_metric(model_fixture: tuple[Any, SmashConfig], device: str) -> None:
    """Test the total time metric."""
    model, smash_config = model_fixture
    metric = TotalTimeMetric(n_iterations=5, n_warmup_iterations=5, device=device)
    pruna_model = PrunaModel(model, smash_config=smash_config)
    move_to_device(pruna_model, device)
    test_dl = smash_config.test_dataloader()
    assert test_dl is not None
    results = metric.compute(pruna_model, test_dl)
    assert results.result > 0  # Assuming total time should be positive
    assert results.higher_is_better is False
    assert results.metric_units == "ms"


@pytest.mark.cpu
@pytest.mark.parametrize("model_fixture", ["resnet_18"], indirect=["model_fixture"])
def test_time_metrics_agent_result_metadata(model_fixture: tuple[Any, SmashConfig]) -> None:
    """Test that time metrics sharing inference through the agent keep their own metadata."""
    model, smash_config = model_fixture
    eval_agent = EvaluationAgent(
        request=[LATENCY, THROUGHPUT, TOTAL_TIME], datamodule=smash_config.data, device="cpu"
    )
    for metric in eval_agent.task.metrics:
        metric.n_iterations = 2
        metric.n_warmup_iterations = 1
    results = {result.name: result for result in eval_agent.evaluate(model)}

    for metric_cls in (LatencyMetric, ThroughputMetric, TotalTimeMetric):
        result = results[metric_cls.metric_name]
        assert result.higher_is_better is metric_cls.higher_is_better
        assert result.metric_units == metric_cls.metric_units
