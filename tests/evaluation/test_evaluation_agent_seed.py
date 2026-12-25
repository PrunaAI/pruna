"""Tests that an evaluation pass does not depend on earlier calls of the model."""

from __future__ import annotations

from typing import Any

import pytest
from datasets import Dataset

from pruna.config.smash_config import SmashConfig
from pruna.data.collate import prompt_collate
from pruna.data.pruna_datamodule import PrunaDataModule
from pruna.engine.pruna_model import PrunaModel
from pruna.evaluation.evaluation_agent import EvaluationAgent
from pruna.evaluation.metrics.metric_mse import MSE
from pruna.evaluation.task import Task


@pytest.mark.cpu
@pytest.mark.parametrize("model_fixture", ["sd_tiny_random"], indirect=True)
def test_pairwise_mse_of_a_model_against_itself_is_zero(model_fixture: tuple[Any, SmashConfig]) -> None:
    """Evaluate one diffusers model twice with one agent: the pairwise MSE against its own outputs must be 0."""
    model, smash_config = model_fixture
    smash_config.device = "cpu"
    pruna_model = PrunaModel(model, smash_config=smash_config)
    pruna_model.inference_handler.model_args.update({"num_inference_steps": 2, "height": 64, "width": 64})

    prompts = Dataset.from_dict({"text": ["a red apple", "a blue car", "a green tree", "a white cat"]})
    datamodule = PrunaDataModule(prompts, prompts, prompts, prompt_collate, dataloader_args={"batch_size": 2})
    agent = EvaluationAgent(Task([MSE(call_type="pairwise", device="cpu")], datamodule=datamodule, device="cpu"))

    agent.evaluate(pruna_model)  # the first pass fills the cache
    pruna_model.run_inference((["one more call between the two passes"], None))
    (result,) = agent.evaluate(pruna_model)

    assert result.result == 0.0
