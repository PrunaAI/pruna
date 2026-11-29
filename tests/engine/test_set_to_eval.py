from unittest.mock import patch

import pytest
import torch

from pruna.engine.utils import set_to_eval
from pruna.logging.logger import pruna_logger


class Llama:
    """Stand-in for llama_cpp.Llama, whose eval(tokens) runs the model on tokens."""

    def __init__(self) -> None:
        self.eval_calls: list = []

    def eval(self, tokens: list[int]) -> None:
        """Record the tokens instead of running a model."""
        self.eval_calls.append(tokens)


Llama.__module__ = "llama_cpp.llama"


@pytest.mark.cpu
def test_set_to_eval_skips_llama_cpp_model() -> None:
    """Test that set_to_eval neither calls Llama.eval nor logs a warning for a llama.cpp model."""
    model = Llama()
    with patch.object(pruna_logger, "warning") as warning:
        set_to_eval(model)
    warning.assert_not_called()
    assert model.eval_calls == []


@pytest.mark.cpu
def test_set_to_eval_sets_torch_module_to_eval() -> None:
    """Test that set_to_eval still switches a torch module to evaluation mode."""
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
    model.train()
    set_to_eval(model)
    assert not any(module.training for module in model.modules())
