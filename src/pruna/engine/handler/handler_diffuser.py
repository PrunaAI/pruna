# Copyright 2025 - Pruna AI GmbH. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Tuple

import torch
from torchvision import transforms

from pruna.engine.handler.handler_inference import InferenceHandler
from pruna.logging.logger import pruna_logger


class DiffuserHandler(InferenceHandler):
    """
    Handle inference arguments, inputs and outputs for diffusers models.

    A generator with a fixed seed (42) is passed as an argument to the model for reproducibility.
    ``reset_seed`` puts it back to that seed, so every evaluation pass draws the same noise.
    The first element of the batch is passed as input to the model.
    The generated outputs are expected to have .images attribute.

    Parameters
    ----------
    call_signature : inspect.Signature
        The signature of the call to the model.
    model_args : Dict[str, Any]
        The arguments to pass to the model.
    """

    seed: int = 42

    def __init__(self, call_signature: inspect.Signature, model_args: Optional[Dict[str, Any]] = None) -> None:
        self.generator = torch.Generator("cpu").manual_seed(self.seed)
        default_args: Dict[str, Any] = {"generator": self.generator}
        self.call_signature = call_signature
        if model_args:
            default_args.update(model_args)
        self.model_args = default_args

    def prepare_inputs(
        self, batch: Tuple[List[str] | torch.Tensor | dict[str, Any], ...]
    ) -> Any:
        """
        Prepare the inputs for the model.

        The batch's first element is considered the model input.
        1. The native pruna data format for generation is a tuple with the first element being a list with the prompts.
        Check ``pruna/src/pruna/data/collate.py`` for more details.
        2. To provide additional arguments to the model (e.g., negative prompts), \
        construct the first element as a dictionary (e.g., ``{"prompt": [...], "negative_prompt": [...]}``).

        Parameters
        ----------
        batch : Tuple[List[str] | torch.Tensor | dict[str, Any], ...]
            The batch to prepare the inputs for.

        Returns
        -------
        Any
            The prepared inputs.
        """
        if "prompt" in self.call_signature.parameters:
            x, _ = batch
            return x if isinstance(x, dict) else {"prompt": x}
        elif "args" in self.call_signature.parameters:
            x, _ = batch
            return x
        else:  # Unconditional generation models
            return None

    def process_output(self, output: Any) -> torch.Tensor:
        """
        Handle the output of the model.

        Parameters
        ----------
        output : Any
            The output to process.

        Returns
        -------
        torch.Tensor
            The processed images.
        """
        generated = output.images
        return torch.stack([transforms.PILToTensor()(g) for g in generated])

    def reset_seed(self) -> None:
        """
        Put the handler's generator back to its seed.

        Every call draws noise from the same generator, so without a reset the noise of a pass depends on how
        often the model ran before. A generator the user put into ``model_args`` is left alone.
        """
        if self.model_args.get("generator") is self.generator:
            self.generator.manual_seed(self.seed)

    def log_model_info(self) -> None:
        """Log information about the inference handler."""
        pruna_logger.info(
            "Detected diffusers model. Using DiffuserHandler with fixed seed.\n"
            "- The first element of the batch is passed as input.\n"
            "- The generated outputs are expected to have .images attribute."
        )
