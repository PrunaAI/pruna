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
    ``reset_generator`` restores it to its initial RNG state, so every evaluation pass draws the same noise.
    The first element of the batch is passed as input to the model.
    The generated outputs are expected to have .images attribute.

    Parameters
    ----------
    call_signature : inspect.Signature
        The signature of the call to the model.
    model_args : Dict[str, Any]
        The arguments to pass to the model.
    """

    def __init__(self, call_signature: inspect.Signature, model_args: Optional[Dict[str, Any]] = None) -> None:
        default_args: Dict[str, Any] = {"generator": torch.Generator("cpu").manual_seed(42)}
        self.call_signature = call_signature
        if model_args:
            default_args.update(model_args)
        self.model_args = default_args
        self._generator_ref: Any = None
        self._generator_state: Any = None
        self._save_generator_state(self.model_args.get("generator"))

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

    def _save_generator_state(self, generator: Any) -> None:
        """Save the initial RNG state of a generator or sequence of generators."""
        if isinstance(generator, torch.Generator):
            self._generator_ref = generator
            self._generator_state = generator.get_state().clone()
        elif isinstance(generator, (list, tuple)) and all(isinstance(g, torch.Generator) for g in generator):
            self._generator_ref = tuple(generator)
            self._generator_state = [g.get_state().clone() for g in generator]
        else:
            self._generator_ref = None
            self._generator_state = None

    def reset_generator(self) -> None:
        """
        Restore the handler's generator to its initial RNG state.

        Every call draws noise from the same generator, so without a reset the noise of a pass depends on how
        often the model ran before. If ``model_args["generator"]`` was replaced with a new generator after
        initialization, its current state is saved as the new baseline to restore on subsequent passes.
        """
        generator = self.model_args.get("generator")
        if isinstance(generator, torch.Generator):
            if generator is self._generator_ref and isinstance(self._generator_state, torch.Tensor):
                generator.set_state(self._generator_state.clone())
            else:
                self._save_generator_state(generator)
        elif isinstance(generator, (list, tuple)) and all(isinstance(g, torch.Generator) for g in generator):
            if (
                isinstance(self._generator_ref, tuple)
                and len(generator) == len(self._generator_ref)
                and all(g is ref for g, ref in zip(generator, self._generator_ref))
                and isinstance(self._generator_state, list)
            ):
                for g, state in zip(generator, self._generator_state):
                    g.set_state(state.clone())
            else:
                self._save_generator_state(generator)

    def log_model_info(self) -> None:
        """Log information about the inference handler."""
        pruna_logger.info(
            "Detected diffusers model. Using DiffuserHandler with fixed seed.\n"
            "- The first element of the batch is passed as input.\n"
            "- The generated outputs are expected to have .images attribute."
        )
