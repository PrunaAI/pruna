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

import time
from typing import Any, Dict, Mapping, cast

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from pruna.engine.pruna_model import PrunaModel
from pruna.engine.utils import (
    device_to_string,
    get_device,
    get_device_map,
    move_to_device,
    set_to_best_available_device,
    split_device,
)
from pruna.evaluation.metrics.metric_base import BaseMetric
from pruna.evaluation.metrics.registry import MetricRegistry
from pruna.evaluation.metrics.result import MetricResult
from pruna.logging.logger import pruna_logger

LATENCY = "latency"
THROUGHPUT = "throughput"
TOTAL_TIME = "total_time"


class InferenceTimeStats(BaseMetric):
    """
    Internal metric for shared inference time computation.

    This class is not intended for direct use by end users. Instead, it serves as a shared internal utility
    to compute timing-related statistics (latency, throughput, and total inference time) used by its
    specialized child metrics: `LatencyMetric`, `ThroughputMetric`, and `TotalTimeMetric`.

    The metric performs warmup and timed inference iterations to calculate:
    1. Total Time: Total execution time across all timed iterations (in milliseconds)
    2. Latency: Average processing time per batch (in milliseconds)
    3. Throughput: Number of samples processed per millisecond

    These values are returned as raw results for consumption by child metrics, which expose them through
    a standardized `MetricResult` interface.

    Parameters
    ----------
    n_iterations : int, default=100
        The number of batches to evaluate the model.
    n_warmup_iterations : int, default=10
        The number of warmup batches to evaluate the model.
    device : str | torch.device | None, optional
        The device to be used, e.g., 'cuda' or 'cpu'. Default is None.
        If None, the best available device will be used.
    timing_type : str, default="sync"
        The type of timing to use.
    """

    runs_on: list[str] = ["accelerate", "cuda", "cpu"]

    def __init__(
        self,
        n_iterations: int = 100,
        n_warmup_iterations: int = 10,
        device: str | torch.device | None = None,
        timing_type: str = "sync",
    ) -> None:
        self.n_iterations = n_iterations
        self.n_warmup_iterations = n_warmup_iterations
        self.device = set_to_best_available_device(device)
        self.timing_type = timing_type

    def _measure(self, model: PrunaModel, dataloader: DataLoader, iterations: int, measure_fn) -> None:
        """Perform iterations and apply the measure function.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        dataloader : DataLoader
            The dataloader to evaluate the model on.
        iterations : int
            The number of iterations to run inference.
        measure_fn : Callable
            The function to apply to each batch.
        """
        c = 0
        while c < iterations:
            for batch in dataloader:
                batch = model.inference_handler.move_inputs_to_device(batch, get_device(model))
                x = model.inference_handler.prepare_inputs(batch)
                measure_fn(model, x)
                c += 1
                if c >= iterations:
                    break

    @staticmethod
    def _count_samples(x: Any, default: int) -> int:
        """
        Count the samples in a prepared model input.

        Parameters
        ----------
        x : Any
            The prepared input: a tensor, a list of samples, a dictionary of those, or None.
        default : int
            The count to use if it cannot be read from the input, e.g. for unconditional models.

        Returns
        -------
        int
            The number of samples in the input.
        """
        if isinstance(x, Mapping):  # also covers transformers BatchEncoding
            keys = [key for key in ("prompt", "input_ids") if key in x]
            candidates = [x[key] for key in keys or x]
        else:
            candidates = [x]
        for value in candidates:
            if isinstance(value, torch.Tensor) and value.ndim > 0:
                return value.shape[0]
            if isinstance(value, (list, tuple)):
                return len(value)
        return default

    def sync_all_cuda_devices(self, model: PrunaModel):
        """
        Synchronize all devices.

        Force the host to wait until all CUDA work already enqueued on the target device(s) is done.
        This is crucial for accurate timing; without a sync, it would measure only how
        fast kernels were queued, not how long they actually took to execute.

        Parameters
        ----------
        model : PrunaModel
            The model to get the device map from.
        """
        device_type, device_idx = split_device(device_to_string(self.device))
        if device_type == "cuda":
            torch.cuda.synchronize(device_idx)  # block until all work on this GPU is done
        elif device_type == "accelerate":
            device_map = get_device_map(model)
            for device in device_map.values():  # iterate over all devices
                torch.cuda.synchronize(device)
        else:
            raise ValueError(f"Device {self.device} not supported for sync timing.")

    def _time_inference(self, model: PrunaModel, x: Any) -> float:
        """
        Time a single inference and return the elapsed time in milliseconds.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        x : Any
            The input to the model.

        Returns
        -------
        float
            The elapsed time in milliseconds.
        """
        if self.timing_type == "async" or self.device == "cpu":
            startevent_time = time.perf_counter()
            _ = model.run_inference(x)
            endevent_time = time.perf_counter()
            return (endevent_time - startevent_time) * 1000  # in ms
        elif self.timing_type == "sync":
            self.sync_all_cuda_devices(model)
            t0 = time.perf_counter()
            _ = model.run_inference(x)
            self.sync_all_cuda_devices(model)
            return (time.perf_counter() - t0) * 1_000  # ms
        else:
            raise ValueError(f"Timing type {self.timing_type} not supported.")

    @torch.no_grad()
    def compute(self, model: PrunaModel, dataloader: DataLoader) -> Dict[str, Any] | MetricResult:
        """
        Compute the inference time for model inference.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        dataloader : DataLoader
            The dataloader to evaluate the model on.

        Returns
        -------
        Dict[str, Any] | MetricResult
            The inference time for model inference.
        """
        if self.timing_type == "async" and self.device == "cpu":
            pruna_logger.warning("Async timing is not supported on CPU. Using sync timing instead.")

        model.set_to_eval()
        move_to_device(model, self.device)

        # Warmup
        self._measure(
            model,
            dataloader,
            self.n_warmup_iterations,
            lambda m, x: (
                m(**x, **m.inference_handler.model_args)  # x is a dict
                if isinstance(x, dict)
                else m(x, **m.inference_handler.model_args)  # x is tensor/list
            ),
        )

        # Measurement
        list_elapsed_times = []
        list_sample_counts = []
        self.batch_size = cast(int, dataloader.batch_size)
        with tqdm(total=self.n_iterations, desc="Measuring inference time", unit="iter") as pbar:
            def measure_with_progress(m, x):
                list_elapsed_times.append(self._time_inference(m, x))
                # count the actual samples: the last batch of a dataloader can be smaller than batch_size
                list_sample_counts.append(self._count_samples(x, self.batch_size))
                pbar.update(1)
            self._measure(model, dataloader, self.n_iterations, measure_with_progress)

        total_elapsed_time = sum(list_elapsed_times)

        raw_results = {
            TOTAL_TIME: total_elapsed_time,
            LATENCY: total_elapsed_time / self.n_iterations,
            THROUGHPUT: sum(list_sample_counts) / total_elapsed_time,
        }

        return cast(Dict[str, Any], raw_results)


@MetricRegistry.register(LATENCY)
class LatencyMetric(InferenceTimeStats):
    """
    View over InferenceTimeStats with latency as primary metric.

    Parameters
    ----------
    n_iterations : int, default=100
        The number of batches to evaluate the model.
    n_warmup_iterations : int, default=10
        The number of warmup batches to evaluate the model.
    device : str | torch.device | None, optional
        The device to be used, e.g., 'cuda' or 'cpu'. Default is None.
        If None, the best available device will be used.
    timing_type : str, default="sync"
        The type of timing to use.
    """

    higher_is_better: bool = False
    metric_name: str = LATENCY
    metric_units: str = "ms/num_iterations"

    def compute(self, model: PrunaModel, dataloader: DataLoader) -> MetricResult:
        """
        Compute the latency for model inference.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        dataloader : DataLoader
            The dataloader to evaluate the model on.

        Returns
        -------
        MetricResult
            The latency for model inference.
        """
        # Note: This runs separate inference if called directly.
        # Use EvaluationAgent to share computation across time metrics.
        raw_results = super().compute(model, dataloader)
        result = cast(Dict[str, Any], raw_results)[self.metric_name]
        return MetricResult(self.metric_name, self.__dict__.copy(), result)


@MetricRegistry.register(THROUGHPUT)
class ThroughputMetric(InferenceTimeStats):
    """
    View over InferenceTimeStats with throughput as primary metric.

    Parameters
    ----------
    n_iterations : int, default=100
        The number of batches to evaluate the model.
    n_warmup_iterations : int, default=10
        The number of warmup batches to evaluate the model.
    device : str | torch.device | None, optional
        The device to be used, e.g., 'cuda' or 'cpu'. Default is None.
        If None, the best available device will be used.
    timing_type : str, default="sync"
        The type of timing to use.
    """

    higher_is_better: bool = True
    metric_units: str = "num_iterations/ms"
    metric_name: str = THROUGHPUT

    def compute(self, model: PrunaModel, dataloader: DataLoader) -> MetricResult:
        """
        Compute the throughput for model inference.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        dataloader : DataLoader
            The dataloader to evaluate the model on.

        Returns
        -------
        MetricResult
            The throughput for model inference.
        """
        # Note: This runs separate inference if called directly.
        # Use EvaluationAgent to share computation across time metrics.
        raw_results = super().compute(model, dataloader)
        result = cast(Dict[str, Any], raw_results)[self.metric_name]
        return MetricResult(self.metric_name, self.__dict__.copy(), result)


@MetricRegistry.register(TOTAL_TIME)
class TotalTimeMetric(InferenceTimeStats):
    """
    View over InferenceTimeStats with elapsed time as primary metric.

    Parameters
    ----------
    n_iterations : int, default=100
        The number of batches to evaluate the model.
    n_warmup_iterations : int, default=10
        The number of warmup batches to evaluate the model.
    device : str | torch.device | None, optional
        The device to be used, e.g., 'cuda' or 'cpu'. Default is None.
        If None, the best available device will be used.
    timing_type : str, default="sync"
        The type of timing to use.
    """

    higher_is_better: bool = False
    metric_units: str = "ms"
    metric_name: str = TOTAL_TIME

    def compute(self, model: PrunaModel, dataloader: DataLoader) -> MetricResult:
        """
        Compute the total time for model inference.

        Parameters
        ----------
        model : PrunaModel
            The model to evaluate.
        dataloader : DataLoader
            The dataloader to evaluate the model on.

        Returns
        -------
        MetricResult
            The total time for model inference.
        """
        # Note: This runs separate inference if called directly.
        # Use EvaluationAgent to share computation across time metrics.
        raw_results = super().compute(model, dataloader)
        result = cast(Dict[str, Any], raw_results)[self.metric_name]
        return MetricResult(self.metric_name, self.__dict__.copy(), result)
