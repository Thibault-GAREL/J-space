"""Step 1: average J_l over generic prompts, on every GPU at once.

The per-prompt Jacobian is jlens's estimator, with one change that keeps the fp16
backward finite on a T4 (a scaled cotangent, see `jacobian_for_prompt`). What this
file adds is the bookkeeping jlens.fit() does not have: several workers in parallel
(one per T4), a state that survives a Kaggle session ending, and the Neuronpedia stop
rule. The running sum is order independent, so two workers give the same lens as one.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from src.config import Config
from src.jlens.fitting import valid_position_mask
from src.jlens.hooks import ActivationRecorder
from src.jlens.lens import JacobianLens


def jacobian_for_prompt(
    model,
    prompt: str,
    source_layers: list[int],
    *,
    target_layer: int,
    dim_batch: int,
    max_seq_len: int,
    skip_first: int,
    cotangent_scale: float = 1.0,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """jlens's estimator (src/jlens/fitting.py), plus a scaled cotangent.

    Same forward on the prompt replicated `dim_batch` times, same one-hot cotangent at
    every valid target position, same mean over source positions. The only change:
    the cotangent is `cotangent_scale` instead of 1, and the rows are divided by it.
    The backward is linear in the cotangent, so with a power of two the result is the
    same J, while the fp16 intermediate values stay under the overflow limit.
    """
    d_model = model.d_model
    input_ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = input_ids.shape[1]
    position_mask = valid_position_mask(seq_len, skip_first=skip_first)
    n_valid = int(position_mask.sum())
    jacobians = {layer: torch.zeros(d_model, d_model, dtype=torch.float32) for layer in source_layers}
    n_passes = math.ceil(d_model / dim_batch)

    with (
        ActivationRecorder(model.layers, at=[*source_layers, target_layer], start_graph_at=min(source_layers)) as rec,
        torch.enable_grad(),
    ):
        model.forward(input_ids.expand(dim_batch, -1))
        target = rec.activations[target_layer]
        sources = [rec.activations[layer] for layer in source_layers]
        valid = position_mask.nonzero(as_tuple=True)[0].to(target.device)
        batch = torch.arange(dim_batch, device=target.device)
        cotangent = torch.zeros_like(target)

        for pass_idx, dim_start in enumerate(range(0, d_model, dim_batch)):
            n_dims = min(dim_batch, d_model - dim_start)
            cotangent.zero_()
            cotangent[batch[:n_dims, None], valid[None, :], dim_start + batch[:n_dims, None]] = cotangent_scale
            grads = torch.autograd.grad(
                outputs=target, inputs=sources, grad_outputs=cotangent, retain_graph=pass_idx < n_passes - 1
            )
            for layer, grad in zip(source_layers, grads, strict=True):
                rows = grad[:n_dims, valid.to(grad.device), :].float().mean(dim=1) / cotangent_scale
                jacobians[layer][dim_start : dim_start + n_dims, :] = rows.cpu()

    return jacobians, seq_len, n_valid


@dataclass
class FitState:
    """Running sum of the per-prompt Jacobians, and what is needed to resume it."""

    source_layers: list[int]
    target_layer: int
    d_model: int
    jacobian_sum: dict[int, torch.Tensor]
    n_done: int = 0
    done: set[int] = field(default_factory=set)  # prompt indices fitted or skipped
    skipped: list[int] = field(default_factory=list)
    rel_changes: list[float] = field(default_factory=list)

    @classmethod
    def empty(cls, cfg: Config, d_model: int) -> FitState:
        return cls(
            source_layers=list(cfg.SOURCE_LAYERS),
            target_layer=cfg.TARGET_LAYER,
            d_model=d_model,
            jacobian_sum={l: torch.zeros(d_model, d_model) for l in cfg.SOURCE_LAYERS},
        )

    def add(self, index: int, per_prompt: dict[int, torch.Tensor]) -> tuple[float, float]:
        """Adds one prompt. Returns jlens's two diagnostics, both max over layers:
        the relative shift of the running mean (falls like 1/n once settled) and the
        prompt's own Jacobian norm (flags heavy-tailed outliers)."""
        sqrt_d = math.sqrt(self.d_model)
        prompt_norm = max(per_prompt[l].norm().item() for l in self.source_layers) / sqrt_d
        rel_change = float("nan")
        if self.n_done > 0:
            rel_change = max(
                (
                    (per_prompt[l] - self.jacobian_sum[l] / self.n_done).norm()
                    / ((self.n_done + 1) * (self.jacobian_sum[l] / self.n_done).norm())
                ).item()
                for l in self.source_layers
            )
            self.rel_changes.append(rel_change)
        for layer in self.source_layers:
            self.jacobian_sum[layer] += per_prompt[layer]
        self.n_done += 1
        self.done.add(index)
        return rel_change, prompt_norm

    def skip(self, index: int) -> None:
        self.done.add(index)
        self.skipped.append(index)

    def window_mean(self, cfg: Config) -> float:
        window = self.rel_changes[-cfg.STOP_WINDOW :]
        return sum(window) / len(window) if window else float("nan")

    def converged(self, cfg: Config) -> bool:
        """The Neuronpedia rule: enough prompts, and the running mean has stopped moving."""
        if self.n_done < cfg.MIN_PROMPTS or len(self.rel_changes) < cfg.STOP_WINDOW:
            return False
        return self.window_mean(cfg) < cfg.STOP_AT_DELTA

    def lens(self) -> JacobianLens:
        if self.n_done == 0:
            raise ValueError("no prompt fitted yet")
        mean = {l: self.jacobian_sum[l] / self.n_done for l in self.source_layers}
        return JacobianLens(jacobians=mean, n_prompts=self.n_done, d_model=self.d_model)

    # --- checkpoint ------------------------------------------------------------

    def to_checkpoint(self, signature: dict) -> dict:
        return {
            "signature": signature,
            "source_layers": self.source_layers,
            "target_layer": self.target_layer,
            "d_model": self.d_model,
            "jacobian_sum": self.jacobian_sum,
            "n_done": self.n_done,
            "done": sorted(self.done),
            "skipped": self.skipped,
            "rel_changes": self.rel_changes,
            "step": self.n_done,  # read by KaggleSession's log lines
        }

    @classmethod
    def from_checkpoint(cls, ckpt: dict, signature: dict) -> FitState:
        if ckpt.get("signature") != signature:
            raise ValueError(
                f"checkpoint fitted with {ckpt.get('signature')}, current run is {signature}. "
                "Start without --resume to discard it."
            )
        return cls(
            source_layers=list(ckpt["source_layers"]),
            target_layer=ckpt["target_layer"],
            d_model=ckpt["d_model"],
            jacobian_sum=ckpt["jacobian_sum"],
            n_done=ckpt["n_done"],
            done=set(ckpt["done"]),
            skipped=list(ckpt["skipped"]),
            rel_changes=list(ckpt["rel_changes"]),
        )


def signature(cfg: Config) -> dict:
    """What must not change between a checkpoint and the run that resumes it."""
    return {
        "model": cfg.MODEL_ID,
        "source_layers": list(cfg.SOURCE_LAYERS),
        "target_layer": cfg.TARGET_LAYER,
        "max_seq_len": cfg.MAX_SEQ_LEN,
        "skip_first": cfg.SKIP_FIRST,
        "dataset": f"{cfg.DATASET_REPO}/{cfg.DATASET_FILE}",
    }


OUT_OF_MEMORY = "out of memory"


def all_finite(per_prompt: dict[int, torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(J).all()) for J in per_prompt.values())


class ParallelFitter:
    """Runs one prompt per worker at the same time, each worker on its own model copy.

    PyTorch releases the GIL inside CUDA kernels, so plain threads keep both T4 busy.
    """

    def __init__(self, cfg: Config, models: list) -> None:
        self.cfg = cfg
        self.models = models
        self.pool = ThreadPoolExecutor(max_workers=len(models), thread_name_prefix="fit")

    def _one(self, model, prompt: str) -> tuple[dict[int, torch.Tensor] | None, float, str]:
        start = time.perf_counter()
        try:
            per_prompt, _seq_len, _n_valid = jacobian_for_prompt(
                model,
                prompt,
                self.cfg.SOURCE_LAYERS,
                target_layer=self.cfg.TARGET_LAYER,
                dim_batch=self.cfg.DIM_BATCH,
                max_seq_len=self.cfg.MAX_SEQ_LEN,
                skip_first=self.cfg.SKIP_FIRST,
                cotangent_scale=self.cfg.COTANGENT_SCALE,
            )
        except ValueError as exc:  # prompt too short, jlens skips it the same way
            return None, time.perf_counter() - start, str(exc)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            # The prompt is replicated DIM_BATCH times and the graph is kept for every
            # backward pass. The caller halves DIM_BATCH and retries, the J is the same.
            # cuBLAS reports the same shortage as a RuntimeError (CUBLAS_STATUS_ALLOC_FAILED).
            message = str(exc)
            if not isinstance(exc, torch.OutOfMemoryError) and "ALLOC_FAILED" not in message and "out of memory" not in message:
                raise
            device = model.input_device
            if device.type == "cuda":
                with torch.cuda.device(device):  # this worker's GPU, not the thread default
                    torch.cuda.empty_cache()
            return None, time.perf_counter() - start, OUT_OF_MEMORY
        if not all_finite(per_prompt):
            return None, time.perf_counter() - start, "non finite Jacobian (fp16 overflow?)"
        return per_prompt, time.perf_counter() - start, ""

    def round(self, prompts: list[str], indices: list[int]) -> list[tuple[int, dict | None, float, str]]:
        """Fits len(indices) prompts, one per worker, and returns them in order."""
        futures = [
            self.pool.submit(self._one, model, prompts[i])
            for model, i in zip(self.models, indices, strict=False)
        ]
        return [(i, *future.result()) for i, future in zip(indices, futures, strict=False)]

    def close(self) -> None:
        self.pool.shutdown(wait=True)
