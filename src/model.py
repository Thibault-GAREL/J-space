"""Load the model the lens works on, one copy per worker.

On Kaggle each T4 gets its own full copy of Qwen3.5-4B, so the two GPUs fit two
prompts at the same time. Locally the smoke test uses the tiny model shipped with jlens.
"""

from __future__ import annotations

import math

import torch

from src.config import Config
from src.jlens.hf import from_hf
from src.jlens.hooks import ActivationRecorder
from src.jlens.tiny import TinyDecoder

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
FP16_SAFE_PEAK = 3.0e4  # fp16 tops out at 65504, keep a margin for the backward pass


def worker_devices(n_workers: int | None = None) -> list[torch.device]:
    """One device per worker: every GPU by default, or the CPU when there is none."""
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        return [torch.device("cpu")] * (n_workers or 1)
    count = n_workers or n_gpu
    return [torch.device(f"cuda:{i % n_gpu}") for i in range(count)]


def load_lens_model(cfg: Config, device: torch.device, dtype_name: str):
    """A jlens LensModel on `device`: the tiny decoder, or Qwen through the HF adapter."""
    if cfg.MODEL_ID == "tiny":
        model = TinyDecoder(n_layers=cfg.N_LAYERS, d_model=16, vocab_size=32, seed=0).to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_ID)
    errors = []
    # Qwen3.5 ships as a vision-language checkpoint. The text-only class is lighter,
    # the multimodal one is the fallback if this transformers version has no mapping.
    for auto in (AutoModelForCausalLM, AutoModelForImageTextToText):
        try:
            hf_model = auto.from_pretrained(
                cfg.MODEL_ID, dtype=DTYPES[dtype_name], device_map={"": str(device)}
            )
            break
        except ValueError as exc:
            errors.append(f"{auto.__name__}: {exc}")
    else:
        raise RuntimeError("no transformers class loads " + cfg.MODEL_ID + " | " + " | ".join(errors))

    lens_model = from_hf(hf_model, tokenizer)
    if lens_model.n_layers != cfg.N_LAYERS:
        raise ValueError(f"{cfg.MODEL_ID} has {lens_model.n_layers} layers, config says {cfg.N_LAYERS}")
    return lens_model


@torch.no_grad()
def residual_peak(lens_model, text: str, max_seq_len: int) -> float:
    """Largest absolute value in the residual stream on one prompt (inf if it overflowed)."""
    input_ids = lens_model.encode(text, max_length=max_seq_len)
    with ActivationRecorder(lens_model.layers, at=range(lens_model.n_layers)) as recorder:
        lens_model.forward(input_ids)
    peak = 0.0
    for activation in recorder.activations.values():
        value = activation.float().abs().max().item()
        if not math.isfinite(value):
            return float("inf")
        peak = max(peak, value)
    return peak


def fp16_is_safe(peak: float) -> bool:
    return peak < FP16_SAFE_PEAK


def model_signature(lens_model) -> str:
    return f"{type(lens_model).__name__}(n_layers={lens_model.n_layers}, d_model={lens_model.d_model})"
