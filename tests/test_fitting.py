"""The parallel fit must give exactly the lens jlens.fit() gives, on the tiny model."""

from __future__ import annotations

import torch

from src.config import smoke_config
from src.fitting import FitState, ParallelFitter, signature
from src.jlens.fitting import fit
from src.model import load_lens_model
from src.prompts import smoke_prompts


def _parallel_fit(cfg, n_workers: int) -> FitState:
    models = [load_lens_model(cfg, torch.device("cpu"), "float32") for _ in range(n_workers)]
    prompts = smoke_prompts(cfg)
    state = FitState.empty(cfg, models[0].d_model)
    fitter = ParallelFitter(cfg, models)
    for start in range(0, len(prompts), n_workers):
        for index, per_prompt, _seconds, _reason in fitter.round(prompts, list(range(start, start + n_workers))):
            state.add(index, per_prompt)
    fitter.close()
    return state


def test_parallel_matches_jlens_fit() -> None:
    cfg = smoke_config()
    cfg.MAX_PROMPTS = 6
    reference = fit(
        load_lens_model(cfg, torch.device("cpu"), "float32"),
        smoke_prompts(cfg),
        source_layers=cfg.SOURCE_LAYERS,
        target_layer=cfg.TARGET_LAYER,
        dim_batch=cfg.DIM_BATCH,
        max_seq_len=cfg.MAX_SEQ_LEN,
        skip_first=cfg.SKIP_FIRST,
    )
    ours = _parallel_fit(cfg, n_workers=2).lens()
    assert ours.n_prompts == reference.n_prompts == 6
    for layer in cfg.SOURCE_LAYERS:
        torch.testing.assert_close(ours.jacobians[layer], reference.jacobians[layer], rtol=1e-5, atol=1e-6)


def test_checkpoint_roundtrip() -> None:
    cfg = smoke_config()
    cfg.MAX_PROMPTS = 4
    state = _parallel_fit(cfg, n_workers=2)
    restored = FitState.from_checkpoint(state.to_checkpoint(signature(cfg)), signature(cfg))
    assert restored.n_done == state.n_done and restored.done == state.done
    for layer in cfg.SOURCE_LAYERS:
        assert torch.equal(restored.jacobian_sum[layer], state.jacobian_sum[layer])
