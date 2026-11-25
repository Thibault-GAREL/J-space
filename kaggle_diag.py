"""GPU diagnostic on Kaggle, after the fp16 backward of the 4B came out non finite.

    python kaggle_tools.py push --hours 0.5 --entry kaggle_diag.py

Answers four questions in one short session, without fitting anything:
1. which output dims of prompt 1 give a non finite fp16 backward, and from which
   layer, module and position it starts
2. whether a scaled cotangent, or bf16, keeps those dims finite
3. seconds per backward pass and peak memory, fp16 against bf16
4. whether one forward plus batched cotangents (is_grads_batched) gives the same rows
   as jlens's replicated forward, for much less memory
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import math
import time
import traceback

import torch

from src.config import Config
from src.jlens.fitting import valid_position_mask
from src.jlens.hooks import ActivationRecorder
from src.kaggle_session import KaggleSession
from src.model import load_lens_model
from src.prompts import wikitext_prompts
from src.run_logger import RunLogger

CFG = Config()
D_MODEL = 2560  # hidden size of Qwen3.5-4B


def build_graph(model, input_ids, replicate: int):
    """One forward with the graph kept from the lowest source layer."""
    recorder = ActivationRecorder(
        model.layers, at=[*CFG.SOURCE_LAYERS, CFG.TARGET_LAYER], start_graph_at=min(CFG.SOURCE_LAYERS)
    )
    with recorder, torch.enable_grad():
        model.forward(input_ids.expand(replicate, -1))
    target = recorder.activations[CFG.TARGET_LAYER]
    sources = [recorder.activations[l] for l in CFG.SOURCE_LAYERS]
    return target, sources


def cotangent_for(target, valid, dims: list[int], scale: float = 1.0):
    cot = torch.zeros_like(target)
    for b, dim in enumerate(dims):
        cot[b, valid, dim] = scale
    return cot


def finite_report(grads) -> tuple[bool, list[int]]:
    bad_layers = [CFG.SOURCE_LAYERS[i] for i, g in enumerate(grads) if not bool(torch.isfinite(g).all())]
    return not bad_layers, bad_layers


def free_cuda() -> None:
    torch.cuda.empty_cache()


def scan(run, model, input_ids, valid, label: str, ks, max_passes: int, dim_batch: int = 2) -> list[int]:
    """Backward passes over the output dims, returns the passes whose rows are not finite."""
    torch.cuda.reset_peak_memory_stats(model.input_device)
    target, sources = build_graph(model, input_ids, dim_batch)
    times: list[float] = []
    bad_passes: list[int] = []
    bad_layers_seen: set[int] = set()
    for p in range(min(max_passes, math.ceil(D_MODEL / dim_batch))):
        ks.tick()
        if ks.time_up():
            break
        dims = list(range(p * dim_batch, (p + 1) * dim_batch))
        start = time.time()
        grads = torch.autograd.grad(
            target, sources, grad_outputs=cotangent_for(target, valid, dims), retain_graph=True
        )
        torch.cuda.synchronize(model.input_device)
        times.append(time.time() - start)
        ok, bad_layers = finite_report(grads)
        if not ok:
            bad_passes.append(p)
            bad_layers_seen.update(bad_layers)
    peak = torch.cuda.max_memory_allocated(model.input_device) / 1024**3
    mean_s = sum(times[1:]) / max(len(times) - 1, 1)
    run.log(f"{label} : {len(times)} passages, {mean_s:.3f} s par passage (dim_batch {dim_batch}), "
            f"memoire pic {peak:.1f} Go, {len(bad_passes)} passages non finis {bad_passes[:12]}, "
            f"couches touchees {sorted(bad_layers_seen)}")
    run.metric(**{
        f"diag/{label}_s_per_pass": mean_s,
        f"diag/{label}_peak_gb": peak,
        f"diag/{label}_bad_passes": len(bad_passes),
        f"diag/{label}_passes": len(times),
    })
    target = sources = None
    free_cuda()
    return bad_passes


def locate(run, model, input_ids, valid, dims: list[int], label: str) -> None:
    """Replays one bad pass with tensor hooks on every block and sub-module output."""
    events: list[tuple[str, float, int]] = []
    handles = []

    def watch(name):
        def forward_hook(_module, _inputs, output):
            tensor = output if torch.is_tensor(output) else (output[0] if isinstance(output, tuple) else None)
            if tensor is None or not torch.is_tensor(tensor) or not tensor.requires_grad:
                return

            def grad_hook(grad):
                g = grad.float()
                mask = torch.isfinite(g)
                n_bad = int((~mask).sum())
                peak = g[mask].abs().max().item() if bool(mask.any()) else float("nan")
                events.append((name, peak, n_bad))

            tensor.register_hook(grad_hook)

        return forward_hook

    for i in range(min(CFG.SOURCE_LAYERS), CFG.N_LAYERS):
        block = model.layers[i]
        handles.append(block.register_forward_hook(watch(f"L{i}")))
        for child_name, child in block.named_children():
            handles.append(child.register_forward_hook(watch(f"L{i}.{child_name}")))
    try:
        target, sources = build_graph(model, input_ids, len(dims))
        grads = torch.autograd.grad(target, sources, grad_outputs=cotangent_for(target, valid, dims))
    finally:
        for handle in handles:
            handle.remove()
    run.log(f"{label} : gradients dans l'ordre du backward (nom, max fini, nb non finis)")
    for name, peak, n_bad in events:
        flag = "  <== NON FINI" if n_bad else ""
        run.log(f"  {name:<28} max {peak:10.3e}  non finis {n_bad}{flag}")
    for layer, grad in zip(CFG.SOURCE_LAYERS, grads, strict=True):
        bad_pos = (~torch.isfinite(grad.float())).any(dim=-1).any(dim=0).nonzero().flatten().tolist()
        if bad_pos:
            more = " ..." if len(bad_pos) > 20 else ""
            run.log(f"  source L{layer} : positions non finies {bad_pos[:20]}{more}")
    target = sources = grads = None
    free_cuda()


def try_scaled(run, model, input_ids, valid, dims: list[int], label: str) -> None:
    """Same pass with the cotangent scaled down: backward is linear, rows just scale back."""
    target, sources = build_graph(model, input_ids, len(dims))
    reference = None
    for scale in (1.0, 2.0**-6, 2.0**-12):
        grads = torch.autograd.grad(
            target, sources, grad_outputs=cotangent_for(target, valid, dims, scale), retain_graph=True
        )
        ok, bad_layers = finite_report(grads)
        rows = torch.stack([g[:, valid].float().mean(dim=1) / scale for g in grads])
        note = ""
        if ok and reference is None:
            reference = rows
        elif ok:
            gap = ((rows - reference).norm() / reference.norm()).item()
            note = f", ecart relatif a la 1re echelle finie {gap:.2e}"
        run.log(f"{label} echelle {scale:.1e} : fini={ok} {bad_layers if not ok else ''}{note}")
    target = sources = None
    free_cuda()


def try_batched(run, model, input_ids, valid, label: str, ks) -> None:
    """One forward with batch 1, then is_grads_batched cotangents, compared to replication."""
    for n in (8, 32):
        dims = list(range(n))
        ks.tick()
        try:
            torch.cuda.reset_peak_memory_stats(model.input_device)
            target, sources = build_graph(model, input_ids, 1)
            cot = torch.zeros((n, *target.shape), dtype=target.dtype, device=target.device)
            for b, dim in enumerate(dims):
                cot[b, 0, valid, dim] = 1.0
            start = time.time()
            grads = torch.autograd.grad(target, sources, grad_outputs=cot, is_grads_batched=True)
            torch.cuda.synchronize(model.input_device)
            seconds = time.time() - start
            peak = torch.cuda.max_memory_allocated(model.input_device) / 1024**3
            batched_rows = torch.stack([g[:, 0, valid].float().mean(dim=1) for g in grads])
            target = sources = grads = cot = None
            free_cuda()

            target, sources = build_graph(model, input_ids, 2)
            replicated = []
            for p in range(n // 2):
                pair = dims[2 * p : 2 * p + 2]
                g2 = torch.autograd.grad(
                    target, sources, grad_outputs=cotangent_for(target, valid, pair), retain_graph=True
                )
                replicated.append(torch.stack([g[:, valid].float().mean(dim=1) for g in g2]))
            replicated_rows = torch.cat(replicated, dim=1)
            target = sources = None
            free_cuda()
            finite = bool(torch.isfinite(batched_rows).all() and torch.isfinite(replicated_rows).all())
            gap = ((batched_rows - replicated_rows).norm() / replicated_rows.norm()).item() if finite else float("nan")
            run.log(f"{label} is_grads_batched {n} dims : {seconds:.2f} s, {seconds / n:.3f} s par dim, "
                    f"memoire pic {peak:.1f} Go, ecart relatif a la replication {gap:.2e}")
            run.metric(**{f"diag/{label}_batched{n}_s_per_dim": seconds / n, f"diag/{label}_batched{n}_peak_gb": peak})
        except Exception as exc:  # noqa: BLE001
            run.log(f"{label} is_grads_batched {n} dims : ECHEC {exc.__class__.__name__}: {str(exc)[:300]}")
            traceback.print_exc()
            free_cuda()
            return


def main() -> None:
    ks = KaggleSession(resume=False)
    with RunLogger("diag-qwen3.5-4b") as run, ks.guard(run):
        run.config(CFG.model_dump())
        prompts = wikitext_prompts(CFG, ks.data_dir("wikitext"))
        devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        dtypes = ["float16", "bfloat16"][: len(devices)]
        run.log(f"gpus     : {devices}, bf16 supporte = {torch.cuda.is_bf16_supported()}")

        models = {}
        for device, dtype in zip(devices, dtypes, strict=False):
            start = time.time()
            models[dtype] = load_lens_model(CFG, device, dtype)
            run.log(f"modele   : {dtype} sur {device} en {time.time() - start:.0f} s, "
                    f"memoire {torch.cuda.memory_allocated(device) / 1024**3:.1f} Go")

        run.section("prompt 1, celui qui a donne un Jacobien non fini")
        bad_dims = None
        for dtype, model in models.items():
            input_ids = model.encode(prompts[1], max_length=CFG.MAX_SEQ_LEN)
            valid = valid_position_mask(input_ids.shape[1], skip_first=CFG.SKIP_FIRST)
            valid = valid.nonzero().flatten().to(model.input_device)
            label = f"{dtype}_p1"
            try:
                # every output dim in fp16, a timing sample in bf16
                max_passes = 10_000 if dtype == "float16" else 60
                bad = scan(run, model, input_ids, valid, label, ks, max_passes=max_passes)
                if bad and bad_dims is None:
                    bad_dims = [2 * bad[0], 2 * bad[0] + 1]
                    locate(run, model, input_ids, valid, bad_dims, label)
                if bad_dims is not None:
                    try_scaled(run, model, input_ids, valid, bad_dims, label)
            except Exception as exc:  # noqa: BLE001
                run.log(f"{label} : ECHEC {exc.__class__.__name__}: {str(exc)[:300]}")
                traceback.print_exc()
                free_cuda()
            if ks.time_up():
                break

        run.section("forward unique + cotangentes groupees")
        for dtype, model in models.items():
            if ks.time_up():
                break
            input_ids = model.encode(prompts[0], max_length=CFG.MAX_SEQ_LEN)
            valid = valid_position_mask(input_ids.shape[1], skip_first=CFG.SKIP_FIRST)
            valid = valid.nonzero().flatten().to(model.input_device)
            try_batched(run, model, input_ids, valid, dtype, ks)
        run.done()


if __name__ == "__main__":
    main()
