"""Steps 1 and 2: fit the Jacobian lens of Qwen3.5-4B, then read a prompt with it.

    python fit_lens.py --smoke                                        local test, tiny model, CPU
    python kaggle_tools.py push --entry fit_lens.py                   fresh fit on the two T4
    python kaggle_tools.py push --resume --entry fit_lens.py          continue after a stop
    python kaggle_tools.py push --hours 0.25 --entry fit_lens.py      calibration run

The fit stops on its own once the lens stops moving (the Neuronpedia rule), then
saves the lens in lens/<run>/ and reads READ_PROMPTS with it (step 2).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time

# Before torch touches CUDA: fewer out-of-memory errors from fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from src.config import Config, smoke_config
from src.fitting import OUT_OF_MEMORY, FitState, ParallelFitter, signature
from src.kaggle_session import KaggleSession
from src.model import (
    FP16_SAFE_PEAK,
    fp16_is_safe,
    load_lens_model,
    residual_peak,
    worker_devices,
)
from src.prompts import smoke_prompts, wikitext_prompts
from src.reading import load_reference, read_and_report
from src.run_logger import RunLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="tiny model on CPU, whole pipeline in seconds")
    parser.add_argument("--workers", type=int, help="model copies fitting in parallel, default one per GPU")
    parser.add_argument("--max-prompts", type=int, help="override MAX_PROMPTS")
    parser.add_argument("--stop-after", type=int, help="test only: stop as at the Kaggle deadline after N prompts")
    parser.add_argument("--resume", action="store_true", help="continue from the last local checkpoint")
    parser.add_argument("--no-read", action="store_true", help="skip step 2")
    args, _ = parser.parse_known_args()  # Kaggle may pass its own arguments
    return args


def load_models(cfg: Config, devices: list[torch.device], dtype: str, run) -> list:
    start = time.time()
    models = [load_lens_model(cfg, device, dtype) for device in devices]
    where = ", ".join(str(d) for d in devices)
    run.log(f"modele   : {cfg.MODEL_ID} en {dtype}, {len(models)} copie(s) sur {where}, "
            f"charge en {time.time() - start:.0f} s")
    return models


def main() -> None:
    args = parse_args()
    cfg = smoke_config() if args.smoke else Config()
    if args.max_prompts:
        cfg.MAX_PROMPTS = args.max_prompts
    sig = signature(cfg)

    ks = KaggleSession(resume=args.resume or None)  # None reads TRAIN_RESUME set by push --resume
    ckpt = ks.load()
    devices = worker_devices(args.workers or (2 if args.smoke else None))

    with RunLogger(cfg.RUN_NAME, system_metrics=not args.smoke, resume_from=ks.run_id(ckpt)) as run, ks.guard(run):
        run.config({
            **cfg.model_dump(),
            "workers": [str(d) for d in devices],
            "platform": "kaggle" if ks.on_kaggle else "local",
            "gpu_count": torch.cuda.device_count(),
        })
        if ks.deadline:
            run.log(f"budget   : arret propre dans {ks.remaining_min():.0f} min")

        run.section("donnees")
        prompts = smoke_prompts(cfg) if args.smoke else wikitext_prompts(cfg, ks.data_dir("wikitext"))
        run.log(f"prompts  : {len(prompts)} paragraphes generiques, {cfg.MAX_SEQ_LEN} tokens chacun au plus")

        run.section("modele")
        dtype = ckpt.get("dtype", cfg.DTYPE) if ckpt else cfg.DTYPE
        models = load_models(cfg, devices, dtype, run)
        if dtype == "float16":
            peak = residual_peak(models[0], prompts[0], cfg.MAX_SEQ_LEN)
            run.metric(**{"model/residual_peak_fp16": peak})
            run.log(f"fp16     : pic du flux residuel {peak:.0f} (limite sure {FP16_SAFE_PEAK:.0f})")
            if not fp16_is_safe(peak):
                run.log("fp16     : trop pres de la limite, rechargement en bfloat16 (plus lent sur T4)")
                del models
                gc.collect()
                torch.cuda.empty_cache()
                dtype = "bfloat16"
                models = load_models(cfg, devices, dtype, run)

        if ckpt:
            state = FitState.from_checkpoint(ckpt, sig)
            run.log(f"reprise  : {state.n_done} prompts deja moyennes, {len(state.skipped)} ignores")
        else:
            state = FitState.empty(cfg, models[0].d_model)

        def checkpoint() -> dict:
            return {**state.to_checkpoint(sig), "dtype": dtype}

        run.section("etape 1, fit de J_l")
        run.log(f"couches  : {cfg.SOURCE_LAYERS[0]} a {cfg.SOURCE_LAYERS[-1]} vers la couche {cfg.TARGET_LAYER}, "
                f"{math.ceil(models[0].d_model / cfg.DIM_BATCH)} backward par prompt")
        run.log(f"arret    : moyenne des {cfg.STOP_WINDOW} derniers ecarts < {cfg.STOP_AT_DELTA}, "
                f"apres {cfg.MIN_PROMPTS} prompts au moins")
        pending = [i for i in range(len(prompts)) if i not in state.done]
        width = len(models)
        n_rounds = math.ceil(len(pending) / width)
        fitter = ParallelFitter(cfg, models)
        stopped = False

        def rounds():
            while pending:  # a prompt leaves `pending` once fitted, an out-of-memory one is retried
                yield pending[:width]

        try:
            for batch in run.track(rounds(), desc="fit", total=n_rounds):
                started = time.time()
                out_of_memory = False
                for index, per_prompt, seconds, reason in fitter.round(prompts, batch):
                    ks.tick()
                    if reason == OUT_OF_MEMORY:
                        out_of_memory = True
                        continue
                    pending.remove(index)
                    if per_prompt is None:
                        state.skip(index)
                        run.log(f"  prompt {index} ignore : {reason}")
                        continue
                    rel_change, prompt_norm = state.add(index, per_prompt)
                    values = {"fit/prompt_norm": prompt_norm, "time/prompt_s": seconds}
                    if not math.isnan(rel_change):
                        values["fit/mean_rel_change"] = rel_change
                        values["fit/window_mean_rel_change"] = state.window_mean(cfg)
                    run.metric(step=state.n_done, show=state.n_done % 10 == 0, **values)
                if out_of_memory:
                    if cfg.DIM_BATCH == 1:
                        raise RuntimeError("out of GPU memory even with DIM_BATCH=1")
                    cfg.DIM_BATCH //= 2  # same J, more backward passes of a smaller batch
                    run.log(f"memoire  : GPU pleine, DIM_BATCH passe a {cfg.DIM_BATCH}, prompt refait")
                    run.metric(step=state.n_done, **{"fit/dim_batch": cfg.DIM_BATCH})
                    continue
                run.metric(step=state.n_done, **{"time/round_s": time.time() - started})

                if state.converged(cfg):
                    run.log(f"converge : {state.n_done} prompts, ecart moyen {state.window_mean(cfg):.5f}")
                    break
                if args.stop_after and state.n_done >= args.stop_after:
                    ks.save(run, checkpoint())
                    ks.stop(run, f"test --stop-after {args.stop_after}")
                    stopped = True
                    break
                if ks.time_up():
                    ks.save(run, checkpoint())
                    ks.stop(run, "budget de temps atteint")
                    stopped = True
                    break
                if ks.tick():
                    ks.save(run, checkpoint())
        finally:
            fitter.close()

        for i in range(torch.cuda.device_count()):
            run.metric(**{f"gpu/max_memory_mb_{i}": torch.cuda.max_memory_allocated(i) / 1024**2})
        if stopped:
            run.done("arret propre, reprise avec push --resume")
            return
        if not state.converged(cfg):
            run.log(f"attention: liste epuisee avant la convergence ({state.n_done} prompts)")

        lens = state.lens()
        lens_dir = ks.root / "lens" / run.name  # outside outputs/, too big for git and for fetch
        lens_dir.mkdir(parents=True, exist_ok=True)
        lens_path = lens_dir / "jacobian_lens.pt"
        lens.save(str(lens_path))
        run.metric(step=state.n_done, **{"fit/n_prompts": state.n_done, "fit/n_skipped": len(state.skipped)})
        run.log(f"lentille : {lens_path} ({lens_path.stat().st_size / 1024**2:.0f} Mo, {state.n_done} prompts)")
        ks.save(run, checkpoint())  # lets a later run extend the fit

        if not args.no_read:
            run.section("etape 2, lecture")
            ks.tick()
            reference = load_reference(cfg)
            read_and_report(run, cfg, models[0], lens, reference)
        run.done()


if __name__ == "__main__":
    main()
