"""Free Kaggle CPU session, before any GPU quota is spent: does Qwen3.5 work there?

    python kaggle_tools.py push --cpu --entry kaggle_check.py

Loads Qwen3.5-0.8B (same hybrid architecture as the 4B, 1.6 GB) on CPU, then checks
what the 4B fit depends on: the transformers version of the Kaggle image, the layout
jlens finds, one backward pass through the Gated DeltaNet layers, and one reading
with the Neuronpedia lens of the 0.8B.
"""

from __future__ import annotations

import platform
import time

import torch

from src.config import Config
from src.jlens.hooks import ActivationRecorder
from src.kaggle_session import KaggleSession
from src.model import load_lens_model, residual_peak
from src.reading import load_reference, read_and_report
from src.run_logger import RunLogger

CHECK = Config(
    MODEL_ID="Qwen/Qwen3.5-0.8B",
    RUN_NAME="check-qwen3.5-0.8b",
    DTYPE="float32",
    N_LAYERS=24,
    SOURCE_LAYERS=list(range(8, 21)),
    TARGET_LAYER=23,
    REFERENCE_FILE="qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
    READ_POSITIONS=3,
    TOP_K=8,
)
TEXT = (
    "The Valkyria Chronicles series is a tactical role-playing game developed by Sega. "
    "The story follows a militia unit that fights during a war between two nations."
)


def one_backward(model, cfg: Config) -> tuple[float, bool]:
    """A single jlens-style backward pass, from the target layer to the source layers."""
    input_ids = model.encode(TEXT, max_length=48).expand(2, -1)
    start = time.time()
    with ActivationRecorder(
        model.layers, at=[*cfg.SOURCE_LAYERS, cfg.TARGET_LAYER], start_graph_at=min(cfg.SOURCE_LAYERS)
    ) as recorder, torch.enable_grad():
        model.forward(input_ids)
        target = recorder.activations[cfg.TARGET_LAYER]
        cotangent = torch.zeros_like(target)
        cotangent[0, 8:, 0] = 1.0
        cotangent[1, 8:, 1] = 1.0
        grads = torch.autograd.grad(
            target, [recorder.activations[l] for l in cfg.SOURCE_LAYERS], grad_outputs=cotangent
        )
    finite = all(bool(torch.isfinite(g).all()) for g in grads)
    return time.time() - start, finite


def main() -> None:
    import transformers

    ks = KaggleSession(resume=False)
    with RunLogger(CHECK.RUN_NAME) as run, ks.guard(run):
        run.config(CHECK.model_dump())
        run.log(f"versions : python {platform.python_version()}, torch {torch.__version__}, "
                f"transformers {transformers.__version__}, {torch.cuda.device_count()} GPU")

        start = time.time()
        model = load_lens_model(CHECK, torch.device("cpu"), CHECK.DTYPE)
        run.log(f"modele   : {model!r}, layout {model.layout.path}, "
                f"classe {type(model._hf_model).__name__}, charge en {time.time() - start:.0f} s")

        peak = residual_peak(model, TEXT, 64)
        run.metric(**{"check/residual_peak": peak})
        run.log(f"flux     : pic {peak:.0f} en float32 (fp16 sur si < 30000)")

        seconds, finite = one_backward(model, CHECK)
        run.metric(**{"check/backward_s_cpu": seconds, "check/backward_finite": float(finite)})
        run.log(f"backward : {seconds:.1f} s sur CPU, gradients finis = {finite}")

        run.section("lecture avec la lentille Neuronpedia du 0.8B")
        read_and_report(run, CHECK, model, None, load_reference(CHECK))
        run.done()


if __name__ == "__main__":
    main()
