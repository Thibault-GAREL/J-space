"""Step 2 alone: read prompts with a lens that is already fitted.

    python read_lens.py --smoke                                       local test, last tiny lens
    python kaggle_tools.py push --resume --entry read_lens.py         our lens from the last version
    python kaggle_tools.py push --entry read_lens.py -- --reference   Neuronpedia's lens only

Our lens lives in lens/<run>/jacobian_lens.pt, on Kaggle in the output of the version
that fitted it, mounted under /kaggle/input when this one is pushed with --resume.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.config import Config, smoke_config
from src.jlens.lens import JacobianLens
from src.kaggle_session import KAGGLE_INPUT, KaggleSession
from src.model import fp16_is_safe, load_lens_model, residual_peak, worker_devices
from src.reading import load_reference, read_and_report
from src.run_logger import RunLogger

RUN_INDEX = re.compile(r"_run-(\d+)")


def find_lens(ks: KaggleSession) -> Path | None:
    """Newest lens/<run>/jacobian_lens.pt here or in the Kaggle inputs."""
    found = list((ks.root / "lens").glob("*/jacobian_lens.pt"))
    if ks.on_kaggle and KAGGLE_INPUT.is_dir():
        found += list(KAGGLE_INPUT.rglob("lens/*/jacobian_lens.pt"))
    if not found:
        return None

    def order(path: Path) -> int:
        match = RUN_INDEX.search(path.parent.name)
        return int(match.group(1)) if match else -1

    return max(found, key=order)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="tiny model, CPU")
    parser.add_argument("--lens", help="path to a jacobian_lens.pt, default the newest one found")
    parser.add_argument("--reference", action="store_true", help="read with the Neuronpedia lens only")
    parser.add_argument("--prompt", action="append", help="message to read, repeatable")
    args, _ = parser.parse_known_args()

    cfg = smoke_config() if args.smoke else Config()
    if args.prompt:
        cfg.READ_PROMPTS = args.prompt
    ks = KaggleSession(resume=False)

    with RunLogger(f"{cfg.RUN_NAME}-read", system_metrics=not args.smoke) as run, ks.guard(run):
        run.config(cfg.model_dump())
        ours = None
        if not args.reference:
            path = Path(args.lens) if args.lens else find_lens(ks)
            if path is None:
                raise FileNotFoundError("no lens found, run fit_lens.py first or pass --reference")
            ours = JacobianLens.load(str(path))
            run.log(f"lentille : {path} ({ours.n_prompts} prompts)")
        reference = load_reference(cfg)

        device = worker_devices(1)[0]
        model = load_lens_model(cfg, device, cfg.DTYPE)
        if cfg.DTYPE == "float16" and not fp16_is_safe(residual_peak(model, cfg.READ_PROMPTS[0], 512)):
            run.log("fp16     : trop pres de la limite, rechargement en bfloat16")
            model = load_lens_model(cfg, device, "bfloat16")
        run.log(f"modele   : {cfg.MODEL_ID} sur {device}")

        run.section("lecture")
        read_and_report(run, cfg, model, ours, reference)
        run.done()


if __name__ == "__main__":
    main()
