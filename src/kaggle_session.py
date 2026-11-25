"""Checkpoints, time budget and stall watchdog for a training that may run on Kaggle.

Skill thibault-kaggle. Claude copies this file to <project>/src/kaggle_session.py,
next to run_logger.py (skill thibault-logging). Stdlib only, torch is imported lazily.
Locally it only saves and reloads checkpoints, so the same script runs everywhere.

    from src.kaggle_session import KaggleSession
    from src.run_logger import RunLogger

    ks = KaggleSession(resume=args.resume)
    ckpt = ks.load()                                   # None on a fresh start
    with RunLogger("resnet-18", resume_from=ks.run_id(ckpt)) as run, ks.guard(run):
        start_epoch = 0
        if ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch, step = ckpt["epoch"], ckpt["step"]
        for epoch in range(start_epoch, epochs):
            for batch in run.track(loader):
                ...
                if ks.tick():                          # True every save_every_min minutes
                    ks.save(run, state(epoch))         # epoch in progress, redone on resume
                if ks.time_up():
                    break
            if ks.time_up():
                ks.save(run, state(epoch))
                ks.stop(run, "budget de temps atteint")
                break
            ks.save(run, state(epoch + 1))             # epoch finished
        run.done()

Kaggle facts behind the design (measured on 2026-11-24, see SKILL.md):
- a version that ends in ERROR cannot be attached as the input of the next one,
  so on Kaggle every exception is logged, then turned into a clean exit (COMPLETE).
- os._exit(0) from a thread also ends in COMPLETE, the watchdog relies on it.
- the push timeout (-t) ends in CANCEL_ACKNOWLEDGED, it is only a last safety net,
  the deadline below always stops the run before it.
"""

from __future__ import annotations

import os
import re
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")
RESCUE_DIR = Path("/tmp/rescue")  # rescue dataset unpacked by the bootstrap (kaggle_tools.py rescue)
CHECKPOINT_NAME = "checkpoint_last.pt"
STATUS_NAME = "STATUS.txt"
RUN_INDEX = re.compile(r"_run-(\d+)")


def on_kaggle() -> bool:
    return KAGGLE_WORKING.is_dir()


class KaggleSession:
    """Saves and reloads checkpoints, stops cleanly before the Kaggle deadline."""

    def __init__(
        self,
        resume: bool | None = None,
        save_every_min: float = 15,
        stall_min: float = 20,
        root: Path | str | None = None,
    ):
        """`resume` : None reads TRAIN_RESUME (set to 1 by `kaggle_tools.py push --resume`).

        `save_every_min` bounds the work lost in a crash. `stall_min` is how long
        the watchdog waits without any `tick()` before it ends a blocked run on
        Kaggle. Call `tick()` in evaluation loops too if they can last that long.
        """
        self.on_kaggle = on_kaggle()
        self.root = Path(root) if root else (KAGGLE_WORKING if self.on_kaggle else Path.cwd())
        if resume is None:
            resume = os.environ.get("TRAIN_RESUME", "0") == "1"
        self.resume = resume
        self.save_every_s = save_every_min * 60
        self.stall_s = stall_min * 60
        deadline = os.environ.get("KAGGLE_DEADLINE")
        self.deadline = float(deadline) if deadline else None
        self._last_save = time.time()
        self._last_tick: float | None = None
        self._stop_reason: str | None = None
        self._log_path: Path | None = None
        if self.on_kaggle:
            # Overwritten at the end. If it still says "running", the process was killed
            # (out of memory, quota emptied) and fetch reports a brutal stop.
            self._write_status("running")
            threading.Thread(target=self._watchdog, name="kaggle-watchdog", daemon=True).start()

    # --- reprise ---------------------------------------------------------

    def load(self) -> dict | None:
        """Latest checkpoint if `resume` is on, else None (fresh start).

        Looks in <root>/outputs/models/*/ and, on Kaggle, in the previous version
        attached as input by `kaggle_tools.py push --resume`, or in the rescue
        dataset when that version had crashed.
        """
        if not self.resume:
            return None
        found = list((self.root / "outputs" / "models").glob(f"*/{CHECKPOINT_NAME}"))
        if self.on_kaggle:
            for base in (KAGGLE_INPUT, RESCUE_DIR):
                if base.is_dir():
                    found += list(base.rglob(f"outputs/models/*/{CHECKPOINT_NAME}"))
        if not found:
            print("reprise  : aucun checkpoint trouve, depart de zero", flush=True)
            return None
        path = max(found, key=_run_order)
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        print(f"reprise  : {path} (step {ckpt.get('step', '?')}, epoch {ckpt.get('epoch', '?')})", flush=True)
        return ckpt

    @staticmethod
    def run_id(ckpt: dict | None) -> str | None:
        """MLflow run_id to give to RunLogger(resume_from=...), None on a fresh start."""
        return ckpt.get("run_id") if ckpt else None

    # --- sauvegarde ------------------------------------------------------

    def save(self, run, state: dict[str, Any]) -> Path:
        """Writes run.model_dir/checkpoint_last.pt atomically, with the MLflow run_id."""
        import torch

        state = {**state, "run_id": run.run_id, "saved_at": time.time()}
        path = run.model_dir / CHECKPOINT_NAME
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        self._last_save = time.time()
        self._log_path = run.log_path
        if self.on_kaggle:
            # Only the newest checkpoint matters on Kaggle. Older ones would be
            # carried from version to version and slow down every output save.
            for old in (self.root / "outputs" / "models").glob(f"*/{CHECKPOINT_NAME}"):
                if old != path:
                    old.unlink(missing_ok=True)
        run.log(f"  checkpoint : step {state.get('step', '?')}, epoch {state.get('epoch', '?')}")
        return path

    def tick(self) -> bool:
        """Heartbeat for the watchdog. True when a periodic checkpoint is due."""
        self._last_tick = time.time()
        return self._last_tick - self._last_save >= self.save_every_s

    def time_up(self) -> bool:
        """True once the Kaggle deadline is reached (never locally)."""
        return self.deadline is not None and time.time() >= self.deadline

    def remaining_min(self) -> float | None:
        return None if self.deadline is None else max(0.0, (self.deadline - time.time()) / 60)

    def stop(self, run, reason: str) -> None:
        """Marks a clean early stop (budget reached), read back by kaggle_tools.py fetch."""
        self._stop_reason = reason
        run.log(f"arret propre : {reason}, reprise possible avec push --resume")

    # --- garde-fous ------------------------------------------------------

    @contextmanager
    def guard(self, run) -> Iterator[KaggleSession]:
        """On Kaggle, turns any exception into a logged, clean exit (status COMPLETE)."""
        self._log_path = run.log_path
        try:
            yield self
        except Exception as exc:  # noqa: BLE001
            self._write_status(f"error: {exc.__class__.__name__}: {exc}")
            if not self.on_kaggle:
                raise
            traceback.print_exc()
            run.log(f"ECHEC : {exc.__class__.__name__}: {exc}")
            run.log("dernier checkpoint garde, sortie propre pour que la version reste reutilisable")
            run.close(status="FAILED")
        else:
            self._write_status(f"stopped: {self._stop_reason}" if self._stop_reason else "finished")

    def _watchdog(self) -> None:
        """Ends a blocked run before Kaggle cancels it, keeping the last checkpoint."""
        while True:
            time.sleep(30)
            now = time.time()
            if self._last_tick is not None and now - self._last_tick > self.stall_s:
                self._hard_exit(f"stalled: aucun step depuis {(now - self._last_tick) / 60:.0f} min")
            if self.deadline is not None and now > self.deadline + 10 * 60:
                self._hard_exit("stalled: deadline depassee de 10 min sans arret propre")

    def _hard_exit(self, reason: str) -> None:
        self._write_status(reason)
        line = f"[{datetime.now():%H:%M:%S}] ARRET FORCE : {reason}, dernier checkpoint garde"
        print(line, flush=True)
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        os._exit(0)  # exit code 0, so the Kaggle version ends COMPLETE and stays reusable

    def _write_status(self, text: str) -> None:
        if self.on_kaggle:
            (self.root / STATUS_NAME).write_text(text + "\n", encoding="utf-8")

    # --- donnees ---------------------------------------------------------

    def data_dir(self, name: str) -> Path:
        """Where to download a dataset. Outside /kaggle/working on Kaggle, otherwise
        Kaggle would save it as an output at the end of every version."""
        path = Path("/tmp/data") / name if self.on_kaggle else self.root / "data" / name
        path.mkdir(parents=True, exist_ok=True)
        return path


def _run_order(path: Path) -> tuple[int, float]:
    """Newest checkpoint first by run number (mtime is reset on Kaggle inputs)."""
    match = RUN_INDEX.search(path.parent.name)
    return (int(match.group(1)) if match else -1, path.stat().st_mtime)
