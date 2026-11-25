"""Run a project's training on a free Kaggle GPU and bring the run back home.

Skill thibault-kaggle. Claude copies this file to the project root.

    python kaggle_tools.py init                          kernel-metadata.json for this project
    python kaggle_tools.py quota                         weekly GPU quota left, reset time
    python kaggle_tools.py estimate --epochs 30 --epoch-s 40
    python kaggle_tools.py push [--hours 3] [--resume] [--cpu] [--entry src/train.py] [-- args]
    python kaggle_tools.py status                        state of the last push, quota spent
    python kaggle_tools.py wait                          polls until the version ends
    python kaggle_tools.py fetch [--with-checkpoints]    outputs/ and mlruns/ merged locally
    python kaggle_tools.py rescue                        crashed version (ERROR) -> private dataset

Kaggle only runs one code file, so push zips the project's code into a small
bootstrap (build/kernel.py). On Kaggle the bootstrap unpacks it into
/kaggle/working, carries the previous version's outputs/ and mlruns/ over when
resuming, installs MLflow if missing, sets the deadline, then runs the entry script.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

if importlib.util.find_spec("kaggle") is None:
    # Venv without the kaggle package (pytorch_py310): rerun with the Python that owns the CLI
    cli = shutil.which("kaggle")
    python = Path(cli).resolve().parent.parent / "python.exe" if cli else None
    if python is None or not python.is_file():
        sys.exit("kaggle introuvable : activer pytorch_py312, qui a le paquet kaggle")
    sys.exit(subprocess.call([str(python), __file__, *sys.argv[1:]]))

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "kernel-metadata.json"
BUILD = ROOT / "build"
BUNDLE = BUILD / "kernel.py"
STATE = BUILD / "kaggle_state.json"

ACCELERATOR = "NvidiaTeslaT4"
SESSION_LIMIT_H = 12.0          # Kaggle hard limit for a CPU or GPU session
STOP_MARGIN_MIN = 10            # final eval, checkpoint and output upload after the deadline
QUOTA_RATE = 1.0                # quota per session hour, T4 x2 counted once (probe 2026-11-24: 308 s for 307 s)
SETUP_MIN = 1.0                 # pip + imports + small dataset before the first step (measured 30 to 35 s)
MLFLOW_PIN = "mlflow-skinny==3.15.1"   # same version as the local pytorch_py312

CODE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".cfg", ".ini"}
SKIP_DIRS = {
    "outputs", "mlruns", "data", "build", ".git", "visualisation", "paper", "notebooks",
    "__pycache__", ".venv", "venv", ".ipynb_checkpoints", "node_modules", ".claude",
}
SKIP_FILES = {"kernel-metadata.json", "kaggle_tools.py"}
MAX_CODE_FILE = 2 * 1024 * 1024
TERMINAL = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED")


# --- helpers ---------------------------------------------------------------


def api():
    from kaggle.api.kaggle_api_extended import KaggleApi

    client = KaggleApi()
    client.authenticate()
    return client


def metadata() -> dict:
    if not METADATA.is_file():
        sys.exit("kernel-metadata.json absent : lancer d'abord  python kaggle_tools.py init")
    return json.loads(METADATA.read_text(encoding="utf-8"))


def kernel_id() -> str:
    return metadata()["id"]


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}


def save_state(state: dict) -> None:
    BUILD.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def gpu_quota() -> dict:
    """Weekly GPU quota in hours, plus the reset time in local time."""
    response = api().quota_view()
    quota = response.gpu_quota
    refresh = response.quota_refresh_time
    if refresh is not None and refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    used = quota.time_used.total_seconds() / 3600
    total = quota.total_time_allowed.total_seconds() / 3600
    return {
        "used_h": used,
        "reserved_h": quota.time_reserved.total_seconds() / 3600,
        "total_h": total,
        "left_h": max(0.0, total - used),
        "reset": refresh.astimezone() if refresh else None,
    }


def kernel_status(kid: str) -> str:
    out = subprocess.run(["kaggle", "kernels", "status", kid], capture_output=True, text=True)
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", out.stdout + out.stderr)
    return match.group(1) if match else "INCONNU"


def hms(hours: float) -> str:
    minutes = round(hours * 60)
    return f"{minutes // 60} h {minutes % 60:02d}" if minutes >= 60 else f"{minutes} min"


# --- init / quota / estimate -----------------------------------------------


def cmd_init(args: argparse.Namespace) -> None:
    if METADATA.is_file() and not args.force:
        print(f"deja present : {METADATA}")
        return
    slug = re.sub(r"[^a-z0-9-]+", "-", ROOT.name.lower()).strip("-")
    data = {
        "id": f"{args.user}/{slug}",
        "title": slug,
        "code_file": "build/kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    METADATA.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"cree : {METADATA} (kernel {data['id']}, prive)")
    gitignore = ROOT / ".gitignore"
    if gitignore.is_file() and "build/" not in gitignore.read_text(encoding="utf-8"):
        with gitignore.open("a", encoding="utf-8") as fh:
            fh.write("\n# Kaggle bundle and download cache (skill thibault-kaggle)\nbuild/\n")
        print("ajoute : build/ dans .gitignore")


def cmd_quota(args: argparse.Namespace) -> None:
    q = gpu_quota()
    reset = f"{q['reset']:%A %d/%m %H:%M}" if q["reset"] else "?"
    print(f"GPU Kaggle : {q['left_h']:.2f} h restantes sur {q['total_h']:.0f} h "
          f"(utilise {q['used_h']:.2f} h, en cours {q['reserved_h']:.2f} h)")
    print(f"remise a zero : {reset} (heure locale)")


def cmd_estimate(args: argparse.Namespace) -> None:
    """Realistic range, from a measured epoch time, never from a guess."""
    lo_speed, hi_speed = (float(x) for x in args.speedup.split(","))
    if args.t4_epoch_s:
        # +15 % on the high side: checkpoints, slower epochs, a busier machine
        t4_lo, t4_hi = args.t4_epoch_s, args.t4_epoch_s * 1.15
        source = f"mesure T4 {args.t4_epoch_s:.0f} s/epoch, +15 % de marge haute"
    elif args.epoch_s:
        t4_lo, t4_hi = args.epoch_s / hi_speed, args.epoch_s / lo_speed
        source = f"mesure locale {args.epoch_s:.0f} s/epoch, T4 x{lo_speed:g} a x{hi_speed:g}"
    else:
        sys.exit("donner --epoch-s (mesure locale) ou --t4-epoch-s (mesure Kaggle)")

    train_lo, train_hi = args.epochs * t4_lo / 3600, args.epochs * t4_hi / 3600
    usable = SESSION_LIMIT_H - STOP_MARGIN_MIN / 60
    sessions = max(1, math.ceil(train_hi / usable))
    setup = sessions * args.setup_min / 60
    wall_lo, wall_hi = train_lo + setup, train_hi + setup
    quota_lo, quota_hi = wall_lo * QUOTA_RATE, wall_hi * QUOTA_RATE
    q = gpu_quota()

    print(f"base        : {source}, {args.epochs} epochs")
    if args.epoch_s:
        print(f"en local    : {hms(args.epochs * args.epoch_s / 3600)} sur la GTX 1660 Ti")
    print(f"sur Kaggle  : {hms(wall_lo)} a {hms(wall_hi)} de session, en {sessions} session(s), "
          f"hors file d'attente (0 a 70 min observes, non decomptes)")
    print(f"quota       : {hms(quota_lo)} a {hms(quota_hi)} sur {q['left_h']:.2f} h restantes")
    if quota_hi > q["left_h"]:
        print("verdict     : DEPASSE le quota de la semaine, decouper ou attendre la remise a zero")
    elif wall_hi < 1:
        print("verdict     : moins d'une heure dans le pire cas, lancement sans attendre le go")
    else:
        print("verdict     : plus d'une heure, attendre le go de Thibault")


# --- build / push ----------------------------------------------------------


def code_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if not path.is_file() or any(part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if path.suffix in CODE_SUFFIXES and rel.name not in SKIP_FILES and path.stat().st_size <= MAX_CODE_FILE:
            files.append(rel)
    return sorted(files)


def local_runs() -> list[str]:
    """Highest local run folder per model, recreated empty on Kaggle so numbering continues."""
    best: dict[str, tuple[int, str]] = {}
    names = [p.name for p in (ROOT / "outputs" / "logs").glob("*_run-*") if p.is_dir()]
    for meta in (ROOT / "mlruns").glob("*/*/meta.yaml"):
        match = re.search(r"^run_name: (.+)$", meta.read_text(encoding="utf-8"), flags=re.M)
        if match:
            names.append(match.group(1).strip().strip("'\""))
    for name in names:
        match = re.match(r"^(.+)_run-(\d+)$", name)
        if match and int(match.group(2)) > best.get(match.group(1), (0, ""))[0]:
            best[match.group(1)] = (int(match.group(2)), name)
    return [name for _, name in best.values()]


def build(entry: str, train_args: list[str], hours: float, resume: bool, pip: list[str]) -> list[Path]:
    files = code_files()
    if entry.endswith(".py") and Path(entry) not in files:
        sys.exit(f"script d'entree introuvable dans le code envoye : {entry}")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            zf.write(ROOT / rel, rel.as_posix())
    source = BOOTSTRAP.format(
        project=ROOT.name,
        entry=entry,
        args=train_args,
        budget_s=int(hours * 3600 - STOP_MARGIN_MIN * 60),
        resume=resume,
        local_runs=local_runs(),
        pip=[MLFLOW_PIN, *pip],
        payload=base64.b64encode(buffer.getvalue()).decode("ascii"),
    )
    BUILD.mkdir(exist_ok=True)
    BUNDLE.write_text(source, encoding="utf-8")
    print(f"bundle : {BUNDLE} ({len(files)} fichiers de code, {BUNDLE.stat().st_size / 1024:.0f} Ko)")
    return files


def default_entry() -> str:
    for candidate in ("train.py", "src/train.py"):
        if (ROOT / candidate).is_file():
            return candidate
    sys.exit("script d'entree non trouve : passer --entry chemin/vers/train.py")


def cmd_push(args: argparse.Namespace) -> None:
    meta = metadata()
    kid = meta["id"]
    q = gpu_quota() if not args.cpu else None
    max_hours = SESSION_LIMIT_H - 0.25
    if q is not None:
        max_hours = min(max_hours, (q["left_h"] - 0.1) / QUOTA_RATE)
        if max_hours < 0.2:
            sys.exit(f"quota GPU presque vide ({q['left_h']:.2f} h), remise a zero {q['reset']:%A %H:%M}")
    hours = min(args.hours or max_hours, max_hours)

    # The rescue dataset is only attached for the push that follows a rescue
    datasets = [d for d in meta.get("dataset_sources", []) if d != rescue_id(kid)]
    sources: list[str] = []
    if args.resume:
        status = kernel_status(kid)
        rescued = load_state().get("rescue_dataset")
        if status == "COMPLETE":
            sources = [kid]
        elif rescued:
            datasets.append(rescued)
            print(f"reprise depuis le dataset de secours {rescued}")
        else:
            sys.exit(f"reprise impossible : la derniere version est en {status}, et Kaggle n'accepte en "
                     "entree que les versions COMPLETE. Lancer d'abord  python kaggle_tools.py rescue")

    build(args.entry or default_entry(), args.train_args, hours, args.resume, args.pip)
    meta.update(
        code_file="build/kernel.py",
        enable_gpu=not args.cpu,
        kernel_sources=sources,
        dataset_sources=datasets,
    )
    METADATA.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    cmd = ["kaggle", "kernels", "push", "-p", str(ROOT), "-t", str(int(hours * 3600 + 15 * 60))]
    if not args.cpu:
        cmd += ["--accelerator", ACCELERATOR]
    print(">", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True)
    print((out.stdout + out.stderr).strip())
    if out.returncode or "successfully pushed" not in out.stdout:
        sys.exit("push refuse, rien n'a ete lance")

    save_state({
        "kernel": kid,
        "pushed_at": time.time(),
        "quota_used_before_h": q["used_h"] if q else None,
        "hours": hours,
        "resume": args.resume,
        "cpu": args.cpu,
    })
    machine = "CPU" if args.cpu else "GPU T4"
    print(f"lance  : {machine}, budget {hms(hours)} (arret propre {STOP_MARGIN_MIN} min avant), "
          f"{'reprise' if args.resume else 'depart de zero'}")
    print(f"page   : https://www.kaggle.com/code/{kid}")


# --- status / wait ---------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> None:
    kid = kernel_id()
    state = load_state()
    print(f"{kid} : {kernel_status(kid)}")
    if state.get("pushed_at"):
        print(f"pousse il y a {hms((time.time() - state['pushed_at']) / 3600)}")
    q = gpu_quota()
    if state.get("quota_used_before_h") is not None:
        print(f"quota consomme depuis le push : {hms(q['used_h'] - state['quota_used_before_h'])} "
              f"(+ {hms(q['reserved_h'])} en cours)")
    print(f"quota restant : {q['left_h']:.2f} h")


def cmd_wait(args: argparse.Namespace) -> None:
    """Polls until the version ends. Meant to run in the background, network errors tolerated."""
    kid = kernel_id()
    start, last = time.time(), None
    while time.time() - start < args.max_hours * 3600:
        try:
            status = kernel_status(kid)
        except Exception as exc:  # noqa: BLE001
            status = f"erreur reseau ({exc.__class__.__name__})"
        if status != last:
            print(f"[{datetime.now():%H:%M:%S}] {status}", flush=True)
            last = status
        if status in TERMINAL:
            return
        time.sleep(30)
    print(f"[{datetime.now():%H:%M:%S}] toujours en cours apres {args.max_hours} h, arret de l'attente")


# --- fetch -----------------------------------------------------------------


def list_output(kid: str) -> tuple[list, str]:
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    owner, slug = kid.split("/")
    files, log, token = [], "", None
    with api().build_kaggle_client() as kaggle:
        while True:
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug, request.page_size = owner, slug, 200
            if token:
                request.page_token = token
            response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)
            files += list(response.files or [])
            log = log or (response.log or "")
            token = response.next_page_token
            if not token:
                return files, log


def download(url: str, dest: Path, skip_same_size: bool) -> bool:
    import requests

    with requests.get(url, stream=True, timeout=300) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", -1))
        if skip_same_size and dest.is_file() and dest.stat().st_size == size:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        if size > 5 * 1024 * 1024:
            print(f"  telechargement {dest.name} ({size / 1024**2:.0f} Mo)", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(1024 * 1024):
                fh.write(chunk)
        tmp.replace(dest)
    return True


def cmd_fetch(args: argparse.Namespace) -> None:
    kid = kernel_id()
    status = kernel_status(kid)
    if status not in TERMINAL:
        sys.exit(f"{kid} est en {status}, attendre la fin (python kaggle_tools.py wait)")
    files, console = list_output(kid)
    staging = BUILD / "kaggle_output"
    if staging.exists():
        shutil.rmtree(staging)
    root = ROOT.resolve()
    runs_before = {p.name for p in (ROOT / "outputs" / "logs").glob("*") if p.is_dir()}
    got = skipped = 0
    kaggle_status = "absent (crash avant le demarrage du script)"

    for item in files:
        name = item.file_name.replace("\\", "/")
        if name == "STATUS.txt":
            dest = staging / name
        elif name.startswith("outputs/"):
            if name.endswith("checkpoint_last.pt") and not args.with_checkpoints:
                continue
            dest = ROOT / name
        elif name.startswith("mlruns/"):
            dest = staging / name
        else:
            continue  # code snapshot, notebook render
        if not dest.resolve().is_relative_to(root):
            sys.exit(f"chemin refuse dans la sortie Kaggle : {name}")
        if download(item.url, dest, skip_same_size=name.startswith("outputs/")):
            got += 1
        else:
            skipped += 1

    if (staging / "STATUS.txt").is_file():
        kaggle_status = (staging / "STATUS.txt").read_text(encoding="utf-8").strip()
        if kaggle_status == "running":
            kaggle_status = "arret brutal (processus tue : memoire, quota ou limite -t), voir kaggle_console.log"
    new_runs = sorted(
        p for p in (ROOT / "outputs" / "logs").glob("*") if p.is_dir() and p.name not in runs_before and any(p.iterdir())
    )
    if console:
        target = new_runs[-1] / "kaggle_console.log" if new_runs else ROOT / "outputs" / "logs" / f"kaggle_console_{datetime.now():%Y-%m-%d_%H%M}.log"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(console, encoding="utf-8")
    if (staging / "mlruns").is_dir():
        merge_mlruns(staging / "mlruns", ROOT / "mlruns")

    state = load_state()
    print(f"version  : {status}, script : {kaggle_status}")
    if status != "COMPLETE":
        print("reprise  : version non reutilisable, lancer  python kaggle_tools.py rescue  puis  push --resume")
    print(f"fichiers : {got} telecharges, {skipped} deja presents")
    for run_dir in new_runs:
        print(f"run      : {run_dir}")
    if state.get("quota_used_before_h") is not None:
        q = gpu_quota()
        print(f"quota    : {hms(q['used_h'] - state['quota_used_before_h'])} consommees, "
              f"{q['left_h']:.2f} h restantes")


def rescue_id(kid: str) -> str:
    return f"{kid}-rescue"


def dataset_status(dataset: str) -> str:
    out = subprocess.run(["kaggle", "datasets", "status", dataset], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip().splitlines()[-1].strip().lower() if (out.stdout + out.stderr).strip() else ""


def cmd_rescue(args: argparse.Namespace) -> None:
    """Publishes the crashed version's checkpoint, outputs and mlruns as a private dataset.

    A version in ERROR or CANCEL cannot be the input of the next one, but its files
    are still downloadable. They go back up as <kernel>-rescue, which the next
    push --resume attaches instead of the kernel itself.
    """
    kid = kernel_id()
    status = kernel_status(kid)
    if status == "COMPLETE":
        sys.exit("derniere version COMPLETE : pas besoin de secours, push --resume suffit")
    if status not in TERMINAL:
        sys.exit(f"{kid} est en {status}, attendre la fin (python kaggle_tools.py wait)")

    stage = BUILD / "rescue"
    if stage.exists():
        shutil.rmtree(stage)
    pack, upload = stage / "pack", stage / "upload"
    files, _ = list_output(kid)
    for item in files:
        name = item.file_name.replace("\\", "/")
        if name == "STATUS.txt" or name.startswith(("outputs/", "mlruns/")):
            dest = pack / name
            if not dest.resolve().is_relative_to(pack.resolve()):
                sys.exit(f"chemin refuse dans la sortie Kaggle : {name}")
            download(item.url, dest, skip_same_size=False)
    checkpoints = list(pack.rglob("checkpoint_last.pt"))
    if not checkpoints:
        sys.exit("aucun checkpoint_last.pt dans la version plantee : rien a reprendre, relancer de zero")
    size = sum(f.stat().st_size for f in pack.rglob("*") if f.is_file()) / 1024**2
    print(f"secours  : {checkpoints[0].relative_to(pack)}, {size:.1f} Mo au total")

    upload.mkdir(parents=True)
    shutil.make_archive(str(upload / "rescue"), "zip", pack)
    dataset = rescue_id(kid)
    meta = {"title": dataset.split("/")[1], "id": dataset, "licenses": [{"name": "CC0-1.0"}]}
    (upload / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    exists = dataset_status(dataset) == "ready"
    cmd = (["kaggle", "datasets", "version", "-p", str(upload), "-m", f"rescue {datetime.now():%Y-%m-%d %H:%M}"]
           if exists else ["kaggle", "datasets", "create", "-p", str(upload)])
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    for _ in range(60):  # Kaggle processes the upload before it can be attached
        time.sleep(10)
        state_now = dataset_status(dataset)
        if state_now == "ready":
            break
        print(f"  dataset {state_now or '?'}", flush=True)
    else:
        sys.exit(f"dataset {dataset} toujours pas pret apres 10 min, relancer rescue plus tard")
    state = load_state()
    state["rescue_dataset"] = dataset
    save_state(state)
    print(f"pret     : dataset prive {dataset}. Suite : python kaggle_tools.py push --resume -- <args>")


def _meta_value(meta: Path, key: str) -> str | None:
    match = re.search(rf"^{key}: (.*)$", meta.read_text(encoding="utf-8"), flags=re.M)
    return match.group(1).strip().strip("'\"") if match else None


def _rewrite(meta: Path, key: str, value: str) -> None:
    text = re.sub(rf"^{key}: .*$", f"{key}: {value}", meta.read_text(encoding="utf-8"), flags=re.M)
    meta.write_text(text, encoding="utf-8")


def merge_mlruns(src: Path, dst: Path) -> None:
    """Moves the Kaggle runs into the local store, fixing ids, paths and dead RUNNING runs."""
    dst.mkdir(exist_ok=True)
    local = {_meta_value(m, "name"): m.parent for m in dst.glob("*/meta.yaml") if _meta_value(m, "name")}
    for exp_meta in src.glob("*/meta.yaml"):
        name = _meta_value(exp_meta, "name")
        if exp_meta.parent.name in ("0", ".trash") or name is None:
            continue
        target = local.get(name)
        if target is None:
            target = dst / exp_meta.parent.name
            target.mkdir()
            shutil.copy2(exp_meta, target / "meta.yaml")
            _rewrite(target / "meta.yaml", "artifact_location", target.resolve().as_uri())
        for run_meta in exp_meta.parent.glob("*/meta.yaml"):
            run_dir = target / run_meta.parent.name
            if run_dir.exists():
                continue
            shutil.copytree(run_meta.parent, run_dir)
            meta = run_dir / "meta.yaml"
            _rewrite(meta, "experiment_id", f"'{target.name}'")
            _rewrite(meta, "artifact_uri", (run_dir / "artifacts").resolve().as_uri())
            if _meta_value(meta, "status") == "1":
                # still RUNNING: the watchdog ended the session, close it as KILLED
                stamps = [int(line.split()[0]) for f in (run_dir / "metrics").rglob("*") if f.is_file()
                          for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
                _rewrite(meta, "status", "5")
                _rewrite(meta, "end_time", str(max(stamps, default=int(time.time() * 1000))))
            print(f"mlruns   : {_meta_value(meta, 'run_name')} ajoute")


# --- bootstrap executed on Kaggle ------------------------------------------

BOOTSTRAP = '''\
# Generated by kaggle_tools.py (skill thibault-kaggle) from {project}. Do not edit.
import base64
import io
import os
import runpy
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
PROJECT = {project!r}
ENTRY = {entry!r}
ARGS = {args!r}
BUDGET_S = {budget_s}
RESUME = {resume}
LOCAL_RUNS = {local_runs!r}
PIP = {pip!r}
PAYLOAD = {payload!r}

work = Path("/kaggle/working")
work.mkdir(parents=True, exist_ok=True)
print(f"bootstrap : {{PROJECT}}, {{os.cpu_count()}} CPU, budget {{BUDGET_S / 3600:.2f}} h, reprise={{RESUME}}", flush=True)

if RESUME:
    # Previous version of this kernel attached as input by push --resume, or the
    # rescue dataset built by kaggle_tools.py rescue when that version had crashed
    rescue = Path("/tmp/rescue")
    for archive in Path("/kaggle/input").rglob("rescue.zip"):
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(rescue)
    roots = [s.parent for base in (Path("/kaggle/input"), rescue) if base.is_dir() for s in base.rglob("STATUS.txt")]
    for previous in roots:
        for sub in ("outputs", "mlruns"):
            if (previous / sub).is_dir():
                shutil.copytree(previous / sub, work / sub, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("checkpoint_last.pt"))
        print(f"bootstrap : sorties precedentes reprises depuis {{previous}}", flush=True)

for name in LOCAL_RUNS:
    (work / "outputs" / "logs" / name).mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as archive:
    archive.extractall(work)
if not any((work / m).exists() for m in (".git", "pyproject.toml", "setup.py", "requirements.txt")):
    (work / "requirements.txt").touch()  # project marker for RunLogger

try:
    import mlflow  # noqa: F401
    PIP = PIP[1:]
except ImportError:
    pass
if PIP:
    print(f"bootstrap : pip install {{' '.join(PIP)}}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], check=False)

os.environ["TZ"] = "Europe/Paris"  # run.log timestamps in Thibault's local time, not UTC
time.tzset()
os.environ["MLFLOW_EXPERIMENT_NAME"] = PROJECT
os.environ["KAGGLE_DEADLINE"] = str(T0 + BUDGET_S)
os.environ["TRAIN_RESUME"] = "1" if RESUME else "0"
os.chdir(work)
sys.path.insert(0, str(work))
sys.argv = [ENTRY, *ARGS]
print(f"bootstrap : pret en {{time.time() - T0:.0f}} s, lancement de {{ENTRY}}", flush=True)
if ENTRY.endswith(".py"):
    runpy.run_path(ENTRY, run_name="__main__")
else:
    runpy.run_module(ENTRY, run_name="__main__", alter_sys=True)
'''


# --- CLI -------------------------------------------------------------------


def main() -> None:
    argv = sys.argv[1:]
    train_args: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, train_args = argv[:cut], argv[cut + 1:]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init")
    p.add_argument("--user", default="thibaultgarel")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    sub.add_parser("quota").set_defaults(func=cmd_quota)

    p = sub.add_parser("estimate")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--epoch-s", type=float, help="seconds per epoch measured locally (eval included)")
    p.add_argument("--t4-epoch-s", type=float, help="seconds per epoch measured on a Kaggle T4")
    p.add_argument("--speedup", default="1.0,3.0", help="T4 vs 1660 Ti range, low,high")
    p.add_argument("--setup-min", type=float, default=SETUP_MIN, help="boot, pip and data per session")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("push")
    p.add_argument("--hours", type=float, help="session budget, default the max allowed")
    p.add_argument("--resume", action="store_true", help="continue from the last COMPLETE version")
    p.add_argument("--cpu", action="store_true", help="CPU session, no GPU quota spent")
    p.add_argument("--entry", help="train.py, src/train.py, or a module like src.train")
    p.add_argument("--pip", action="append", default=[], help="extra package to install on Kaggle")
    p.set_defaults(func=cmd_push)

    sub.add_parser("status").set_defaults(func=cmd_status)

    p = sub.add_parser("wait")
    p.add_argument("--max-hours", type=float, default=13)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("fetch")
    p.add_argument("--with-checkpoints", action="store_true")
    p.set_defaults(func=cmd_fetch)

    sub.add_parser("rescue").set_defaults(func=cmd_rescue)

    args = parser.parse_args(argv)
    args.train_args = train_args
    args.func(args)


if __name__ == "__main__":
    main()
