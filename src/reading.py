"""Step 2: read the words a prompt lights up in the middle layers.

Nothing is changed in the model here: one forward pass, then each layer's residual
is mapped through J_l and the model's own unembedding. The same reading is done with
three lenses side by side, ours, the Neuronpedia reference, and the plain logit lens
(J = I) as the baseline the J-lens is meant to beat.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.jlens.lens import JacobianLens


def chat_text(tokenizer, message: str) -> str:
    """The prompt as the model sees it in a chat, ending where the answer starts."""
    if not getattr(tokenizer, "chat_template", None):
        return message  # tiny model of the smoke test
    messages = [{"role": "user", "content": message}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def decode(tokenizer, token_id: int) -> str:
    return tokenizer.decode([int(token_id)]).replace("\n", "\\n")


def top_words(logits: torch.Tensor, tokenizer, k: int) -> list[str]:
    return [decode(tokenizer, i) for i in logits.topk(k).indices.tolist()]


def read_prompt(
    model,
    lenses: dict[str, JacobianLens],
    message: str,
    layers: list[int],
    n_positions: int,
    k: int,
) -> dict:
    """Top-k words per lens, per layer, at the last `n_positions` tokens of the prompt.

    The key "logit lens" in `lenses` is read without J (use_jacobian=False).
    """
    text = chat_text(model.tokenizer, message)
    positions = list(range(-n_positions, 0))
    result: dict = {"message": message, "layers": layers, "lenses": {}}
    for name, lens in lenses.items():
        lens_logits, model_logits, input_ids = lens.apply(
            model,
            text,
            layers=layers,
            positions=positions,
            max_seq_len=512,
            use_jacobian=name != "logit lens",
        )
        result["lenses"][name] = {
            str(layer): [top_words(row, model.tokenizer, k) for row in lens_logits[layer]]
            for layer in layers
        }
        result["tokens"] = [decode(model.tokenizer, t) for t in input_ids[0, positions].tolist()]
        result["model_next"] = [top_words(row, model.tokenizer, k) for row in model_logits]
    return result


def overlap(a: list[str], b: list[str]) -> float:
    return len(set(a) & set(b)) / max(len(a), 1)


def overlap_by_layer(result: dict, lens_a: str, lens_b: str) -> dict[int, float]:
    """Mean top-k overlap between two lenses over the read positions, per layer."""
    out = {}
    for layer in result["layers"]:
        rows_a = result["lenses"][lens_a][str(layer)]
        rows_b = result["lenses"][lens_b][str(layer)]
        out[layer] = sum(overlap(a, b) for a, b in zip(rows_a, rows_b, strict=True)) / len(rows_a)
    return out


def relative_distance(ours: JacobianLens, reference: JacobianLens) -> dict[int, float]:
    """||J_ours - J_ref|| / ||J_ref|| per shared layer, how far the two fits are."""
    out = {}
    for layer in ours.source_layers:
        if layer in reference.jacobians:
            ref = reference.jacobians[layer].float()
            out[layer] = ((ours.jacobians[layer].float() - ref).norm() / ref.norm()).item()
    return out


def write_markdown(results: list[dict], path: Path, top: int = 5) -> None:
    """One table per prompt: the last position, every layer, every lens side by side."""
    lines = ["# What the middle layers read", ""]
    for result in results:
        names = list(result["lenses"])
        lines += [
            f"## {result['message']}",
            "",
            (
                f"Last prompt token: `{result['tokens'][-1]}`. The model's own next token: "
                + ", ".join(f"`{w}`" for w in result["model_next"][-1][:top])
            ),
            "",
            "| Layer | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
        ]
        for layer in result["layers"]:
            cells = [
                ", ".join(f"`{w}`" for w in result["lenses"][name][str(layer)][-1][:top]) for name in names
            ]
            lines.append(f"| {layer} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_json(results: list[dict], path: Path) -> None:
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


def log_artifact(run, path: Path) -> None:
    """RunLogger has no artifact method, reuse its MLflow handle when it is open."""
    if getattr(run, "_mlflow", None) is not None:
        run._mlflow_safe(run._mlflow.log_artifact, str(path))


def load_reference(cfg) -> JacobianLens | None:
    """The Neuronpedia lens of the same model (406 MB, every layer but the last)."""
    if not cfg.REFERENCE_FILE:
        return None
    from huggingface_hub import hf_hub_download

    return JacobianLens.load(hf_hub_download(cfg.REFERENCE_REPO, cfg.REFERENCE_FILE))


def read_and_report(run, cfg, model, ours: JacobianLens | None, reference: JacobianLens | None) -> list[dict]:
    """Reads every READ_PROMPTS message, logs the comparisons, writes the tables."""
    lenses: dict[str, JacobianLens] = {}
    if ours is not None:
        lenses["J-lens (ours)"] = ours
    if reference is not None:
        lenses["J-lens (Neuronpedia)"] = reference
    if not lenses:
        raise ValueError("no lens to read with")
    lenses["logit lens"] = next(iter(lenses.values()))  # same forward pass, J skipped

    layers = [l for l in cfg.SOURCE_LAYERS if all(l in lens.jacobians for lens in lenses.values())]
    if ours is not None and reference is not None:
        distances = relative_distance(ours, reference)
        for layer, value in distances.items():
            run.metric(step=layer, **{"compare/rel_distance_vs_reference": value})
        mean = sum(distances.values()) / len(distances)
        run.log(f"ecart    : ||J_nous - J_ref|| / ||J_ref|| = {mean:.3f} en moyenne sur {len(distances)} couches")

    results = [
        read_prompt(model, lenses, message, layers, cfg.READ_POSITIONS, cfg.TOP_K)
        for message in cfg.READ_PROMPTS
    ]
    pairs = [("J-lens (ours)", "J-lens (Neuronpedia)"), ("J-lens (ours)", "logit lens")]
    for lens_a, lens_b in pairs:
        if lens_a not in lenses or lens_b not in lenses:
            continue
        key = "compare/top_k_overlap_vs_reference" if "Neuronpedia" in lens_b else "compare/top_k_overlap_vs_logit_lens"
        per_layer = {l: 0.0 for l in layers}
        for result in results:
            for layer, value in overlap_by_layer(result, lens_a, lens_b).items():
                per_layer[layer] += value / len(results)
        for layer, value in per_layer.items():
            run.metric(step=layer, **{key: value})
        run.log(f"accord   : {lens_a} vs {lens_b}, top-{cfg.TOP_K} commun a "
                f"{100 * sum(per_layer.values()) / len(per_layer):.0f} % en moyenne")

    for result in results:
        run.log(f"lecture  : \"{result['message']}\"")
        for layer in layers[:: max(1, len(layers) // 6)]:
            words = ", ".join(result["lenses"][next(iter(lenses))][str(layer)][-1][:6])
            run.log(f"  couche {layer:>2d} : {words}")

    md_path = run.results_dir / "readout.md"
    json_path = run.results_dir / "readout.json"
    write_markdown(results, md_path)
    write_json(results, json_path)
    for path in (md_path, json_path):
        log_artifact(run, path)
    run.log(f"tableaux : {md_path}")
    return results
