"""The generic prompts J_l is averaged over.

Same corpus as the Neuronpedia lens of Qwen3.5-4B: wikitext-103, one paragraph per
prompt, cut to 2000 characters, then to 128 tokens by the tokenizer. Paragraphs are
taken in file order, so the list is the same on every machine and every resume.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Config

SMOKE_TEXT = (
    "The residual stream carries every token through the network. Each layer reads it, "
    "computes something and adds the result back. In the middle layers a few dozen "
    "concepts are active at once, and the lens tries to name them. "
)


def wikitext_prompts(cfg: Config, data_dir: Path) -> list[str]:
    """The first MAX_PROMPTS paragraphs long enough to fill MAX_SEQ_LEN tokens."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(cfg.DATASET_REPO, cfg.DATASET_FILE, repo_type="dataset", local_dir=data_dir)
    prompts: list[str] = []
    for text in pd.read_parquet(path, columns=["text"])["text"]:
        text = text.strip()
        if len(text) < cfg.MIN_CHARS or text.startswith("="):  # headings look like " = Title = "
            continue
        prompts.append(text[: cfg.MAX_CHARS])
        if len(prompts) == cfg.MAX_PROMPTS:
            break
    return prompts


def smoke_prompts(cfg: Config) -> list[str]:
    """Synthetic prompts for the tiny model, all different, all long enough."""
    words = SMOKE_TEXT.split()
    prompts = []
    for i in range(cfg.MAX_PROMPTS):
        shift = (7 * i) % len(words)
        rotated = " ".join(words[shift:] + words[:shift])
        prompts.append(f"Prompt {i}. {rotated}")
    return prompts
