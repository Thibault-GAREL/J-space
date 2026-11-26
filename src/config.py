"""Every setting of the project in one place.

Plain pydantic BaseModel, because the venv pytorch_py312 has no pydantic-settings.
`smoke_config()` gives the same settings shrunk for the local test on the tiny model.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Config(BaseModel):
    # --- model ---------------------------------------------------------------
    # The Hugging Face weights in bf16. Ollama's GGUF cannot be used: transformers
    # does not load a qwen3_5 GGUF, and 4-bit weights would not give the same derivatives.
    MODEL_ID: str = "Qwen/Qwen3.5-4B"
    RUN_NAME: str = "jlens-qwen3.5-4b"
    # A T4 has fp16 tensor cores but no native bf16. fp16 is tried first and the
    # script falls back to bfloat16 if the residual stream gets close to the fp16 limit.
    DTYPE: str = "float16"
    N_LAYERS: int = 32

    # --- which layers the lens reads ------------------------------------------
    # Middle band only. The first layers still parse tokens (the lens reads noise
    # there) and the last ones only word the next token. Starting at layer 10 also
    # shortens every backward pass by a third, since it stops at the lowest source layer.
    SOURCE_LAYERS: list[int] = Field(default_factory=lambda: list(range(10, 29)))
    TARGET_LAYER: int = 31

    # --- step 1, fitting J_l ----------------------------------------------------
    # Output dims per backward pass. On a T4 the cost per dim is the same at 2 or 32
    # (measured 0.08 s), and 2 keeps the retained graph at 9.7 GB out of 14.6.
    DIM_BATCH: int = 2
    # The fp16 backward of the Gated DeltaNet layers overflows on a few dims (2 of 1280
    # passes on a measured prompt). The backward is linear, so the cotangent is scaled
    # down by a power of two and the rows scaled back up, which is exact.
    COTANGENT_SCALE: float = 2.0**-6
    MAX_SEQ_LEN: int = 128
    SKIP_FIRST: int = 16
    MAX_PROMPTS: int = 1000
    # Same stop rule as the Neuronpedia lens of this model (it stopped at 417 prompts):
    # the mean of the last STOP_WINDOW relative changes falls under STOP_AT_DELTA.
    MIN_PROMPTS: int = 100
    STOP_AT_DELTA: float = 0.002
    STOP_WINDOW: int = 10

    # --- corpus, the same as the Neuronpedia lens -------------------------------
    DATASET_REPO: str = "Salesforce/wikitext"
    DATASET_FILE: str = "wikitext-103-raw-v1/train-00000-of-00002.parquet"
    MIN_CHARS: int = 600
    MAX_CHARS: int = 2000

    # --- reference lens, to check ours against ----------------------------------
    REFERENCE_REPO: str = "neuronpedia/jacobian-lens"
    REFERENCE_FILE: str = "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens.pt"

    # --- our lens, published once fitted (read_lens.py falls back to it) --------
    PUBLISHED_REPO: str = "Thibault-GAREL/qwen3.5-4b-jacobian-lens"
    PUBLISHED_FILE: str = "Qwen3.5-4B_jacobian_lens.pt"

    # --- step 2, reading ---------------------------------------------------------
    READ_PROMPTS: list[str] = Field(
        default_factory=lambda: ["Write me a short play about two friends who argue over a secret."]
    )
    READ_POSITIONS: int = 6  # last tokens of the prompt, where the answer gets planned
    TOP_K: int = 10


def smoke_config() -> Config:
    """Tiny CPU model, a few prompts, a loose stop rule: the whole pipeline in seconds."""
    return Config(
        MODEL_ID="tiny",
        RUN_NAME="jlens-tiny",
        DTYPE="float32",
        MAX_SEQ_LEN=64,
        SKIP_FIRST=4,
        MAX_PROMPTS=40,
        MIN_PROMPTS=8,
        STOP_AT_DELTA=0.02,
        STOP_WINDOW=3,
        REFERENCE_FILE="",
        PUBLISHED_REPO="",
        READ_POSITIONS=3,
        TOP_K=5,
    )


config = Config()
