"""Stage 9 settings from training/config.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "training" / "config.yaml"
DATA_DIR = ROOT / "training" / "data"
OUT_DIR = ROOT / "training" / "out"


class ModelRef(BaseModel):
    ollama_tag: str = ""
    hf_repo: str = ""
    licence: str = ""


class Review(BaseModel):
    fraction: float = 0.10
    minimum: int = 30
    max_reject: float = 0.05


class Lora(BaseModel):
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str]


class Train(BaseModel):
    epochs: int = 2
    learning_rate: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 8
    val_fraction: float = 0.1
    max_length: int = 4096
    gradient_checkpointing: bool = False


class Export(BaseModel):
    quant: str = "Q4_K_M"
    name_prefix: str = "groundcv-ft"


class TrainingConfig(BaseModel):
    base: ModelRef
    teacher: ModelRef
    main_model: str = "gemma4:e4b"
    teach_per_task: int = 250
    allowed_licences: list[str]
    tasks: list[str]
    inputs_per_task: int
    seed: int
    review: Review
    lora: Lora
    train: Train
    export: Export
    # Inputs left out of a task's training set by their expected label (owner, 2026-12-01:
    # no off-topic chat in the routing set). Marked "excluded" without a model call.
    exclude: dict[str, list[str]] = Field(default_factory=dict)


class LicenceRefused(ValueError):
    pass


def load_config(path: Path = CONFIG_PATH) -> TrainingConfig:
    return TrainingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def check_licence(ref: ModelRef, config: TrainingConfig, what: str) -> None:
    """Stop unless the model's recorded licence is in the allowed list (PLAN 12: weights are
    checked individually on their model cards)."""
    if ref.licence not in config.allowed_licences:
        shown = ref.licence or "not recorded"
        raise LicenceRefused(
            f"The {what} model's licence is {shown}; allowed: "
            f"{', '.join(config.allowed_licences)}. Check its model card and record the licence "
            "in training/config.yaml."
        )
