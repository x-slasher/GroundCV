"""Load ONNX models from GROUNDCV_HOME/models, offline only (hard rule 5, R18).

`HF_HUB_OFFLINE=1` is set when this module is imported, before onnxruntime or tokenizers are
imported (both are imported lazily inside functions). Downloads happen only at install time
through scripts/download_models.py; this module never downloads anything.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import hashlib  # noqa: E402
import logging  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import yaml  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from core.config import get_settings  # noqa: E402

log = logging.getLogger(__name__)

REGISTRY_PATH = Path(__file__).parent / "registry.yaml"
DOWNLOAD_HINT = "uv run python scripts/download_models.py"


class ModelMissing(Exception):
    """A registered model's files are not installed."""


class ModelChecksumError(ModelMissing):
    """A model file exists but its SHA-256 does not match the registry."""


class ModelFile(BaseModel):
    path: str
    sha256: str
    size: int = 0


class ModelSpec(BaseModel):
    name: str
    repo: str
    revision: str
    kind: str = ""  # reranker, nli, test
    license: str = ""
    files: list[ModelFile]


def load_registry(path: Path | None = None) -> list[ModelSpec]:
    data = yaml.safe_load((path or REGISTRY_PATH).read_text(encoding="utf-8")) or {}
    return [ModelSpec.model_validate(m) for m in data.get("models") or []]


def get_spec(name: str, registry: Path | None = None) -> ModelSpec:
    for spec in load_registry(registry):
        if spec.name == name:
            return spec
    raise ModelMissing(f"Model '{name}' is not in the model registry.")


def models_dir(home: Path | None = None) -> Path:
    return (home.expanduser() / "models") if home else get_settings().models_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=128)
def _verified(path: str, mtime_ns: int, size: int, expected: str) -> bool:
    return sha256_file(Path(path)) == expected.lower()


def resolve(name: str, *, home: Path | None = None, registry: Path | None = None) -> Path:
    """Return the model's folder after checking every file exists and matches its checksum."""
    spec = get_spec(name, registry)
    folder = models_dir(home) / spec.name
    for item in spec.files:
        file = folder / item.path
        if not file.is_file():
            raise ModelMissing(
                f"Model '{name}' is not installed (missing {item.path}). Download it with: "
                f"{DOWNLOAD_HINT}"
            )
        stat = file.stat()
        if not _verified(str(file), stat.st_mtime_ns, stat.st_size, item.sha256):
            raise ModelChecksumError(
                f"Model file {item.path} for '{name}' does not match its checksum. "
                f"Delete it and download again with: {DOWNLOAD_HINT}"
            )
    return folder


def is_installed(name: str, *, home: Path | None = None, registry: Path | None = None) -> bool:
    try:
        resolve(name, home=home, registry=registry)
    except ModelMissing:
        return False
    return True


def load_onnx_session(
    name: str,
    file: str | None = None,
    *,
    home: Path | None = None,
    registry: Path | None = None,
    num_threads: int | None = None,
) -> Any:
    """Verify and load an ONNX model on CPU. `file` defaults to the first .onnx file listed."""
    folder = resolve(name, home=home, registry=registry)
    spec = get_spec(name, registry)
    if file is None:
        onnx_files = [f.path for f in spec.files if f.path.endswith(".onnx")]
        if not onnx_files:
            raise ModelMissing(f"Model '{name}' lists no .onnx file.")
        file = onnx_files[0]
    import onnxruntime as ort

    options = ort.SessionOptions()
    threads = num_threads or get_settings().onnx_threads
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    log.info("loading onnx model name=%s", name)
    return ort.InferenceSession(
        str(folder / file), sess_options=options, providers=["CPUExecutionProvider"]
    )


def load_tokenizer(
    name: str,
    file: str = "tokenizer.json",
    *,
    home: Path | None = None,
    registry: Path | None = None,
) -> Any:
    """Load a `tokenizers` tokenizer from a verified local file (never from the Hub)."""
    folder = resolve(name, home=home, registry=registry)
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(folder / file))
