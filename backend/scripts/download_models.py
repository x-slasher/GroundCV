"""Download the pinned ONNX models listed in core/models/registry.yaml (install time only).

Downloads the models GroundCV uses (the configured reranker and NLI model); `--all` adds the
evaluation-only candidates. Shows each model's size and asks before downloading, unless --yes.
With --dry-run it only prints what it would download (R32). Every file is checked against its
SHA-256.

This is the only module allowed to import huggingface_hub (R18).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import get_settings  # noqa: E402
from core.models.loader import (  # noqa: E402
    REGISTRY_PATH,
    ModelSpec,
    is_installed,
    load_registry,
    sha256_file,
)


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def ask(question: str) -> bool:
    try:
        answer = input(f"{question} [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def download(spec: ModelSpec, target: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import hf_hub_download

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        for item in spec.files:
            path = Path(
                hf_hub_download(
                    repo_id=spec.repo, filename=item.path, revision=spec.revision, local_dir=tmp
                )
            )
            got = sha256_file(path)
            if got != item.sha256.lower():
                raise SystemExit(
                    f"Checksum mismatch for {spec.name}/{item.path}. Nothing was installed."
                )
        for item in spec.files:
            dest = target / item.path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(Path(tmp) / item.path), dest)


def openvino_snapshot(hf_id: str, target: Path, *, yes: bool, dry_run: bool) -> str | None:
    """Stage 7 benchmark only (developer tool, never at app run time): download a
    pre-converted OpenVINO IR repository after showing its size and asking. Returns the
    commit it was downloaded at (recorded in the benchmark report), or None if skipped."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(hf_id, files_metadata=True)
    size = human_size(sum((s.size or 0) for s in info.siblings or []))
    if dry_run:
        print(f"Would download {hf_id} ({size}) at {info.sha} into {target}.")
        return None
    if not yes and not ask(f"Download {hf_id} ({size}) into {target}?"):
        print("Not downloaded.")
        return None
    snapshot_download(hf_id, revision=info.sha, local_dir=target)
    return info.sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="answer yes to every download")
    parser.add_argument("--dry-run", action="store_true", help="only print what would happen")
    parser.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    parser.add_argument("--home", type=Path, default=None)
    parser.add_argument(
        "--all", action="store_true", help="also the evaluation-only candidates (for CI and evals)"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    home = (args.home or settings.home).expanduser()
    specs = load_registry(args.registry)
    if not args.all and args.registry == REGISTRY_PATH:
        in_use = {settings.reranker, settings.nli_model} - {""}
        specs = [s for s in specs if s.name in in_use]
    if not specs:
        print("No ONNX models are registered yet. Nothing to download.")
        return 0
    failed = False
    for spec in specs:
        size = human_size(sum(f.size for f in spec.files))
        if is_installed(spec.name, home=home, registry=args.registry):
            print(f"{spec.name}: already installed.")
            continue
        line = f"{spec.name}: {spec.repo} at {spec.revision[:12]}, {size}"
        if args.dry_run:
            print(f"Would download {line}")
            continue
        if not args.yes and not ask(f"Download {line}?"):
            print(f"Skipped {spec.name}. GroundCV will run without it.")
            continue
        print(f"Downloading {spec.name}...")
        try:
            download(spec, home / "models" / spec.name)
        except Exception as exc:  # report and continue with the next model
            print(f"Download of {spec.name} failed: {type(exc).__name__}: {exc}")
            failed = True
            continue
        print(f"{spec.name}: installed and verified.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
