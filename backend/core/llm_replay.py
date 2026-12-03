"""Record and replay LLM responses (R33).

`RecordingLLM` wraps any `LLMClient` and stores each response under a key made of the
prompt name, the SHA-256 of the fixed prompt part (system messages plus the schema) and the
SHA-256 of the variable part (all other messages plus the temperature). `ReplayLLM` serves
those recordings and raises `ReplayMissing` for an unknown key, so editing a prompt
invalidates its recordings. Recordings are made from synthetic data only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from core import tracing
from core.llm import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    LLMClient,
    Schema,
    parse_reply,
    schema_json,
    schema_name,
)

DEFAULT_REPLAY_DIR = Path(__file__).resolve().parent.parent / "tests" / "eval" / "replay"


class ReplayMissing(LookupError):
    """No recording for this call (new input, or the prompt changed since recording)."""


def _sha(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def call_key(
    prompt_name: str, messages: list[dict], schema: Schema | None, temperature: float
) -> tuple[str, str]:
    fixed = [m for m in messages if m.get("role") == "system"]
    variable = [m for m in messages if m.get("role") != "system"]
    fixed_hash = _sha(
        {
            "prompt": prompt_name,
            "fixed": fixed,
            "schema": schema_json(schema) if schema is not None else None,
        }
    )
    variables_hash = _sha({"variable": variable, "temperature": temperature})
    return fixed_hash, variables_hash


def _path(root: Path, prompt_name: str, fixed_hash: str, variables_hash: str) -> Path:
    return root / prompt_name / f"{fixed_hash[:16]}_{variables_hash[:16]}.json"


def _embed_path(root: Path, model: str, text: str) -> Path:
    return root / "_embed" / f"{_sha({'model': model, 'text': text})[:32]}.json"


class RecordingLLM:
    def __init__(
        self, inner: LLMClient, root: Path = DEFAULT_REPLAY_DIR, embed_model: str = ""
    ) -> None:
        self.inner = inner
        self.root = Path(root)
        self.embed_model = embed_model or getattr(inner, "embed_model", "")
        self.written: list[Path] = []

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        result = await self.inner.chat(
            prompt_name, messages, schema, temperature, max_output_tokens=max_output_tokens
        )
        fixed_hash, variables_hash = call_key(prompt_name, messages, schema, temperature)
        stored = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
        path = _path(self.root, prompt_name, fixed_hash, variables_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "prompt_name": prompt_name,
                    "fixed_sha256": fixed_hash,
                    "variables_sha256": variables_hash,
                    "schema": schema_name(schema),
                    "response": stored,
                },
                indent=1,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        self.written.append(path)
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = await self.inner.embed(texts)
        for text, vector in zip(texts, vectors, strict=True):
            path = _embed_path(self.root, self.embed_model, text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"vector": vector}) + "\n", encoding="utf-8")
            self.written.append(path)
        return vectors


class ReplayLLM:
    def __init__(self, root: Path = DEFAULT_REPLAY_DIR, embed_model: str = "") -> None:
        self.root = Path(root)
        self.embed_model = embed_model

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        with tracing.span(
            "llm.chat", prompt=prompt_name, model="replay", schema_call=schema is not None
        ):
            return self._replay(prompt_name, messages, schema, temperature)

    def _replay(
        self, prompt_name: str, messages: list[dict], schema: Schema | None, temperature: float
    ) -> str | BaseModel | dict:
        fixed_hash, variables_hash = call_key(prompt_name, messages, schema, temperature)
        path = _path(self.root, prompt_name, fixed_hash, variables_hash)
        if not path.is_file():
            raise ReplayMissing(
                f"No recording for prompt '{prompt_name}' with these inputs. If the prompt "
                "changed, run scripts/rerecord.py."
            )
        response = json.loads(path.read_text(encoding="utf-8"))["response"]
        if schema is None:
            return response
        return parse_reply(json.dumps(response), schema)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            path = _embed_path(self.root, self.embed_model, text)
            if not path.is_file():
                raise ReplayMissing("No recorded embedding for this text.")
            out.append(json.loads(path.read_text(encoding="utf-8"))["vector"])
        return out
