"""Helpers shared by the Stage 0 tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel

from core.config import Settings

SAMPLES_PATH = Path(__file__).parent / "token_samples.yaml"
TOKEN_REFS_PATH = Path(__file__).parent / "token_refs.json"


class Ping(BaseModel):
    ok: bool
    word: str


def settings(**overrides: object) -> Settings:
    return Settings(**overrides)  # type: ignore[arg-type]


def chat_reply(content: str, **extra: object) -> dict:
    return {
        "model": "test",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "prompt_eval_count": 10,
        "prompt_eval_duration": 1_000_000,
        "eval_count": 5,
        "eval_duration": 1_000_000,
        **extra,
    }


class Recorder:
    """A MockTransport handler that replays responses and records request bodies."""

    def __init__(self, responses: list[dict] | Callable[[httpx.Request], httpx.Response]):
        self.responses = responses
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        if callable(self.responses):
            return self.responses(request)
        return httpx.Response(200, json=self.responses[len(self.requests) - 1])

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def build_tiny_onnx(path: Path) -> None:
    """Write a tiny ONNX model: Y = X + 1 on a float vector of length 3."""
    import onnx
    from onnx import TensorProto, helper

    one = helper.make_tensor("one", TensorProto.FLOAT, [3], [1.0, 1.0, 1.0])
    node = helper.make_node("Add", ["X", "one"], ["Y"])
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3])],
        initializer=[one],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def write_registry(path: Path, name: str, files: list[dict]) -> Path:
    import yaml

    path.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "name": name,
                        "repo": "example/tiny",
                        "revision": "0" * 40,
                        "kind": "test",
                        "files": files,
                    }
                ]
            }
        )
    )
    return path
