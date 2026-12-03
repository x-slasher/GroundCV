"""The DSPy program for one target prompt (Stage 8, build 3).

DSPy optimizes the predictor's instructions and few-shot demos. The program never uses DSPy's
own prompt format: `forward` renders the predictor's current instructions and demos into a
plain GroundCV prompt file and runs the real runtime path (`route()` or `parse_answers()`
through `core/llm.py`, JSON schema in Ollama's `format` field) with that file. So what DSPy
scores is exactly what the app would run.

A successful call is recorded in DSPy's trace with the model's validated JSON reply, which is
how BootstrapFewShot collects demos: each demo is a train example the model got right.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from core.config import Settings
from core.llm import DEFAULT_MAX_OUTPUT_TOKENS, LLMClient, LLMError, OllamaClient, Schema
from evals.prompt_evals import load_answers, load_routing, run_answers, run_routing
from optimize.data import INPUT_FIELDS, OptExample, PromptName
from optimize.lm import CallBudget
from optimize.render import render_candidate

LLMFactory = Callable[[], AbstractAsyncContextManager[LLMClient]]


class BudgetExhausted(LLMError):
    """The run's call cap was reached; the case is scored as failed without a call."""


class CapturingLLM:
    """Counts calls against the budget and keeps the last validated reply for the prompt."""

    def __init__(self, inner: LLMClient, prompt: str, budget: CallBudget) -> None:
        self.inner = inner
        self.prompt = prompt
        self.budget = budget
        self.reply = ""

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        if not self.budget.take():
            raise BudgetExhausted("call budget reached")
        result = await self.inner.chat(
            prompt_name, messages, schema, temperature, max_output_tokens=max_output_tokens
        )
        if prompt_name == self.prompt:
            data = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
            self.reply = json.dumps(data, ensure_ascii=False)
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.inner.embed(texts)


@dataclass
class RunResult:
    ok: bool
    reply: str = ""


def ollama_factory(settings: Settings) -> LLMFactory:
    @asynccontextmanager
    async def make() -> AsyncIterator[LLMClient]:
        async with OllamaClient(settings) as client:
            yield client

    return make


class CandidateRunner:
    """Runs one eval case with a candidate prompt text through the runtime path."""

    def __init__(self, prompt: PromptName, budget: CallBudget, llm_factory: LLMFactory) -> None:
        self.prompt = prompt
        self.budget = budget
        self.llm_factory = llm_factory
        if prompt == "route":
            data = load_routing()
            self.routing_cases = {c.id: c for c in data.cases}
            self.situations = data.situations
        else:
            answers = load_answers()
            self.answer_cases = {c.id: c for c in answers.cases}
            self.item_sets = answers.item_sets

    def __deepcopy__(self, memo: dict) -> CandidateRunner:
        return self

    def __call__(self, text: str, case_id: str) -> RunResult:
        return asyncio.run(self.run(text, case_id))

    async def run(self, text: str, case_id: str) -> RunResult:
        from optimize.render import prompt_override

        async with self.llm_factory() as client:
            llm = CapturingLLM(client, self.prompt, self.budget)
            with prompt_override(self.prompt, text):
                if self.prompt == "route":
                    case = self.routing_cases[case_id]
                    result = await run_routing(llm, [case], self.situations)
                else:
                    case = self.answer_cases[case_id]
                    result = await run_answers(llm, [case], self.item_sets)
        return RunResult(result.results[0].ok, llm.reply)


def signature(prompt: PromptName, task: str) -> Any:
    import dspy

    fields: dict[str, Any] = {
        name: (str, dspy.InputField(desc=f"the <{name}> block the model reads"))
        for name in INPUT_FIELDS[prompt]
    }
    fields["reply"] = (str, dspy.OutputField(desc="the JSON reply that matches the schema"))
    return dspy.Signature(fields, task)


def make_program(prompt: PromptName, current: str, runner: CandidateRunner) -> Any:
    import dspy

    from optimize.render import split_prompt

    task = split_prompt(current).task

    class PromptProgram(dspy.Module):
        """Renders the predictor's instructions and demos into a GroundCV prompt file and runs
        the real runtime path with it."""

        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(signature(prompt, task))

        def candidate_text(self) -> str:
            return candidate_from(prompt, current, self.predict)

        def forward(self, **inputs: Any) -> Any:
            result = runner(self.candidate_text(), inputs["case_id"])
            if result.ok and result.reply and dspy.settings.trace is not None:
                shown = {k: inputs[k] for k in INPUT_FIELDS[prompt]}
                dspy.settings.trace.append((self.predict, shown, {"reply": result.reply}))
            return dspy.Prediction(reply=result.reply, ok=result.ok)

    return PromptProgram()


def candidate_from(prompt: PromptName, current: str, predictor: Any) -> str:
    """The prompt file for a predictor's instructions and demos."""
    demos = []
    for demo in predictor.demos:
        reply = demo.get("reply", "") if hasattr(demo, "get") else ""
        variables = {k: demo.get(k, "") for k in INPUT_FIELDS[prompt]}
        if reply and variables.get("user_message"):
            demos.append((variables, reply))
    return render_candidate(current, predictor.signature.instructions, demos)


def to_dspy(examples: list[OptExample]) -> list[Any]:
    import dspy

    out = []
    for ex in examples:
        out.append(
            dspy.Example(case_id=ex.case_id, **ex.variables).with_inputs(
                "case_id", *ex.variables.keys()
            )
        )
    return out


def metric(example: Any, prediction: Any, trace: Any = None) -> float:
    return 1.0 if getattr(prediction, "ok", False) else 0.0
