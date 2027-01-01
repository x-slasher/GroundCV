"""Settings with environment overrides.

Environment variables: GROUNDCV_MODEL, GROUNDCV_EMBED_MODEL, OLLAMA_HOST, GROUNDCV_HOME,
plus GROUNDCV_<FIELD> for every other field (for example GROUNDCV_NUM_CTX).
GROUNDCV_TRACE=1 turns on developer timing traces (core/tracing.py; read there, not here).
GROUNDCV_TRAINING_CAPTURE=1 is the Stage 9 developer capture flag (core/capture.py, R13).
GROUNDCV_HELPER_MODEL names an optional helper model for three JSON prompts (DECISIONS 40).
"""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GROUNDCV_", extra="ignore")

    # Models and Ollama
    model: str = "gemma4:e4b"  # chosen by the Stage 0 benchmark (DECISIONS.md "Default model")
    # DECISIONS 40: optional helper for route, parse_answers and extract_jd only; empty = off
    helper_model: str = ""
    embed_model: str = "qwen3-embedding:0.6b"
    # The model words what is said back to an answer; code checks it (docs/TASKS.md, task 4).
    natural_replies: bool = False
    ollama_host: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias=AliasChoices("OLLAMA_HOST", "GROUNDCV_OLLAMA_HOST"),
    )
    home: Path = Path("~/.groundcv")

    # LLM call settings
    num_ctx: int = 4096
    # 0 = automatic: Ollama picks the number for this computer. A fixed number above the CPUs a
    # computer has makes the threads wait for each other, and replies then time out.
    num_thread: int = Field(default=0, ge=0)
    llm_timeout_s: float = 300.0
    llm_connect_timeout_s: float = 5.0
    chars_per_token: float = 3.85  # R63: set from tests/stage0/token_refs.json
    # Stage 11: chat requests one client keeps in flight at once (1 = one after another).
    # Ollama runs two at once only with OLLAMA_NUM_PARALLEL=2; otherwise it queues them.
    # Default 1 by the S11-L02 rule: 2 was only 4% faster on the reference CPU, below the 15%
    # bar (evals/reports/stage11_parallel.json).
    llm_parallel: int = Field(default=1, ge=1)
    # Stage 11: Ollama `keep_alive` sent with every chat request; empty sends none
    keep_alive: str = "30m"

    # Matching, editing and verification thresholds
    tau_low: float = 0.35  # fixed in v1 (R65)
    reranker: str = "jina-reranker-v1-tiny-en"  # registry name; empty switches it off (R24)
    rerank_low: float = 0.55  # tuned in Stage 2 (evals/reports/stage2_ablation.md)
    rerank_high: float = 0.60  # tuned in Stage 2 (evals/reports/stage2_ablation.md)
    # Stage 13: the main model also judges items that describe a skill ("concurrency") when the
    # reranker finds no similar wording; named tools are still decided without it
    judge_described: bool = True
    nli_model: str = "nli-deberta-v3-small"  # adopted in Stage 4; empty switches it off (R24)
    nli_pass: float = 0.80
    nli_fail: float = 0.50

    # Sessions and files
    session_ttl_hours: int = 24
    max_upload_mb: int = 10
    # Reading a PDF CV (Stage 19): its own process, ended at these limits
    pdf_max_pages: int = 15
    pdf_timeout_s: int = 40
    pdf_memory_mb: int = 2048
    max_unzipped_mb: int = 50
    # One message or job post. A long job post is about 10,000 characters.
    max_message_chars: int = 50_000
    soffice_timeout_s: int = 60

    # Web server (Stage 6): this machine only (hard rule 5)
    api_host: str = "127.0.0.1"
    api_port: int = 8080

    # Stage 9 developer flag (R13): off by default, source checkouts only (core/capture.py)
    training_capture: bool = False

    # Stage 10 limited agent loop for free-form change requests (conversation/agent.py).
    # GROUNDCV_AGENT=on|off; the default follows the S10-L01 adoption decision (build 8):
    # adopted 2026-12-02, test split 0.789 on vs 0.367 off, zero violations
    # (evals/reports/stage10_agent.json).
    agent: bool = True

    # Test hooks (R44). `llm` is honoured only when `testing` is true.
    llm: str = ""
    testing: bool = False

    @field_validator("ollama_host")
    @classmethod
    def _ollama_on_this_machine(cls, value: str) -> str:
        """Hard rule 5: the only run-time network calls go to Ollama on this machine."""
        url = normalise_host(value)
        if not is_loopback_url(url):
            raise ValueError(
                "OLLAMA_HOST must point to this machine (127.0.0.1, ::1 or localhost). "
                "GroundCV sends your data nowhere else."
            )
        return url

    @field_validator("api_host")
    @classmethod
    def _api_on_this_machine(cls, value: str) -> str:
        """Hard rule 5: the API binds to 127.0.0.1 only."""
        if value.strip() not in ("127.0.0.1", "localhost"):
            raise ValueError("The GroundCV server only listens on 127.0.0.1 (this machine).")
        return "127.0.0.1"

    @property
    def home_dir(self) -> Path:
        return self.home.expanduser()

    @property
    def ollama_threads(self) -> dict[str, int]:
        """The thread option of an Ollama request; none when automatic, so that Ollama decides."""
        return {"num_thread": self.num_thread} if self.num_thread else {}

    @property
    def onnx_threads(self) -> int:
        """Threads for the small ONNX models: at most 6, and never more than there are CPUs."""
        return self.num_thread or min(6, os.cpu_count() or 1)

    @property
    def models_dir(self) -> Path:
        return self.home_dir / "models"


def normalise_host(value: str) -> str:
    """Accept Ollama's own OLLAMA_HOST forms: add a missing scheme, and map the
    all-interfaces bind address (0.0.0.0 or ::) to this machine."""
    url = value.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    parts = urlsplit(url)
    if parts.hostname in ("0.0.0.0", "::"):
        port = f":{parts.port}" if parts.port else ""
        url = f"{parts.scheme}://127.0.0.1{port}"
    return url


def is_loopback_url(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def get_settings() -> Settings:
    """Read settings fresh from the environment."""
    return Settings()
