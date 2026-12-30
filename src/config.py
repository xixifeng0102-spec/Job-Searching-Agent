"""Configuration loader — reads config.yaml + build_model() factory.

The runtime section is injected by CLI flags, never serialised to YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Config sub-models
# ---------------------------------------------------------------------------


class LimitsConfig(BaseModel):
    max_llm_usd: float = 2.0
    max_iterations: int = 30
    max_jobs_per_source: int = 100
    request_timeout_seconds: int = 30
    classified_rate_threshold: float = 0.10


class FeaturesConfig(BaseModel):
    render: bool = True


class ObservabilityConfig(BaseModel):
    langfuse_enabled: bool = False
    jsonl_log_dir: str = "logs"


class RuntimeConfig(BaseModel):
    """Injected by CLI flags (--fixtures / --mock-llm), not from YAML."""

    fixtures_dir: Path | None = None
    mock_llm: bool = False

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Top-level Config
# ---------------------------------------------------------------------------


class Config(BaseModel):
    model: str = "deepseek:deepseek-chat"
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    sources: list[str] = Field(default_factory=lambda: ["fiveone_job"])
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(path: Path | str = "config.yaml") -> Config:
    """Load config from a YAML file.  Returns defaults if the file is missing."""
    path = Path(path)
    if path.exists():
        raw: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    else:
        raw = {}

    # runtime is never read from YAML — always default
    raw.pop("runtime", None)
    return Config(**raw)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

# Provider prefix → (PydanticAI provider literal, optional base_url override)
_PROVIDER_MAP: dict[str, str] = {
    "deepseek": "deepseek",
    "openai": "openai",
    "anthropic": "anthropic",
    "qwen": "openai",  # Qwen uses OpenAI-compatible API
    "glm": "openai",  # GLM/ZhipuAI uses OpenAI-compatible API
    "kimi": "openai",  # Moonshot/Kimi uses OpenAI-compatible API
}

# Providers that need custom base_url via openai.AsyncOpenAI
_CUSTOM_BASE_URLS: dict[str, str] = {
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "kimi": "https://api.moonshot.cn/v1",
}

_API_KEY_ENV_VARS: dict[str, str] = {
    "qwen": "DASHSCOPE_API_KEY",
    "glm": "GLM_API_KEY",
    "kimi": "KIMI_API_KEY",
}


def build_model(config: Config) -> Any:
    """Build a PydanticAI model instance from the config model string.

    When ``config.runtime.mock_llm`` is True, returns a ``TestModel`` for
    fully offline unit testing.

    The model string format is ``provider:model-name``, e.g.
    ``deepseek:deepseek-chat`` or ``openai:gpt-4o-mini``.
    """
    if config.runtime.mock_llm:
        from pydantic_ai.models.test import TestModel

        return TestModel()

    model_str = config.model
    if ":" not in model_str:
        raise ValueError(f"Model string must be 'provider:model-name', got: {model_str!r}")

    provider_prefix, model_name = model_str.split(":", 1)

    if provider_prefix not in _PROVIDER_MAP:
        raise ValueError(
            f"Unsupported model provider: {provider_prefix!r}. "
            f"Supported: {', '.join(sorted(_PROVIDER_MAP))}"
        )

    pydantic_ai_provider = _PROVIDER_MAP[provider_prefix]

    # Providers with custom base_url need a manual AsyncOpenAI client
    if provider_prefix in _CUSTOM_BASE_URLS:
        import os

        from openai import AsyncOpenAI

        from pydantic_ai.models.openai import OpenAIModel
        from pydantic_ai.providers.openai import OpenAIProvider

        api_key = os.environ.get(_API_KEY_ENV_VARS[provider_prefix], "")
        client = AsyncOpenAI(
            base_url=_CUSTOM_BASE_URLS[provider_prefix],
            api_key=api_key,
        )
        return OpenAIModel(model_name, provider=OpenAIProvider(openai_client=client))

    if pydantic_ai_provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel

        return AnthropicModel(model_name)

    # openai / deepseek — use built-in provider literal
    from pydantic_ai.models.openai import OpenAIModel

    return OpenAIModel(model_name, provider=pydantic_ai_provider)
