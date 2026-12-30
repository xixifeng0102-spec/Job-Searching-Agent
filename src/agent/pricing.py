"""Local token cost accounting — model pricing table + accumulator.

Prices are approximate USD per token.  Used by guardrails for real-time
budget capping (Langfuse async cost is too slow for that).
"""

from __future__ import annotations


# model_string → {input_usd_per_token, output_usd_per_token}
PRICING_TABLE: dict[str, dict[str, float]] = {
    # DeepSeek
    "deepseek:deepseek-chat": {
        "input_usd_per_token": 0.14e-6,
        "output_usd_per_token": 0.28e-6,
    },
    # OpenAI
    "openai:gpt-4o-mini": {
        "input_usd_per_token": 0.15e-6,
        "output_usd_per_token": 0.60e-6,
    },
    "openai:gpt-4o": {
        "input_usd_per_token": 2.50e-6,
        "output_usd_per_token": 10.0e-6,
    },
    # Anthropic
    "anthropic:claude-sonnet-4-6": {
        "input_usd_per_token": 3.0e-6,
        "output_usd_per_token": 15.0e-6,
    },
    "anthropic:claude-haiku-4-5": {
        "input_usd_per_token": 0.80e-6,
        "output_usd_per_token": 4.0e-6,
    },
    # Qwen
    "qwen:qwen-turbo": {
        "input_usd_per_token": 0.30e-6,
        "output_usd_per_token": 0.60e-6,
    },
    # GLM / ZhipuAI
    "glm:glm-4-flash": {
        "input_usd_per_token": 0.10e-6,
        "output_usd_per_token": 0.10e-6,
    },
    # Kimi / Moonshot
    "kimi:moonshot-v1-8k": {
        "input_usd_per_token": 0.17e-6,
        "output_usd_per_token": 0.17e-6,
    },
}

# Conservative fallback for unknown models
_FALLBACK_PRICING = {
    "input_usd_per_token": 5.0e-6,
    "output_usd_per_token": 15.0e-6,
}


class TokenAccumulator:
    """Accumulates token usage and converts to USD using the pricing table."""

    def __init__(self, model: str) -> None:
        self._pricing = PRICING_TABLE.get(model, _FALLBACK_PRICING)
        self.total_usd: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

    def add(self, *, input_tokens: int, output_tokens: int) -> None:
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_usd += (
            input_tokens * self._pricing["input_usd_per_token"]
            + output_tokens * self._pricing["output_usd_per_token"]
        )
