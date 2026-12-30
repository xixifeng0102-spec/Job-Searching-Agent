"""Scripted FunctionModel for --mock-llm E2E smoke tests.

Calls tools in a realistic sequence:
  expand_query → (search_jobs → fetch_and_classify) × N → DONE

Produces deterministic results from fixtures, exercising the full pipeline offline.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage


def _usage() -> RequestUsage:
    return RequestUsage(input_tokens=10, output_tokens=10)


def _tool_call(name: str, args: dict[str, Any]) -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(tool_name=name, args=args)],
        usage=_usage(),
        model_name="mock-orchestrator",
    )


def _text(content: str) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=content)],
        usage=_usage(),
        model_name="mock-orchestrator",
    )


def _last_tool_return(messages: list[ModelMessage]) -> ToolReturnPart | None:
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            for part in reversed(msg.parts):
                if isinstance(part, ToolReturnPart):
                    return part
    return None


def _all_tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    returns: list[ToolReturnPart] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    returns.append(part)
    return returns


def _count_stored(messages: list[ModelMessage]) -> int:
    return sum(
        1
        for tr in _all_tool_returns(messages)
        if tr.tool_name == "fetch_and_classify" and "inserted" in str(tr.content)
    )


_SITES = ["fiveone_job", "shixiseng", "nowcoder", "lagou", "bigtech"]


def _mock_orchestrator(
    messages: list[ModelMessage], info: AgentInfo
) -> ModelResponse:
    last = _last_tool_return(messages)

    if last is None:
        return _tool_call("expand_query", {"query": "AI Engineer 校招"})

    if last.tool_name == "expand_query":
        return _tool_call(
            "search_jobs", {"keyword": "AI Engineer", "site_name": _SITES[0]}
        )

    if last.tool_name == "search_jobs":
        content = str(last.content)
        if "error" in content or "0 results" in content:
            # Move to next site
            search_returns = [
                tr for tr in _all_tool_returns(messages)
                if tr.tool_name == "search_jobs"
            ]
            site_idx = len(search_returns)
            if site_idx < len(_SITES):
                return _tool_call(
                    "search_jobs",
                    {"keyword": "AI Engineer", "site_name": _SITES[site_idx]},
                )
            return _text("DONE — all sites searched.")

        # Parse stub lines and fetch_and_classify the first one
        lines = [l for l in content.strip().split("\n") if l.strip() and not l.startswith("0")]
        if not lines:
            return _text("DONE — no stubs.")

        try:
            stub = json.loads(lines[0])
            site = stub.get("source", _SITES[0])
        except (json.JSONDecodeError, TypeError):
            return _text("DONE — parse error.")

        return _tool_call(
            "fetch_and_classify",
            {"site_name": site, "stub_json": lines[0]},
        )

    if last.tool_name == "fetch_and_classify":
        # Find stubs from the last search_jobs result
        search_returns = [
            tr for tr in _all_tool_returns(messages)
            if tr.tool_name == "search_jobs"
        ]
        classify_count = sum(
            1 for tr in _all_tool_returns(messages)
            if tr.tool_name == "fetch_and_classify"
        )

        if search_returns:
            last_search = search_returns[-1]
            content = str(last_search.content)
            lines = [l for l in content.strip().split("\n") if l.strip() and not l.startswith("0")]

            # More stubs to process from current search
            if classify_count < len(lines):
                try:
                    stub = json.loads(lines[classify_count % len(lines)])
                    site = stub.get("source", _SITES[0])
                except (json.JSONDecodeError, TypeError):
                    site = _SITES[0]
                    stub = {}
                return _tool_call(
                    "fetch_and_classify",
                    {"site_name": site, "stub_json": json.dumps(stub)},
                )

        # Move to next site
        site_idx = len(search_returns)
        if site_idx < len(_SITES):
            return _tool_call(
                "search_jobs",
                {"keyword": "AI Engineer", "site_name": _SITES[site_idx]},
            )

        return _tool_call("get_progress", {})

    if last.tool_name == "get_progress":
        return _text("DONE — I have collected all available jobs from the fixtures.")

    return _text("DONE")


def build_mock_model() -> FunctionModel:
    return FunctionModel(_mock_orchestrator, model_name="mock-orchestrator")
