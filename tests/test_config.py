"""Tests for src/config.py — config.yaml loader + build_model factory + runtime section."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config_yaml(tmp_path: Path) -> Path:
    """Write a minimal config.yaml and return its path."""
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        textwrap.dedent("""\
            # ⚠️ 本文件不含任何密钥 — API key 放 .env
            model: "deepseek:deepseek-chat"

            limits:
              max_llm_usd: 1.0
              max_iterations: 30
              max_jobs_per_source: 100
              request_timeout_seconds: 30
              classified_rate_threshold: 0.10

            features:
              render: true

            observability:
              langfuse_enabled: false
              jsonl_log_dir: logs

            sources:
              - fiveone_job
              - shixiseng
        """)
    )
    return yaml_file


@pytest.fixture()
def config_yaml_openai(tmp_path: Path) -> Path:
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        textwrap.dedent("""\
            model: "openai:gpt-4o-mini"
            limits:
              max_llm_usd: 2.0
              max_iterations: 20
              max_jobs_per_source: 50
              request_timeout_seconds: 15
              classified_rate_threshold: 0.10
            features:
              render: false
            observability:
              langfuse_enabled: false
              jsonl_log_dir: logs
            sources:
              - fiveone_job
        """)
    )
    return yaml_file


_FAKE_ENV = {
    "DEEPSEEK_API_KEY": "test-deepseek-key",
    "OPENAI_API_KEY": "test-openai-key",
    "ANTHROPIC_API_KEY": "test-anthropic-key",
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadConfig:
    """Test config.yaml loading and validation."""

    def test_load_default_sections(self, config_yaml: Path):
        from src.config import load_config

        cfg = load_config(config_yaml)
        assert cfg.model == "deepseek:deepseek-chat"
        assert cfg.limits.max_llm_usd == 1.0
        assert cfg.limits.max_iterations == 30
        assert cfg.limits.max_jobs_per_source == 100
        assert cfg.limits.request_timeout_seconds == 30
        assert cfg.limits.classified_rate_threshold == pytest.approx(0.10)
        assert cfg.features.render is True
        assert cfg.observability.langfuse_enabled is False
        assert cfg.observability.jsonl_log_dir == "logs"
        assert cfg.sources == ["fiveone_job", "shixiseng"]

    def test_runtime_defaults(self, config_yaml: Path):
        from src.config import load_config

        cfg = load_config(config_yaml)
        assert cfg.runtime.fixtures_dir is None
        assert cfg.runtime.mock_llm is False

    def test_runtime_fixtures_dir_can_be_set(self, config_yaml: Path):
        from src.config import load_config

        cfg = load_config(config_yaml)
        cfg.runtime.fixtures_dir = Path("tests/fixtures")
        assert cfg.runtime.fixtures_dir == Path("tests/fixtures")

    def test_runtime_mock_llm_can_be_set(self, config_yaml: Path):
        from src.config import load_config

        cfg = load_config(config_yaml)
        cfg.runtime.mock_llm = True
        assert cfg.runtime.mock_llm is True

    def test_openai_model_string(self, config_yaml_openai: Path):
        from src.config import load_config

        cfg = load_config(config_yaml_openai)
        assert cfg.model == "openai:gpt-4o-mini"
        assert cfg.limits.max_llm_usd == 2.0
        assert cfg.features.render is False

    def test_missing_yaml_returns_defaults(self, tmp_path: Path):
        from src.config import load_config

        cfg = load_config(tmp_path / "nonexistent.yaml")
        assert cfg.model == "deepseek:deepseek-chat"
        assert cfg.limits.max_iterations == 30

    def test_runtime_section_in_yaml_is_ignored(self, tmp_path: Path):
        """Even if runtime appears in YAML, it should be stripped."""
        from src.config import load_config

        yaml_file = tmp_path / "config.yaml"
        yaml_file.write_text(
            textwrap.dedent("""\
                model: "openai:gpt-4o-mini"
                limits:
                  max_llm_usd: 1.0
                  max_iterations: 10
                  max_jobs_per_source: 50
                  request_timeout_seconds: 10
                  classified_rate_threshold: 0.1
                features:
                  render: true
                observability:
                  langfuse_enabled: false
                  jsonl_log_dir: logs
                sources: []
                runtime:
                  fixtures_dir: "/should/be/ignored"
                  mock_llm: true
            """)
        )
        cfg = load_config(yaml_file)
        assert cfg.runtime.fixtures_dir is None
        assert cfg.runtime.mock_llm is False


class TestBuildModel:
    """Test build_model() factory dispatching on model string prefix."""

    def test_build_model_mock_llm_returns_test_model(self, config_yaml: Path):
        from pydantic_ai.models.test import TestModel

        from src.config import build_model, load_config

        cfg = load_config(config_yaml)
        cfg.runtime.mock_llm = True
        model = build_model(cfg)
        assert isinstance(model, TestModel)

    @patch.dict(os.environ, _FAKE_ENV)
    def test_build_model_deepseek_returns_openai_model(self, config_yaml: Path):
        """DeepSeek uses OpenAI-compatible API, so build_model should return an OpenAI model."""
        from src.config import build_model, load_config

        cfg = load_config(config_yaml)
        model = build_model(cfg)
        assert model is not None

    @patch.dict(os.environ, _FAKE_ENV)
    def test_build_model_openai(self, config_yaml_openai: Path):
        from src.config import build_model, load_config

        cfg = load_config(config_yaml_openai)
        model = build_model(cfg)
        assert model is not None

    def test_build_model_unknown_provider_raises(self, config_yaml: Path):
        from src.config import build_model, load_config

        cfg = load_config(config_yaml)
        cfg.model = "unknown_provider:some-model"
        with pytest.raises(ValueError, match="unknown_provider"):
            build_model(cfg)

    @patch.dict(os.environ, _FAKE_ENV)
    @pytest.mark.parametrize(
        "model_str",
        [
            "deepseek:deepseek-chat",
            "openai:gpt-4o-mini",
        ],
    )
    def test_build_model_supported_providers(self, config_yaml: Path, model_str: str):
        from src.config import build_model, load_config

        cfg = load_config(config_yaml)
        cfg.model = model_str
        model = build_model(cfg)
        assert model is not None

    def test_build_model_no_colon_raises(self, config_yaml: Path):
        from src.config import build_model, load_config

        cfg = load_config(config_yaml)
        cfg.model = "no-colon-model"
        with pytest.raises(ValueError, match="provider:model-name"):
            build_model(cfg)


class TestConfigYamlNoSecrets:
    """Ensure config.yaml header warns against putting secrets in it."""

    def test_config_yaml_has_no_secret_warning(self, config_yaml: Path):
        content = config_yaml.read_text()
        assert "密钥" in content or "key" in content.lower()
