"""Configuration for OpenAI API (YAML, dataclasses)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import yaml
except ImportError as err:
    raise ImportError(
        "The pyyaml library is not installed. Install it: pip install pyyaml"
    ) from err

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class WebSearchConfig:
    """Web Search configuration."""

    tool_choice: Literal["auto", "required", "none"] = "auto"
    search_context_size: Literal["low", "medium", "high"] = "medium"
    user_location: dict[str, Any] | None = None
    # Preferred model for web search when caller does not pass model=
    model: str | None = "gpt-6.2-astra"


@dataclass
class OpenAIConfig:
    """Configuration for OpenAI API calls."""

    api_key: str | None = None
    model: str = "gpt-6.2-sol"
    # None = omit temperature (recommended for GPT-6 reasoning models)
    temperature: float | None = None
    max_completion_tokens: int | None = None
    # Align with OpenAI Python SDK default (10 minutes)
    timeout: float = 600.0
    # Passed to the OpenAI SDK as additional retries (attempts = 1 + max_retries)
    max_retries: int = 2
    base_url: str | None = None
    organization: str | None = None
    defaults: dict[str, Any] | None = None
    web_search: WebSearchConfig | None = None
    # Applied only to active GPT-6 models. None omits the field.
    reasoning_effort: str | None = "medium"

    @classmethod
    def _find_config_path(cls) -> Path | None:
        """Find configuration file in standard locations."""
        env_path = os.getenv("OPENAI_CONFIG_PATH")
        if env_path:
            return Path(env_path)

        current = Path("openai_config.yaml")
        if current.exists():
            return current

        module_config = Path(__file__).parent / "openai_config.yaml"
        if module_config.exists():
            return module_config

        return None

    @classmethod
    def from_yaml(cls, config_path: str | Path | None = None) -> OpenAIConfig:
        """Load configuration from YAML file.

        Args:
            config_path: Path to file. If None, searches automatically.

        Returns:
            OpenAIConfig instance.

        Raises:
            FileNotFoundError: Configuration file not found.
            yaml.YAMLError: YAML parsing error.
        """
        if config_path is None:
            config_path = cls._find_config_path()
        if config_path is None:
            return cls()

        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as error:
            mark = getattr(error, "problem_mark", None)
            location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise yaml.YAMLError(f"YAML parsing error: {path}{location}") from None

        if data is None:
            data = {}
        elif not isinstance(data, dict):
            raise yaml.YAMLError(f"{path}: configuration root must be a mapping or null")

        web_search_data = data.get("web_search")
        if web_search_data is not None and not isinstance(web_search_data, dict):
            raise yaml.YAMLError(f"{path}: web_search must be a mapping or null")

        # API key is taken ONLY from environment variable (security)
        api_key = os.getenv("OPENAI_API_KEY")

        # max_completion_tokens with fallback to max_tokens for compatibility
        mct = data.get("max_completion_tokens")
        if mct is None:
            mct = data.get("max_tokens")

        # temperature: missing key → None (omit); explicit null → None
        temperature = data.get("temperature", None)

        # Web Search configuration
        web_search_config = None
        if web_search_data:
            web_search_config = WebSearchConfig(
                tool_choice=web_search_data.get("tool_choice", "auto"),
                search_context_size=web_search_data.get(
                    "search_context_size", "medium"
                ),
                user_location=web_search_data.get("user_location"),
                model=web_search_data.get("model", "gpt-6.2-astra"),
            )

        return cls(
            api_key=api_key,
            model=data.get("model", "gpt-6.2-sol"),
            temperature=temperature,
            max_completion_tokens=mct,
            timeout=data.get("timeout", 600.0),
            max_retries=data.get("max_retries", 2),
            base_url=data.get("base_url"),
            organization=data.get("organization"),
            defaults=data.get("defaults"),
            web_search=web_search_config,
            reasoning_effort=data.get("reasoning_effort", "medium"),
        )


# =============================================================================
# Helper Functions
# =============================================================================


def _resolve_config(
    config: OpenAIConfig | None,
    config_path: str | Path | None,
) -> OpenAIConfig | None:
    """Resolve configuration from various sources."""
    if config is not None:
        return config
    if config_path is not None:
        return OpenAIConfig.from_yaml(config_path)
    try:
        return OpenAIConfig.from_yaml()
    except FileNotFoundError:
        return None
    except yaml.YAMLError as e:
        logger.warning("Config parsing error, using defaults: %s", e)
        return None


def parse_json(text: str, *, max_error_snippet: int = 400) -> Any:
    """Parse JSON with error diagnostics.

    Public function for use in Schema module (SGR).

    Args:
        text: JSON string to parse.
        max_error_snippet: Maximum length of text snippet in error message.

    Returns:
        Parsed JSON object.

    Raises:
        ValueError: Invalid JSON with error diagnostics.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        snippet = text[:max_error_snippet]
        raise ValueError(
            f"Invalid JSON in model response: {e.msg} (pos={e.pos}). "
            f"Response start: {snippet!r}"
        ) from e


__all__ = [
    "WebSearchConfig",
    "OpenAIConfig",
    "_resolve_config",
    "parse_json",
]
