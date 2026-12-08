"""Types, constants, model registries, and routing for OpenAI API."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        """String enum for the Python 3.10 standard library."""

        __str__ = str.__str__
from typing import Any, Literal, TypedDict

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

# Status codes for retry (used only if custom retry is enabled)
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})

# Parameters forbidden in text mode (tool-calling/multimodality).
# When calling call(), these parameters will raise an error.
_FORBIDDEN_TEXT_KWARGS = frozenset(
    {
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "functions",
        "function_call",
        "modalities",
        "audio",
        "input_audio_format",
        "output_audio_format",
    }
)

# Chat Completions parameters absent from the Responses create reference.
_RESPONSES_REJECTED_CHAT_PARAMS = frozenset(
    {
        "n",
        "seed",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "logprobs",
    }
)

# Present on Responses, but GPT-6 rejects them unless reasoning effort is none.
_REASONING_SAMPLING_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "top_logprobs",
    }
)

# Allowed roles in text mode
_ALLOWED_ROLES = frozenset({"system", "developer", "user", "assistant"})

# Known model-id prefixes (warning only; does not block the call)
_KNOWN_MODEL_PREFIXES = (
    "gpt-",
    "ft:",
    "chatgpt-",
)


# =============================================================================
# Types
# =============================================================================


class ToolChoice(StrEnum):
    """Tool usage strategy."""

    AUTO = "auto"
    REQUIRED = "required"
    NONE = "none"


class SearchContextSize(StrEnum):
    """Context size for Web Search."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Message(TypedDict, total=False):
    """Message accepted by the client. System text becomes developer input."""

    role: Literal["system", "developer", "user", "assistant"]
    content: str
    name: str  # optional


class ModelCategory(StrEnum):
    """OpenAI model category."""

    STANDARD = "standard"  # Chat Completions / Responses text
    SEARCH = "search"  # Chat Completions search path
    RESEARCH = "research"  # Heavy research / high-reasoning web search


class ModelLifecycle(StrEnum):
    """Lifecycle state relative to OpenAI deprecations (as of 2026-12)."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class ModelInfo:
    """OpenAI model information (Standard tier, short context)."""

    snapshot: str
    category: ModelCategory
    input_cost_per_m: float  # $/1M tokens
    output_cost_per_m: float  # $/1M tokens
    cached_input_cost_per_m: float | None = None  # $/1M cached input tokens
    lifecycle: ModelLifecycle = ModelLifecycle.ACTIVE
    shutdown_date: str | None = None  # ISO date if announced
    supports_reasoning_effort_none: bool = False
    notes: str = ""


# =============================================================================
# OpenAI Model Registry (December 2026)
# =============================================================================

MODELS_REGISTRY: dict[str, ModelInfo] = {
    # Current flagship / efficient (Active)
    "gpt-6-luna": ModelInfo(
        "gpt-6-luna",
        ModelCategory.STANDARD,
        0.10,
        0.50,
        cached_input_cost_per_m=0.01,
        supports_reasoning_effort_none=True,
        notes="High-volume model. reasoning effort none is allowed; other efforts reject temperature.",
    ),
    "gpt-6.2-sol": ModelInfo(
        "gpt-6.2-sol",
        ModelCategory.STANDARD,
        2.00,
        10.00,
        cached_input_cost_per_m=0.10,
        notes="Everyday capable model (SDK default examples)",
    ),
    "gpt-6.2-astra": ModelInfo(
        "gpt-6.2-astra",
        ModelCategory.RESEARCH,
        8.00,
        40.00,
        cached_input_cost_per_m=0.40,
        notes="Reasoning and research model; evaluate quality and cost for the target workload.",
    ),
    "gpt-6.1-terra": ModelInfo(
        "gpt-6.1-terra",
        ModelCategory.STANDARD,
        1.00,
        5.00,
        cached_input_cost_per_m=0.05,
        supports_reasoning_effort_none=True,
        notes="Supports reasoning effort none. Documented for visual tasks.",
    ),
    "gpt-6.1-sol": ModelInfo(
        "gpt-6.1-sol",
        ModelCategory.STANDARD,
        2.00,
        10.00,
        cached_input_cost_per_m=0.10,
    ),
    # Chat Completions search (legacy path; Responses web_search preferred)
    "gpt-5-search-api": ModelInfo(
        "gpt-5-search-api",
        ModelCategory.SEARCH,
        1.25,
        10.00,
        cached_input_cost_per_m=0.125,
        notes="Chat Completions search only; both Responses call paths reject this model.",
    ),
    # Still callable until 2027-01-14 (migration window)
    "gpt-4o": ModelInfo(
        "gpt-4o-2024-11-20",
        ModelCategory.STANDARD,
        2.50,
        10.00,
        cached_input_cost_per_m=1.25,
        lifecycle=ModelLifecycle.DEPRECATED,
        shutdown_date="2027-01-14",
        notes="Replace with gpt-6-luna or gpt-6.2-sol",
    ),
    "gpt-4o-mini": ModelInfo(
        "gpt-4o-mini-2024-07-18",
        ModelCategory.STANDARD,
        0.15,
        0.60,
        cached_input_cost_per_m=0.075,
        lifecycle=ModelLifecycle.DEPRECATED,
        shutdown_date="2027-01-14",
        notes="Replace with gpt-6-luna",
    ),
    "gpt-4.1": ModelInfo(
        "gpt-4.1-2025-04-14",
        ModelCategory.STANDARD,
        2.00,
        8.00,
        cached_input_cost_per_m=0.50,
        lifecycle=ModelLifecycle.DEPRECATED,
        shutdown_date="2027-01-14",
        notes="Replace with gpt-6-luna or gpt-6.2-sol",
    ),
    "gpt-4.1-mini": ModelInfo(
        "gpt-4.1-mini-2025-04-14",
        ModelCategory.STANDARD,
        0.40,
        1.60,
        cached_input_cost_per_m=0.10,
        lifecycle=ModelLifecycle.DEPRECATED,
        shutdown_date="2027-01-14",
        notes="Replace with gpt-6-luna",
    ),
    # Shutdown — kept so resolve_snapshot / docs can warn clearly
    "o3-mini": ModelInfo(
        "o3-mini-2025-01-31",
        ModelCategory.STANDARD,
        1.10,
        4.40,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-10-23",
        notes="Shutdown; use gpt-6.2-sol",
    ),
    "o4-mini": ModelInfo(
        "o4-mini-2025-04-16",
        ModelCategory.STANDARD,
        1.10,
        4.40,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-10-23",
        notes="Shutdown; use gpt-6.1-terra or gpt-6.2-sol",
    ),
    "gpt-4o-search-preview": ModelInfo(
        "gpt-4o-search-preview",
        ModelCategory.SEARCH,
        2.50,
        10.00,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-07-23",
        notes="Shutdown; use Responses web_search",
    ),
    "gpt-4o-mini-search-preview": ModelInfo(
        "gpt-4o-mini-search-preview",
        ModelCategory.SEARCH,
        0.15,
        0.60,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-07-23",
        notes="Shutdown; use Responses web_search",
    ),
    "o3-deep-research": ModelInfo(
        "o3-deep-research",
        ModelCategory.RESEARCH,
        1.10,
        4.40,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-07-23",
        notes="Shutdown; use gpt-6.2-astra + web_search (background for long runs)",
    ),
    "o4-mini-deep-research": ModelInfo(
        "o4-mini-deep-research",
        ModelCategory.RESEARCH,
        1.10,
        4.40,
        lifecycle=ModelLifecycle.SHUTDOWN,
        shutdown_date="2026-07-23",
        notes="Shutdown; use gpt-6.2-astra + web_search",
    ),
}

# Backward compatibility aliases
MODELS_DEEP_RESEARCH: dict[str, str] = {
    alias: info.snapshot
    for alias, info in MODELS_REGISTRY.items()
    if info.category == ModelCategory.RESEARCH
}

MODELS_ALL: dict[str, str] = {
    alias: info.snapshot for alias, info in MODELS_REGISTRY.items()
}
MODELS_STANDARD: dict[str, str] = {
    alias: info.snapshot
    for alias, info in MODELS_REGISTRY.items()
    if info.category == ModelCategory.STANDARD
}
MODELS_SEARCH: dict[str, str] = {
    alias: info.snapshot
    for alias, info in MODELS_REGISTRY.items()
    if info.category == ModelCategory.SEARCH
}


def _get_model_info(model: str) -> ModelInfo | None:
    """Look up both registry aliases and their exact snapshot IDs."""
    return MODELS_REGISTRY.get(model) or next(
        (info for info in MODELS_REGISTRY.values() if info.snapshot == model), None
    )


def warn_model_lifecycle(model: str) -> None:
    """Log a warning for deprecated or shutdown model IDs."""
    info = _get_model_info(model)
    if info is None:
        if not any(model.startswith(p) for p in _KNOWN_MODEL_PREFIXES):
            logger.warning("Unknown model: %s (possible typo)", model)
        return
    if info.lifecycle == ModelLifecycle.SHUTDOWN:
        logger.warning(
            "Model %s was shut down on %s. %s",
            model,
            info.shutdown_date or "unknown date",
            info.notes or "Pick an active replacement from MODELS_REGISTRY.",
        )
    elif info.lifecycle == ModelLifecycle.DEPRECATED:
        logger.warning(
            "Model %s is deprecated (shutdown %s). %s",
            model,
            info.shutdown_date or "TBA",
            info.notes or "Migrate to an active GPT-6 model.",
        )


# =============================================================================
# Model Routing
# =============================================================================


def _default_high_risk_keywords() -> tuple[str, ...]:
    """Keywords checked as whole words / multi-word phrases (case-insensitive)."""
    return (
        # Russian phrases / stems as whole tokens where practical
        "строго",
        "обязательно",
        "не допускается",
        "json schema",
        "jsonl",
        "без домысл",
        "без галлюцин",
        "запрещено",
        # English: prefer phrases / longer tokens to avoid substring false positives
        "must not",
        "no hallucin",
        "forbidden",
        "prohibited",
        "mandatory",
        "exactly",
        "precisely",
        "strictly",
        "schema",
        "citation",
        "criteria",
    )


@dataclass(frozen=True)
class RoutingConfig:
    """Configuration for automatic model selection.

    Attributes:
        default_cheap: Model when no rule triggers (default "gpt-6-luna").
        default_capable: Model for routing triggers (default "gpt-6.2-sol").
        token_threshold: Token estimate at which the capable model is selected.
            Default is 922_001, one above the verified 922_000 max input of
            gpt-6-luna and gpt-6.2-sol, so length does not switch models.
        instruction_chars_threshold: Instruction characters threshold.
        force_capable_on_strict_schema: Opt in to selecting capable for JSON output.
        high_risk_keywords: Keywords/phrases signaling complexity.

    Warning:
        Keywords are matched as whole words (or full phrases), case-insensitive.
        Empty list disables the instruction-complexity criterion.
    """

    default_cheap: str = "gpt-6-luna"
    default_capable: str = "gpt-6.2-sol"
    token_threshold: int = 922_001
    instruction_chars_threshold: int = 1800
    force_capable_on_strict_schema: bool = False
    high_risk_keywords: tuple[str, ...] = field(
        default_factory=_default_high_risk_keywords
    )


# Module-level constant for reuse
_DEFAULT_ROUTING_CONFIG = RoutingConfig()


def estimate_tokens(text: str) -> int:
    """Approximate token count.

    ASCII-heavy text ≈ 4 chars/token; non-ASCII (e.g. Cyrillic) ≈ 2 chars/token.
    """
    if not text:
        return 0
    weight = 0
    for ch in text:
        weight += 1 if ord(ch) < 128 else 2
    return max(1, weight // 4)


def _keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    """Count keyword/phrase hits with word boundaries for single tokens."""
    if not text or not keywords:
        return 0
    lowered = text.lower()
    hits = 0
    for kw in keywords:
        kw_l = kw.lower()
        if " " in kw_l:
            if kw_l in lowered:
                hits += 1
        else:
            if re.search(rf"(?<!\w){re.escape(kw_l)}(?!\w)", lowered, flags=re.UNICODE):
                hits += 1
    return hits


def choose_model(
    system_prompt: str = "",
    user_prompt: str = "",
    attachments_text: str = "",
    *,
    strict_schema: bool = False,
    cfg: RoutingConfig = _DEFAULT_ROUTING_CONFIG,
) -> str:
    """Automatic model selection based on length, keywords, and opt-in JSON policy.

    Args:
        system_prompt: System prompt.
        user_prompt: User prompt.
        attachments_text: Attachments text.
        strict_schema: Whether strict JSON schema is used.
        cfg: Routing configuration.

    Returns:
        Model from cfg.default_cheap when no rule triggers
        Model from cfg.default_capable when a rule triggers
    """
    full_text = f"{system_prompt}\n{user_prompt}\n{attachments_text}".strip()
    token_est = estimate_tokens(full_text)

    instruction_block = f"{system_prompt}\n{user_prompt}"
    keyword_hits = 0
    if len(instruction_block) >= cfg.instruction_chars_threshold:
        keyword_hits = _keyword_hits(instruction_block, cfg.high_risk_keywords)

    chosen_model = cfg.default_cheap
    reason = "default"

    if token_est >= cfg.token_threshold:
        chosen_model = cfg.default_capable
        reason = "tokens"
    elif strict_schema and cfg.force_capable_on_strict_schema:
        chosen_model = cfg.default_capable
        reason = "strict_schema"
    elif keyword_hits >= 2:
        chosen_model = cfg.default_capable
        reason = "keywords"

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Model routing: tokens=%d, strict=%s, keyword_hits=%d, chosen=%s (reason=%s)",
            token_est,
            strict_schema,
            keyword_hits,
            chosen_model,
            reason,
        )

    return chosen_model


def maybe_escalate(
    output_text: str,
    strict_schema: bool = False,
    cfg: RoutingConfig = _DEFAULT_ROUTING_CONFIG,
) -> str | None:
    """Escalation after failure: if JSON is invalid, retry with capable model.

    Args:
        output_text: Model response text.
        strict_schema: Whether strict schema was used.
        cfg: Routing configuration (for selecting capable model).

    Returns:
        Model from cfg.default_capable if escalation needed, None if result is OK.

    Example (pattern for pipeline):
        >>> model = choose_model(system_prompt, user_prompt, strict_schema=True)
        >>> result = call_openai(prompt, model=model)
        >>>
        >>> escalate_to = maybe_escalate(result, strict_schema=True)
        >>> if escalate_to:
        ...     result = call_openai(prompt, model=escalate_to)
    """
    if strict_schema:
        try:
            json.loads(output_text)
        except (json.JSONDecodeError, TypeError):
            return cfg.default_capable
    return None


# =============================================================================
# Web Search Helpers
# =============================================================================


def _get_output_list(response: Any) -> list[dict[str, Any]]:
    """Extract output list from Responses API response."""
    payload = response.model_dump() if hasattr(response, "model_dump") else response
    output = payload.get("output") if isinstance(payload, dict) else None
    return output if isinstance(output, list) else []


def extract_web_sources(response: Any) -> list[dict[str, Any]]:
    """Extract sources from Responses API response with Web Search.

    Requires request with include_sources=True (or include=["web_search_call.action.sources"]).

    Args:
        response: Raw response from Responses API (return_raw=True).

    Returns:
        List of sources [{url, title, snippet, ...}, ...].
    """
    sources: list[dict[str, Any]] = []
    for item in _get_output_list(response):
        if not isinstance(item, dict) or item.get("type") != "web_search_call":
            continue
        action = item.get("action") or {}
        if not isinstance(action, dict):
            continue
        lst = action.get("sources")
        if isinstance(lst, list):
            sources.extend(s for s in lst if isinstance(s, dict))
    return sources


def extract_url_citations(response: Any) -> list[dict[str, Any]]:
    """Extract url_citation annotations (inline citations) from Responses API response.

    Args:
        response: Raw response from Responses API (return_raw=True).

    Returns:
        List of citations [{url, title, start_index, end_index, ...}, ...].
    """
    citations: list[dict[str, Any]] = []
    for item in _get_output_list(response):
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            annotations = part.get("annotations") if isinstance(part, dict) else None
            if isinstance(annotations, list):
                citations.extend(
                    a
                    for a in annotations
                    if isinstance(a, dict) and a.get("type") == "url_citation"
                )
    return citations


__all__ = [
    # Constants
    "_RETRYABLE_STATUS_CODES",
    "_FORBIDDEN_TEXT_KWARGS",
    "_ALLOWED_ROLES",
    "_KNOWN_MODEL_PREFIXES",
    # Types
    "ToolChoice",
    "SearchContextSize",
    "ModelCategory",
    "ModelLifecycle",
    "Message",
    "ModelInfo",
    # Registries
    "MODELS_REGISTRY",
    "MODELS_ALL",
    "MODELS_STANDARD",
    "MODELS_SEARCH",
    "MODELS_DEEP_RESEARCH",
    "warn_model_lifecycle",
    # Routing
    "RoutingConfig",
    "choose_model",
    "maybe_escalate",
    "estimate_tokens",
    # Web Search helpers
    "extract_web_sources",
    "extract_url_citations",
]
