"""OpenAI API client (OpenAIClient class and context manager).

Text, structured output, and web search all go through the Responses API.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal, overload

try:
    from openai import OpenAI
except ImportError as err:
    raise ImportError(
        "The openai library is not installed. Install it: pip install openai"
    ) from err

from .openai_config import (
    OpenAIConfig,
    WebSearchConfig,
    _resolve_config,
)
from .openai_config import (
    parse_json as _parse_json,
)
from .openai_types import (
    _ALLOWED_ROLES,
    _DEFAULT_ROUTING_CONFIG,
    _FORBIDDEN_TEXT_KWARGS,
    _get_model_info,
    _REASONING_SAMPLING_PARAMS,
    _RESPONSES_REJECTED_CHAT_PARAMS,
    MODELS_REGISTRY,
    Message,
    ModelCategory,
    ModelLifecycle,
    SearchContextSize,
    ToolChoice,
    choose_model,
    warn_model_lifecycle,
)

logger = logging.getLogger(__name__)

# Tool fields the web-search guide places on the tool object, not the request.
_WEB_SEARCH_TOOL_KEYS = ("filters", "external_web_access", "return_token_budget")


# =============================================================================
# Request shaping
# =============================================================================


def response_format_to_text_format(response_format: dict[str, Any]) -> dict[str, Any]:
    """Map a Chat Completions response_format object to Responses text.format.

    Chat Completions nests name/strict/schema under ``json_schema``.
    Responses puts those fields on ``text.format`` directly.
    """
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be a dict")

    fmt_type = response_format.get("type")
    if fmt_type == "json_object":
        return {"type": "json_object"}
    if fmt_type == "text":
        return {"type": "text"}
    if fmt_type != "json_schema":
        raise ValueError(f"Unsupported response_format type: {fmt_type!r}")

    inner = response_format.get("json_schema")
    source = inner if isinstance(inner, dict) else response_format
    name = source.get("name")
    schema = source.get("schema")
    if not isinstance(name, str) or not name:
        raise ValueError("json_schema response_format requires name")
    if not isinstance(schema, dict):
        raise ValueError("json_schema response_format requires schema")

    result: dict[str, Any] = {
        "type": "json_schema",
        "name": name,
        "schema": schema,
    }
    if "strict" in source:
        result["strict"] = source["strict"]
    if "description" in source:
        result["description"] = source["description"]
    return result


def split_instructions(
    messages: list[Message],
) -> tuple[None, list[dict[str, Any]]]:
    """Keep reusable guidance in input, mapping system to developer messages.

    The first tuple element is retained for compatibility. Request-specific
    instructions can still be passed through the top-level instructions kwarg.
    """
    items: list[dict[str, Any]] = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{i}] must be dict")
        role = message.get("role")
        if role not in _ALLOWED_ROLES:
            raise ValueError(
                f"messages[{i}].role must be one of {sorted(_ALLOWED_ROLES)}"
            )
        items.append({
            "role": "developer" if role == "system" else role,
            "content": message.get("content"),
        })

    if not any(item["role"] in {"user", "assistant"} for item in items):
        raise ValueError(
            "Must specify a user prompt or at least one user or assistant message"
        )
    return None, items


def _choose_model_for_messages(messages: list[Message], *, strict_schema: bool) -> str:
    """Route equivalent transcripts identically, preserving instruction roles."""
    by_role: dict[str, list[str]] = {role: [] for role in _ALLOWED_ROLES}
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            role = message.get("role")
            if role in by_role:
                by_role[role].append(message["content"])
    return choose_model(
        system_prompt="\n".join(by_role["system"] + by_role["developer"]),
        user_prompt="\n".join(by_role["user"]),
        attachments_text="\n".join(by_role["assistant"]),
        strict_schema=strict_schema,
    )


def _refusal_text(response: Any) -> str | None:
    output = getattr(response, "output", None) or []
    for item in output:
        content = getattr(item, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, "type", None) == "refusal":
                refusal = getattr(part, "refusal", None)
                if isinstance(refusal, str) and refusal:
                    return refusal
    return None


def completed_output_text(response: Any) -> str:
    """Return SDK ``output_text`` from a finished response."""
    status = getattr(response, "status", None)
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) if details is not None else None
        raise ValueError(f"Response incomplete ({reason})")
    if status == "failed":
        error = getattr(response, "error", None)
        raise ValueError(f"Response failed: {getattr(error, 'message', None) or error}")
    if status not in (None, "completed"):
        raise ValueError(
            f"Response is not completed (status={status}). "
            "This client does not poll background jobs. Pass return_raw=True."
        )

    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text:
        return text

    refusal = _refusal_text(response)
    if refusal:
        raise ValueError(f"Model refusal: {refusal}")

    output = getattr(response, "output", None) or []
    texts: list[str] = []
    for item in output:
        if getattr(item, "type", None) != "message":
            continue
        content = getattr(item, "content", None)
        if isinstance(content, list):
            for part in content:
                if getattr(part, "type", None) == "output_text":
                    part_text = getattr(part, "text", "")
                    if part_text:
                        texts.append(part_text)
        elif isinstance(content, str) and content:
            texts.append(content)
    if texts:
        return "\n".join(texts)
    raise ValueError("Response contains no output text")


def iter_output_text_deltas(stream: Any) -> Iterator[str]:
    """Yield text, validate the terminal response, and always close the stream."""
    completed = False
    try:
        for event in stream:
            event_type = getattr(event, "type", None)
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", None)
                if delta:
                    yield delta
            elif event_type in {
                "response.completed", "response.incomplete", "response.failed"
            }:
                completed_output_text(event.response)
                completed = event_type == "response.completed"
            elif event_type == "response.refusal.done":
                raise ValueError(f"Model refusal: {event.refusal}")
            elif event_type == "error":
                message = getattr(event, "message", None) or "Responses stream error"
                raise RuntimeError(message)
        if not completed:
            raise ValueError("Response stream ended without response.completed")
    finally:
        stream.close()


def _get_or_create_client(
    client: "OpenAIClient | None",
    config: OpenAIConfig | None,
    config_path: str | Path | None,
) -> tuple["OpenAIClient", bool]:
    """Return (client, own_client) for lifecycle management."""
    if client is not None:
        return client, False
    resolved = _resolve_config(config, config_path)
    return OpenAIClient(resolved), True


# =============================================================================
# OpenAI Client
# =============================================================================


class OpenAIClient:
    """Client for the OpenAI Responses API."""

    def __init__(self, config: OpenAIConfig | None = None):
        """Initialize OpenAI client.

        Args:
            config: Configuration. If None, defaults are used.

        Raises:
            ValueError: API key not found.
        """
        self.config = config or OpenAIConfig()

        api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "API key not found. Set OPENAI_API_KEY "
                "or pass api_key in configuration."
            )

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.config.timeout,
            "max_retries": max(0, int(self.config.max_retries)),
        }
        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url
        if self.config.organization:
            client_kwargs["organization"] = self.config.organization

        self.client = OpenAI(**client_kwargs)

    def close(self) -> None:
        """Close HTTP client."""
        try:
            self.client.close()
        except Exception:
            pass

    def _prepare_responses_params(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Build a Responses request. kwargs override config and defaults."""
        params: dict[str, Any] = {**(self.config.defaults or {}), **kwargs}
        params.setdefault("model", self.config.model)

        if "max_tokens" in params:
            warnings.warn(
                "max_tokens is deprecated, use max_completion_tokens",
                DeprecationWarning,
                stacklevel=3,
            )
            legacy_tokens = params.pop("max_tokens")
            params.setdefault("max_completion_tokens", legacy_tokens)

        legacy_max = params.pop("max_completion_tokens", None)
        if legacy_max is not None:
            params.setdefault("max_output_tokens", legacy_max)
        elif self.config.max_completion_tokens is not None:
            params.setdefault(
                "max_output_tokens", self.config.max_completion_tokens
            )

        if "temperature" not in kwargs:
            if self.config.temperature is not None:
                params["temperature"] = self.config.temperature

        if "response_format" in params:
            if "text" in params:
                raise ValueError("Pass either response_format or text, not both")
            params["text"] = {
                "format": response_format_to_text_format(params.pop("response_format"))
            }

        if "reasoning_effort" in params:
            flat_effort = params.pop("reasoning_effort")
            reasoning = dict(params.get("reasoning") or {})
            if flat_effort is not None:
                reasoning.setdefault("effort", flat_effort)
            if reasoning:
                params["reasoning"] = reasoning
            else:
                params.pop("reasoning", None)

        model = params.get("model")
        info = _get_model_info(model) if isinstance(model, str) else None
        apply_reasoning = (
            info is not None
            and info.lifecycle == ModelLifecycle.ACTIVE
            and info.category in {ModelCategory.STANDARD, ModelCategory.RESEARCH}
        )
        reasoning = params.get("reasoning")
        reasoning = dict(reasoning) if isinstance(reasoning, dict) else {}
        is_astra_63 = info is not None and info.snapshot == "gpt-6.3-astra"
        experimental = reasoning.get("experimental")
        persistent = (
            is_astra_63
            and isinstance(experimental, dict)
            and "persistent" in experimental
        )
        if persistent:
            settings = experimental["persistent"]
            if not isinstance(settings, dict) or settings.get("deadline") != "24h":
                raise ValueError("Persistent reasoning requires deadline='24h'.")
            if "effort" in reasoning:
                raise ValueError("Omit reasoning effort when using persistent reasoning.")
            tools = list(params.get("tools") or [])
            if not any(isinstance(tool, dict) and tool.get("type") == "clock" for tool in tools):
                raise ValueError("Persistent reasoning requires the clock tool.")
            params["tools"] = tools
            if "conversation" in params or "truncation" in params:
                raise ValueError("Persistent reasoning does not support conversation or truncation.")
        if apply_reasoning and not persistent and self.config.reasoning_effort:
            reasoning.setdefault("effort", self.config.reasoning_effort)
        if reasoning:
            params["reasoning"] = reasoning
        effort = reasoning.get("effort")

        if is_astra_63:
            if effort is not None and effort not in ("low", "medium", "high", "xhigh", "max"):
                raise ValueError(f"{model} requires reasoning effort low, medium, high, xhigh, or max.")
            if reasoning.get("mode") == "pro":
                raise ValueError(f"{model} does not support reasoning mode pro. Omit mode.")
            if params.get("service_tier") in ("ultrafast", "flex"):
                raise ValueError(f"{model} does not support this service_tier. Use fast or omit it.")

        if (
            effort == "none"
            and info is not None
            and apply_reasoning
            and not info.supports_reasoning_effort_none
        ):
            raise ValueError(
                f"{model} rejects reasoning effort none. Use low or higher."
            )

        sampling = _REASONING_SAMPLING_PARAMS.intersection(params)
        if apply_reasoning and effort != "none" and sampling:
            raise ValueError(
                "Omit temperature, top_p, and top_logprobs when reasoning "
                f"effort is not none. Got {sorted(sampling)}."
            )

        include = params.get("include") or []
        if (
            apply_reasoning
            and effort != "none"
            and "message.output_text.logprobs" in include
        ):
            raise ValueError(
                "Remove message.output_text.logprobs from include when "
                "reasoning effort is not none."
            )

        rejected = _RESPONSES_REJECTED_CHAT_PARAMS.intersection(params)
        if rejected:
            raise ValueError(
                f"Not part of the Responses API: {sorted(rejected)}."
            )
        return params

    def _reject_unusable_model(self, model: str) -> None:
        warn_model_lifecycle(model)
        info = _get_model_info(model)
        if info is None:
            return
        if info.lifecycle == ModelLifecycle.SHUTDOWN:
            raise ValueError(
                f"Model {model} shut down on {info.shutdown_date}. {info.notes}"
            )
        if info.category == ModelCategory.SEARCH:
            raise ValueError(
                f"{model} is a Chat Completions search model. "
                "Use call_web_search()."
            )

    def _validate_text_only(
        self,
        messages: list[Message],
        request_params: dict[str, Any],
    ) -> None:
        """Forbid tool parameters and require string message content."""
        forbidden = _FORBIDDEN_TEXT_KWARGS.intersection(request_params.keys())
        if forbidden:
            raise ValueError(
                f"Forbidden parameters for text mode: {sorted(forbidden)}. "
                "Use call_web_search() for tools or return_raw=True."
            )

        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"messages[{i}] must be dict")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError(
                    f"messages[{i}].content must be string (text-only mode)"
                )

    def _build_messages(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
    ) -> list[Message]:
        """Build a message list from a prompt or an existing transcript."""
        if messages is not None:
            return messages

        result: list[Message] = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        if prompt:
            result.append({"role": "user", "content": prompt})
        if not result:
            raise ValueError(
                "Must specify prompt or messages with at least one message"
            )
        return result

    def _create(self, params: dict[str, Any], *, return_raw: bool) -> Any:
        if params.get("background") and not return_raw:
            raise ValueError(
                "background=True is not polled by this client. "
                "Pass return_raw=True and continue the job yourself."
            )
        return self.client.responses.create(**params)

    @overload
    def call(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        *,
        stream: Literal[False] = False,
        return_raw: Literal[False] = False,
        auto_model: bool = False,
        resolve_snapshot: bool = False,
        **kwargs: Any,
    ) -> str: ...

    @overload
    def call(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        *,
        stream: Literal[True],
        return_raw: Literal[False] = False,
        auto_model: bool = False,
        resolve_snapshot: bool = False,
        **kwargs: Any,
    ) -> Iterator[str]: ...

    @overload
    def call(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        *,
        stream: bool = False,
        return_raw: Literal[True],
        auto_model: bool = False,
        resolve_snapshot: bool = False,
        **kwargs: Any,
    ) -> Any: ...

    def call(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        stream: bool = False,
        return_raw: bool = False,
        auto_model: bool = False,
        resolve_snapshot: bool = False,
        **kwargs: Any,
    ) -> str | Iterator[str] | Any:
        """Call a model through the Responses API.

        System text becomes a cacheable developer message in ``input``.
        ``max_completion_tokens`` is sent as ``max_output_tokens``. A ``response_format``
        is translated to ``text.format``.

        Args:
            prompt: User prompt.
            system_prompt: Reusable developer guidance at the start of input.
            messages: Message list (alternative to prompt/system_prompt).
            stream: If True, returns an iterator of text deltas.
            return_raw: If True, returns the raw response or stream.
            auto_model: Choose gpt-6-luna or gpt-6.2-sol from the prompt.
            resolve_snapshot: Replace a registry alias with its snapshot.
            **kwargs: Responses API parameters.

        Returns:
            Response text, an iterator of text deltas, or the raw object.

        Raises:
            ValueError: Invalid parameters, a shutdown model, or empty output.
        """
        msgs = self._build_messages(prompt, system_prompt, messages)

        if auto_model and "model" not in kwargs:
            text_options = kwargs.get("text")
            text_format = text_options.get("format") if isinstance(text_options, dict) else None
            json_format = (
                isinstance(text_format, dict)
                and text_format.get("type") in {"json_schema", "json_object"}
            )
            kwargs["model"] = _choose_model_for_messages(
                msgs, strict_schema="response_format" in kwargs or json_format
            )

        request_params = self._prepare_responses_params({**kwargs, "stream": stream})
        model = request_params.get("model", self.config.model)
        if resolve_snapshot and model in MODELS_REGISTRY:
            model = MODELS_REGISTRY[model].snapshot
            request_params["model"] = model
        if isinstance(model, str):
            self._reject_unusable_model(model)

        if not return_raw:
            self._validate_text_only(msgs, request_params)

        _, items = split_instructions(msgs)
        request_params["input"] = items

        if stream:
            if return_raw:
                return self._create(request_params, return_raw=True)

            def _stream() -> Iterator[str]:
                stream_obj = self._create(request_params, return_raw=False)
                yield from iter_output_text_deltas(stream_obj)

            return _stream()

        response = self._create(request_params, return_raw=return_raw)
        if return_raw:
            return response
        return completed_output_text(response)

    def call_structured(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        *,
        response_format: dict[str, Any],
        parse: bool = True,
        auto_model: bool = False,
        resolve_snapshot: bool = False,
        auto_escalate: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Call expecting JSON. ``response_format`` is sent as ``text.format``.

        Prefer ``{"type": "json_schema", ...}`` with ``strict: true``.
        ``json_object`` is still accepted and warns. With ``auto_escalate=True``,
        only the default cheap model can retry on the default capable model.
        """
        if kwargs.pop("stream", False):
            raise ValueError(
                "call_structured does not support stream=True (needs complete JSON)"
            )

        fmt_type = (
            response_format.get("type") if isinstance(response_format, dict) else None
        )
        if fmt_type == "json_object":
            warnings.warn(
                "response_format type 'json_object' does not enforce a schema. "
                "Prefer type 'json_schema' with strict=True.",
                UserWarning,
                stacklevel=2,
            )

        if auto_model and "model" not in kwargs:
            kwargs["model"] = _choose_model_for_messages(
                self._build_messages(prompt, system_prompt, messages), strict_schema=True
            )

        text = self.call(
            prompt=prompt,
            system_prompt=system_prompt,
            messages=messages,
            stream=False,
            return_raw=False,
            response_format=response_format,
            auto_model=auto_model,
            resolve_snapshot=resolve_snapshot,
            **kwargs,
        )
        if not isinstance(text, str):
            raise ValueError("Expected string, but got non-string result")

        if auto_escalate and fmt_type in {"json_object", "json_schema"}:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                escalate_to = _DEFAULT_ROUTING_CONFIG.default_capable
            else:
                return parsed if parse else text

            current_model = kwargs.get(
                "model", (self.config.defaults or {}).get("model", self.config.model)
            )
            current_info = _get_model_info(current_model)
            current_snapshot = current_info.snapshot if current_info else current_model
            cheap_model = _DEFAULT_ROUTING_CONFIG.default_cheap
            cheap_info = _get_model_info(cheap_model)
            cheap_snapshot = cheap_info.snapshot if cheap_info else cheap_model
            target_info = _get_model_info(escalate_to)
            target_snapshot = target_info.snapshot if target_info else escalate_to
            if current_snapshot == cheap_snapshot and target_snapshot != current_snapshot:
                logger.info(
                    "Structured output invalid JSON; escalating %s -> %s",
                    current_model,
                    escalate_to,
                )
                text = self.call(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    messages=messages,
                    stream=False,
                    return_raw=False,
                    response_format=response_format,
                    auto_model=False,
                    resolve_snapshot=resolve_snapshot,
                    **{**kwargs, "model": escalate_to},
                )
                if not isinstance(text, str):
                    raise ValueError("Expected string, but got non-string result")

        return _parse_json(text) if parse else text

    def call_web_search(
        self,
        prompt: str | None = None,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        model: str | None = None,
        tool_choice: ToolChoice | str | None = None,
        search_context_size: SearchContextSize | str | None = None,
        user_location: dict[str, Any] | None = None,
        include_sources: bool = False,
        return_raw: bool = False,
        resolve_snapshot: bool = False,
        **kwargs: Any,
    ) -> str | Any:
        """Call the Responses API with the hosted ``web_search`` tool.

        The default model is ``web_search.model`` (``gpt-6-luna``).
        ``tool_choice`` ``auto``, ``required``, and ``none`` match the API.
        """
        if kwargs.get("stream"):
            raise ValueError("call_web_search does not stream.")

        msgs = self._build_messages(prompt, system_prompt, messages)
        ws_config = self.config.web_search or WebSearchConfig()

        if model is not None:
            kwargs["model"] = model
        elif "model" not in kwargs:
            kwargs["model"] = ws_config.model or self.config.model

        if tool_choice is not None:
            kwargs["tool_choice"] = str(tool_choice)
        elif "tool_choice" not in kwargs:
            kwargs["tool_choice"] = str(ws_config.tool_choice)

        kw_size = kwargs.pop("search_context_size", None)
        size = search_context_size or kw_size or ws_config.search_context_size
        kw_location = kwargs.pop("user_location", None)
        location = user_location if user_location is not None else kw_location
        if location is None:
            location = ws_config.user_location

        request_params = self._prepare_responses_params({**kwargs, "stream": False})
        effective_model = request_params.get("model", self.config.model)
        if resolve_snapshot and effective_model in MODELS_REGISTRY:
            effective_model = MODELS_REGISTRY[effective_model].snapshot
            request_params["model"] = effective_model
        if isinstance(effective_model, str):
            self._reject_unusable_model(effective_model)

        if "tools" in request_params:
            raise ValueError("call_web_search sets the web_search tool. Do not pass tools.")

        tool: dict[str, Any] = {
            "type": "web_search",
            "search_context_size": str(size),
        }
        if location:
            tool["user_location"] = location
        for key in _WEB_SEARCH_TOOL_KEYS:
            if key in request_params:
                tool[key] = request_params.pop(key)
        request_params["tools"] = [tool]

        choice = request_params.pop("tool_choice", "auto")
        if str(choice) != "auto":
            request_params["tool_choice"] = str(choice)

        if include_sources:
            include_list = list(request_params.get("include") or [])
            if "web_search_call.action.sources" not in include_list:
                include_list.append("web_search_call.action.sources")
            request_params["include"] = include_list

        _, items = split_instructions(msgs)
        request_params["input"] = items

        response = self._create(request_params, return_raw=return_raw)
        if return_raw:
            return response
        return completed_output_text(response)


# =============================================================================
# Context Manager
# =============================================================================


@contextmanager
def openai_client(
    config: OpenAIConfig | None = None,
    config_path: str | Path | None = None,
):
    """Context manager for creating a client.

    Example:
        >>> with openai_client() as client:
        ...     response = client.call("Hello")
    """
    resolved_config = _resolve_config(config, config_path)
    client = OpenAIClient(resolved_config)
    try:
        yield client
    finally:
        client.close()


__all__ = [
    "OpenAIClient",
    "openai_client",
    "_get_or_create_client",
    "response_format_to_text_format",
    "split_instructions",
    "completed_output_text",
    "iter_output_text_deltas",
]
