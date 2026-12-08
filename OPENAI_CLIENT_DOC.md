# OpenAI Smart Client API reference

**Version 2.0.1 | verified December 8, 2026 | Python 3.10+**

[README](README.md) | [Model reference](MODEL_REFERENCE.md) | [Changelog](CHANGELOG.md) | [Agent instructions](00_AGENT_INSTRUCTIONS.md)

## Import and configuration

Import the directory as a package, for example `openai_client_module`. See the README for cloning and environment setup.

Functional calls and `openai_client()` load YAML unless a configuration or reusable client is supplied. Configuration precedence is `client` > explicit `config` > explicit `config_path` > automatic YAML discovery > dataclass defaults. Automatic discovery checks `OPENAI_CONFIG_PATH`, the current directory, then the module directory.

`OpenAIClient(config=None)` itself uses dataclass defaults and does not discover YAML. Use `OpenAIConfig.from_yaml()` to load a configuration explicitly. Missing explicit files raise `FileNotFoundError`; malformed explicit YAML raises `yaml.YAMLError`. Automatic loading falls back to defaults for missing files and logs malformed YAML before falling back.

The constructor uses `config.api_key` when provided, otherwise `OPENAI_API_KEY`. The YAML loader ignores keys in YAML and reads the environment. `.env` files are not loaded automatically. Never commit credentials.

## Functional API

The signatures below match the implementation. Import `Any`, `Iterator`, `Path`, and the exported configuration/message types if using these signatures in annotations.

### call_openai

```python
def call_openai(
    prompt: str | None = None,
    system_prompt: str | None = None,
    messages: list[Message] | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_completion_tokens: int | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
    return_raw: bool = False,
    auto_model: bool = False,
    resolve_snapshot: bool = False,
    config: OpenAIConfig | None = None,
    config_path: str | Path | None = None,
    client: OpenAIClient | None = None,
    **kwargs: Any,
) -> str | Iterator[str] | Any: ...
```

Provide `prompt` with an optional `system_prompt`, or `messages`. When `messages` is provided, it takes precedence over both prompt arguments. Content is text-only unless `return_raw=True`.

- `system` messages become `developer` messages in Responses `input`. Existing developer, user, and assistant messages retain their order. At least one user or assistant message is required.
- Top-level `instructions=` remains available for current-request guidance. Reusable developer messages are eligible for prompt caching; with `previous_response_id`, send persistent guidance only on the first request.
- `max_completion_tokens` maps to `max_output_tokens`. The deprecated `max_tokens` alias emits `DeprecationWarning`; `max_completion_tokens` takes precedence over that alias.
- An explicit `model=` wins over `auto_model=True`. Otherwise automatic routing chooses the model before request construction.
- `resolve_snapshot=True` uses the registry snapshot ID. Some entries map to the same ID; this option does not guarantee deterministic output.
- Extra supported Responses SDK arguments are passed through. The wrapper supplies `input` from prompt/messages rather than accepting a separate input transcript through kwargs.

| Options | Functional return value |
| --- | --- |
| Default | `str` |
| `stream=True` | Lazy iterator of text deltas |
| `return_raw=True` | SDK Response object |
| Both options | Lazy iterator of SDK stream events |

The class method `OpenAIClient.call(stream=True, return_raw=True)` returns the actual SDK stream; its caller owns stream closure and event validation. Raw responses and events are not checked for completion by the wrapper.

### call_openai_structured

```python
def call_openai_structured(
    prompt: str | None = None,
    system_prompt: str | None = None,
    messages: list[Message] | None = None,
    *,
    response_format: dict[str, Any],
    parse: bool = True,
    model: str | None = None,
    temperature: float | None = None,
    max_completion_tokens: int | None = None,
    auto_model: bool = False,
    resolve_snapshot: bool = False,
    config: OpenAIConfig | None = None,
    config_path: str | Path | None = None,
    client: OpenAIClient | None = None,
    **kwargs: Any,
) -> Any: ...
```

Pass `response_format={"type": "json_schema", "json_schema": {"name": ..., "schema": ..., "strict": True}}`. It is converted to Responses `text.format`. `json_object` is accepted with `UserWarning`; it constrains JSON syntax, not the schema.

`parse=True` applies `parse_json()` after receiving a complete textual response. There is no second local JSON Schema validator. `parse=False` returns the JSON text. Streaming is rejected.

`auto_escalate=True` can be passed through kwargs. Invalid JSON can then cause one additional request to the capable model. The actual selected model, including automatic routing and `defaults.model`, is considered; the same capable model is not called again. This is separate from SDK transport retries. Refusals and incomplete responses raise before JSON escalation.

### call_openai_web_search

```python
def call_openai_web_search(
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
    config: OpenAIConfig | None = None,
    config_path: str | Path | None = None,
    client: OpenAIClient | None = None,
    **kwargs: Any,
) -> str | Any: ...
```

The model defaults to `web_search.model`, then the general configuration model when the search model is unset. `WebSearchConfig()` supplies `gpt-6.2-astra` by default.

Omitted `tool_choice`, `search_context_size`, and `user_location` inherit search configuration. Explicit options override it. Tool choice is `auto`, `required`, or `none`; context size is `low`, `medium`, or `high`. The client builds one `web_search` tool. `filters`, `external_web_access`, and `return_token_budget` kwargs are moved onto that tool object.

`include_sources=True` adds `web_search_call.action.sources` to `include`. Use `return_raw=True` to access source metadata. `extract_web_sources(response)` reads the full source list; `extract_url_citations(response)` reads inline citation annotations. Neither helper fetches URLs.

Search streaming and caller-supplied `tools` are rejected. `gpt-5-search-api` is not supported by this Responses-only path; select a Responses-compatible model instead.

### call_openai_markdown

```python
def call_openai_markdown(
    prompt: str | None = None,
    system_prompt: str | None = None,
    messages: list[Message] | None = None,
    **kwargs: Any,
) -> str: ...
```

Adds a Markdown instruction and returns text. Passing `response_format` in kwargs is rejected. This helper expects a string result; use `call_openai()` for streaming or raw responses.

## Reusable client and streaming lifecycle

Use `with openai_client(config=..., config_path=...) as client:` for repeated calls. This reuses connections for sequential requests; it does not submit an OpenAI Batch job. `OpenAIClient` exposes `call`, `call_structured`, `call_web_search`, and `close`.

A text stream starts its HTTP request on first iteration. The functional API also delays construction of an owned client until iteration. It closes the stream and owned client on exhaustion, explicit iterator closure, or failure. A client passed by the caller remains open.

```python
from contextlib import closing
from openai_client_module import openai_client

with openai_client() as client:
    with closing(client.call("Explain iterators.", stream=True)) as parts:
        for part in parts:
            print(part, end="", flush=True)
```

Text streams require `response.completed`. They raise for failed/incomplete responses, refusals, explicit error events, and termination without completion. A stream may already have yielded text before failing; do not treat that text as a successful complete answer. A plain `break` does not guarantee immediate iterator closure; use `closing` when stopping early.

## Configuration types

```python
@dataclass
class OpenAIConfig:
    api_key: str | None = None
    model: str = "gpt-6.2-sol"
    temperature: float | None = None
    max_completion_tokens: int | None = None
    timeout: float = 600.0
    max_retries: int = 2
    base_url: str | None = None
    organization: str | None = None
    defaults: dict[str, Any] | None = None
    web_search: WebSearchConfig | None = None
    reasoning_effort: str | None = "medium"

@dataclass
class WebSearchConfig:
    tool_choice: Literal["auto", "required", "none"] = "auto"
    search_context_size: Literal["low", "medium", "high"] = "medium"
    user_location: dict[str, Any] | None = None
    model: str | None = "gpt-6.2-astra"
```

`defaults` supplies extra Responses arguments; explicit call kwargs override matching keys. For temperature, precedence is an explicit call value, then non-null `config.temperature`, then `defaults.temperature`. Reasoning configuration uses the Responses `reasoning` object; the flat `reasoning_effort` convenience argument is translated to `reasoning.effort`. Set `config.reasoning_effort=None` to omit the configured default.

## Message and model types

`Message` is a `TypedDict` with `role` (`system`, `developer`, `user`, `assistant`) and text `content`. The optional legacy `name` field is not transmitted.

`ModelInfo` contains `snapshot`, `category`, input/output/cached-input prices per million tokens, `lifecycle`, `shutdown_date`, `supports_reasoning_effort_none`, and `notes`. Prices describe Standard short-context reference rates; they are not a full billing calculator and exclude cache-write, tool, tier, and long-context charges.

## Model registry

The [OpenAI model reference](MODEL_REFERENCE.md) covers the wider catalog, including specialized models and retirement dates, as checked on December 8, 2026. The table below describes only the registry implemented by this client.

| State in the December 2026 registry | IDs | Client behavior |
| --- | --- | --- |
| Active text/reasoning | `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6.2-sol`, `gpt-6.2-astra` | Accepted, subject to API/account support |
| Chat Completions search reference | `gpt-5-search-api` | Rejected by both call paths |
| Deprecated; shutdown announced for January 14, 2027 | `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini` | Warning, request allowed |
| Shutdown | Registered search previews, deep-research models, `o3-mini`, `o4-mini` | `ValueError` before the request |

Lifecycle lookup recognizes registry aliases and their exact registered snapshots, including after `resolve_snapshot=True`. Unknown model IDs are passed to the SDK; this registry is not an exhaustive allowlist or a live model-discovery service. Lifecycle states are static and must be maintained as models retire.

`MODELS_ALL`, `MODELS_STANDARD`, `MODELS_SEARCH`, and `MODELS_DEEP_RESEARCH` are alias-to-snapshot maps. Their category names do not guarantee that every listed model is callable. `warn_model_lifecycle()` logs lifecycle information.

## Routing

`choose_model(system_prompt="", user_prompt="", attachments_text="", *, strict_schema=False, cfg=RoutingConfig())` applies these rules in order:

1. Estimated tokens at or above `token_threshold`: capable model.
2. `strict_schema` with `force_capable_on_strict_schema`: capable model.
3. At least two configured keyword hits in an instruction block of sufficient length: capable model.
4. Otherwise: cheap model.

Defaults are `gpt-6-luna`, `gpt-6.2-sol`, `token_threshold=922001`, and `instruction_chars_threshold=1800`. The wrapper treats the presence of `response_format` or `text` call arguments as an output-format routing signal; it does not inspect schema complexity.

The default token threshold is above the documented 922000-token maximum input of both routing models. It is not a context-limit validator. `estimate_tokens()` is a character-based heuristic (ASCII about four characters/token, other characters about two); it is not a tokenizer. Lower the threshold in a custom `RoutingConfig` if length should affect your policy. Routing to the capable model does not increase these models' documented input window.

Equivalent prompt/system-prompt and message-list inputs use the same routing logic. System/developer and user text contribute to instruction complexity; assistant history contributes to the total token estimate.

`maybe_escalate(text, strict_schema=True)` returns the capable model when JSON parsing fails, otherwise `None`. It does not validate JSON against a schema.

## Errors and unsupported parameters

The OpenAI SDK owns transport retries. `max_retries=2` means up to two additional attempts; no application retry loop wraps them. Streaming is not restarted after text has been delivered. `timeout=600.0` configures the SDK timeout, not an overall wall-clock deadline across retries.

| Condition | Behavior |
| --- | --- |
| Invalid messages, conflicting formats, or forbidden text-mode tools | `ValueError` |
| Failed/incomplete response, refusal, missing completion, or empty text | `ValueError` in text mode |
| Explicit stream error event | `RuntimeError`, or an SDK exception if the SDK handles it first |
| Invalid JSON | `ValueError` from `parse_json`, including a response snippet |
| API/connection error | SDK exception propagates |
| `background=True` without `return_raw=True` | `ValueError`; no polling is implemented |
| Shutdown model or Chat Completions search model | `ValueError` before a request |
| Chat-only `n`, `seed`, `stop`, penalties, `logit_bias`, `logprobs` | `ValueError` |
| Sampling parameters on registered active GPT-6 with effort other than `none` | `ValueError` |
| Effort `none` on a registered model that disallows it | `ValueError` |

Plain text mode rejects tools, tool choice, function calling, and audio-related kwargs. Raw mode bypasses the text-only guard, but callers must handle tool events/results themselves. `prompt_cache_options` can be passed through to the SDK. See the current prompt-caching guide before using legacy cache parameters.

## CLI and verification

Run the CLI from the parent of the importable package directory:

```bash
python -m openai_client_module.openai_api "Explain decorators"
python -m openai_client_module.openai_api --search "Latest Python news"
python -m openai_client_module.openai_api --json "Return JSON with a greeting"
```

The CLI uses Markdown, search, or legacy JSON-object mode respectively. Live commands require credentials and incur API usage.

Run offline tests from the module directory with `python -B -m unittest discover -s tests -v`. The 25 tests cover streaming and cleanup, search configuration, routing and escalation, snapshots, request formatting, and the Python 3.10 enum fallback. Verified with Python 3.12.3, OpenAI SDK 3.66.0, and PyYAML 6.0.4. No live API or native Python 3.10 run was performed.

## Official references

Checked December 8, 2026:

- [Responses migration](https://developers.openai.com/api/docs/guides/migrate-to-responses): request and output formats.
- [Using GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model): reasoning and parameter compatibility.
- [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching): reusable instructions and cache eligibility.
- [Web search](https://developers.openai.com/api/docs/guides/tools-web-search): tools, sources, and options.
- [Deprecations](https://developers.openai.com/api/docs/deprecations): model shutdown schedules.
