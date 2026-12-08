# OpenAI Smart Client

A synchronous Python wrapper around the OpenAI Responses API for text, streaming, structured JSON, and web search.

**Version 2.0.1 | December 8, 2026 | Python 3.10+**

[API reference](OPENAI_CLIENT_DOC.md) | [Model reference](MODEL_REFERENCE.md) | [Changelog and migration notes](CHANGELOG.md) | [Agent instructions](00_AGENT_INSTRUCTIONS.md)

## Installation

Clone into a directory that can be imported as a Python package:

```bash
git clone https://github.com/kreslavskii/openai_smart_client.git openai_client_module
python -m pip install -r openai_client_module/requirements.txt
```

Run your application from the parent directory, or put that parent directory on `PYTHONPATH`. You can also copy the module folder into an existing project. This repository is a source module; it has no `pip install .` package configuration.

Set `OPENAI_API_KEY` before running API examples. For PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

For Bash or zsh:

```bash
export OPENAI_API_KEY="your-api-key"
```

The module does not load `.env` files automatically. YAML API keys are ignored. Applications can alternatively pass `OpenAIConfig(api_key=...)` in memory.

## Quick start

```python
from openai_client_module import call_openai

text = call_openai("Explain Python decorators in one paragraph.")
print(text)
```

| Workload | Default model |
| --- | --- |
| Text and structured output | `gpt-6.2-sol` |
| Simple requests with `auto_model=True` | `gpt-6-luna` |
| Complex requests with `auto_model=True` | `gpt-6.2-sol` |
| Web search | `gpt-6.2-astra` |

See the [OpenAI model reference](MODEL_REFERENCE.md) for the current model catalog, task-specific choices, client compatibility, and retirement dates. Checked against official OpenAI documentation on December 8, 2026.

## Streaming

```python
from contextlib import closing
from openai_client_module import call_openai

with closing(call_openai("Explain generators.", stream=True)) as parts:
    for part in parts:
        print(part, end="", flush=True)
```

Text streaming starts on first iteration. It raises on failed or incomplete responses, refusals, and streams that end without `response.completed`. Partial text may already have been delivered before an error. Exhausting or closing the iterator releases its response; `closing` also handles an early `break`.

## Structured JSON

```python
from openai_client_module import call_openai_structured

person_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
            "additionalProperties": False,
        },
    },
}

person = call_openai_structured(
    "Create a fictional person.", response_format=person_format
)
print(person["name"])
```

The client converts `response_format` to Responses `text.format` and parses the returned JSON. Schema enforcement belongs to the API. `parse=False` returns text. The older `json_object` format is accepted with a warning and does not enforce a schema.

## Web search and sources

```python
from openai_client_module import call_openai_web_search, extract_url_citations

response = call_openai_web_search(
    "What changed in Python this week?",
    tool_choice="required",
    include_sources=True,
    return_raw=True,
)
print(response.output_text)
print(extract_url_citations(response))
```

Use `extract_web_sources(response)` for the full source list requested by `include_sources=True`. Omitted search options inherit the configuration. `tool_choice="auto"` lets the model decide whether to search; `"required"` requires a tool call. This wrapper does not stream web-search responses.

## Reusing connections and selecting models

```python
from openai_client_module import openai_client

with openai_client() as client:
    for prompt in ["Explain a tuple.", "Explain a dictionary."]:
        print(client.call(prompt, auto_model=True))
```

This reuses one HTTP client for sequential calls; it is not the OpenAI Batch API. An explicit `model=` takes precedence over automatic selection. Routing is a heuristic based on text length, output-format settings, and instruction keywords, not a measured quality guarantee.

For a custom policy, call `choose_model(..., cfg=RoutingConfig(...))` and pass the result as `model=`. Invalid JSON can trigger a second request only when `auto_escalate=True`; a request already using the capable model is not repeated by that mechanism.

## Configuration

Functional calls and `openai_client()` search for `openai_config.yaml` in this order:

1. `OPENAI_CONFIG_PATH`.
2. The current directory.
3. The module directory.

```yaml
model: "gpt-6.2-sol"
temperature: null
max_completion_tokens: null
timeout: 600.0
max_retries: 2
reasoning_effort: medium

web_search:
  model: "gpt-6.2-astra"
  tool_choice: "auto"
  search_context_size: "medium"
```

`OpenAIClient()` uses dataclass defaults; to load YAML directly, use `OpenAIClient(OpenAIConfig.from_yaml())`. When a reusable `client=` is supplied to a functional call, that client's configuration is used.

- `max_retries` counts additional SDK attempts. There is no second retry loop.
- `max_completion_tokens` maps to `max_output_tokens`, including reasoning tokens.
- Active registered GPT-6 models default to `reasoning.effort="medium"`. Sampling parameters require effort `none`, which `gpt-6.2-sol` and `gpt-6.2-astra` reject.
- `system_prompt` becomes a developer message in `input`, making repeated guidance eligible for caching. Use `instructions=` for guidance specific to one request.
- With `previous_response_id`, send persistent developer guidance on the first request; it stays in history.
- Background jobs require `return_raw=True`; the wrapper does not poll them.

The registry includes deprecated models for migration and rejects registered shutdown aliases and snapshots before a request. `gpt-5-search-api` is a registry reference only: neither call path invokes Chat Completions. See the [API reference](OPENAI_CLIENT_DOC.md#model-registry) for details.

## Upgrading from 1.0

Version 2 uses Responses for text, JSON, and search. Review parameter compatibility, changed defaults, streaming behavior, and instruction persistence before upgrading. See [migration notes](CHANGELOG.md#migrating-from-10).

## Tests

From the cloned module directory, after installing the requirements:

```bash
python -B -m unittest discover -s tests -v
```

The 25 regression tests use the real SDK with an in-memory HTTP transport. They require no API key or network access. The suite passed on Python 3.12.3 with `openai==3.66.0` and `PyYAML==6.0.4`. Python 3.10 enum compatibility is checked by emulating the absence of `enum.StrEnum`; a native Python 3.10 run and live API tests were not performed.

## Files

| File | Purpose |
| --- | --- |
| `openai_api.py` | Functional helpers and CLI |
| `openai_client.py` | Reusable client, request shaping, streaming |
| `openai_config.py` / `openai_config.yaml` | Configuration and JSON parsing |
| `openai_types.py` | Types, model registry, routing, source extraction |
| `__init__.py` | Public exports and version |
| `tests/test_client.py` | Offline regression tests |

Requirements: `openai>=3.65.0`, `PyYAML>=6.0.4`. Model availability and prices are account- and date-dependent; the registry is a December 2026 reference, not a live catalog.
