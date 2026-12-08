# OpenAI Smart Client

A synchronous Python wrapper around the OpenAI Responses API for text, streaming, structured JSON, and web search.

**Version 2.1.0 | December 8, 2026 | Python 3.10+**

[Model reference](MODEL_REFERENCE.md) | [Model catalog](data/models.json) | [Client API](openai_client.py) | [Configuration](openai_config.py) | [Checks](.github/workflows/checks.yml)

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
| Text and structured output | `gpt-6-luna` |
| `auto_model=True`, no length/keyword trigger (including JSON) | `gpt-6-luna` |
| `auto_model=True`, length/keyword trigger | `gpt-6.2-sol` |
| Web search | `gpt-6-luna` |

The client starts with Luna to limit routine costs. JSON output and web search do not automatically select a more expensive model. Use an explicit `model=` or configuration when your workload needs another model. Offline client tests verify API contracts, not the quality of model answers.

A local comparison on December 8, 2026 made 112 API calls across 10 distinct tasks: eight text/JSON tasks repeated three times and two single-fact searches repeated twice per model. Luna, Terra, Sol, and Astra each passed 28/28 objective checks at `reasoning_effort="medium"` and `max_output_tokens=4096`. Sol cost 8.4 times Luna for text/JSON; Astra cost 5.6 times Luna for search. The total estimate was $0.62, including cache writes and search fees at the [published rates](https://developers.openai.com/api/docs/pricing). This small synthetic sample supports the starting choice; it does not establish equal quality on long contexts, deep research, or your production tasks. Raw records remain in the local `old/` archive.

## Model reference

[data/models.json](data/models.json) records the observed OpenAI catalog, lifecycle states, shutdown dates, source URLs, and retrieval date. From the repository directory, print the model IDs, catalog groups, and states with:

```bash
python -B scripts/model_data.py --list
```

The catalog includes models beyond this wrapper's text, JSON, and web-search interface. It does not imply client compatibility or access for your account. The runtime registry in [openai_types.py](openai_types.py) defines the models and restrictions known to the client. Check the recorded retrieval date before relying on model availability or pricing.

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

This reuses one HTTP client for sequential calls; it is not the OpenAI Batch API. An explicit `model=` takes precedence over automatic selection. Routing uses fixed rules, not a model that measures task difficulty. With `auto_model=True`, an estimated token threshold or keywords in long instructions can select Sol. JSON output and text verbosity alone keep Luna. A short difficult question can still route to Luna; select a model explicitly when the task requires it.

For a custom policy, call `choose_model(..., cfg=RoutingConfig(...))` and pass the result as `model=`. Set `force_capable_on_strict_schema=True` in that policy to restore JSON-based promotion. Invalid JSON can trigger a second request only when `auto_escalate=True`; a request already using the capable model is not repeated by that mechanism. This checks JSON syntax, not factual accuracy or business rules. For cost-sensitive work, compare accepted answers, total billed tokens (including reasoning), search calls, and latency. Escalate on a meaningful validation failure or an explicit task requirement.

## Configuration

Functional calls and `openai_client()` search for `openai_config.yaml` in this order:

1. `OPENAI_CONFIG_PATH`.
2. The current directory.
3. The module directory.

```yaml
model: "gpt-6-luna"
temperature: null
max_completion_tokens: null
timeout: 600.0
max_retries: 2
reasoning_effort: medium

web_search:
  model: "gpt-6-luna"
  tool_choice: "auto"
  search_context_size: "medium"
```

`OpenAIClient()` uses dataclass defaults; to load YAML directly, use `OpenAIClient(OpenAIConfig.from_yaml())`. When a reusable `client=` is supplied to a functional call, that client's configuration is used.

Empty or null YAML uses defaults. The document root and `web_search` must be mappings or null. An invalid explicitly selected file raises `yaml.YAMLError`; an invalid automatically discovered file produces a warning and falls back to defaults. YAML errors identify the file and, where available, the line and column without including configuration values.

- `max_retries` counts additional SDK attempts. There is no second retry loop.
- `max_completion_tokens` maps to `max_output_tokens`, including reasoning tokens.
- Active registered GPT-6 models default to `reasoning.effort="medium"`. Sampling parameters require effort `none`, which `gpt-6.2-sol` and `gpt-6.2-astra` reject.
- `system_prompt` becomes a developer message in `input`, making repeated guidance eligible for caching. Use `instructions=` for guidance specific to one request.
- With `previous_response_id`, send persistent developer guidance on the first request; it stays in history.
- Background jobs require `return_raw=True`; the wrapper does not poll them.

The registry includes deprecated models for migration and rejects registered shutdown aliases and snapshots before a request. `gpt-5-search-api` is a registry reference only: neither call path invokes Chat Completions. See [the runtime registry](openai_types.py) for model metadata and restrictions.

## Upgrading from 2.0

Version 2.1 changes the default text, JSON, and web-search model to Luna and disables promotion based only on JSON output. Existing explicit model settings keep their values. To preserve the previous model defaults, set `model: "gpt-6.2-sol"` and `web_search.model: "gpt-6.2-astra"` in your configuration. Review quality on your own tasks before deployment.

## Upgrading from 1.0

Version 2 uses Responses for text, JSON, and search. Chat Completions parameters `n`, `seed`, and `stop` are rejected. `max_completion_tokens` is translated to `max_output_tokens`. Review the defaults, streaming error behavior, and developer-message handling described above before upgrading.

## Development checks

From the repository directory:

```bash
python -m pip install -r requirements-dev.txt
python -B scripts/check.py
```

This runs Ruff, offline regression tests, and model-data validation. API tests use the real SDK with an in-memory HTTP transport and require no API key or network access. CI runs the same checks on Python 3.10 and 3.12.

Enable the optional local pre-commit hook in each clone:

```bash
git config core.hooksPath .githooks
```

The hook uses `.venv` when present, otherwise the `python` command. Install the development requirements in that environment.

## Updating model data

```bash
python -B scripts/model_data.py --check-remote
python -B scripts/model_data.py --candidate _work/models.candidate.json
```

The first command detects changes to official source pages. The second saves a separate candidate for review. Compare it with `data/models.json`, review changes against the cited sources, update affected entries in `openai_types.py`, then replace the accepted catalog and run `scripts/check.py`. Remove the scratch candidate after review.

Source hashes detect content changes; they do not prove semantic correctness or account access. Offline validation rejects data older than 30 days and model records whose shutdown date has arrived without a matching shutdown state.

[GitHub Actions](.github/workflows/checks.yml) runs checks on pushes and pull requests. The source comparison runs on manual dispatch and on Mondays at 06:17 UTC (09:17 Moscow time). Failed checks require review; new data is not accepted automatically.

## Files

| File | Purpose |
| --- | --- |
| `openai_api.py` | Functional helpers and CLI |
| `openai_client.py` | Reusable client, request shaping, streaming |
| `openai_config.py` / `openai_config.yaml` | Configuration and JSON parsing |
| `openai_types.py` | Types, model registry, routing, source extraction |
| `__init__.py` | Public exports and version |
| `tests/` | Offline API, configuration, and model-data regression tests |
| `data/models.json` | Model catalog with retrieval date and source hashes |
| `scripts/check.py` / `scripts/model_data.py` | Development checks and model-data maintenance |
| `.githooks/` / `.github/workflows/` | Local and CI check hooks |

Requirements are declared in [requirements.txt](requirements.txt). Model availability and prices depend on the date and account; the registry is a reviewed snapshot.

`old/` is a local archive excluded from Git. It may contain historical documents and audit materials; the client, tests, and checks do not depend on it.
