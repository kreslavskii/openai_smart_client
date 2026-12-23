# OpenAI Smart Client

A synchronous Python wrapper around the OpenAI Responses API for text, streaming, structured JSON, and web search.

**Version 2.2.0 | December 12, 2026 | Python 3.10+**

[Model reference](MODEL_REFERENCE.md) | [Model catalog](data/models.json) | [Client API](openai_client.py) | [Configuration](openai_config.py) | [Checks](.github/workflows/checks.yml)

## Installation

Clone with an importable directory name:

```bash
git clone https://github.com/kreslavskii/openai_smart_client.git openai_client_module
python -m pip install -r openai_client_module/requirements.txt
```

This is a source module without `pip install .` support. Import it from its parent directory.

Authentication: `OPENAI_API_KEY` or `OpenAIConfig(api_key=...)`. The module does not load `.env`; YAML `api_key` is ignored.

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

## Model reference

[data/models.json](data/models.json) contains model IDs, lifecycle states, shutdown dates, sources, and the retrieval date. List its entries:

```bash
python -B scripts/model_data.py --list
```

The catalog excludes models already shut down or scheduled to shut down by December 31, 2026. It covers more models than the client supports. Runtime metadata and restrictions are in [openai_types.py](openai_types.py).

Select GPT-6.3 Astra explicitly:

```python
text = call_openai(
    "Review this design: ...", model="gpt-6.3-astra", reasoning_effort="high"
)
```

See [GPT-6.3 Astra](MODEL_REFERENCE.md#gpt-63-astra) for supported modes, pricing, and the model's knowledge cutoff.

## Streaming

```python
from contextlib import closing
from openai_client_module import call_openai

with closing(call_openai("Explain generators.", stream=True)) as parts:
    for part in parts:
        print(part, end="", flush=True)
```

Requests start on first iteration. Failed or incomplete responses, refusals, and a missing `response.completed` raise even after partial output. Exhaust or close the iterator to release the HTTP response. The `stream` argument overrides `defaults.stream`; structured JSON and web search always use complete responses.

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

The client maps `response_format` to Responses `text.format` and parses JSON; the API enforces the schema. `parse=False` returns text. `json_object` is accepted with a warning and does not enforce a schema.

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

`extract_web_sources(response)` returns the full source list requested by `include_sources=True`. Search options inherit the configuration. `tool_choice="auto"` makes search optional; `"required"` requires a tool call. Web-search responses do not stream.

## Reusing connections and selecting models

```python
from openai_client_module import openai_client

with openai_client() as client:
    for prompt in ["Explain a tuple.", "Explain a dictionary."]:
        print(client.call(prompt, auto_model=True))
```

The context manager reuses one HTTP client for sequential calls. An explicit `model=` takes precedence over automatic selection. With `auto_model=True`, an estimated token threshold or keywords in long instructions can select Sol. JSON output and text verbosity alone keep Luna. These rules do not assess task difficulty.

For a custom policy, call `choose_model(..., cfg=RoutingConfig(...))` and pass the result as `model=`. Set `force_capable_on_strict_schema=True` in that policy to select the capable model for JSON output. With `auto_escalate=True`, invalid JSON can trigger one retry from the default cheap model (`gpt-6-luna`) to the default capable model (`gpt-6.2-sol`). Other selected models keep their identity, including Astra and custom model IDs. This checks JSON syntax, not factual accuracy or business rules.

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

Empty or null YAML uses defaults. The root and `web_search` must be mappings or null. Invalid explicit configuration raises `yaml.YAMLError`; invalid automatically discovered configuration logs a warning and falls back to defaults. Error messages omit configuration values.

- `max_retries` counts additional SDK attempts.
- `max_completion_tokens` maps to `max_output_tokens`, including reasoning tokens.
- Active registered GPT-6 models default to `reasoning.effort="medium"`, except when using persistent reasoning with GPT-6.3 Astra. Client sampling checks require effort `none`, which registered Sol and Astra models reject.
- `system_prompt` becomes a developer message in `input`, making repeated guidance eligible for caching. Use `instructions=` for guidance specific to one request.
- With `previous_response_id`, send persistent developer guidance on the first request; it stays in history.
- Background jobs require `return_raw=True`; the wrapper does not poll them.

Registered shutdown aliases and snapshots are rejected before a request. `gpt-5-search-api` is also rejected: this client uses Responses, not Chat Completions.

## Upgrading from 2.1

Version 2.2 registers `gpt-6.3-astra` for explicit selection and supports its persistent reasoning parameters through raw responses. See the [model reference](MODEL_REFERENCE.md#gpt-63-astra) for examples, compatible modes, and the model's knowledge cutoff. Default models remain unchanged from 2.1.

- The `stream` argument takes precedence over `defaults.stream`; structured JSON and web search always request complete responses.
- `auto_escalate=True` retries invalid JSON only from Luna to Sol. Other selected models are preserved.
- The catalog and runtime registry exclude models already shut down or scheduled to shut down by December 31, 2026.

## Upgrading from 2.0

Version 2.1 changes the default text, JSON, and web-search model to Luna and disables promotion based only on JSON output. Existing explicit model settings keep their values. To preserve the previous model defaults, set `model: "gpt-6.2-sol"` and `web_search.model: "gpt-6.2-astra"` in your configuration.

## Upgrading from 1.0

Version 2 uses Responses for text, JSON, and search. Chat Completions parameters `n`, `seed`, and `stop` are rejected. `max_completion_tokens` is translated to `max_output_tokens`.

## Development checks

From the repository directory:

```bash
python -m pip install -r requirements-dev.txt
python -B scripts/check.py
```

Runs Ruff, regression tests, and model-data validation without an API key or network access. CI uses Python 3.10 and 3.12.

Enable the optional local pre-commit hook in each clone:

```bash
git config core.hooksPath .githooks
```

The hook uses `.venv` when present, otherwise the `python` command.

## Updating model data

```bash
python -B scripts/model_data.py --report-remote
python -B scripts/model_data.py --check-remote
python -B scripts/model_data.py --candidate _work/models.candidate.json
```

`--report-remote` reports source changes as warnings and shows differences in parsed models and shutdown dates. On GitHub Actions it also writes a job summary. It does not update stored data. Download, parser, and data-validation errors still fail the check.

`--check-remote` is the strict mode: any changed source hash fails the check. `--candidate` writes a separate catalog. Review the candidate against its sources, update affected entries in `openai_types.py`, replace `data/models.json`, and run `scripts/check.py`. Delete the scratch candidate afterward.

Retrieval and validation exclude models already shut down or scheduled to shut down by December 31, 2026, and any later shutdown dates that have passed. Validation also rejects catalogs older than 30 days.

[GitHub Actions](.github/workflows/checks.yml) runs checks on pushes and pull requests. Source comparison uses `--report-remote` on manual dispatch and Mondays at 06:17 UTC (09:17 Moscow time). Catalog updates require manual acceptance.
