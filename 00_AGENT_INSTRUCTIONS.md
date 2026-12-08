# Agent integration instructions

**OpenAI Smart Client 2.0.1 | December 8, 2026 | Python 3.10+**

Read this file before integrating the module. Use [OPENAI_CLIENT_DOC.md](OPENAI_CLIENT_DOC.md) for signatures and behavior, [README.md](README.md) for installation, and [CHANGELOG.md](CHANGELOG.md) for migration. If documentation and implementation disagree, inspect the implementation before making a call.

## Setup

1. Import the directory as a package, for example `openai_client_module`.
2. Install `requirements.txt`: `openai>=3.65.0`, `PyYAML>=6.0.4`.
3. Set `OPENAI_API_KEY` or provide `OpenAIConfig(api_key=...)` in memory. YAML API keys are ignored and `.env` files are not loaded automatically.
4. Functional calls and `openai_client()` discover YAML. Direct `OpenAIClient()` uses dataclass defaults unless given a configuration.

```python
from openai_client_module import call_openai, call_openai_web_search

text = call_openai("Explain a Python iterator.")
search = call_openai_web_search("Latest Python news", tool_choice="required")
```

## Defaults

| Setting | Value |
| --- | --- |
| Text / structured model | `gpt-6.2-sol` |
| Automatic simple / capable routing | `gpt-6-luna` / `gpt-6.2-sol` |
| Search model | `gpt-6.2-astra` |
| Reasoning effort for registered active GPT-6 | `medium` |
| Temperature | Omitted unless configured |
| SDK timeout | 600 seconds |
| SDK retries | 2 additional attempts |

## Request rules

- Text, structured output, and web search use Responses. Do not send Chat Completions-only parameters.
- `system_prompt` becomes developer input for reusable guidance. Use `instructions=` for current-request instructions. With `previous_response_id`, persistent developer guidance is sent on the first request and remains in history.
- `messages` overrides `prompt` and `system_prompt`. Accepted roles are `system`, `developer`, `user`, and `assistant`.
- `max_completion_tokens` maps to `max_output_tokens`, including reasoning tokens.
- Prefer `response_format` with `type="json_schema"` and `strict=True`. It maps to `text.format`; `json_object` does not enforce a schema.
- Automatic model selection is heuristic. An explicit `model=` wins. A custom `RoutingConfig` is used with `choose_model()`, then the selected model is passed to the call.
- JSON escalation is opt-in via `auto_escalate=True`; it can incur another request. It does not retry the same capable model.
- Do not pass sampling parameters with the default reasoning effort. `gpt-6.2-sol` and `gpt-6.2-astra` reject effort `none`.
- Omitted web-search options inherit configuration. Use `return_raw=True` with `include_sources=True` to inspect citations and sources.
- Registered shutdown aliases and snapshots are rejected. `gpt-5-search-api` is not invoked by this Responses wrapper.
- Background jobs require `return_raw=True`; polling is the caller's responsibility.

## Resource ownership

Use `with openai_client() as client:` for repeated calls. Text streams are lazy, validate completion, and close their responses on exhaustion or explicit closure. Use `contextlib.closing` if iteration may stop early. Handle exceptions even after receiving partial text.

Functional helpers close clients they create and leave supplied clients open. Class-level raw streaming returns an SDK stream: callers close it and validate events themselves.

## Verification

```bash
python -B -m unittest discover -s tests -v
```

The 25 offline tests use an in-memory HTTP transport. They passed on Python 3.12.3 with SDK 3.66.0 and PyYAML 6.0.4. Native Python 3.10 and live API behavior were not tested; the enum fallback is tested by emulation. Do not describe these tests as live API validation.
