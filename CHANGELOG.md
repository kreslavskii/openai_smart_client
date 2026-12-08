# Changelog

## 2.0.1 - 2026-12-08

Adds Responses API support and fixes model routing, configuration inheritance, and streaming resource handling. See the migration notes below when upgrading from 1.0.0.

### Changed

- Text, structured JSON, and web search use the Responses API.
- Default text and capable-routing model: `gpt-6.2-sol`; cheap-routing model: `gpt-6-luna`; search model: `gpt-6.2-astra`.
- Structured output formats map to `text.format`; output limits map to `max_output_tokens`.
- Stable system guidance becomes developer input for prompt caching. Per-request `instructions` remain available.
- The SDK owns transport retries. Defaults are a 600-second timeout and two additional retries.
- Model lifecycle information and parameter restrictions reflect the December 2026 reference data.
- Added dependency requirements, offline regression tests, and installation/API documentation.

### Fixed

- Text streams report failed/incomplete responses, refusals, and missing completion.
- Early stream closure and request failures release owned resources; unconsumed streams create no HTTP request.
- Python 3.10 enum fallback serializes option values correctly.
- Functional web search honors configured tool choice and context size.
- Registered snapshot IDs cannot bypass shutdown checks.
- Equivalent prompt and message inputs use the same routing logic.
- JSON escalation checks the actual selected model and avoids repeating the capable model.
- `defaults.temperature` is preserved when a more specific value is absent.

### Migrating from 1.0

- Review extra kwargs: `n`, `seed`, `stop`, frequency/presence penalties, `logit_bias`, and top-level `logprobs` are rejected on the Responses path.
- Remove sampling parameters unless the model supports effort `none` and that effort is selected. The default models use reasoning effort `medium`.
- Review timeout and retry assumptions: retries are SDK additional attempts, and a timeout is not a total request/retry deadline.
- Treat a stream as successful only after normal exhaustion. Partial text may precede an exception; explicitly close iterators if stopping early.
- Persistent system/developer guidance now remains in history when using `previous_response_id`. Send it once; use `instructions=` for guidance that applies to only one request.
- Omitted search options now use YAML configuration. Pass explicit values to override it.
- Select a supported Responses model instead of Chat Completions search or shutdown model IDs.
- `resolve_snapshot=True` resolves registry IDs; it does not guarantee identical outputs.

### Validation

25 regression tests passed on Python 3.12.3 with OpenAI SDK 3.66.0 and PyYAML 6.0.4. Ruff checks passed. Tests use an in-memory HTTP transport; no paid API requests were made. Python 3.10 enum fallback was emulated, not run under a native Python 3.10 interpreter.
