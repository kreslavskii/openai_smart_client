# OpenAI model reference

**Checked December 12, 2026 | OpenAI API catalog | OpenAI Smart Client 2.2.0**

[README](README.md) | [Client API](openai_client.py)

Catalog model IDs and aliases, excluding dated snapshots, custom fine-tuned models, models already shut down, and models scheduled to shut down by December 31, 2026. Account availability: [`GET /v1/models`](https://developers.openai.com/api/reference/resources/models/methods/list).

## Models registered in this client

| Model ID | Main use | Use in this project |
| --- | --- | --- |
| `gpt-6.3-astra` | Complex coding, visual design, and research | Explicit choice for text, JSON, and web search; persistent reasoning through raw responses |
| `gpt-6.2-sol` | General work, coding, and agents | Model for routing triggers and optional JSON retry; selectable explicitly |
| `gpt-6.2-astra` | Demanding reasoning, coding, and research | Explicit choice for text, JSON, and web search |
| `gpt-6.1-terra` | Visual reasoning, computer use, and writing | Selectable for text/JSON; visual and computer-use workflows require caller-managed integration |
| `gpt-6-luna` | Focused tasks with high request volume and cost constraints | Default model for text, JSON, and web search |
| `gpt-6.1-sol` | Earlier model for complex work | Registered alternative; selectable explicitly |

Model IDs and roles: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all).

For registered Sol and Astra models, the client rejects reasoning effort `none` and sampling parameters such as `temperature` and `top_p`.

## GPT-6.3 Astra

Registration is independent of account access. Select `model="gpt-6.3-astra"`; the default models and routing remain unchanged. API access errors propagate to the caller without replacing the selected model.

Ordinary requests accept reasoning effort `low`, `medium`, `high`, `xhigh`, or `max`; the client defaults to `medium`. Pro mode and the `ultrafast` service tier are unsupported; use ordinary reasoning and omit the tier or select `fast`. See the [migration guide](https://developers.openai.com/api/docs/guides/latest-model).

The [model card](https://developers.openai.com/api/docs/models/gpt-6.3-astra) lists a 1,050,000-token context window, up to 922,000 input tokens and 128,000 output tokens. It supports text, image, and audio input and text output; video uses the `video_read` tool. Multimodal requests require `return_raw=True`; this wrapper does not implement a tool execution loop.

Registry prices are Standard-tier USD per million tokens: input $8, cached input $0.40, output $40. Above 272,000 input tokens, the entire request uses long-context rates: $16, $0.80, and $60 respectively. Cache writes and tools have separate charges. Fast mode doubles model token rates; Batch halves them. Flex is unsupported. See [pricing](https://developers.openai.com/api/docs/pricing).

### Persistent reasoning

This beta mode requires `deadline="24h"` and the hosted `clock` tool. The client omits the configured default effort and rejects an explicitly supplied effort, `conversation`, or `truncation`. Use `call(..., return_raw=True)` to retain response IDs and tool output:

```python
from openai_client_module import openai_client

with openai_client() as client:
    response = client.call(
        "Find a schedule satisfying these constraints: ...",
        model="gpt-6.3-astra",
        return_raw=True,
        background=True,
        tools=[{"type": "clock"}],
        reasoning={"experimental": {"persistent": {"deadline": "24h"}}},
    )
    print(response.id, response.status)
    # Check status later; this single retrieval does not wait for completion.
    response = client.client.responses.retrieve(response.id)
```

Background polling and cancellation belong to the caller. For continuations containing tool results or full response history, use the underlying SDK (`client.client.responses.create`): preserve all output items, assistant `phase`, reasoning settings, and tools including `clock`. The wrapper's `messages` accepts role/content messages only. The text helpers do not combine persistent reasoning with structured output or web search; pass the corresponding Responses parameters through a raw call instead. Persistent reasoning can increase token use and cost; compare it with fixed effort on representative tasks. See the [persistent reasoning guide](https://developers.openai.com/api/docs/guides/persistent-reasoning).

### Notes as of December 12, 2026

- The documented model knowledge cutoff is **May 18, 2026**; later facts need current sources.
- Registration and request checks follow the official documentation available on the update date. Persistent reasoning is beta and its API may change.
- Live access with the configured API key was confirmed on December 12, 2026. The checks below cover integration behavior; production quality, account quotas, billed charges, maximum context length, and 24-hour operation remain unverified. Registration does not depend on these account-specific results.

### Live verification on December 12, 2026

Endpoint: `https://api.openai.com/v1/`; Python SDK: `openai 3.66.0`. Model listing, retrieval, and an actual completed generation confirmed access to `gpt-6.3-astra`. All 26 bounded integration scenarios passed, along with 64 offline regression tests, Ruff, and catalog validation.

| Area | Verified result |
| --- | --- |
| Public text, streaming, and strict JSON helpers | Expected text, complete stream, and parsed schema-conforming JSON |
| Reasoning and service tier | `low`, `medium`, `high`, `xhigh`, `max`, and an actual `fast` response |
| Web search | Required search call, sources, and URL citations |
| Function calling | Correct arguments and SDK continuation with the tool result and complete output history |
| Multimodal raw requests | Red image recognized; one-second silent audio accepted and identified as having no speech |
| Background and persistent reasoning | Completed jobs retrieved; hosted `clock` and deadline items preserved; stored test responses deleted |
| Invalid parameters (12 cases) | API returned HTTP 400 for unsupported effort, Pro/Ultrafast/Flex, sampling/logprobs, and conflicting or missing persistent settings |

Inputs were synthetic, output limits were 64-2,048 tokens, and background polling was bounded to 40 seconds per job. All jobs completed; no test jobs remain running. The temporary test runner was removed after verification.

## Other text models still listed

Outside the client's runtime registry; unknown model IDs are passed through to the SDK.

| Model IDs | Catalog role |
| --- | --- |
| `gpt-6-astra`, `gpt-6-sol` | Earlier GPT-6 models for reasoning, coding, and agent workflows |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` | Earlier family spanning complex work, balanced cost, and high-volume tasks |
| `gpt-5.5`, `gpt-5.5-pro` | Earlier general-purpose models and their Pro variant |
| `gpt-5.4`, `gpt-5.4-pro`, `gpt-5.4-mini` | Earlier general-purpose models with Pro and mini variants |
| `gpt-5.2`, `gpt-5.2-pro` | Previous flagship model and its Pro variant |

The catalog also lists `chat-latest`, a changing alias for the ChatGPT Instant model, and explicitly does not recommend ChatGPT models for API use. Source: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all).

## Specialized models

No dedicated client helpers are provided for these models.

| Task | Model IDs |
| --- | --- |
| Image generation and editing | `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare` |
| Earlier image generation and editing | `gpt-image-2.5-sunburst`, `gpt-image-2.5-flare` |
| Full-duplex voice | `gpt-live-1.1` |
| Realtime audio and tool use | `gpt-realtime-2.1`, `gpt-realtime-2.1-mini` |
| Other audio models | `gpt-realtime-1.5`, `gpt-audio-1.5` |
| Streaming speech translation | `gpt-realtime-translate` |
| Realtime transcription | `gpt-live-transcribe`, `gpt-realtime-whisper` |
| File and Realtime transcription | `gpt-transcribe` |
| Text embeddings | `text-embedding-3-large`, `text-embedding-3-small` |
| Earlier text embeddings | `text-embedding-ada-002` |
| Moderation | `omni-moderation-latest` |
| Authorized security research | `gpt-6-cyber`, `gpt-5.6-cyber` |
| Life sciences (restricted access) | `gpt-rosalind-research` |
| Open weights | `gpt-oss-120b`, `gpt-oss-20b` |

`gpt-audio-1.5` uses Chat Completions. The `gpt-oss` entries are downloadable weights under Apache 2.0. Source: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all).

## Web search

`call_openai_web_search()` uses `gpt-6-luna` with the Responses `web_search` tool. Override the model with `model=` or `web_search.model` in the configuration.

OpenAI still documents `gpt-5-search-api` for existing Chat Completions search integrations. This client retains that ID as a registry reference but rejects it in both call paths because it uses Responses. Source: [OpenAI web-search guide](https://developers.openai.com/api/docs/guides/tools-web-search).

## Announced shutdowns

| Announced shutdown | Affected models or aliases |
| --- | --- |
| January 6, 2027 | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| January 14, 2027 | Registered `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, and `gpt-4.1-mini` snapshots |
| January 20, 2027 | `gpt-realtime`, `gpt-audio`, `gpt-realtime-mini`, `gpt-audio-mini` |
| February 10, 2027 | `gpt-image-2` |
| February 26, 2027 | `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `gpt-4o-transcribe-diarize` |
| April 1, 2027 | `gpt-5.1`, `gpt-5.3-codex`, `gpt-5.4-nano` |
| June 1, 2027 | `gpt-live-1`, `gpt-realtime-2` |

The table groups affected aliases and families; individual snapshots are listed in [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations). Runtime lifecycle checks apply only to registered aliases and snapshots.
