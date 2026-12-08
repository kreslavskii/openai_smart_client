# OpenAI model reference

**Checked December 8, 2026 | OpenAI API catalog | OpenAI Smart Client 2.1.0**

[README](README.md) | [Client API](openai_client.py)

Catalog model IDs and aliases, excluding dated snapshots and custom fine-tuned models. Account availability: [`GET /v1/models`](https://developers.openai.com/api/reference/resources/models/methods/list).

## Models registered in this client

| Model ID | Main use | Use in this project |
| --- | --- | --- |
| `gpt-6.2-sol` | General work, coding, and agents | Model for routing triggers and optional JSON retry; selectable explicitly |
| `gpt-6.2-astra` | Demanding reasoning, coding, and research | Explicit choice for text, JSON, and web search |
| `gpt-6.1-terra` | Visual reasoning, computer use, and writing | Selectable for text/JSON; visual and computer-use workflows require caller-managed integration |
| `gpt-6-luna` | Focused tasks with high request volume and cost constraints | Default model for text, JSON, and web search |
| `gpt-6.1-sol` | Earlier model for complex work | Registered alternative; selectable explicitly |

Model IDs and roles: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all).

Sol and Astra reject reasoning effort `none`, `temperature`, and `top_p`. See [Using GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model).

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
| December 11, 2026 | `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5-pro`, `o3`, `o3-pro` |
| January 6, 2027 | `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| January 14, 2027 | Registered `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, and `gpt-4.1-mini` snapshots |
| January 20, 2027 | `gpt-realtime`, `gpt-audio`, `gpt-realtime-mini`, `gpt-audio-mini` |
| February 10, 2027 | `gpt-image-2` |
| February 26, 2027 | `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `gpt-4o-transcribe-diarize` |
| April 1, 2027 | `gpt-5.1`, `gpt-5.3-codex`, `gpt-5.4-nano` |
| June 1, 2027 | `gpt-live-1`, `gpt-realtime-2` |

The table groups affected aliases and families; individual snapshots are listed in [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations). Registered `o3-mini`, `o4-mini`, search-preview, and deep-research models are already blocked. Shutdown checks cover only registered aliases and snapshots.
