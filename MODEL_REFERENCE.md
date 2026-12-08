# OpenAI model reference

**Checked December 8, 2026 | OpenAI API catalog | OpenAI Smart Client 2.0.1**

[README](README.md) | [Client API](openai_client.py)

This reference covers named models and aliases in the current official catalog. Dated snapshots and custom fine-tuned models are omitted. Account access can differ from the public catalog. The sections below distinguish current choices, earlier models still listed, and announced retirements.

## Models registered in this client

| Model ID | Main use | Use in this project |
| --- | --- | --- |
| `gpt-6.2-sol` | General work, coding, and agents | Default text/JSON model and capable automatic-routing model |
| `gpt-6.2-astra` | Demanding reasoning, coding, and research | Default web-search model; also selectable for text/JSON |
| `gpt-6.1-terra` | Visual reasoning, computer use, and writing | Selectable for text/JSON; visual and computer-use workflows require caller-managed integration |
| `gpt-6-luna` | Focused tasks with high request volume and cost constraints | Cheap automatic-routing model; selectable explicitly |
| `gpt-6.1-sol` | Earlier model for complex work | Registered alternative; the default is `gpt-6.2-sol` |

The first four are the catalog's featured models. Model capabilities extend beyond this wrapper's text helpers; a catalog entry does not mean that every modality or tool is implemented here. Source: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all), checked December 8, 2026.

```python
from openai_client_module import call_openai

text = call_openai("Explain the trade-offs in this design.", model="gpt-6.2-sol")
```

An explicit `model=` overrides automatic routing. The wrapper defaults to `reasoning.effort="medium"`. GPT-6.2 Sol and Astra do not support effort `none` or sampling controls such as `temperature` and `top_p`. Source: [Using GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model), checked December 8, 2026.

## Other text models still listed

These are additional catalog entries, not the current defaults of this project. They are outside its built-in model registry. The wrapper passes unknown IDs to the SDK, so model-specific parameter compatibility and access must be checked before use.

| Model IDs | Catalog role |
| --- | --- |
| `gpt-6-astra`, `gpt-6-sol` | Earlier GPT-6 models for reasoning, coding, and agent workflows |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` | Earlier family spanning complex work, balanced cost, and high-volume tasks |
| `gpt-5.5`, `gpt-5.5-pro` | Earlier general-purpose models and their Pro variant |
| `gpt-5.4`, `gpt-5.4-pro`, `gpt-5.4-mini` | Earlier general-purpose models with Pro and mini variants |
| `gpt-5.2`, `gpt-5.2-pro` | Previous flagship model and its Pro variant |

The catalog also lists `chat-latest`, a changing alias for the ChatGPT Instant model, and explicitly does not recommend ChatGPT models for API use. Source: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all), checked December 8, 2026.

## Specialized models

The catalog lists the following models outside its deprecated section. Image generation, audio, embeddings, and moderation need their corresponding API integrations; this package provides no dedicated helpers for them. Specialized reasoning models also require checking access and model-specific options.

| Task | Model IDs | Purpose |
| --- | --- | --- |
| Image generation and editing | `gpt-image-2.6-sunburst`, `gpt-image-2.6-flare` | Detailed visual work or faster iteration |
| Earlier image generation and editing | `gpt-image-2.5-sunburst`, `gpt-image-2.5-flare` | Earlier image-model generation still listed |
| Full-duplex voice | `gpt-live-1.1` | Multilingual spoken conversations |
| Realtime audio and tool use | `gpt-realtime-2.1`, `gpt-realtime-2.1-mini` | Voice interactions with reasoning and tools |
| Other audio models | `gpt-realtime-1.5`, `gpt-audio-1.5` | Audio input/output; `gpt-audio-1.5` uses Chat Completions |
| Streaming speech translation | `gpt-realtime-translate` | Speech-to-speech translation |
| Realtime transcription | `gpt-live-transcribe`, `gpt-realtime-whisper` | Streaming speech-to-text |
| File and Realtime transcription | `gpt-transcribe` | Speech-to-text |
| Text embeddings | `text-embedding-3-large`, `text-embedding-3-small` | Vector representations for retrieval and similarity |
| Earlier text embeddings | `text-embedding-ada-002` | Older embedding model still listed |
| Moderation | `omni-moderation-latest` | Classification of potentially harmful text and images |
| Authorized security research | `gpt-6-cyber`, `gpt-5.6-cyber` | Vulnerability research and security testing |
| Life sciences | `gpt-rosalind-research` | Research reasoning for approved organizations |
| Open weights | `gpt-oss-120b`, `gpt-oss-20b` | Downloadable model weights under Apache 2.0; deployment is a separate integration |

Source: [OpenAI model catalog](https://developers.openai.com/api/docs/models/all), checked December 8, 2026. The open-weight entries are included for reference; their presence in the catalog is not a promise of hosted API access.

## Web search

The shipped search configuration selects `gpt-6.2-astra`; this is a default, not evidence that every lookup needs that model. `call_openai_web_search()` sends the Responses `web_search` tool and accepts an explicit `model=`, including `gpt-6-luna`. Compare accuracy and citation quality on your queries before choosing a higher-cost model. Web search is a tool-enabled workflow, not a separate GPT-6 search-model ID.

OpenAI still documents `gpt-5-search-api` for existing Chat Completions search integrations. This client retains that ID as a registry reference but rejects it in both call paths because it uses Responses. Source: [OpenAI web-search guide](https://developers.openai.com/api/docs/guides/tools-web-search), checked December 8, 2026.

## Retirement dates to check before migration

**Deprecated** means retirement is announced but requests can continue until shutdown. **Shutdown** means the standard API no longer accepts requests. These models are not current choices for new integrations.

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

This is a selected migration checklist, not every affected snapshot. Registered `o3-mini`, `o4-mini`, search-preview, and deep-research models are already shut down and are blocked by this client. Other deprecated IDs outside the local registry are not automatically blocked. Source: [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations), checked December 8, 2026.

## Checking your account

Use the authenticated [`GET /v1/models` endpoint](https://developers.openai.com/api/reference/resources/models/methods/list) to inspect models available to the API credentials you intend to use. Check any published shutdown date and the model's documented endpoint and parameters before selecting it. Being listed does not establish compatibility with every client method.

This document is a dated reference. The Python registry is a smaller, separately maintained set; changing this document does not add runtime support or change the default models.
