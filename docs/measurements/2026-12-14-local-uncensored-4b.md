# Local uncensored 4B evidence record (2026-12-14)

## Scope

This record keeps operational evidence out of the `/models` picker description for:

```text
ollama/qwen3.5-4b-uncensored-hauhaucs-aggressive:q4_k_m
```

The source is the publisher card at pinned revision
[`c09cdbcdb1fefad6d335809d445621b5f5ba0c6e`](https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/tree/c09cdbcdb1fefad6d335809d445621b5f5ba0c6e).
The catalogue row retains the source URL, quantised filenames, selection guidance, and capability limits.

## Evidence states

| State | Value | Exact scope |
|---|---|---|
| Documented | `confirmed` | The publisher card documents 262K context and image/video input. |
| Served-public | `not_claimed` | No public hosted-service listing is claimed for this local Ollama address. |
| Account-served | `confirmed` | The exact alias was listed by the operator's local Ollama server. |
| Working | `confirmed` | Local text completion worked through direct Ollama and HAL calls. This value covers no other capability. |

The catalogue's `text+vision+video` modality and `262144` context window are documented metadata. They are not Working evidence.

## Original onboarding observations (2026-12-14)

The original onboarding probe recorded these outcomes:

- Ollama listed the exact alias with digest prefix `e8bc28749df2`, size 2.7GB, family `qwen35`, parameter size `4.2B`, and quantisation `Q4_K_M`.
- Direct `/api/chat` requests returned OK with default thinking and with `think:false`.
- `ProviderRegistry.chat` returned OK with caller defaults `temperature=0.7` and `max_tokens=16384`. It returned `finish_reason=stop` and did not fall back to another model.
- The `gemma3:12b` control returned OK. A nonsense model id returned HTTP 404 in the same run.
- A separate HAL request with a 128-token cap returned empty content and `finish_reason=length` because reasoning consumed the cap. This bounded request does not replace the successful default-caller text-completion result.

## Read-only endpoint cross-check (2026-12-15)

A later read-only cross-check separated metadata that the original picker prose had combined. No model pull or new inference was performed.

| Endpoint | Observed capability or metadata |
|---|---|
| `/api/tags` | `capabilities: [completion]` |
| `/api/show` | `capabilities: [tools, thinking, completion]` |
| `/api/show` parameters | `num_ctx 8192` and `temperature 0` |
| `/api/show` model information | `qwen35.context_length: 262144` |

`/api/tags` returned the same exact alias and this full digest:

```text
e8bc28749df2dfddecd2f4c8ecea23341f36ba5fa2d07f15c0310ac30b5a9b85
```

Its reported size was `2707514070` bytes. The digest matches the prefix recorded during onboarding.

The configured `num_ctx 8192`, the documented 262K context, and actual usable context are different facts. Neither endpoint's metadata proves practical 262K operation. Advertised `tools` metadata likewise does not prove a successful tool-calling round trip.

The read-only checks used:

```bash
curl --fail --silent --show-error http://127.0.0.1:11434/api/tags
curl --fail --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-uncensored-hauhaucs-aggressive:q4_k_m"}' \
  http://127.0.0.1:11434/api/show
```

## Still unproven

- Image or video input.
- Practical 262K-context operation.
- Tool calling.
- The publisher's `0/465` refusal claim.
- The publisher's zero-capability-loss or capability-retention claim.
- Runtime performance and RAM fit beyond the completed text calls above.

These items need separate scoped probes before their evidence state can change.
