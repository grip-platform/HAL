"""Shared Mistral 5 Nano and Flash metadata.

Primary sources read 2026-12-17:
- https://docs.mistral.ai/llms/models/mistral-5-nano/llms.txt
- https://docs.mistral.ai/llms/models/mistral-5-flash/llms.txt
- https://docs.mistral.ai/inference/pricing.md

This module names API metadata only. It does not place either model in a
route, fallback, tier chain, council seat, judge, or launch pin.

Price tuples are (input, output, cached input, cache write) in USD per
million tokens. Mistral publishes no cache-write rate, so the input rate is
the upper bound. Parameters are billions of weights, including the vision
encoder where published.
"""

CANONICAL_MODELS: tuple[str, ...] = (
    "mistral-5-nano",
    "mistral-5-flash",
)

ALIASES: dict[str, str] = {
    "mistral-5-0-nano": "mistral-5-nano",
    "mistral-5-0-flash": "mistral-5-flash",
}

API_MODEL_IDS: tuple[str, ...] = (*CANONICAL_MODELS, *ALIASES)

PRICING: dict[str, tuple[float, float, float, float]] = {
    "mistral-5-nano": (0.105, 0.30, 0.0125, 0.105),
    "mistral-5-flash": (0.21, 0.60, 0.025, 0.21),
}

REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")

PARAMETERS: dict[str, dict[str, float]] = {
    "mistral-5-nano": {"total": 95.2, "active": 6.7, "vision_encoder": 1.6},
    "mistral-5-flash": {"total": 422.1, "active": 24.1, "vision_encoder": 1.6},
}
