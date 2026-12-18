"""Forward anchors for five documented local uncensored GGUF builds.

No test pulls, imports, or probes a model. Explicit Ollama routing is checked
through the registry and fanout parsers; local rows deliberately stay outside
the implicit cloud router.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lib.hal.gateway_egress import LOCAL_PROVIDER_ENDPOINTS
from lib.hal.gateway_fanout import _parse_rungs
from lib.hal.model_route import strip_provider_prefix
from lib.hal.models_command import annotate_availability, load_catalogue
from lib.hal.registry import parse_model_address

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "config" / "model_catalog.yaml"
PROVIDERS = ROOT / "config" / "providers.yaml"

EXPECTED = {
    "ollama/qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive:q4_k_m": {
        "modality": "text+vision+video",
        "context_window": 262144,
        "source": "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive",
        "files": (
            "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
            "mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf",
        ),
    },
    "ollama/gemma-4-e4b-it-heretic:q4_k_m-imat": {
        "modality": "text+vision+audio",
        "context_window": 131072,
        "source": "spale04/gemma-4-E4B-it-heretic-GGUF",
        "files": (
            "gemma-4-E4B-it-heretic-Q4_K_M-imat.gguf",
            "mmproj-gemma-4-E4B-it-heretic-F16.gguf",
        ),
    },
    "ollama/qwen3.5-9b-heretic:q4_k_m": {
        "modality": "text+vision",
        "context_window": 262144,
        "source": "darrellbest/Qwen3.5-9B-Heretic-GGUF",
        "files": (
            "Qwen3.5-9B-Heretic-Q4_K_M.gguf",
            "Qwen3.5-9B-Heretic-mmproj-F16.gguf",
        ),
    },
    "ollama/qwen3.5-2b-uncensored-hauhaucs-aggressive:q4_k_m": {
        "modality": "text+vision+video",
        "context_window": 262144,
        "source": "HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive",
        "files": (
            "Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
            "mmproj-Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-f16.gguf",
        ),
    },
    "ollama/qwen3.5-4b-uncensored-hauhaucs-aggressive:q4_k_m": {
        "modality": "text+vision+video",
        "context_window": 262144,
        "source": "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive",
        "files": (
            "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
            "mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
        ),
    },
}

TARGET = "ollama/qwen3.5-4b-uncensored-hauhaucs-aggressive:q4_k_m"
TARGET_REVISION = "c09cdbcdb1fefad6d335809d445621b5f5ba0c6e"


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _row(address: str) -> dict:
    matches = [row for row in _yaml(CATALOGUE).get("models", [])
               if isinstance(row, dict) and row.get("address") == address]
    assert len(matches) == 1, f"expected exactly one catalogue row for {address}"
    return matches[0]


@pytest.mark.parametrize("address, expected", EXPECTED.items())
def test_documented_local_row_reaches_real_catalogue_consumer(address, expected):
    row = _row(address)
    assert row["tier"] == "local"
    assert row["paid"] is False
    assert row["modality"] == expected["modality"]
    assert row["context_window"] == expected["context_window"]
    assert {"local", "open-weight", "uncensored", "multimodal"} <= set(row["tags"])
    assert row["strengths"]

    parsed = {entry.address: entry for entry in load_catalogue(str(CATALOGUE))}
    consumer_row = parsed[address]
    assert consumer_row.tier == "local"
    assert consumer_row.paid is False
    assert consumer_row.modality == expected["modality"]
    assert consumer_row.context_window == expected["context_window"]


@pytest.mark.parametrize("address, expected", EXPECTED.items())
def test_source_identity_and_quantised_filenames(address, expected):
    description = _row(address)["description"]
    assert f"https://huggingface.co/{expected['source']}" in description
    for filename in expected["files"]:
        assert filename in description
    if address == TARGET:
        assert f"/tree/{TARGET_REVISION}" in description


@pytest.mark.parametrize("address", EXPECTED)
def test_structured_evidence_separates_documented_served_and_working(address):
    entries = {entry.address: entry for entry in load_catalogue(str(CATALOGUE))}
    entry = entries[address]
    assert entry.evidence_documented == "confirmed"
    assert entry.evidence_served_public == "not_claimed"
    if address == TARGET:
        assert entry.evidence_account_served == "confirmed"
        assert entry.evidence_working == "confirmed"
        assert "text completion only" in entry.description
        assert "docs/measurements/2026-12-14-local-uncensored-4b.md" in entry.description
    else:
        assert entry.evidence_account_served == "unverified"
        assert entry.evidence_working == "unverified"


def test_healthy_ollama_availability_follows_structured_evidence():
    entries = [entry for entry in load_catalogue(str(CATALOGUE)) if entry.address in EXPECTED]
    assert {entry.address for entry in entries} == set(EXPECTED)
    registry = SimpleNamespace(list_providers=lambda: [
        SimpleNamespace(name="ollama", healthy=True),
    ])
    annotated = {
        row.entry.address: row
        for row in annotate_availability(entries, registry, {})
    }
    for address in EXPECTED:
        expected_status = "ready" if address == TARGET else "unverified"
        assert annotated[address].status == expected_status
        if expected_status == "unverified":
            assert "account-Served" in annotated[address].note
            assert "WORKING" in annotated[address].note
            assert "explicit address" in annotated[address].note


@pytest.mark.parametrize("address", EXPECTED)
def test_explicit_local_routing_preserves_quantised_alias(address):
    alias = address.split("/", 1)[1]
    assert "ollama" in LOCAL_PROVIDER_ENDPOINTS
    assert parse_model_address(address) == ("ollama", alias)
    assert _parse_rungs(address) == (("ollama", alias),)
    assert strip_provider_prefix(address, "ollama") == alias


def test_new_aliases_stay_outside_implicit_routing():
    routing = yaml.safe_dump(_yaml(PROVIDERS)["routing"], sort_keys=False)
    for address in EXPECTED:
        assert address not in routing
        assert address.split("/", 1)[1] not in routing


def test_ollama_remains_auto_discovered_without_provider_model_pins():
    providers = _yaml(PROVIDERS)["providers"]
    ollama = next(row for row in providers if row.get("name") == "ollama")
    assert ollama["type"] == "local"
    assert ollama["detect"] is True
    assert ollama["models"] == "auto"
