"""Mistral 5 Nano and Flash onboarding, verified 2026-12-17.

Vendor primary sources read that day:
- docs.mistral.ai/llms/models/mistral-5-nano/llms.txt
- docs.mistral.ai/llms/models/mistral-5-flash/llms.txt
- docs.mistral.ai/inference/pricing.md
- mistral.ai/news/mistral-5/

Both public-preview models are metered through api.mistral.ai, with 1,048,576
context tokens, 256K maximum output, text/image input, and low/high/max
reasoning efforts. The account's exhaustive GET /v1/models returned the two
canonical ids and their mistral-5-0-* aliases, with per-id low/high/max
reasoning_efforts metadata. No routing default, fallback, tier chain, council
seat, judge, or launch pin moves in this onboarding.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from lib.hal import cost_tracker, mistral5, model_quirks
from lib.hal.model_catalog import ModelCatalog
from lib.hal.model_route import route_model
from lib.hal.models_command import load_catalogue
from tests._public_tree import require

REPO = Path(__file__).resolve().parents[1]
CANONICAL = mistral5.CANONICAL_MODELS
API_IDS = mistral5.API_MODEL_IDS
PRICE_COLUMNS = ("input", "output", "cache_read", "cache_write")
OLD_PROVIDERS = {
    "providers.yaml": [
        "mistral-small-latest", "mistral-small-2603",
        "mistral-large-latest", "mistral-large-4",
    ],
    "providers.windows.yaml": ["mistral-small-latest", "mistral-large-latest"],
}
NEAR_SIBLINGS = (
    "mistral-5-nano-preview",
    "mistral-5-flash-lite",
    "mistral-5-0-nano-preview",
    "mistral-5-0-flash-lite",
)
PLACEMENT_SURFACES = (
    "config/w4_cascade.json",
    "lib/hal/raillm_ladder.py",
    "lib/hal/happi/providers/openai_compat.py",
    "lib/hal_council_dispatch.py",
    "lib/hal/cc_env_bridge.py",
)


def _config(name: str) -> dict:
    return yaml.safe_load((REPO / "config" / name).read_text(encoding="utf-8"))


def _provider_models(filename: str) -> list[str]:
    return next(provider["models"] for provider in _config(filename)["providers"]
                if provider["name"] == "mistral")


def _catalogue_rows() -> dict[str, dict]:
    return {row["address"]: row for row in _config("model_catalog.yaml")["models"]}


def _audit_report() -> dict:
    path = require("audit/mistral-5-onboarding-2026-12-17.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _surface_texts() -> dict[str, str]:
    return {name: (REPO / name).read_text(encoding="utf-8")
            for name in PLACEMENT_SURFACES}


def _ledger_rates(model: str) -> tuple[float, float, float, float]:
    """Read the independent versioned ledger, not the shared runtime prices."""
    row = _config("model_prices.yaml")["models"][model][-1]
    return tuple(float(row[column]) for column in PRICE_COLUMNS)


@pytest.mark.parametrize("model", API_IDS)
def test_each_api_id_has_its_own_published_cost_row(model):
    expected = _ledger_rates(model)
    assert cost_tracker._PRICING[model] == expected
    assert cost_tracker._resolve_pricing(model) == expected
    assert cost_tracker._resolve_pricing(f"mistral/{model}") == expected


@pytest.mark.parametrize("model", API_IDS)
def test_removing_a_new_cost_row_falls_to_the_loud_default(model, monkeypatch):
    monkeypatch.delitem(cost_tracker._PRICING, model)
    assert cost_tracker._resolve_pricing(model) == cost_tracker._DEFAULT_PRICING


@pytest.mark.parametrize("model", API_IDS)
def test_versioned_price_ledger_carries_every_served_alias(model):
    rows = _config("model_prices.yaml")["models"]
    assert model in rows
    row = rows[model][-1]
    canonical_row = rows[mistral5.ALIASES.get(model, model)][-1]
    assert row["effective"] == "2026-12-17"
    for column in PRICE_COLUMNS:
        assert row[column] == canonical_row[column]
    assert row["cache_write_1h"] is None
    assert "docs.mistral.ai/inference/pricing" in row["source"]


@pytest.mark.parametrize("model", CANONICAL)
def test_real_catalogue_consumer_exposes_verified_model(model):
    address = f"mistral/{model}"
    entries = {row.address: row for row in load_catalogue()}
    row = entries[address]
    assert row.context_window == 1_048_576
    assert row.paid is True
    assert row.modality == "text+vision"
    assert row.evidence_documented == "confirmed"
    assert row.evidence_served_public == "confirmed"
    assert row.evidence_account_served == "confirmed"
    assert row.evidence_working == "confirmed"
    assert row.parameters == mistral5.PARAMETERS[model]
    raw = _catalogue_rows()[address]
    assert "explicit address only" in raw["description"].lower()
    assert "mistral-5-0-" in raw["description"]


def test_catalogue_prose_distinguishes_the_two_model_tiers():
    descriptions = {
        model: _catalogue_rows()[f"mistral/{model}"]["description"]
        for model in CANONICAL
    }
    assert len(set(descriptions.values())) == len(CANONICAL)
    for model, description in descriptions.items():
        assert model.removeprefix("mistral-5-") in description.lower()


def test_shared_id_set_matches_the_successful_live_probe_record():
    results = _audit_report()["results"]
    recorded = {
        row["requested_model"] for row in results
        if row["requested_model"].startswith("mistral-5-")
        and row["http_status"] == 200
    }
    assert set(API_IDS) == recorded
    assert set(mistral5.ALIASES.values()) == set(CANONICAL)
    assert set(mistral5.ALIASES).isdisjoint(CANONICAL)


def test_live_probe_record_separates_working_ids_from_the_nonsense_control():
    report = _audit_report()
    assert report["probed_at"].startswith("2026-12-17T")
    results = {row["requested_model"]: row for row in report["results"]}
    for model in (*API_IDS, "mistral-large-4"):
        assert results[model]["http_status"] == 200
        assert results[model]["served_model"] == model
        assert results[model]["usage"]["total_tokens"] > 0
    control = results["mistral-5-nonsense-onboarding-control"]
    assert 400 <= control["http_status"] < 500
    error = json.loads(control["error_body_verbatim"])
    assert error["object"] == "error"
    assert control["requested_model"] in error["message"]


def test_model_listing_record_proves_reasoning_efforts_and_capabilities():
    listing = _audit_report()["model_listing"]
    assert listing["endpoint"] == "https://api.mistral.ai/v1/models"
    assert listing["probed_at"].startswith("2026-12-17T")
    assert listing["control_present"] is False
    results = {row["id"]: row for row in listing["results"]}
    assert set(results) == set(API_IDS)
    assert listing["model_count"] >= len(results)
    for model in API_IDS:
        row = results[model]
        assert row["reasoning_efforts"] == ["low", "high", "max"]
        assert row["max_context_length"] == 1_048_576
        assert row["default_model_temperature"] == 1.0
        assert row["capabilities"]["completion_chat"] is True
        assert row["capabilities"]["function_calling"] is True
        assert row["capabilities"]["reasoning"] is True
        assert row["capabilities"]["vision"] is True


def test_happi_probe_record_proves_working_through_the_hal_caller_path():
    report = _audit_report()
    working = report["happi_working"]
    assert working["caller_path"] == "bin/hal --happi-api"
    assert working["probed_at"].startswith("2026-12-17T")
    results = {row["requested_model"]: row for row in working["results"]}
    for model in (*CANONICAL, "mistral-large-4"):
        assert results[model]["exit_code"] == 0
        assert results[model]["completed"] is True
        assert results[model]["delta_text"].strip()
        assert results[model]["usage"]["in"] > 0
        assert results[model]["usage"]["out"] > 0


@pytest.mark.parametrize("filename", OLD_PROVIDERS)
def test_new_ids_are_last_and_every_prior_position_is_unchanged(filename):
    models = _provider_models(filename)
    assert models[:-2] == OLD_PROVIDERS[filename]
    assert models[-2:] == list(CANONICAL)
    assert len(models) == len(set(models))


@pytest.mark.parametrize("model", API_IDS)
def test_static_cost_router_metadata_matches_vendor(model):
    canonical = mistral5.ALIASES.get(model, model)
    info = ModelCatalog().get(model)
    assert info is not None
    assert info.name == canonical
    assert info.provider == "mistral"
    assert info.context_window == 1_048_576
    assert info.max_output_tokens == 256 * 1024
    expected = _ledger_rates(canonical)
    assert (info.input_cost_per_mtok, info.output_cost_per_mtok) == expected[:2]


def test_aliases_resolve_without_becoming_static_catalogue_entries():
    names = {info.name for info in ModelCatalog().list_all()}
    assert set(CANONICAL) <= names
    assert set(mistral5.ALIASES).isdisjoint(names)


@pytest.mark.parametrize("model", API_IDS)
def test_existing_family_router_and_new_reasoning_shape(model):
    assert route_model(model).provider == "mistral"
    assert route_model(f"mistral/{model}").provider == "mistral"
    assert model_quirks.reasoning_effort_levels(model) == ("low", "high", "max")
    assert model_quirks.reasoning_effort_levels(f"mistral/{model}") == (
        "low", "high", "max",
    )
    assert model_quirks.reasoning_control(model) == {
        "kind": "reasoning_effort", "default": None, "forced": False,
    }
    assert model_quirks.locked_sampling_params(model) == ()
    assert model_quirks.refused_reasoning_efforts(model) == ()
    assert model_quirks.uses_max_completion_tokens(model) is False
    assert model_quirks.tools_require_responses_api(model) is False


@pytest.mark.parametrize("model", NEAR_SIBLINGS)
def test_near_sibling_never_inherits_exact_id_reasoning_controls(model):
    assert model_quirks.reasoning_effort_levels(model) == ()
    assert model_quirks.reasoning_control(model) == {
        "kind": None, "default": None, "forced": False,
    }


def _assert_no_implicit_placement(routing_text: str, other_surfaces: str) -> None:
    for model in API_IDS:
        assert model not in routing_text
        assert model not in other_surfaces


def test_new_ids_have_no_default_fallback_tier_or_council_placement():
    routing_text = "\n".join(
        yaml.safe_dump(_config(name)["routing"])
        for name in OLD_PROVIDERS
    )
    _assert_no_implicit_placement(
        routing_text, "\n".join(_surface_texts().values()),
    )


@pytest.mark.parametrize("surface", PLACEMENT_SURFACES)
@pytest.mark.parametrize("model", API_IDS)
def test_every_named_placement_surface_guard_has_teeth(model, surface):
    surfaces = _surface_texts()
    surfaces[surface] += f'\n"default_model": "{model}"'
    with pytest.raises(AssertionError):
        _assert_no_implicit_placement("", "\n".join(surfaces.values()))


@pytest.mark.parametrize("model", API_IDS)
def test_never_a_default_guard_has_teeth(model):
    with pytest.raises(AssertionError):
        _assert_no_implicit_placement(
            f"default_model: mistral/{model}",
            "",
        )
    with pytest.raises(AssertionError):
        _assert_no_implicit_placement(
            "default_model: groq/openai/gpt-oss-120b",
            f'"default_model": "{model}"',
        )
