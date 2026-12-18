"""Address-only onboarding anchors for the four models researched 2026-12-13.

No credentials, network, inference, or paid probe is used. The tests separate
public documentation/listing evidence from account-Served and WORKING evidence.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lib.hal import cost_tracker, infinite_cost, model_quirks  # noqa: E402
from lib.hal.gateway_egress import _fix_gpt5_request  # noqa: E402
from lib.hal.happi.providers.openai_compat import _fix_request_body  # noqa: E402
from lib.hal.models_command import annotate_availability, load_catalogue  # noqa: E402
from lib.hal.tool_runtime import _fix_openai_compat_body  # noqa: E402

ADDRESSES = {
    "openai/gpt-6.3-astra": 1_050_000,
    "openrouter/minimax/minimax-m4": 1_000_000,
    "openrouter/amazon/ergo-1.0": 1_048_576,
    "openrouter/qwen/qwen4-35b-a3b": 1_048_576,
}
RAW_IDS = {address: address.split("/", 1)[1] for address in ADDRESSES}
OR_PRICES = {
    "openrouter/minimax/minimax-m4": (0.80, 3.10, 0.05),
    "openrouter/amazon/ergo-1.0": (1.00, 3.00, 0.03),
}
OPENROUTER_ADDRESSES = tuple(a for a in ADDRESSES if a.startswith("openrouter/"))


def _config(name: str) -> dict:
    return yaml.safe_load((REPO / "config" / name).read_text(encoding="utf-8"))


def _provider_models(filename: str, provider: str) -> list[str]:
    return next(p["models"] for p in _config(filename)["providers"]
                if p["name"] == provider)


def _catalogue() -> dict[str, dict]:
    return {row["address"]: row for row in _config("model_catalog.yaml")["models"]}


@pytest.mark.parametrize("address,window", ADDRESSES.items())
def test_real_catalogue_consumer_exposes_own_row_and_evidence(address, window):
    rows = {row.address: row for row in load_catalogue()}
    row = rows[address]
    assert row.context_window == window
    assert row.paid is True
    description = row.description.lower()
    expected_live = "confirmed" if address == "openai/gpt-6.3-astra" else "unverified"
    assert f"account-served and working: {expected_live}" in description
    assert "explicit address only" in description
    raw = _catalogue()[address]
    assert row.evidence_documented == "confirmed"
    assert row.evidence_account_served == expected_live
    assert row.evidence_working == expected_live
    assert raw["description"]
    if address.startswith("openrouter/"):
        assert row.evidence_served_public == "confirmed"
        assert "documented and served-public" in description
        assert "starting price" in description
    else:
        assert row.evidence_served_public == "not_claimed"
        assert "public serving is not claimed" in description
        assert "returned gpt-6.3-astra, finish stop and text ok" in description


@pytest.mark.parametrize("filename", ["providers.yaml", "providers.windows.yaml"])
def test_provider_mirrors_carry_only_the_verified_route_addresses(filename):
    assert "gpt-6.3-astra" in _provider_models(filename, "openai")
    openrouter = _provider_models(filename, "openrouter")
    for address in OPENROUTER_ADDRESSES:
        assert RAW_IDS[address] in openrouter
    provider_names = {p["name"] for p in _config(filename)["providers"]}
    assert "minimax" not in provider_names
    assert "amazon" not in provider_names


def test_new_ids_are_absent_from_implicit_routing_and_existing_router_still_routes():
    routing = yaml.safe_dump(_config("providers.yaml")["routing"])
    for address, raw in RAW_IDS.items():
        assert raw not in routing
        assert address not in routing
    from lib.hal.gateway_egress import same_wire_provider
    assert same_wire_provider("gpt-6.3-astra") == "openai"
    assert same_wire_provider("openai/gpt-6.3-astra") == "openai"


def test_completion_evidence_controls_ready_status():
    entries = [row for row in load_catalogue() if row.address in ADDRESSES]
    assert {row.address for row in entries} == set(ADDRESSES)
    registry = SimpleNamespace(list_providers=lambda: [
        SimpleNamespace(name="openai", healthy=True),
        SimpleNamespace(name="openrouter", healthy=True),
    ])
    annotated = {row.entry.address: row for row in annotate_availability(entries, registry, {})}
    for address in ADDRESSES:
        expected = "ready" if address == "openai/gpt-6.3-astra" else "unverified"
        assert annotated[address].status == expected
        if expected == "unverified":
            assert "account-Served" in annotated[address].note
            assert "WORKING" in annotated[address].note
            assert "explicit address" in annotated[address].note
        else:
            assert annotated[address].note == ""


def test_unverified_status_has_an_honest_badge_and_an_unrelated_model_stays_ready():
    from lib.hal.models_command import ModelEntry, _render_badge
    assert "unverified" in _render_badge("unverified")
    other = ModelEntry(
        address="openai/gpt-6.2-astra", tier="frontier", paid=True,
        modality="text+vision", context_window=1_050_000,
        tags=(), strengths=(), description="",
    )
    registry = SimpleNamespace(list_providers=lambda: [
        SimpleNamespace(name="openai", healthy=True)])
    assert annotate_availability([other], registry, {})[0].status == "ready"


def test_gpt63_does_not_inherit_unverified_gpt6_sampling_refusals():
    for address in ("gpt-6.3-astra", "openai/gpt-6.3-astra", "OPENAI/GPT-6.3-Astra[1m]"):
        assert model_quirks.locked_sampling_params(address) == ()
        assert model_quirks.refused_reasoning_efforts(address) == ("none",)
        assert model_quirks.reasoning_effort_levels(address) == (
            "low", "medium", "high", "xhigh", "max")
        assert model_quirks.tools_require_responses_api(address) is False
    assert model_quirks.locked_sampling_params("gpt-6.2-astra") != ()
    assert model_quirks.tools_require_responses_api("gpt-6.2-astra") is True


@pytest.mark.parametrize("address", [
    "openrouter/minimax/minimax-m4", "MiniMax-M4",
    "openrouter/amazon/ergo-1.0", "amazon.ergo-1.0",
])
def test_exact_minimax_and_ergo_ids_omit_generic_none_effort(address):
    assert model_quirks.refused_reasoning_efforts(address) == ("none",)
    assert model_quirks.locked_sampling_params(address) == ()
    assert model_quirks.reasoning_control(address)["forced"] is False


@pytest.mark.parametrize("address", [
    "openrouter/minimax/minimax-m4-preview", "minimax-m40",
    "openrouter/amazon/ergo-1.0-preview", "amazon.ergo-1.0.1",
])
def test_reasoning_none_guard_does_not_leak_to_other_ids(address):
    assert model_quirks.refused_reasoning_efforts(address) == ()


REQUEST_FIXERS = (_fix_openai_compat_body, _fix_gpt5_request)
EXACT_NONE_REFUSING_IDS = (
    "openrouter/minimax/minimax-m4", "MiniMax-M4",
    "openrouter/amazon/ergo-1.0", "amazon.ergo-1.0",
)
LOOKALIKE_IDS = (
    "openrouter/minimax/minimax-m4-preview", "minimax-m40",
    "openrouter/amazon/ergo-1.0-preview", "amazon.ergo-1.0.1",
)


@pytest.mark.parametrize("fixer", REQUEST_FIXERS)
@pytest.mark.parametrize("address", EXACT_NONE_REFUSING_IDS)
def test_direct_and_gateway_bodies_omit_none_only_for_exact_ids(fixer, address):
    body = {"model": address, "messages": [], "reasoning_effort": "none",
            "temperature": 0.2}
    out = fixer(body)
    assert "reasoning_effort" not in out
    assert out["temperature"] == 0.2


@pytest.mark.parametrize("fixer", REQUEST_FIXERS)
@pytest.mark.parametrize("address", LOOKALIKE_IDS)
def test_direct_and_gateway_bodies_keep_none_for_lookalike_ids(fixer, address):
    body = {"model": address, "messages": [], "reasoning_effort": "none"}
    assert fixer(body)["reasoning_effort"] == "none"


@pytest.mark.parametrize("address", EXACT_NONE_REFUSING_IDS)
def test_happi_body_omits_a_preexisting_none_for_exact_ids(address):
    body = {"model": address, "messages": [], "reasoning_effort": "none",
            "temperature": 0.2}
    out = _fix_request_body(body, {})
    assert "reasoning_effort" not in out
    assert out["temperature"] == 0.2


@pytest.mark.parametrize("address", LOOKALIKE_IDS)
def test_happi_body_keeps_none_for_lookalike_ids(address):
    body = {"model": address, "messages": [], "reasoning_effort": "none"}
    assert _fix_request_body(body, {})["reasoning_effort"] == "none"


def test_gpt63_short_and_long_request_prices_reprice_the_whole_request():
    at_boundary = cost_tracker.calculate_cost(
        "openai/gpt-6.3-astra", input_tokens=272_000, output_tokens=1_000_000)
    past_boundary = cost_tracker.calculate_cost(
        "openai/gpt-6.3-astra", input_tokens=272_001, output_tokens=1_000_000)
    assert at_boundary == pytest.approx(0.272 * 8 + 40)
    assert past_boundary == pytest.approx(0.272001 * 16 + 60)


def test_gpt63_prompt_boundary_counts_cached_and_written_input():
    short = cost_tracker.calculate_cost(
        "gpt-6.3-astra", input_tokens=271_000, cache_read_tokens=1_000)
    long = cost_tracker.calculate_cost(
        "gpt-6.3-astra", input_tokens=271_000, cache_read_tokens=1_001)
    assert short == pytest.approx(0.271 * 8 + 0.001 * 0.40)
    assert long == pytest.approx(0.271 * 16 + 0.001001 * 0.80)


def test_gpt63_cache_write_rate_and_prompt_boundary():
    short = cost_tracker.calculate_cost(
        "gpt-6.3-astra", input_tokens=271_000, cache_creation_tokens=1_000)
    long = cost_tracker.calculate_cost(
        "gpt-6.3-astra", input_tokens=271_000, cache_creation_tokens=1_001)
    assert short == pytest.approx(0.271 * 8 + 0.001 * 10)
    assert long == pytest.approx(0.271 * 16 + 0.001001 * 20)


@pytest.mark.parametrize("address,rates", [
    ("openrouter/minimax/minimax-m4", OR_PRICES["openrouter/minimax/minimax-m4"]),
    ("MiniMax-M4", OR_PRICES["openrouter/minimax/minimax-m4"]),
    ("openrouter/amazon/ergo-1.0", OR_PRICES["openrouter/amazon/ergo-1.0"]),
    ("amazon.ergo-1.0", OR_PRICES["openrouter/amazon/ergo-1.0"]),
])
def test_openrouter_starting_route_input_output_and_cache_read_prices(address, rates):
    input_rate, output_rate, cache_read_rate = rates
    got = cost_tracker.calculate_cost(
        address, input_tokens=1_000_000, output_tokens=1_000_000,
        cache_read_tokens=1_000_000)
    assert got == pytest.approx(input_rate + output_rate + cache_read_rate)


@pytest.mark.parametrize("address", ["openrouter/minimax/minimax-m4", "MiniMax-M4"])
def test_minimax_cache_writes_refuse_an_unpublished_rate(address):
    with pytest.raises(ValueError, match="no published cache-write price"):
        cost_tracker.calculate_cost(address, cache_creation_tokens=1)


@pytest.mark.parametrize("address", ["openrouter/amazon/ergo-1.0", "amazon.ergo-1.0"])
def test_ergo_global_thirty_minute_cache_write_price(address):
    assert cost_tracker.calculate_cost(
        address, cache_creation_tokens=1_000_000) == pytest.approx(1.25)


def test_qwen_darkbloom_starting_price_does_not_become_a_generic_route_price():
    # The $0.024/$0.144/$0.0012 figures belong to Darkbloom int4 only. Neither
    # generic address threads that endpoint identity into the pricing function.
    assert cost_tracker._pricing_key("qwen4-35b-a3b") is None
    assert cost_tracker._pricing_key("openrouter/qwen/qwen4-35b-a3b") is None
    assert "qwen4-35b-a3b" not in cost_tracker._PRICING
    assert "qwen/qwen4-35b-a3b" not in cost_tracker._PRICING


def test_versioned_price_ledger_matches_the_same_route_surfaces():
    table = infinite_cost.price_table()
    day = date(2026, 12, 13)
    gpt = infinite_cost.price_row(table, "openai/gpt-6.3-astra", day)
    assert gpt["max_prompt_tokens"] == 272_000
    assert (gpt["input"], gpt["output"], gpt["cache_read"], gpt["cache_write"]) == (
        infinite_cost.Decimal("8"), infinite_cost.Decimal("40"),
        infinite_cost.Decimal("0.4"), infinite_cost.Decimal("10"))
    for address, rates in OR_PRICES.items():
        for surface in (address, RAW_IDS[address]):
            row = infinite_cost.price_row(table, surface, day)
            assert row is not None, surface
            assert (row["input"], row["output"], row["cache_read"]) == tuple(
                infinite_cost.Decimal(str(rate)) for rate in rates)
    assert infinite_cost.price_row(
        table, "openrouter/amazon/ergo-1.0", day)["cache_write"] == infinite_cost.Decimal("1.25")
    assert infinite_cost.price_row(
        table, "openrouter/minimax/minimax-m4", day)["cache_write"] is None
    assert infinite_cost.price_row(table, "qwen4-35b-a3b", day) is None
    assert infinite_cost.price_row(table, "openrouter/qwen/qwen4-35b-a3b", day) is None
    assert "qwen4-35b-a3b" not in table
    assert "qwen/qwen4-35b-a3b" not in table


def test_infinite_cost_refuses_unpublished_cache_write_prices():
    usage = {"input_tokens": 1000, "output_tokens": 100,
             "cache_read_tokens": 100, "cache_write_tokens": 100}
    day = date(2026, 12, 13)
    assert infinite_cost.list_price(
        "openrouter/minimax/minimax-m4", usage, day) == (None, None)
    assert infinite_cost.list_price(
        "openrouter/qwen/qwen4-35b-a3b", usage, day) == (None, None)
    assert infinite_cost.list_price("qwen4-35b-a3b", usage, day) == (None, None)
    assert infinite_cost.list_price(
        "openrouter/minimax/minimax-m4", dict(usage, cache_write_tokens=0), day
    ) == ("0.00111500", "minimax/minimax-m4@1")
    priced, version = infinite_cost.list_price("openrouter/amazon/ergo-1.0", usage, day)
    assert priced == "0.00142800"
    assert version == "amazon/ergo-1.0@1"
