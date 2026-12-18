"""``python -m lib.hal.decide models --check-pin``: has a Jev alias moved since it was pinned?

Offline: the HTTP opener is a stand-in, and the key is a canary that must never
appear in any output. The fixture is seeded from TypeSafe's real ``GET /v1/models``
reply of 2026-10-17, which names each alias with a release date and no target
version. Each test names the mutation that turns it red.
"""
import json
from unittest.mock import MagicMock

import pytest

from lib.hal.decide import catalog, typesafe
from lib.hal.decide import __main__ as cli

CANARY = "FAKE-CANARY-NOT-A-CREDENTIAL"
LATEST = "2026-09-10T18:38:01.391457+00:00"
PREVIEW = "2026-09-10T18:39:06.057655+00:00"


def listing(latest=LATEST, preview=PREVIEW):
    """The live reply's shape, read 2026-10-17 (descriptions copied verbatim)."""
    rows = []
    if latest is not None:
        rows.append({"name": "jev-latest", "release_date": latest,
                     "description": "The latest iteration of TypeSafe's System One Model: Jev"})
    if preview is not None:
        rows.append({"name": "jev-preview", "release_date": preview,
                     "description": "A preview version of `jev-latest`: should be better in most ways"})
    return json.dumps({"models": rows}).encode()


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.delenv(catalog.CONFIG_ENV, raising=False)
    monkeypatch.setattr(typesafe, "_resolve_key", lambda source: CANARY)
    opener = MagicMock()
    response = opener.open.return_value.__enter__.return_value
    response.status, response.headers = 200, {}
    response.read.return_value = listing()
    build = MagicMock(return_value=opener)
    monkeypatch.setattr(typesafe.urllib.request, "build_opener", build)
    return opener, response, build


def test_unmoved_aliases_pass_through_a_free_get_on_the_safe_opener(wire, capsys):
    """Mutation: POST (a billed decision) instead of GET, keep proxies, or follow a redirect."""
    opener, _, build = wire
    assert cli.main(["models", "--check-pin"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"jev-latest: OK (released {LATEST}, as pinned)",
                     f"jev-preview: OK (released {PREVIEW}, as pinned)"]
    request = opener.open.call_args.args[0]
    assert request.full_url == "https://api.typesafe.ai/v1/models"
    assert request.get_method() == "GET" and request.data is None
    assert request.get_header("Authorization") == "Bearer " + CANARY
    proxy, redirect = build.call_args.args
    assert proxy.proxies == {}
    assert redirect.redirect_request(request, None, 302, "", {}, "https://example.com") is None


def test_a_new_release_date_is_drift(wire, capsys):
    """Mutation: compare nothing, or compare the wrong field."""
    wire[1].read.return_value = listing(latest="2026-11-02T09:00:00.000000+00:00")
    assert cli.main(["models", "--check-pin"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"jev-latest: DRIFT (released 2026-11-02T09:00:00.000000+00:00; pinned {LATEST})"
    assert lines[1].startswith("jev-preview: OK")


def test_a_drift_is_never_hidden_behind_an_unreadable_alias(wire, capsys):
    """Mutation: let "cannot tell" (2) outrank a definite move (1), so the heartbeat
    that notifies only on 1 stays silent while jev-latest has moved."""
    wire[1].read.return_value = listing(latest="2026-11-02T09:00:00Z", preview=None)
    assert cli.main(["models", "--check-pin"]) == 1
    out = capsys.readouterr().out
    assert "jev-latest: DRIFT" in out and "jev-preview: UNKNOWN" in out


@pytest.mark.parametrize("status,body", [
    (503, b"{}"), (302, b"{}"), (200, b"not json"), (200, b'{"models": []}'),
    (200, b'{"models": [{"name": "jev-latest"}]}'),
    (200, b'{"data": [{"id": "jev-latest", "target": "jev-1.13.0"}]}'),
], ids=["503", "redirect", "not-json", "empty", "no-release-date", "invented-shape"])
def test_an_unreadable_listing_is_cannot_tell(wire, capsys, status, body):
    """Mutation: read a reply the check cannot interpret as a pass (exit 0)."""
    wire[1].status, wire[1].read.return_value = status, body
    assert cli.main(["models", "--check-pin"]) == 2
    assert capsys.readouterr().out.count("UNKNOWN") == 2


@pytest.mark.parametrize("failure", ["transport", "resolver", "response"])
def test_the_key_never_escapes(wire, monkeypatch, capsys, caplog, failure):
    """Mutation: print or log an exception or a reply that carries the key."""
    if failure == "transport":
        wire[0].open.side_effect = RuntimeError(CANARY)
    elif failure == "resolver":
        def refuse(source):
            raise RuntimeError(CANARY)
        monkeypatch.setattr(typesafe, "_resolve_key", refuse)
    else:
        wire[1].read.return_value = listing(latest=CANARY, preview=CANARY)
    assert cli.main(["models", "--check-pin"]) == 2
    output = capsys.readouterr()
    assert CANARY not in output.out + output.err + caplog.text


def test_the_pin_is_read_from_the_catalogue(wire, tmp_path, monkeypatch, capsys):
    """Mutation: hard-code the release dates instead of reading config/decision_models.yaml."""
    path = tmp_path / "models.yaml"
    path.write_text(catalog.DEFAULT_CONFIG.read_text().replace("2026-09-10T18:3", "2026-09-11T18:3"))
    monkeypatch.setenv(catalog.CONFIG_ENV, str(path))
    assert cli.main(["models", "--check-pin"]) == 1
    assert capsys.readouterr().out.count("DRIFT") == 2


def test_no_key_sends_nothing(wire, monkeypatch, capsys):
    """Mutation: send the request without a key, or call a missing key a pass."""
    monkeypatch.setattr(typesafe, "_resolve_key", lambda source: None)
    assert cli.main(["models", "--check-pin"]) == 2
    wire[0].open.assert_not_called()
    assert capsys.readouterr().out.count("UNKNOWN") == 2


def test_jev_preview_keeps_no_version_pin():
    """Mutation: pin jev-preview to a version nobody has seen it serve, so every
    jev-preview decision starts reading as drifted."""
    _, models = catalog.load()
    assert models["jev-latest"].pinned == "jev-1.13.0"
    assert models["jev-preview"].pinned == ""
    assert models["jev-latest"].pinned_release == LATEST
    assert models["jev-preview"].pinned_release == PREVIEW


@pytest.mark.parametrize("endpoint,expected", [
    ("https://api.typesafe.ai/v1/systemone", "https://api.typesafe.ai/v1/models"),
    ("https://api.typesafe.ai/v1/systemone/", "https://api.typesafe.ai/v1/models"),
    ("https://api.typesafe.ai", "https://api.typesafe.ai/models"),
    ("https://api.typesafe.ai/", "https://api.typesafe.ai/models"),
    ("api.typesafe.ai/v1/systemone", ""),
], ids=["usual", "trailing-slash", "root", "root-slash", "no-scheme"])
def test_the_model_list_stays_on_the_endpoints_host(endpoint, expected):
    """Codex on HAL#775: splitting the string sent a root endpoint's request, and the
    key, to a host named "models". Mutation: split the string again."""
    assert typesafe._models_url(endpoint) == expected


def test_a_malformed_sibling_row_does_not_hide_a_drift(wire, capsys):
    """Codex on HAL#775. Mutation: void the whole list for one bad row, as it was."""
    wire[1].read.return_value = listing(latest="2026-11-02T09:00:00.000000+00:00", preview="not-a-date")
    assert cli.main(["models", "--check-pin"]) == 1
    out = capsys.readouterr().out
    assert "jev-latest: DRIFT" in out and "jev-preview: UNKNOWN" in out


def test_the_same_instant_spelt_with_z_is_not_drift(wire, capsys):
    """Codex on HAL#775. Mutation: compare the two spellings as strings again."""
    wire[1].read.return_value = listing(latest=LATEST.replace("+00:00", "Z"))
    assert cli.main(["models", "--check-pin"]) == 0
    assert capsys.readouterr().out.count("OK (") == 2


def test_a_name_listed_twice_is_cannot_tell(wire, capsys):
    """Mutation: keep whichever duplicate came last, so a stray row decides the pin."""
    rows = json.loads(listing())["models"] + [{"name": "jev-latest", "release_date": "2026-11-02T09:00:00Z"}]
    wire[1].read.return_value = json.dumps({"models": rows}).encode()
    assert cli.main(["models", "--check-pin"]) == 2
    out = capsys.readouterr().out
    assert "jev-latest: UNKNOWN" in out and "jev-preview: OK" in out
