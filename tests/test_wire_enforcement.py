"""The first-signal enforcement stop, end to end over loopback TLS, fake accounts only.

V>> approved "Harden, then add" for the account pool on 2026-10-08 (GRIP
``plans/ULTRAPLAN-2026-10-08-claude-capacity.md``, section 4, phase 1). A 401 or a
403 whose message names a revocation or a suspension, from ANY account, stops all
account switching and tells the operator once; a 403 is never switched; a 401 that
only says it expired keeps the dead-token switch.

Every body here is made up: Anthropic documents the error types, not the wording an
enforcement action is sent with (``lib/hal/auth_signal.py``).
"""
import json
import sys
import time

import pytest

from lib.hal import account_ledger, account_switch, auth_signal, spend_guard
from lib.hal.notification import NotificationHub
from tests import test_wire_proxy as h
from tests import test_wire_replay as replay
from tests.test_wire_proxy import (  # noqa: F401 -- fixtures pytest finds by name here:
    home, pki, make_wire,  # the wire fixture and held ask for them in this module
)
from tests.test_wire_hold import held  # noqa: F401 -- the hold-path fixture
from tests.test_wire_replay import A, B, C, OK, LIMIT, reply, request, posts


@pytest.fixture(autouse=True)
def _healthy_attempts(monkeypatch):
    from lib.hal.wire_cascade import Attempts
    monkeypatch.setattr(Attempts, '_unhealthy', False, raising=False)


def error(status, message, error_type):
    payload = {"type": "error", "error": {"type": error_type, "message": message}}
    return reply(status, json.dumps(payload).encode())


SUSPENDED = error(403, "Your account has been suspended.", "permission_error")
REVOKED = error(401, "OAuth token has been revoked.", "authentication_error")
EXPIRED = error(401, "OAuth token has expired.", "authentication_error")


class Upstream(replay.Upstream):
    """The replay tests' fake, whose organisation lookup can also be refused."""

    probes = None

    def _one(self, tls, reader, number):
        head = reader.until(b"\r\n\r\n")
        if not head:
            return False
        body = reader.exact(h._header_int(head, b"content-length"))
        self.requests.append((number, head + body))
        token = h._bearer_of(head)
        if head.startswith(b"GET /v1/models"):
            tls.sendall(self.probes.get(token) or reply(
                200, b"{}", b"anthropic-organization-id: fake-org-" + token.encode() + b"\r\n"))
        else:
            tls.sendall(self.answers.get(token, OK))
        return True


class GraceTimer:
    """A grace timer the test runs by hand: ``start`` only records it, and ``fire``
    runs it even after ``cancel``, as a real timer can when its cancel comes late."""

    made: list = []

    def __init__(self, interval, function, args=()):
        self.interval, self.function, self.args = interval, function, args
        self.daemon = False
        self.cancelled = False
        GraceTimer.made.append(self)

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.function(*self.args)


@pytest.fixture(autouse=True)
def fresh_stop(monkeypatch):
    """Every test starts with switching on, no stop recorded or waiting and nothing
    told; a withheld stop's grace runs only when the test fires it."""
    monkeypatch.setattr(account_switch, "NOTICES", NotificationHub())
    monkeypatch.setattr(account_switch, "_TIMER", GraceTimer)
    monkeypatch.setattr(GraceTimer, "made", [])
    account_switch._UNRECORDED_STOP.clear()
    account_switch.forget_withheld()
    yield
    account_switch.forget_withheld()
    account_switch._UNRECORDED_STOP.clear()


@pytest.fixture
def wire(make_wire, monkeypatch):
    monkeypatch.setattr(h, "FakeUpstream", Upstream)
    monkeypatch.setattr(Upstream, "answers", {A: LIMIT})
    monkeypatch.setattr(Upstream, "probes", {})
    monkeypatch.setattr(spend_guard, "_OAUTH_PREFIX", "fake-account-")
    monkeypatch.setattr(account_switch, "_ORGS", {})
    monkeypatch.setattr(account_switch, "_ORG_RETRY", {})
    monkeypatch.setattr(account_switch, "_EXHAUSTED", {})
    monkeypatch.setattr(account_switch, "_read_pool", lambda: [("B", B), ("C", C)])
    built = make_wire(pool_size=0)
    built.proxy._ledger = account_ledger.AccountLedger(resolver=account_ledger.AccountResolver(
        pool=lambda: [("A", A), ("B", B), ("C", C)]))
    return built


def rows(home, event):
    return h._wait_for(lambda: [row for row in h._rows(home) if row.get("event") == event])


def told(home):
    """What the operator was told: the notification hub's history, as kept on disk."""
    path = home / "state" / "hal" / "notifications" / "history.json"
    if not path.exists():
        return []
    return [n for n in json.loads(path.read_text()) if n["event"] == account_switch.STOP_EVENT]


def reason():
    record = account_switch.off_reason() or {}
    return {key: record.get(key) for key in ("stopped_by", "account", "status", "signal",
                                              "error_type", "word")}


def judged(status, message, error_type="permission_error"):
    payload = {"type": "error", "error": {"type": error_type, "message": message}}
    return auth_signal.classify(status, json.dumps(payload).encode())


# --------------------------------------------------------------------------- #
# Over the wire.
# --------------------------------------------------------------------------- #
def test_an_enforcement_401_stops_switching_records_why_and_the_next_turn_is_not_switched(wire):
    wire.fake.answers[A] = REVOKED
    raw = request()
    assert h._exchange(wire, raw) == REVOKED          # unchanged: no replay, no pause
    assert posts(wire) == [raw]
    assert not account_switch.switching_on()
    assert reason() == {"stopped_by": "enforcement", "account": "A", "status": 401,
                        "signal": "enforcement", "error_type": "authentication_error",
                        "word": "revoked"}
    notices = told(wire.home)
    assert len(notices) == 1 and notices[0]["severity"] == "error"
    assert "account 'A' was answered 401" in notices[0]["message"]
    signal_rows = rows(wire.home, "wire.enforcement_signal")
    assert [(r["account"], r["stopped_switching"], r["word"]) for r in signal_rows] == [
        ("A", True, "revoked")]
    # The next turn finds A's limit reached. Switching would carry it to B: not now.
    wire.fake.answers[A] = LIMIT
    assert h._exchange(wire, raw) == LIMIT
    assert posts(wire) == [raw, raw]
    kept = (account_switch.off_marker().read_text()
            + (wire.home / "state/hal/notifications/history.json").read_text()
            + json.dumps(h._rows(wire.home)))
    assert not any(token in kept for token in (A, B, C))
    assert "OAuth token has been revoked" not in kept   # the message is never kept


def test_an_enforcement_401_is_never_paused_even_with_a_spent_pool_account(wire):
    """With B merely spent to a known reset, a dead 401 would be answered with the
    honest exhaustion 429. One that names a revocation is not a dead token: it
    reaches Claude Code unchanged, never masked with a reset."""
    account_switch._EXHAUSTED[spend_guard.account_key(B)] = time.time() + 120
    wire.fake.answers[A] = REVOKED
    assert h._exchange(wire, request()) == REVOKED
    assert reason()["account"] == "A"


def test_an_enforcement_403_is_relayed_unchanged_stops_switching_and_holds_the_token_dead(wire):
    wire.fake.answers[A] = SUSPENDED
    raw = request()
    assert h._exchange(wire, raw) == SUSPENDED
    assert posts(wire) == [raw]
    assert (reason()["account"], reason()["status"], reason()["word"]) == ("A", 403, "suspended")
    assert account_ledger.LedgerView().token_health("A", A) == "dead"


def test_a_chunked_enforcement_body_is_judged_and_relayed_byte_for_byte(wire):
    payload = json.dumps({"type": "error", "error": {"type": "permission_error",
                                                     "message": "Account disabled."}}).encode()
    chunked = (b"HTTP/1.1 403 Test\r\nContent-Type: application/json\r\n"
               b"Transfer-Encoding: chunked\r\n\r\n"
               + f"{len(payload):x};keep=yes\r\n".encode() + payload + b"\r\n0\r\n\r\n")
    wire.fake.answers[A] = chunked
    assert h._exchange(wire, request()) == chunked
    assert reason()["word"] == "disabled"


def test_an_enforcement_answer_to_an_aux_call_stops_switching_too(wire):
    """The first signal counts, whichever call it came on: here a quota check."""
    wire.fake.answers[A] = SUSPENDED
    assert h._exchange(wire, request(payload=h.QUOTA)) == SUSPENDED
    assert reason()["account"] == "A" and not account_switch.switching_on()


def test_an_expiry_401_still_switches_as_before(wire):
    wire.fake.answers[A] = EXPIRED
    raw = request()
    assert h._exchange(wire, raw) == OK
    assert posts(wire) == [raw, raw.replace(A.encode(), B.encode())]
    assert account_switch.switching_on() and account_switch.off_reason() is None
    assert told(wire.home) == []
    dead = rows(wire.home, "wire.dead_token")
    assert [(r["account"], r["switched"], r["signal"]) for r in dead] == [("A", True, "expiry")]


def test_an_enforcement_answer_from_the_replacement_stops_switching(wire):
    """A's limit is reached and B is asked; B's answer names a suspension. The
    original 429 is restored, and the next limit is not carried to C."""
    wire.fake.answers[B] = SUSPENDED
    raw = request()
    assert h._exchange(wire, raw) == LIMIT
    assert posts(wire) == [raw, raw.replace(A.encode(), B.encode())]
    assert reason()["account"] == "B"
    assert h._exchange(wire, raw) == LIMIT
    assert posts(wire)[2:] == [raw]


def test_an_enforcement_answer_to_the_organisation_lookup_stops_switching(wire):
    """The free organisation lookup is the account's own answer too. B's names a
    suspension while A's turn looks for a replacement: switching stops there, and
    C, whose lookup succeeds right after, is not given the turn."""
    wire.fake.probes[B] = SUSPENDED
    raw = request()
    assert h._exchange(wire, raw) == LIMIT
    assert posts(wire) == [raw]
    assert reason()["account"] == "B"
    assert account_ledger.LedgerView().token_health("B", B) == "dead"


# --------------------------------------------------------------------------- #
# The unpooled-token carve-out: a routine OAuth rotation also answers 401
# "revoked" on a token the pool ledger has never seen (HAL#1015). The stop waits
# for the session to be served again, and applies if it is not.
# --------------------------------------------------------------------------- #
D = "fake-account-D-token"  # presented by no pool account: resolves to UNPOOLED
E = "fake-account-E-token"  # D after a rotation: also unrecognised
SESSION = "5e5510a1-0000-4000-8000-000000000001"  # made-up Claude Code session ids
OTHER = "5e5510a1-0000-4000-8000-000000000002"


def unpooled(raw: bytes) -> bytes:
    return raw.replace(A.encode(), D.encode())


def rotated(raw: bytes) -> bytes:
    return raw.replace(A.encode(), E.encode())


def in_session(raw: bytes, session: str = SESSION) -> bytes:
    """The request as a Claude Code session sends it, naming itself."""
    return raw.replace(b"Content-Type:",
                       f"X-Claude-Code-Session-Id: {session}\r\nContent-Type:".encode(), 1)


def withheld_told(home):
    """What the operator was told about a withheld stop, kept on disk."""
    path = home / "state" / "hal" / "notifications" / "history.json"
    if not path.exists():
        return []
    return [n for n in json.loads(path.read_text())
            if n["event"] == account_switch.WITHHELD_EVENT]


def events(home, event):
    """The rows of one event written so far, without waiting for any."""
    return [row for row in h._rows(home) if row.get("event") == event]


def test_an_unpooled_401_revoked_waits_and_is_recorded_and_told(wire):
    """A token the pool ledger does not recognise answered 401 "revoked": the
    word a routine OAuth access-token rotation also uses on such a token. The
    stop waits for the session to be served again; the signal is logged and
    told at once."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert account_switch.switching_on() and account_switch.off_reason() is None
    signal_rows = rows(wire.home, "wire.enforcement_signal")
    assert [(r["account"], r["stopped_switching"], r["word"], r.get("stop_withheld_reason"))
            for r in signal_rows] == [
        (account_ledger.UNPOOLED, False, "revoked", account_switch.WITHHELD_UNPOOLED_ROTATION)]
    notices = withheld_told(wire.home)
    assert len(notices) == 1 and "within 5 minutes, switching stops" in notices[0]["message"]
    assert [t.interval for t in GraceTimer.made] == [account_switch.WITHHOLD_GRACE_SECONDS]


def test_a_withheld_stop_is_dropped_when_its_session_is_served_again(wire):
    """The session's next turn is served on its refreshed, still unrecognised
    token: the revocation was a rotation that healed, so the grace, even one
    that fires late, finds nothing to stop."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert h._exchange(wire, in_session(rotated(request()))) == OK
    assert [r["account"] for r in rows(wire.home, "wire.enforcement_withhold_healed")] == [
        account_ledger.UNPOOLED]
    GraceTimer.made[0].fire()
    assert account_switch.switching_on() and account_switch.off_reason() is None
    assert told(wire.home) == [] and events(wire.home, "wire.enforcement_withhold_expired") == []


def test_a_withheld_stop_is_applied_when_its_session_is_not_served_again_in_time(wire):
    """Nothing reaches that session before the grace runs out: the revocation did
    not heal, so the brake works as it always has. Switching stops and the
    operator is told why."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert account_switch.switching_on()
    GraceTimer.made[0].fire()
    assert not account_switch.switching_on()
    assert reason() == {"stopped_by": "enforcement", "account": account_ledger.UNPOOLED,
                        "status": 401, "signal": "enforcement",
                        "error_type": "authentication_error", "word": "revoked"}
    assert len(told(wire.home)) == 1
    assert [r["stopped_switching"]
            for r in rows(wire.home, "wire.enforcement_withhold_expired")] == [True]


def test_a_2xx_to_another_session_does_not_drop_a_withheld_stop(wire):
    """Only the session that was refused can show its own login working again."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert h._exchange(wire, in_session(rotated(request()), OTHER)) == OK
    GraceTimer.made[0].fire()
    assert not account_switch.switching_on()
    assert reason()["account"] == account_ledger.UNPOOLED


def test_a_2xx_on_a_pooled_account_does_not_drop_a_withheld_stop(wire):
    """A 2xx on a pooled account says nothing about the session's own login, so
    serving the session from the pool never hides a revocation."""
    wire.fake.answers[D] = REVOKED
    wire.fake.answers[A] = OK
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert h._exchange(wire, in_session(request())) == OK
    GraceTimer.made[0].fire()
    assert not account_switch.switching_on()


def test_a_second_revocation_from_the_same_session_joins_the_first_grace(wire):
    """Two in-flight turns refused a second apart (as on 2026-12-12 08:58:22 and
    08:58:23 UTC) wait on one grace, which the second never extends."""
    wire.fake.answers[D] = REVOKED
    raw = in_session(unpooled(request()))
    assert h._exchange(wire, raw) == REVOKED
    assert h._exchange(wire, raw) == REVOKED
    assert len(GraceTimer.made) == 1 and account_switch.switching_on()
    assert len(withheld_told(wire.home)) == 1  # told once, when the wait began


def test_a_rotation_while_switching_is_already_off_is_not_withheld(wire):
    """With switching already off there is nothing to leave on, so no wait begins
    and no notice claims that switching was left on (AGORA on HAL#1015)."""
    account_switch.set_switching(False)
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert GraceTimer.made == [] and withheld_told(wire.home) == []
    assert not account_switch.switching_on()


def test_an_unpooled_401_revoked_from_no_session_stops_at_once(wire):
    """A request that names no session gives nothing to watch heal, so the brake
    works at once, exactly as it did before this carve-out."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, unpooled(request())) == REVOKED
    assert not account_switch.switching_on()
    assert reason()["account"] == account_ledger.UNPOOLED
    assert GraceTimer.made == []


def test_a_grace_that_cannot_start_stops_at_once(wire, monkeypatch):
    """No timer means no grace, so the stop is made at once."""
    class Broken(GraceTimer):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(account_switch, "_TIMER", Broken)
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    assert not account_switch.switching_on()
    assert reason()["account"] == account_ledger.UNPOOLED


def test_a_pooled_401_revoked_still_stops_switching(wire):
    """The same wording on a POOLED account is unchanged: the pool has capacity
    on that account to switch away from, so it still stops everything."""
    wire.fake.answers[A] = REVOKED
    assert h._exchange(wire, request()) == REVOKED
    assert not account_switch.switching_on()
    assert reason()["account"] == "A"


def test_an_unpooled_403_still_stops_switching(wire):
    """A 403 is never withheld: it is a permission answer, not a guess about
    wording."""
    wire.fake.answers[D] = SUSPENDED
    raw = unpooled(request())
    assert h._exchange(wire, raw) == SUSPENDED
    assert not account_switch.switching_on()
    assert reason()["account"] == account_ledger.UNPOOLED


def test_an_unpooled_401_suspended_still_stops_switching(wire):
    """Any OTHER enforcement word on an unpooled token is unchanged: only
    "revoked"/"revocation" is the rotation carve-out."""
    suspended_401 = error(401, "Account suspended.", "permission_error")
    wire.fake.answers[D] = suspended_401
    raw = unpooled(request())
    assert h._exchange(wire, raw) == suspended_401
    assert not account_switch.switching_on()
    assert reason()["account"] == account_ledger.UNPOOLED


def test_an_unpooled_401_naming_a_revocation_and_a_suspension_stops_at_once(wire):
    """A message that names a suspension or a violation as well as a revocation is
    no rotation, whichever word comes first (Codex on HAL#1015): it stops at once,
    even from a session that names itself."""
    mixed = error(401, "Token revoked because account suspended for policy violation.",
                  "authentication_error")
    wire.fake.answers[D] = mixed
    assert h._exchange(wire, in_session(unpooled(request()))) == mixed
    assert not account_switch.switching_on()
    assert reason()["word"] == "revoked" and GraceTimer.made == []


def test_a_late_2xx_on_the_refused_token_does_not_drop_a_withheld_stop(wire):
    """An older turn on the refused token, answered after the revocation, shows no
    recovery (Codex on HAL#1015): only a turn on the rotated token can drop the
    wait, so here the grace still applies the stop."""
    wire.fake.answers[D] = REVOKED
    assert h._exchange(wire, in_session(unpooled(request()))) == REVOKED
    wire.fake.answers[D] = OK
    assert h._exchange(wire, in_session(unpooled(request()))) == OK
    assert events(wire.home, "wire.enforcement_withhold_healed") == []
    GraceTimer.made[0].fire()
    assert not account_switch.switching_on()


def test_a_2xx_on_the_refused_or_an_unknown_credential_heals_nothing():
    """Only another known credential, which a rotation hands the session, drops
    the wait; the refused digest and an unknown one leave it to the grace."""
    expired = []
    assert account_switch.hold_open(SESSION, lambda: expired.append(True), credential="d1")
    assert account_switch.served(SESSION, account_ledger.UNPOOLED, "d1") is None
    assert account_switch.served(SESSION, account_ledger.UNPOOLED, None) is None
    GraceTimer.made[0].fire()
    assert expired == [True]


def test_a_2xx_on_a_rotated_credential_drops_the_wait():
    expired = []
    assert account_switch.hold_open(SESSION, lambda: expired.append(True), credential="d1")
    assert account_switch.served(SESSION, account_ledger.UNPOOLED, "e1") is not None
    GraceTimer.made[0].fire()
    assert expired == []


def test_a_revocation_whose_credential_is_unknown_stops_at_once():
    """No refused credential means no way to tell a rotated login from it, so
    nothing can show the session healing: the caller stops at once."""
    assert not account_switch.hold_open(SESSION, lambda: None, credential=None)
    assert GraceTimer.made == []


def test_every_credential_refused_during_the_wait_is_kept_from_healing_it():
    """A second credential refused while the wait is open joins the refused ones,
    so a late 2xx on it heals nothing either (Codex on HAL#1015)."""
    expired = []

    def stop():
        expired.append(True)

    assert account_switch.hold_open(SESSION, stop, credential="d1") == account_switch.HOLD_OPENED
    assert account_switch.hold_open(SESSION, stop, credential="e1") == account_switch.HOLD_JOINED
    assert account_switch.served(SESSION, account_ledger.UNPOOLED, "e1") is None
    assert account_switch.served(SESSION, account_ledger.UNPOOLED, "d1") is None
    assert len(GraceTimer.made) == 1
    GraceTimer.made[0].fire()
    assert expired == [True]


def test_a_grace_that_fires_at_once_still_finds_its_wait_and_stops(monkeypatch):
    """The wait is registered before its timer starts, so a timer that fires before
    hold_open returns still applies the stop (AGORA on HAL#1015)."""
    class Instant(GraceTimer):
        def start(self):
            self.fire()

    monkeypatch.setattr(account_switch, "_TIMER", Instant)
    expired = []
    account_switch.hold_open(SESSION, lambda: expired.append(True), credential="d1")
    assert expired == [True] and not account_switch.withholds_pending()


def test_only_a_message_naming_nothing_but_rotation_words_is_withheld(home):
    """Both rotation words, alone or together, are withheld on an unpooled 401; a
    suspension named beside them is not, whichever word comes first."""
    def signal(message):
        return auth_signal.classify(401, json.dumps({"error": {
            "type": "authentication_error", "message": message}}).encode())

    rotation = account_switch.WITHHELD_UNPOOLED_ROTATION
    for message in ("token revoked", "token revocation", "revoked by revocation"):
        assert account_switch.withhold_reason(signal(message), account_ledger.UNPOOLED) == rotation
    assert account_switch.withhold_reason(
        signal("revocation after suspension"), account_ledger.UNPOOLED) is None


# --------------------------------------------------------------------------- #
# On the hold path, which Claude Code's streamed turns take.
# --------------------------------------------------------------------------- #
def _pool_of_two(held):
    held.proxy._ledger = account_ledger.AccountLedger(resolver=account_ledger.AccountResolver(
        pool=lambda: [("A", A), ("B", B)]))


def test_on_the_hold_path_an_enforcement_401_reaches_the_client_unchanged(held):
    from tests.test_wire_hold import exchange, SUCCESS, posts as held_posts
    _pool_of_two(held)
    held.fake.actions = [REVOKED, SUCCESS]
    assert exchange(held) == REVOKED
    assert [h._bearer_of(r) for r in held_posts(held)] == [A]
    assert reason()["account"] == "A" and not account_switch.switching_on()


def test_on_the_hold_path_a_served_turn_drops_a_withheld_stop(held):
    """Claude Code's streamed turns take the hold path, which judges every head it
    reads, so a served turn from the refused session drops its withheld stop."""
    from tests.test_wire_hold import exchange, turn, SUCCESS
    _pool_of_two(held)
    held.fake.actions = [REVOKED, SUCCESS]
    assert exchange(held, in_session(unpooled(turn()))) == REVOKED
    assert account_switch.switching_on()
    assert b"answer" in exchange(held, in_session(rotated(turn())))
    GraceTimer.made[0].fire()
    assert account_switch.switching_on() and account_switch.off_reason() is None


def test_on_the_hold_path_an_enforcement_answer_from_a_replacement_stops_switching(
        held, monkeypatch):
    """The hold moves a throttled turn to B; B's answer names a suspension. The
    hold goes back to A, which is no switch, and the turn is served there."""
    from tests.test_wire_hold import exchange, SUCCESS, posts as held_posts
    from lib.hal import wire_hold
    monkeypatch.setattr(wire_hold, "BUDGET_S", 5.0)
    _pool_of_two(held)
    held.fake.actions = ([reply(429, b"throttle")] * wire_hold.THROTTLE_ATTEMPTS
                         + [SUSPENDED, SUCCESS])
    raw = exchange(held)
    assert b"answer" in raw and b"suspended" not in raw
    assert ([h._bearer_of(r) for r in held_posts(held)]
            == [A] * wire_hold.THROTTLE_ATTEMPTS + [B, A])
    assert reason()["account"] == "B" and not account_switch.switching_on()


def test_on_the_hold_path_a_later_throttle_is_not_switched_after_a_stop(held, monkeypatch):
    """AGORA's third review of HAL#703 asked for the switch decision after a stop.
    The hold moves a throttled turn to another account, whose answer names a
    suspension; back on A the turn is throttled again as many times as moved it
    before, and this time it stays on A until A serves it.

    A third account is ready throughout. With only two, the suspended account's
    token is held dead and nothing is left to switch to, so the test passed with
    the stop removed: it could not tell the stop from that dead mark."""
    from tests.test_wire_hold import exchange, SUCCESS, posts as held_posts
    from lib.hal import wire_hold
    monkeypatch.setattr(wire_hold, "BUDGET_S", 5.0)
    monkeypatch.setattr(account_switch, "_read_pool", lambda: [("A", A), ("B", B), ("C", C)])
    held.proxy._ledger = account_ledger.AccountLedger(resolver=account_ledger.AccountResolver(
        pool=lambda: [("A", A), ("B", B), ("C", C)]))
    throttles = [reply(429, b"throttle")] * wire_hold.THROTTLE_ATTEMPTS
    held.fake.actions = throttles + [SUSPENDED] + throttles + [SUCCESS]
    raw = exchange(held)
    assert b"answer" in raw
    bearers = [h._bearer_of(r) for r in held_posts(held)]
    moved_to = bearers[wire_hold.THROTTLE_ATTEMPTS]
    assert moved_to in (B, C)
    assert bearers == ([A] * wire_hold.THROTTLE_ATTEMPTS + [moved_to]
                       + [A] * (wire_hold.THROTTLE_ATTEMPTS + 1))
    assert reason()["account"] == {B: "B", C: "C"}[moved_to]


# --------------------------------------------------------------------------- #
# The stop itself, and the operator's command line.
# --------------------------------------------------------------------------- #
def test_status_prints_the_recorded_reason_off_keeps_it_and_on_clears_it(home, capsys):
    assert account_switch.stop_for_enforcement(judged(403, "Account suspended."), "bob")
    assert account_switch.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "account switching is off" in out
    assert "account 'bob' was answered 403 permission_error, naming 'suspended'" in out
    assert account_switch.main(["off"]) == 0
    assert account_switch.off_reason()["account"] == "bob"   # off kept the record
    assert account_switch.main(["on"]) == 0
    assert account_switch.switching_on() and account_switch.off_reason() is None
    assert "account switching is on" in capsys.readouterr().out


def test_the_operator_is_told_once_and_the_first_reason_stands(home):
    first = judged(401, "OAuth token revoked.", "authentication_error")
    assert account_switch.stop_for_enforcement(first, "A") is True
    assert account_switch.stop_for_enforcement(judged(403, "suspended"), "B") is False
    assert account_switch.off_reason()["account"] == "A"
    assert len(told(home)) == 1


def test_a_marker_turned_off_by_hand_still_records_the_stop_and_tells(home):
    account_switch.set_switching(False)
    assert not account_switch.switching_on() and account_switch.off_reason() is None
    assert account_switch.stop_for_enforcement(judged(403, "suspended"), "A") is True
    assert account_switch.off_reason()["account"] == "A"
    assert len(told(home)) == 1


def test_a_stop_that_cannot_be_written_still_holds_in_this_process(home, monkeypatch):
    def refuse(text):
        raise PermissionError("fake: the marker cannot be written")

    monkeypatch.setattr(account_switch, "_write_marker", refuse)
    assert account_switch.stop_for_enforcement(judged(403, "suspended"), "A") is True
    assert not account_switch.off_marker().exists()
    assert not account_switch.switching_on()
    assert account_switch.stop_for_enforcement(judged(403, "suspended"), "B") is False
    assert len(told(home)) == 1
    account_switch.set_switching(True)
    assert account_switch.switching_on()


# --------------------------------------------------------------------------- #
# Gaps a mutation sweep found (2026-12-13): each test below kills a mutant of
# lib/hal/account_switch.py that the whole wire suite let through.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("content", ['{"stopped_by": "operator"}', "[1, 2]", '"off"'])
def test_a_marker_that_is_no_enforcement_record_names_no_stop(content):
    """``off_reason`` reads only a stop it wrote itself; other JSON names no reason."""
    marker = account_switch.off_marker()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(content, encoding="utf-8")
    assert account_switch.off_reason() is None


def test_a_stop_that_fails_inside_holds_the_brake_and_reports_no_stop_made():
    class Malformed:
        def fields(self):
            raise RuntimeError("no fields")

    assert account_switch.stop_for_enforcement(Malformed(), "A") is False
    assert not account_switch.switching_on()


def test_a_long_account_label_is_cut_to_64_characters_in_the_stop_record():
    assert account_switch.stop_for_enforcement(judged(403, "suspended"), "x" * 100) is True
    assert account_switch.off_reason()["account"] == "x" * 64


def test_the_grace_timer_never_holds_a_stopping_wire_open():
    """A daemon timer lets the wire exit at once on a restart; a waiting grace would
    otherwise keep the process up for as long as WITHHOLD_GRACE_SECONDS."""
    assert account_switch.hold_open("s1", lambda: None, credential="c1") == account_switch.HOLD_OPENED
    assert GraceTimer.made[-1].daemon is True


def test_a_grace_that_cannot_start_leaves_no_dead_wait_behind(monkeypatch):
    """A later revocation in the same session must open its own wait, never join one
    whose timer never ran: that wait would never stop switching."""
    class Broken(GraceTimer):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(account_switch, "_TIMER", Broken)
    assert account_switch.hold_open("s1", lambda: None, credential="c1") is None
    monkeypatch.setattr(account_switch, "_TIMER", GraceTimer)
    assert account_switch.hold_open("s1", lambda: None, credential="c2") == account_switch.HOLD_OPENED


def test_the_command_line_turns_switching_back_on(monkeypatch, capsys):
    """``python -m lib.hal.account_switch on`` is the documented way back after a stop."""
    account_switch.set_switching(False)
    monkeypatch.setattr(sys, "argv", ["account_switch", "on"])
    assert account_switch.main() == 0
    assert account_switch.switching_on()
    assert "account switching is on" in capsys.readouterr().out


def test_a_long_account_label_is_cut_to_64_characters_in_the_withheld_notice():
    account_switch.note_withheld(judged(401, "OAuth token has been revoked"), "x" * 100,
                                 account_switch.WITHHELD_UNPOOLED_ROTATION)
    told_now = account_switch.NOTICES.recent(1, account_switch.WITHHELD_EVENT)
    assert told_now and told_now[0].metadata["account"] == "x" * 64
