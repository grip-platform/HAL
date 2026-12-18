"""The wire release tool: a record of every move, a rehearsal before it, a way back after.

Written before ``lib/hal/wire_release.py`` existed. The fakes stand in for git,
launchd and the network. The last group starts a real stand-in wire process, and
makes real git worktrees and home copies, to prove a rehearsal leaves nothing behind.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from lib.hal import wire_release as wr

pytestmark = pytest.mark.skipif(
    wr.fcntl is None,
    reason="wire release controls launchd/systemd services and requires POSIX file locking",
)

LIVE = "com.hal.wire.4011"

PLIST = {
    "Label": LIVE,
    "ProgramArguments": ["/v/.grip/venv/bin/python", "-m", "lib.hal.wire_proxy",
                         "--port", "4011", "--no-reclaim"],
    "WorkingDirectory": "/v/.hal-worktrees/wire-live",
    "EnvironmentVariables": {"HAL_HOME": "/v/.hal"},
}

UNIT = textwrap.dedent("""\
    # ~/.config/systemd/user/hal-wire.service
    [Service]
    WorkingDirectory=~/.hal
    ExecStart="~/.hal/venv/bin/python" -m lib.hal.wire_proxy --port 4011 --no-reclaim
    """)


# -- what a wire service is --------------------------------------------------------

def test_a_launchd_plist_that_runs_the_wire_becomes_a_service():
    assert wr.service_from_plist(PLIST) == wr.Service(
        name=LIVE, manager="launchd", port=4011,
        workdir=Path("/v/.hal-worktrees/wire-live"), python="/v/.grip/venv/bin/python")


def test_a_plist_for_another_hal_program_is_not_a_wire():
    gateway = dict(PLIST, ProgramArguments=["/v/py", "-m", "lib.hal.gateway", "--port", "4010"])
    assert wr.service_from_plist(gateway) is None


def test_a_wire_with_no_port_flag_listens_on_the_wire_default():
    bare = dict(PLIST, ProgramArguments=["/v/py", "-m", "lib.hal.wire_proxy"])
    assert wr.service_from_plist(bare).port == 4011


def test_a_systemd_unit_that_runs_the_wire_becomes_a_service():
    assert wr.service_from_unit("hal-wire", UNIT) == wr.Service(
        name="hal-wire", manager="systemd", port=4011,
        workdir=Path("~/.hal"), python="~/.hal/venv/bin/python")


def test_a_unit_that_runs_something_else_is_not_a_wire():
    assert wr.service_from_unit("x", UNIT.replace("wire_proxy", "gateway")) is None


def test_only_a_wire_running_outside_the_hal_checkout_is_pinned(tmp_path):
    home, pin = tmp_path / "hal", tmp_path / "pin"
    home.mkdir()
    pin.mkdir()
    assert not wr.Service("s", "launchd", 1, home, "py").pinned(home)
    assert wr.Service("s", "launchd", 1, pin, "py").pinned(home)


def test_a_malformed_plist_beside_the_wire_is_skipped(tmp_path):
    import plistlib
    (tmp_path / "another-app.plist").write_text(
        "<?xml version='1.0'?><plist><dict><key>a</key><string>x & y</string></dict></plist>")
    with (tmp_path / "com.hal.wire.4011.plist").open("wb") as handle:
        plistlib.dump(PLIST, handle)
    assert [service.name for service in wr.launchd_services(tmp_path)] == [LIVE]


def test_each_manager_restarts_the_service_by_its_own_command():
    mac = wr.Service(LIVE, "launchd", 4011, Path("/p"), "py")
    vps = wr.Service("hal-wire", "systemd", 4011, Path("/p"), "py")
    assert wr.restart_argv(mac, uid=501) == ["launchctl", "kickstart", "-k", f"gui/501/{LIVE}"]
    assert wr.restart_argv(vps, uid=1000) == ["systemctl", "--user", "restart", "hal-wire"]


LAUNCHCTL = ("PID\tStatus\tLabel\n4942\t-15\tcom.hal.wire.4011\n"
             "4921\t-15\tcom.hal.wire\n-\t0\tcom.hal.idle\n")


def test_launchctl_list_gives_the_pid_of_exactly_the_named_label():
    assert wr.parse_launchctl_pid(LAUNCHCTL, "com.hal.wire") == 4921
    assert wr.parse_launchctl_pid(LAUNCHCTL, LIVE) == 4942
    assert wr.parse_launchctl_pid(LAUNCHCTL, "com.hal.idle") is None
    assert wr.parse_launchctl_pid(LAUNCHCTL, "com.hal.gone") is None


def test_ps_start_time_reads_as_local_time():
    started = wr.parse_lstart("Sun Dec 13 16:12:08 2026    ")
    assert time.localtime(started)[:6] == (2026, 12, 13, 16, 12, 8)


def test_a_pin_moved_after_its_process_started_is_not_running_yet():
    assert wr.restart_pending(process_started=1000.0, pin_moved=1002.0)
    assert not wr.restart_pending(process_started=1000.0, pin_moved=1001.0)
    assert not wr.restart_pending(process_started=1000.0, pin_moved=900.0)


# -- where a rollback goes -----------------------------------------------------------

REFLOG = [
    "65063ddb0d0bae10e27ba08b388cc9506f1b62a1 checkout: moving from "
    "96f2c6e09d92caf6e40b76c31aa705c4a85c63ea to 65063ddb0d0bae10e27ba08b388cc9506f1b62a1",
    "96f2c6e09d92caf6e40b76c31aa705c4a85c63ea checkout: moving from "
    "f61eb8492db4a8f05077f8713e0d617dd293194a to 96f2c6e0",
    "f61eb8492db4a8f05077f8713e0d617dd293194a",
]


def test_the_previous_pin_is_the_last_different_head_in_the_reflog():
    assert wr.previous_head(REFLOG) == "96f2c6e09d92caf6e40b76c31aa705c4a85c63ea"
    assert wr.previous_head(["B x", "B y", "A z"]) == "A"


def test_a_pin_that_never_moved_has_no_previous():
    assert wr.previous_head(["A x"]) is None
    assert wr.previous_head(["A x", "A y"]) is None
    assert wr.previous_head([]) is None


def row(kind, frm, to, result="live", service=LIVE):
    return wr.Row(at="2026-12-13T14:12:09Z", service=service, kind=kind,
                  from_sha=frm, to_sha=to, result=result)


def test_the_log_keeps_every_row_in_order(tmp_path):
    path = tmp_path / "state" / "hal" / wr.LOG_NAME
    wr.append_log(path, row("release", "A", "B"))
    wr.append_log(path, row("rollback", "B", "A"))
    assert wr.read_log(path) == [row("release", "A", "B"), row("rollback", "B", "A")]


def test_a_damaged_line_is_skipped_and_the_rest_still_read(tmp_path):
    path = tmp_path / wr.LOG_NAME
    wr.append_log(path, row("release", "A", "B"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
        handle.write('{"at": "2026-12-13T14:12:09Z"}\n')
        handle.write('["a list, not a row"]\n')
    wr.append_log(path, row("rollback", "B", "A"))
    assert [r.kind for r in wr.read_log(path)] == ["release", "rollback"]


def test_a_missing_log_reads_as_no_moves(tmp_path):
    assert wr.read_log(tmp_path / "absent.jsonl") == []


def test_rollback_goes_to_where_the_live_release_came_from():
    assert wr.rollback_target([row("release", "A", "B")], LIVE, head="B",
                              reflog_previous="X") == ("A", "log")


def test_a_second_rollback_goes_further_back_never_forward():
    rows = [row("release", "Z", "A"), row("release", "A", "B"), row("rollback", "B", "A")]
    assert wr.rollback_target(rows, LIVE, head="A", reflog_previous="B") == ("Z", "log")


def test_after_a_rollback_with_nothing_older_it_asks_for_a_target():
    rows = [row("release", "A", "B"), row("rollback", "B", "A")]
    target, why = wr.rollback_target(rows, LIVE, head="A", reflog_previous="B")
    assert target is None and "--to" in why


def test_with_no_record_the_pins_own_history_names_the_target():
    assert wr.rollback_target([], LIVE, head="B", reflog_previous="A") == ("A", "reflog")


def test_other_services_and_failed_moves_never_name_a_target():
    rows = [row("release", "A", "B", service="hal-wire"),
            row("release", "C", "B", result="rolled-back")]
    assert wr.rollback_target(rows, LIVE, head="B", reflog_previous="R") == ("R", "reflog")


def test_with_no_record_and_no_history_there_is_no_target():
    target, why = wr.rollback_target([], LIVE, head="B", reflog_previous=None)
    assert target is None and "--to" in why


def test_the_newest_release_onto_the_pin_decides_where_it_goes_back():
    rows = [row("release", "A", "B"), row("release", "C", "B")]
    assert wr.rollback_target(rows, LIVE, head="B", reflog_previous="R") == ("C", "log")


# -- when a pin is too old to stay quiet ---------------------------------------------

def test_a_pin_inside_both_limits_raises_nothing():
    assert wr.drift_reasons(commits=10, days=3.0, max_commits=50, max_days=14) == []


def test_the_october_pin_would_have_been_reported_on_both_counts():
    reasons = wr.drift_reasons(commits=142, days=59.0, max_commits=50, max_days=14)
    assert len(reasons) == 2
    assert "142 commits" in reasons[0] and "59 days" in reasons[1]


def test_each_limit_includes_its_own_boundary():
    assert wr.drift_reasons(commits=50, days=14.0, max_commits=50, max_days=14) == []
    assert len(wr.drift_reasons(commits=51, days=1.0, max_commits=50, max_days=14)) == 1
    assert len(wr.drift_reasons(commits=1, days=14.5, max_commits=50, max_days=14)) == 1


def test_check_reports_drift_a_pending_restart_and_a_silent_wire():
    problems = wr.check_problems(commits=142, days=59.0, pending=True, healthy=False,
                                 max_commits=50, max_days=14)
    assert len(problems) == 4
    assert any("started with" in p for p in problems)
    assert any("/health" in p for p in problems)


def test_check_is_quiet_for_a_fresh_healthy_pin():
    assert wr.check_problems(commits=0, days=0.0, pending=False, healthy=True,
                             max_commits=50, max_days=14) == []


# -- moving the live pin -------------------------------------------------------------

SVC = wr.Service(LIVE, "launchd", 4011, Path("/pin"), "py")


class FakeMove:
    """git, launchd and the probes, scripted. ``verdicts`` answer each health check in turn."""

    def __init__(self, head, verdicts=(True,), unswitchable=()):
        self.current = head
        self.calls = []
        self._verdicts = list(verdicts)
        self._unswitchable = set(unswitchable)
        self._pid = 100

    def head(self, workdir):
        return self.current

    def switch(self, workdir, sha):
        self.calls.append(("switch", sha))
        if sha in self._unswitchable:
            raise RuntimeError(f"cannot switch to {sha}")
        self.current = sha

    def pid(self, service):
        return self._pid

    def restart(self, service):
        self.calls.append(("restart",))
        self._pid += 1

    def healthy(self, service, old_pid):
        ok = self._verdicts.pop(0)
        self.calls.append(("verify", ok, old_pid))
        return ok, "serving" if ok else "health did not answer"


def test_a_healthy_move_goes_live_and_is_recorded(tmp_path):
    ops, log = FakeMove("A"), tmp_path / wr.LOG_NAME
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert (moved.result, moved.from_sha, moved.to_sha, moved.kind) == ("live", "A", "B", "release")
    assert ops.calls == [("switch", "B"), ("restart",), ("verify", True, 100)]
    assert wr.read_log(log) == [moved]


def test_an_unhealthy_move_goes_back_to_the_old_pin(tmp_path):
    ops, log = FakeMove("A", verdicts=(False, True)), tmp_path / wr.LOG_NAME
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "rolled-back" and ops.current == "A"
    assert ops.calls == [("switch", "B"), ("restart",), ("verify", False, 100),
                         ("switch", "A"), ("restart",), ("verify", True, 101)]
    assert "health did not answer" in moved.detail
    assert wr.read_log(log) == [moved]


def test_a_failed_return_is_recorded_as_broken(tmp_path):
    ops = FakeMove("A", verdicts=(False, False))
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=tmp_path / wr.LOG_NAME)
    assert moved.result == "broken"


def test_a_pin_that_will_not_switch_is_refused_without_a_restart(tmp_path):
    ops, log = FakeMove("A", unswitchable={"B"}), tmp_path / wr.LOG_NAME
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "refused" and "cannot switch to B" in moved.detail
    assert ops.calls == [("switch", "B")]
    assert wr.read_log(log) == [moved]


def test_a_restart_that_raises_counts_as_unhealthy_and_goes_back(tmp_path):
    ops = FakeMove("A", verdicts=(True,))
    real_restart, failures = ops.restart, []

    def restart_once_broken(service):
        if not failures:
            failures.append(1)
            ops.calls.append(("restart",))
            raise OSError("launchctl: no such service")
        real_restart(service)

    ops.restart = restart_once_broken
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=tmp_path / wr.LOG_NAME)
    assert moved.result == "rolled-back" and ops.current == "A"
    assert "no such service" in moved.detail


def test_moving_to_the_running_pin_does_nothing_and_records_nothing(tmp_path):
    ops, log = FakeMove("B"), tmp_path / wr.LOG_NAME
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "unchanged" and ops.calls == [] and wr.read_log(log) == []


def test_a_failed_rehearsal_never_touches_the_live_wire():
    moves = []
    failed = wr.Rehearsal("B", [wr.Step("health", False, "no answer")])
    code = wr.guarded_move(SVC, "B", "rollback", rehearse_fn=lambda sha: failed,
                           move_fn=lambda *args: moves.append(args) or 0)
    assert code == 1 and moves == []


def test_a_passing_rehearsal_hands_over_to_the_move():
    moves = []
    passed = wr.Rehearsal("B", [wr.Step("health", True, "ok")])
    code = wr.guarded_move(SVC, "B", "rollback", rehearse_fn=lambda sha: passed,
                           move_fn=lambda *args: moves.append(args) or 0)
    assert code == 0 and moves == [(SVC, "B", "rollback")]


# -- rehearsing a target -------------------------------------------------------------

class FakeFiles:
    """The checkout, the home copy and the test gate, scripted."""

    def __init__(self, events, *, tests=(True, "12 passed"), add_error=None, live_marker=None):
        self.events = events
        self.home = Path("/tmp/rehearsal-home")
        self.live_marker = (live_marker if live_marker is not None
                            else Path("/nonexistent-rehearsal-live/account-switch.off"))
        self._tests, self._add_error = tests, add_error

    def add_worktree(self, sha):
        self.events.append("add")
        if self._add_error:
            raise self._add_error
        return Path("/tmp/rehearsal-code")

    def remove_worktree(self, path):
        self.events.append("remove")

    def copy_home(self):
        self.events.append("copy")
        return self.home

    def drop_home(self, path):
        self.events.append("drop")

    def run_tests(self, code):
        self.events.append("tests")
        return self._tests


class FakeWire:
    """A trial wire on a spare port, scripted."""

    def __init__(self, events, home, *, health=None, e2e=(True, "404"), start_error=None,
                 writes=None):
        self.events = events
        self._writes = writes
        self.e2e_ca = None
        self._health = health if health is not None else {
            "ok": True, "account_switch": "on",
            "ca_cert": str(home / "state" / "wire-ca" / "hal-wire-ca.pem")}
        self._e2e, self._start_error = e2e, start_error

    def free_port(self):
        return 54321

    def start(self, code, home, port):
        self.events.append("start")
        if self._start_error:
            raise self._start_error
        if self._writes is not None:
            self._writes.parent.mkdir(parents=True, exist_ok=True)
            self._writes.write_text("{}")
        return "process"

    def stop(self, handle):
        self.events.append("stop")

    def wait_health(self, port):
        self.events.append("health")
        return self._health.get("ok") is True, self._health

    def e2e(self, port, ca_cert):
        self.events.append("e2e")
        self.e2e_ca = ca_cert
        return self._e2e


def trial(files_kw=None, **wire_kw):
    events = []
    files = FakeFiles(events, **(files_kw or {}))
    return files, FakeWire(events, files.home, **wire_kw), events


def run_trial(files, wire, **kw):
    return wr.rehearse("A", files=files, wire=wire, expect_switch="on", **kw)


def test_a_good_rehearsal_starts_probes_and_cleans_up_in_order():
    files, wire, events = trial()
    assert run_trial(files, wire).ok
    assert events == ["add", "copy", "start", "health", "e2e", "stop", "drop", "remove"]


def test_a_rehearsal_that_never_answers_fails_and_still_cleans_up():
    files, wire, events = trial(health={"ok": False})
    assert not run_trial(files, wire).ok
    assert "e2e" not in events
    assert events[-3:] == ["stop", "drop", "remove"]


def test_a_wire_that_will_not_start_fails_and_leaves_nothing_behind():
    files, wire, events = trial(start_error=OSError("port held"))
    result = run_trial(files, wire)
    assert not result.ok and "port held" in result.summary()
    assert "stop" not in events and events[-2:] == ["drop", "remove"]


def test_a_rehearsal_serving_a_ca_outside_its_own_home_is_not_isolated():
    files, wire, events = trial(health={"ok": True, "account_switch": "on",
                                        "ca_cert": "~/.hal/state/wire-ca/hal-wire-ca.pem"})
    result = run_trial(files, wire)
    assert not result.ok and "not isolated" in result.summary()
    assert "e2e" not in events


def test_old_code_reading_the_switch_differently_fails_the_rehearsal():
    files, wire, events = trial(health={
        "ok": True, "account_switch": "off",
        "ca_cert": "/tmp/rehearsal-home/state/wire-ca/hal-wire-ca.pem"})
    result = run_trial(files, wire)
    assert not result.ok and "account_switch" in result.summary()
    assert "e2e" not in events


def test_a_wire_too_old_to_report_the_switch_is_noted_not_failed():
    files, wire, _events = trial(health={
        "ok": True, "ca_cert": "/tmp/rehearsal-home/state/wire-ca/hal-wire-ca.pem"})
    assert run_trial(files, wire).ok


def test_a_wire_that_does_not_name_its_ca_is_probed_with_the_one_in_its_home():
    files, wire, _events = trial(health={"ok": True, "account_switch": "on"})
    assert run_trial(files, wire).ok
    assert wire.e2e_ca == str(files.home / "state" / "wire-ca" / "hal-wire-ca.pem")


def test_a_proxy_that_does_not_reach_the_api_fails_the_rehearsal():
    files, wire, events = trial(e2e=(False, "502"))
    result = run_trial(files, wire)
    assert not result.ok and "502" in result.summary()
    assert events[-3:] == ["stop", "drop", "remove"]


def test_failing_tests_stop_a_release_before_any_wire_starts():
    files, wire, events = trial(files_kw={"tests": (False, "3 failed, 9 passed")})
    result = run_trial(files, wire, tests=True)
    assert not result.ok and "3 failed" in result.summary()
    assert "start" not in events and events[-2:] == ["drop", "remove"]


def test_tests_run_only_when_asked():
    files, wire, events = trial()
    run_trial(files, wire)
    assert "tests" not in events
    files, wire, events = trial()
    assert run_trial(files, wire, tests=True).ok
    assert events.index("tests") < events.index("start")


def test_a_target_git_cannot_check_out_fails_cleanly():
    files, wire, events = trial(files_kw={"add_error": RuntimeError("unknown revision")})
    result = run_trial(files, wire)
    assert not result.ok and "unknown revision" in result.summary()
    assert events == ["add"]


def test_with_the_live_switch_unknown_nothing_is_compared():
    files, wire, _events = trial()
    assert wr.rehearse("A", files=files, wire=wire, expect_switch=None).ok


def test_a_cleanup_that_fails_fails_the_rehearsal_and_the_rest_still_runs():
    files, wire, events = trial()

    def drop_fails(path):
        events.append("drop")
        raise OSError("busy")

    files.drop_home = drop_fails
    result = run_trial(files, wire)
    assert not result.ok and "could not remove the state copy" in result.summary()
    assert events[-3:] == ["stop", "drop", "remove"]


def test_a_rehearsal_with_no_steps_proves_nothing():
    assert not wr.Rehearsal("A", []).ok


def test_a_rehearsal_runs_with_its_own_home_and_no_proxy_or_live_code(tmp_path):
    base = {"PATH": "/bin", "HTTPS_PROXY": "http://127.0.0.1:4011", "https_proxy": "x",
            "HTTP_PROXY": "x", "ALL_PROXY": "x", "NO_PROXY": "x", "PYTHONPATH": "/v/.hal",
            "HAL_HOME": "/v/.hal", "HAL_WIRE_CA_STORE": "auto"}
    env = wr.rehearsal_env(base, tmp_path)
    assert env["HAL_HOME"] == str(tmp_path)
    assert env["HAL_WIRE_CA_STORE"] == "file"
    assert env["PATH"] == "/bin"
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "PYTHONPATH"):
        assert name not in env


# -- the real pieces: processes, worktrees and home copies ---------------------------

STAND_IN = textwrap.dedent('''\
    import json, os, sys
    from http.server import BaseHTTPRequestHandler
    from socketserver import TCPServer
    requested_port = int(sys.argv[sys.argv.index("--port") + 1])
    home = os.environ["HAL_HOME"]
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"ok": True, "account_switch": "on",
                               "ca_cert": home + "/state/wire-ca/hal-wire-ca.pem",
                               "pythonpath": os.environ.get("PYTHONPATH"),
                               "home": os.environ.get("HOME"),
                               "userbase": os.environ.get("PYTHONUSERBASE")}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    with TCPServer(("127.0.0.1", requested_port), Health) as server:
        print(f"Listening on {server.server_address[1]}", flush=True)
        server.serve_forever()
    ''')


def stand_in_code(root: Path) -> Path:
    package = root / "lib" / "hal"
    package.mkdir(parents=True)
    (root / "lib" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "wire_proxy.py").write_text(STAND_IN, encoding="utf-8")
    return root


@contextmanager
def running_stand_in(wire, code, home):
    # Let the child bind an ephemeral port itself so no other process can claim
    # it between the parent's free_port() probe and the child's bind().
    process = wire.start(code, home, 0)
    try:
        deadline = time.monotonic() + 20
        log = wire.last_log.read_text(encoding="utf-8", errors="replace")
        while process.poll() is None and time.monotonic() < deadline:
            for line in log.splitlines():
                if line.startswith("Listening on "):
                    yield process, int(line.removeprefix("Listening on "))
                    return
            time.sleep(0.05)
            log = wire.last_log.read_text(encoding="utf-8", errors="replace")
        pytest.fail(f"stand-in wire never bound its port (exit {process.poll()}):\n{log}")
    finally:
        wire.stop(process)


def test_a_started_stand_in_answers_health_and_is_gone_after_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/live")
    wire = wr.LiveTrialWire(python=sys.executable, log_dir=tmp_path)
    code, home = stand_in_code(tmp_path / "code"), tmp_path / "home"
    home.mkdir()
    with running_stand_in(wire, code, home) as (process, port):
        ok, health = wire.wait_health(port, timeout=20)
        assert ok, health
        assert health["ca_cert"].startswith(str(home))
        assert health["pythonpath"] is None
    assert process.poll() is not None
    assert wire.last_log == tmp_path / "hal-rehearsal-wire-0.log"


def test_a_wire_that_never_answers_is_reported_within_its_timeout():
    wire = wr.LiveTrialWire(python=sys.executable)
    started = time.monotonic()
    ok, _health = wire.wait_health(wire.free_port(), timeout=1.5)
    assert not ok and time.monotonic() - started < 10


def test_the_copied_home_holds_state_and_config_but_no_ca_locks_or_bulk(tmp_path):
    live = tmp_path / "hal"
    (live / "state" / "hal").mkdir(parents=True)
    (live / "state" / "hal" / "account-ledger.json").write_text("{}")
    (live / "state" / "hal" / "account-ledger.json.lock").write_text("")
    (live / "state" / "wire-ca").mkdir()
    (live / "state" / "wire-ca" / "hal-wire-ca.pem").write_text("CERT")
    (live / "state" / "infinite").mkdir()
    (live / "state" / "infinite" / "thread.jsonl").write_text("{}")
    (live / "config").mkdir()
    (live / "config" / "providers.yaml").write_text("x: 1")
    files = wr.LiveFiles(hal_home=live)
    home = files.copy_home()
    try:
        assert (home / "state" / "hal" / "account-ledger.json").read_text() == "{}"
        assert (home / "config" / "providers.yaml").read_text() == "x: 1"
        assert not (home / "state" / "wire-ca").exists()
        assert not (home / "state" / "hal" / "account-ledger.json.lock").exists()
        assert not (home / "state" / "infinite").exists()
        assert home.stat().st_mode & 0o777 == 0o700
    finally:
        files.drop_home(home)
    assert not home.exists()
    assert (live / "state" / "wire-ca" / "hal-wire-ca.pem").read_text() == "CERT"


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
         "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_a_rehearsal_worktree_holds_the_target_and_is_removed_after(tmp_path):
    repo = tmp_path / "hal"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "marker.txt").write_text("old")
    git(repo, "add", "marker.txt")
    git(repo, "commit", "-qm", "old")
    old = git(repo, "rev-parse", "HEAD")
    (repo / "marker.txt").write_text("new")
    git(repo, "commit", "-qam", "new")
    files = wr.LiveFiles(hal_home=repo)
    code = files.add_worktree(old)
    try:
        assert (code / "marker.txt").read_text() == "old"
    finally:
        files.remove_worktree(code)
    assert not code.exists()
    assert str(code) not in git(repo, "worktree", "list")
    assert (repo / "marker.txt").read_text() == "new"


def test_the_test_gate_runs_under_the_wires_own_interpreter(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_wire_x.py").write_text("")
    (tmp_path / "tests" / "test_unrelated.py").write_text("")
    seen = []
    files = wr.LiveFiles(hal_home=tmp_path, python="/v/.grip/venv/bin/python",
                         runner=gate_runner(seen))
    ok, detail = files.run_tests(tmp_path)
    argv, kwargs = pytest_call(seen)
    assert ok and argv[0] == "/v/.grip/venv/bin/python"
    assert argv[-1] == "tests/test_wire_x.py" and "tests/test_unrelated.py" not in argv
    assert "HAL_HOME" not in kwargs["env"] and kwargs["cwd"] == str(tmp_path)
    assert detail == "1 test file: 1 passed in 0.1s"


def gate_runner(seen, *, writes=None):
    """A fake subprocess.run for the gate: answers the user-base probe, then pytest."""
    def runner(argv, **kwargs):
        seen.append((argv, kwargs))
        if "-c" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="/v/Library/Python/3.14\n", stderr="")
        if writes is not None:
            writes.parent.mkdir(parents=True, exist_ok=True)
            writes.write_text("{}")
        return subprocess.CompletedProcess(argv, 0, stdout="1 passed in 0.1s\n", stderr="")
    return runner


def pytest_call(seen):
    return next((argv, kwargs) for argv, kwargs in seen if "pytest" in argv)


def test_the_test_gate_runs_with_a_throwaway_home_and_its_own_user_site(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_wire_x.py").write_text("")
    seen = []
    files = wr.LiveFiles(hal_home=tmp_path / "live", python="/v/py", runner=gate_runner(seen))
    assert files.run_tests(tmp_path)[0]
    env = pytest_call(seen)[1]["env"]
    assert env["HOME"] != str(Path.home()) and not Path(env["HOME"]).exists()
    assert env["PYTHONUSERBASE"] == "/v/Library/Python/3.14"
    assert "HAL_HOME" not in env and "PYTHONPATH" not in env


def test_a_gate_run_that_writes_the_live_stop_marker_fails_loudly(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_wire_x.py").write_text("")
    live = tmp_path / "live"
    marker = live / "state" / "hal" / "account-switch.off"
    files = wr.LiveFiles(hal_home=live, python="/v/py", runner=gate_runner([], writes=marker))
    ok, detail = files.run_tests(tmp_path)
    assert not ok and "live stop marker" in detail and "account_switch on" in detail


def test_a_commit_with_no_wire_tests_fails_the_gate(tmp_path):
    (tmp_path / "tests").mkdir()
    ok, detail = wr.LiveFiles(hal_home=tmp_path, python="py").run_tests(tmp_path)
    assert not ok and "no wire tests" in detail


def test_the_help_shows_only_the_commands_people_use():
    text = wr.build_parser().format_help()
    for command in ("status", "rehearse", "release", "rollback"):
        assert command in text
    assert "_move" not in text and "SUPPRESS" not in text


# -- review round one: Codex findings on HAL#1017 ------------------------------------

def test_a_pid_lookup_that_fails_after_the_switch_still_goes_back_and_records(tmp_path):
    ops, log, failures = FakeMove("A", verdicts=(True,)), tmp_path / wr.LOG_NAME, []
    real_pid = ops.pid

    def pid_fails_once(service):
        if not failures:
            failures.append(1)
            raise OSError("launchctl timed out")
        return real_pid(service)

    ops.pid = pid_fails_once
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "rolled-back" and ops.current == "A"
    assert "launchctl timed out" in moved.detail
    assert wr.read_log(log) == [moved]


def test_a_pid_lookup_that_fails_on_the_way_back_is_recorded_as_broken(tmp_path):
    ops, log, calls = FakeMove("A", verdicts=(False,)), tmp_path / wr.LOG_NAME, []
    real_pid = ops.pid

    def pid_fails_second_time(service):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("launchctl timed out")
        return real_pid(service)

    ops.pid = pid_fails_second_time
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "broken" and wr.read_log(log) == [moved]


def test_a_pin_whose_head_cannot_be_read_is_refused_and_recorded(tmp_path):
    ops, log = FakeMove("A"), tmp_path / wr.LOG_NAME

    def head_fails(workdir):
        raise wr.ReleaseError("not a git repository")

    ops.head = head_fails
    moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "refused" and "not a git repository" in moved.detail
    assert ops.calls == [] and wr.read_log(log) == [moved]


def test_the_pin_history_never_points_back_at_a_release_that_failed():
    for failed in ("rolled-back", "broken"):
        rows = [row("release", "A", "B", result=failed)]
        target, why = wr.rollback_target(rows, LIVE, head="A", reflog_previous="B")
        assert target is None and "--to" in why and "failed" in why


def test_a_move_while_another_holds_the_wire_is_refused_untouched(tmp_path):
    ops, log = FakeMove("A"), tmp_path / wr.LOG_NAME
    with wr.exclusive(wr.lock_path(log, SVC)):
        moved = wr.move(SVC, "B", kind="release", ops=ops, log_path=log)
    assert moved.result == "refused" and "another move" in moved.detail
    assert ops.calls == [] and wr.read_log(log) == [moved]


def test_the_wire_lock_is_free_again_after_a_move(tmp_path):
    log = tmp_path / wr.LOG_NAME
    wr.move(SVC, "B", kind="release", ops=FakeMove("A"), log_path=log)
    with wr.exclusive(wr.lock_path(log, SVC)):
        pass


def test_a_404_from_a_transfer_that_failed_is_not_a_pass():
    def runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 18, stdout="404", stderr="")

    ok, status = wr.curl_through(4011, "/ca.pem", runner)
    assert not ok and "18" in status


def test_a_clean_404_through_the_wire_is_a_pass():
    def runner(argv, **kwargs):
        assert argv[argv.index("--proxy") + 1] == "http://127.0.0.1:4011"
        return subprocess.CompletedProcess(argv, 0, stdout="404", stderr="")

    assert wr.curl_through(4011, "/ca.pem", runner) == (True, "404")


def test_a_move_on_a_fresh_install_makes_its_state_folder(tmp_path):
    log = tmp_path / "state" / "hal" / wr.LOG_NAME
    moved = wr.move(SVC, "B", kind="release", ops=FakeMove("A"), log_path=log)
    assert moved.result == "live" and wr.read_log(log) == [moved]


# -- review round two: AGORA on HAL#1017 ----------------------------------------------

def test_a_start_or_move_time_that_cannot_be_read_is_unknown_never_all_clear():
    assert wr.pending_state(started=None, moved=1002.0) is None
    assert wr.pending_state(started=1000.0, moved=None) is None
    assert wr.pending_state(started=1000.0, moved=1002.0) is True
    assert wr.pending_state(started=1000.0, moved=1001.0) is False


def test_check_fails_closed_when_it_cannot_tell_what_the_wire_runs():
    problems = wr.check_problems(commits=0, days=0.0, pending=None, healthy=True,
                                 max_commits=50, max_days=14)
    assert len(problems) == 1 and "could not tell" in problems[0]


class LaunchctlList:
    """A fake runner that answers ``launchctl list`` with the given pid for LIVE."""

    def __init__(self, pid):
        self.pid = pid

    def __call__(self, argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 0, stdout=f"PID\tStatus\tLabel\n{self.pid}\t0\t{LIVE}\n", stderr="")


def unreachable(*args, **kwargs):
    raise AssertionError("a refused move must not probe further (and port 4011 is live)")


def test_healthy_refuses_a_wire_whose_process_never_changed(monkeypatch):
    monkeypatch.setattr(wr, "NEW_PID_TIMEOUT_S", 0.3)
    monkeypatch.setattr(wr, "wait_health", unreachable)
    monkeypatch.setattr(wr, "curl_through", unreachable)
    ok, detail = wr.LiveMoveOps(runner=LaunchctlList(100), uid=501).healthy(SVC, 100)
    assert not ok and "no new process" in detail


def test_healthy_refuses_a_new_wire_that_does_not_answer_health(monkeypatch):
    monkeypatch.setattr(wr, "wait_health", lambda port, timeout=30: (False, {"error": "refused"}))
    monkeypatch.setattr(wr, "curl_through", unreachable)
    ok, detail = wr.LiveMoveOps(runner=LaunchctlList(101), uid=501).healthy(SVC, 100)
    assert not ok and "/health" in detail


def test_healthy_refuses_a_new_wire_whose_request_fails(monkeypatch):
    monkeypatch.setattr(wr, "wait_health", lambda port, timeout=30: (True, {"ok": True, "ca_cert": "/ca"}))
    monkeypatch.setattr(wr, "curl_through", lambda port, ca, run: (False, "502"))
    ok, detail = wr.LiveMoveOps(runner=LaunchctlList(101), uid=501).healthy(SVC, 100)
    assert not ok and "502" in detail


def test_healthy_passes_a_new_wire_that_serves(monkeypatch):
    monkeypatch.setattr(wr, "wait_health", lambda port, timeout=30: (True, {"ok": True, "ca_cert": "/ca"}))
    monkeypatch.setattr(wr, "curl_through", lambda port, ca, run: (True, "404"))
    ok, detail = wr.LiveMoveOps(runner=LaunchctlList(101), uid=501).healthy(SVC, 100)
    assert ok and "pid 101" in detail


# -- HAL#1019: tell the operator when a pinned wire needs attention -------------------

def test_a_wire_that_needs_attention_is_told_once_a_day(tmp_path):
    from lib.hal.notification import NotificationHub
    hub, state = NotificationHub(), tmp_path / "notices.json"
    problems = ["the pin is 59 days older than main (limit 14)"]
    assert wr.notify_attention(SVC, problems, hub=hub, state=state, today="2026-12-14") is True
    assert wr.notify_attention(SVC, problems, hub=hub, state=state, today="2026-12-14") is False
    assert wr.notify_attention(SVC, problems, hub=hub, state=state, today="2026-12-15") is True
    told = hub.recent(10, wr.ATTENTION_EVENT)
    assert len(told) == 2 and told[0].severity == "warning"
    assert LIVE in told[0].message and "59 days" in told[0].message


def test_a_wire_with_no_problems_is_never_told(tmp_path):
    from lib.hal.notification import NotificationHub
    hub = NotificationHub()
    assert wr.notify_attention(SVC, [], hub=hub, state=tmp_path / "n.json", today="2026-12-14") is False
    assert hub.recent(10) == []


def test_each_wire_gets_its_own_daily_notice(tmp_path):
    from lib.hal.notification import NotificationHub
    hub, state = NotificationHub(), tmp_path / "n.json"
    vps = wr.Service("hal-wire", "systemd", 4011, Path("/p"), "py")
    assert wr.notify_attention(SVC, ["x"], hub=hub, state=state, today="2026-12-14") is True
    assert wr.notify_attention(vps, ["x"], hub=hub, state=state, today="2026-12-14") is True


def test_two_overlapping_checks_tell_the_operator_once(tmp_path):
    """Codex on HAL#1022: a scheduled and a manual check that overlap must not both
    send today's notice. The hub sleeps inside notify to widen the race window."""
    import threading
    from lib.hal.notification import NotificationHub

    class SlowHub(NotificationHub):
        def notify(self, *args, **kwargs):
            time.sleep(0.2)
            return super().notify(*args, **kwargs)

    hub, state = SlowHub(), tmp_path / "notices.json"
    barrier, results = threading.Barrier(2), []

    def check():
        barrier.wait()
        results.append(wr.notify_attention(SVC, ["x"], hub=hub, state=state, today="2026-12-14"))

    threads = [threading.Thread(target=check) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [False, True]
    assert len(hub.recent(10, wr.ATTENTION_EVENT)) == 1


# -- HAL#1021: the trial wire gets a throwaway HOME, as the test gate does -----------------

def test_the_trial_wire_runs_with_a_home_inside_the_rehearsal_folder_and_its_own_user_site(
        tmp_path):
    """Code under rehearsal is untrusted, so code that finds its home through ``~``
    must land in the rehearsal's own folder, never the live one."""
    import site
    wire = wr.LiveTrialWire(python=sys.executable, log_dir=tmp_path)
    code, home = stand_in_code(tmp_path / "code"), tmp_path / "home"
    home.mkdir()
    with running_stand_in(wire, code, home) as (_, port):
        ok, health = wire.wait_health(port, timeout=20)
        assert ok, health
        assert Path(health["home"]).resolve().is_relative_to(home.resolve())
        assert health["home"] != str(Path.home())
        assert health["userbase"] == site.getuserbase()


def test_a_trial_wire_that_writes_the_live_stop_marker_fails_the_rehearsal(tmp_path):
    marker = tmp_path / "live" / "state" / "hal" / "account-switch.off"
    files, wire, events = trial({"live_marker": marker}, writes=marker)
    result = run_trial(files, wire)
    assert not result.ok
    assert "live stop marker" in result.summary() and "account_switch on" in result.summary()
    assert events[-3:] == ["stop", "drop", "remove"]


def test_a_stop_marker_that_was_there_before_the_rehearsal_is_not_blamed_on_it(tmp_path):
    marker = tmp_path / "live" / "state" / "hal" / "account-switch.off"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}")
    files, wire, _ = trial({"live_marker": marker})
    assert run_trial(files, wire).ok


def test_a_live_marker_that_cannot_be_read_is_a_failed_step_never_an_exception(
        tmp_path, monkeypatch):
    """HAL#1025: Python 3.11 to 3.13 raise PermissionError from Path.exists on an
    unreadable path (3.14 returns False), and the VPS runs 3.12. Every error in a
    rehearsal becomes a step, the marker's too, and nothing is touched."""
    marker = tmp_path / "live" / "account-switch.off"
    real_exists = Path.exists

    def unreadable(self, *args, **kwargs):
        if self == marker:
            raise PermissionError(13, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", unreadable)
    files, wire, events = trial({"live_marker": marker})
    result = run_trial(files, wire)
    assert [(step.name, step.ok) for step in result.steps] == [("error", False)]
    assert "PermissionError" in result.steps[0].detail and events == []


def test_a_marker_that_turns_unreadable_mid_rehearsal_fails_it_and_cleanup_still_runs(
        tmp_path, monkeypatch):
    """AGORA on HAL#1026: the marker check in the finally must never raise, or the trial
    wire, the state copy and the checkout are all left behind."""
    marker = tmp_path / "live" / "account-switch.off"
    real_exists = Path.exists
    reads = []

    def readable_once(self, *args, **kwargs):
        if self == marker:
            reads.append(1)
            if len(reads) > 1:
                raise PermissionError(13, "Permission denied", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", readable_once)
    files, wire, events = trial({"live_marker": marker})
    result = run_trial(files, wire)
    failed = [step for step in result.steps if not step.ok]
    assert [step.name for step in failed] == ["live state"]
    assert "could not read the live stop marker" in failed[0].detail
    assert events[-3:] == ["stop", "drop", "remove"]


def test_cleanup_runs_even_when_the_marker_check_fails_in_an_unexpected_way(
        tmp_path, monkeypatch):
    """AGORA round two on HAL#1026: whatever the second read raises, the trial wire,
    the state copy and the checkout are cleaned up before the error surfaces."""
    marker = tmp_path / "live" / "account-switch.off"
    real_exists = Path.exists
    reads = []

    def odd_second_read(self, *args, **kwargs):
        if self == marker:
            reads.append(1)
            if len(reads) > 1:
                raise ValueError("embedded null byte")
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", odd_second_read)
    files, wire, events = trial({"live_marker": marker})
    with pytest.raises(ValueError):
        run_trial(files, wire)
    assert events[-3:] == ["stop", "drop", "remove"]

