"""Wire releases: a record of every move of a wire, a rehearsal before it, a way back after.

Why this exists. Sessions on a Mac reach Anthropic through one HAL wire,
``com.hal.wire.4011``. It runs from a pinned worktree
(``~/.hal-worktrees/wire-live``) so that branch work in ``~/.hal`` never changes
the code that sessions run through. The pin did its job and hid its age. It stayed
on a commit from 15 October, 142 commits behind main, until 13 December. Then one
move took every session across all 142 commits at once. Nothing recorded that
move, nothing rehearsed it, and no command could undo it.

This module adds the three missing pieces:

* A record: ``$HAL_HOME/state/hal/wire-releases.jsonl`` holds one row per move.
  Each row says where the pin came from, where it went and how the move ended.
* A rehearsal: the target code starts on a spare loopback port against a copy of
  today's ``state/hal`` and ``config``, with its own throwaway CA in a file
  store. It is probed through ``/health`` and one request to the API, then
  stopped. It touches no live wire, no live state and no keychain entry. A
  rehearsal of an older commit is the backward-compatibility test of a rollback,
  because it runs old code against the state that new code wrote.
* A way back: ``rollback`` moves the pin to where the current release came from,
  after a rehearsal of that target. A detached process makes the move. It checks
  the wire, and returns to the old pin when the new one does not serve.

``status --check`` exits 1 when a pinned wire needs attention. That happens when
the pin is too far behind ``origin/main`` (50 commits or 14 days by default),
when the pin moved but the process never restarted, or when the wire does not
answer.

Commands: ``python -m lib.hal.wire_release status|rehearse|release|rollback``.
A move of a wire that sessions route through always runs detached, so the move
finishes, verifies and rolls back on its own even when its caller goes away.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import platform
import plistlib
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from xml.parsers.expat import ExpatError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from lib.hal.account_switch import OFF_MARKER_NAME as OFF_MARKER

try:
    import fcntl
except ImportError:  # Windows: a move is refused there; status and rehearsals still work
    fcntl = None

LOG_NAME = "wire-releases.jsonl"
MOVE_OUTPUT = "wire-release-move.log"
WIRE_MODULE = "lib.hal.wire_proxy"
DEFAULT_PORT = 4011
E2E_URL = "https://api.anthropic.com/"
E2E_EXPECTED = "404"
CA_RELATIVE = Path("state") / "wire-ca" / "hal-wire-ca.pem"
COPIED = (Path("state") / "hal", Path("config"))
PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
              "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")
GATE_PATTERNS = ("test_wire_*.py", "test_account_*.py", "test_auth_signal.py",
                 "test_limits_json_writers.py")
LIVE = "live"
FAILED_RESULTS = ("rolled-back", "broken")
ATTENTION_EVENT = "wire_release.attention"
NOTICE_STATE = "wire-release-notices.json"
TRIAL_HOME = "trial-home"
MAX_COMMITS = 50
MAX_DAYS = 14.0
HEALTH_TIMEOUT_S = 30.0
NEW_PID_TIMEOUT_S = 30.0
TEST_TIMEOUT_S = 1200
MOVE_WAIT_S = 180.0

Runner = Callable[..., subprocess.CompletedProcess]


class ReleaseError(RuntimeError):
    """A refusal the operator can act on; the message says what to do."""


class WireBusy(ReleaseError):
    """Another move of the same wire holds its lock."""


# -- what a wire service is --------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Service:
    """One wire process as its service manager starts it."""

    name: str
    manager: str
    port: int
    workdir: Path
    python: str

    def pinned(self, hal_home: Path) -> bool:
        """True when the wire runs from its own worktree, not from the HAL checkout.

        Only a pinned wire keeps its code when other work moves ``~/.hal``."""
        return Path(self.workdir).resolve() != Path(hal_home).resolve()


def _port_from_args(args: Sequence[str]) -> int:
    if "--port" in args:
        index = list(args).index("--port")
        if index + 1 < len(args):
            return int(args[index + 1])
    return DEFAULT_PORT


def _wire_service(name: str, manager: str, args: Sequence[str],
                  workdir: Optional[str]) -> Optional[Service]:
    if not args or WIRE_MODULE not in args or not workdir:
        return None
    return Service(name=name, manager=manager, port=_port_from_args(args),
                   workdir=Path(workdir), python=str(args[0]))


def service_from_plist(data: Mapping[str, Any]) -> Optional[Service]:
    """The wire a launchd job runs, or None when the job runs something else."""
    return _wire_service(str(data.get("Label", "")), "launchd",
                         list(data.get("ProgramArguments") or []),
                         data.get("WorkingDirectory"))


def service_from_unit(name: str, text: str) -> Optional[Service]:
    """The wire a systemd unit runs (``systemctl --user cat`` text), or None."""
    fields = {}
    for line in text.splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key in ("WorkingDirectory", "ExecStart"):
            fields[key] = value.strip()
    return _wire_service(name, "systemd", shlex.split(fields.get("ExecStart", "")),
                         fields.get("WorkingDirectory"))


def restart_argv(service: Service, *, uid: int) -> list:
    """The one command that restarts this service under its own manager."""
    if service.manager == "launchd":
        return ["launchctl", "kickstart", "-k", f"gui/{uid}/{service.name}"]
    return ["systemctl", "--user", "restart", service.name]


def parse_launchctl_pid(text: str, label: str) -> Optional[int]:
    """The pid ``launchctl list`` shows for exactly ``label``; None when it is not running."""
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[2].strip() == label:
            return int(parts[0]) if parts[0].strip().isdigit() else None
    return None


def parse_lstart(text: str) -> float:
    """Epoch seconds from ``ps -o lstart=`` output, read in local time."""
    return time.mktime(time.strptime(" ".join(text.split()), "%a %b %d %H:%M:%S %Y"))


def restart_pending(*, process_started: float, pin_moved: float) -> bool:
    """True when the pin moved after the process started, so the process runs older code.

    Both clocks have whole-second resolution, so a move in the same second as
    the start, or the second before it, counts as already running."""
    return pin_moved > process_started + 1.0


def pending_state(*, started: Optional[float], moved: Optional[float]) -> Optional[bool]:
    """Whether the wire still runs code older than its pin; None when that cannot be told.

    An unreadable start time (``ps`` failed or printed something else) or move
    time is unknown, never "all clear": that unknown is exactly the case a
    stale-restart check exists to catch."""
    if started is None or moved is None:
        return None
    return restart_pending(process_started=started, pin_moved=moved)


# -- the record, and where a rollback goes -----------------------------------------

@dataclasses.dataclass(frozen=True)
class Row:
    """One move of one wire's pin, and how it ended."""

    at: str
    service: str
    kind: str
    from_sha: str
    to_sha: str
    result: str
    detail: str = ""


def log_path(hal_home: Path) -> Path:
    return Path(hal_home) / "state" / "hal" / LOG_NAME


def append_log(path: Path, row: Row) -> None:
    """Append one row and flush it to disk before returning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dataclasses.asdict(row), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _row_from(line: str) -> Optional[Row]:
    try:
        return Row(**json.loads(line))
    except (ValueError, TypeError):
        return None


def read_log(path: Path) -> list:
    """Every readable row in order. A damaged line is skipped, never fatal."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    return [row for row in map(_row_from, lines) if row is not None]


def previous_head(reflog: Sequence[str]) -> Optional[str]:
    """The newest different commit in ``git reflog --format='%H %gs'`` lines, newest first."""
    shas = [line.split()[0] for line in reflog if line.strip()]
    for sha in shas[1:]:
        if sha != shas[0]:
            return sha
    return None


def rollback_target(rows: Sequence[Row], service: str, *, head: str,
                    reflog_previous: Optional[str]) -> tuple:
    """Where a rollback of ``service`` goes from ``head``: ``(sha, source)`` or ``(None, why)``.

    The record wins: the target is where the newest live release onto ``head``
    came from. When ``head`` is where a rollback landed and nothing older is
    recorded, there is no target, because the pin's own history would point
    forward again. With no record at all, the pin's history names the target."""
    landed = [r for r in rows if r.service == service and r.result == LIVE and r.to_sha == head]
    releases = [r for r in landed if r.kind == "release"]
    if releases:
        return releases[-1].from_sha, "log"
    if landed:
        return None, ("this pin is where a rollback landed and no earlier release is "
                      "recorded; name a target with --to <commit>")
    if reflog_previous and reflog_previous in _rejected(rows, service):
        return None, (f"the pin's history points at {reflog_previous[:12]}, a move that failed "
                      "and went back; name a target with --to <commit>")
    if reflog_previous:
        return reflog_previous, "reflog"
    return None, "no earlier pin is recorded; name a target with --to <commit>"


def _rejected(rows: Sequence[Row], service: str) -> set:
    """Commits a move of ``service`` tried and gave up on: never a way back."""
    return {r.to_sha for r in rows if r.service == service and r.result in FAILED_RESULTS}


# -- when a pin is too old to stay quiet ---------------------------------------------

def _days_text(days: float) -> str:
    return f"{round(days, 1):g}"


def drift_reasons(*, commits: int, days: float, max_commits: int, max_days: float) -> list:
    """Why a pin is too far behind main; empty when it is within both limits."""
    reasons = []
    if commits > max_commits:
        reasons.append(f"main is {commits} commits ahead of this pin (limit {max_commits})")
    if days > max_days:
        reasons.append(f"the pin is {_days_text(days)} days older than main "
                       f"(limit {_days_text(max_days)})")
    return reasons


def check_problems(*, commits: int, days: float, pending: Optional[bool], healthy: bool,
                   max_commits: int, max_days: float) -> list:
    """Everything ``status --check`` fails a pinned wire for. ``pending`` is None when
    it cannot be told, which fails the check rather than passing it."""
    problems = drift_reasons(commits=commits, days=days, max_commits=max_commits,
                             max_days=max_days)
    if pending is None:
        problems.append("could not tell whether the wire runs its pinned code: its start "
                        "time or the pin's move time could not be read")
    elif pending:
        problems.append("the pin moved after the wire started, so the wire still runs "
                        "the code it started with")
    if not healthy:
        problems.append("the wire did not answer /health")
    return problems


def notify_attention(service: Service, problems: Sequence[str], *, hub: Any, state: Path,
                     today: str) -> bool:
    """Tell the operator that ``service`` needs attention, at most once a day per wire.

    The notice goes into HAL's notification history, which GRIP's forwarder
    (``bin/grip-hal-notices``) carries to the operator's /notify backends. True
    when a notice was written. The day's check, the notice and the day's mark
    happen under one lock, so a scheduled and a manual check that overlap tell
    the operator once and keep every other wire's mark."""
    if not problems:
        return False
    with _held(Path(state).with_name(Path(state).name + ".lock")):
        told = _read_json(state)
        if told.get(service.name) == today:
            return False
        hub.notify(ATTENTION_EVENT,
                   f"{service.name} needs attention: {'; '.join(problems)}. "
                   "To see more: hal-wire-release status",
                   severity="warning", service=service.name, problems=list(problems))
        hub.save_history()
        told[service.name] = today
        _write_json(state, told)
    return True


@contextlib.contextmanager
def _held(lock: Path) -> Iterator[None]:
    """Wait for ``lock``'s exclusive lock and hold it for the block."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".partial")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.write(json.dumps(data, sort_keys=True))
    os.replace(partial, path)


# -- moving a live pin ---------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _why(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _record(path: Path, row: Row) -> Row:
    append_log(path, row)
    return row


def _restart_and_verify(service: Service, ops: Any) -> tuple:
    try:
        old_pid = ops.pid(service)
        ops.restart(service)
        return ops.healthy(service, old_pid)
    except Exception as exc:  # a failed lookup or restart is an unhealthy wire, never a crash
        return False, _why(exc)


def _go_back(service: Service, sha: str, ops: Any) -> tuple:
    try:
        ops.switch(service.workdir, sha)
    except Exception as exc:
        return False, _why(exc)
    return _restart_and_verify(service, ops)


def lock_path(log: Path, service: Service) -> Path:
    return Path(log).parent / f"wire-release-{service.name}.lock"


@contextlib.contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Hold ``path``'s exclusive lock for the block, or raise WireBusy at once."""
    if fcntl is None:
        raise ReleaseError("moving a wire needs a POSIX file lock, which this platform lacks")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WireBusy(f"the lock {path} is held") from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def move(service: Service, to_sha: str, *, kind: str, ops: Any, log_path: Path,
         clock: Callable[[], str] = _now) -> Row:
    """Move ``service``'s pin to ``to_sha``, verify it, and go back when it does not serve.

    ``ops`` supplies ``head``, ``switch``, ``pid``, ``restart`` and ``healthy``.
    Every outcome but "unchanged" is recorded. "refused" means the pin never
    moved, "rolled-back" means the old pin serves again, and "broken" means
    neither pin was proved to serve, which needs a person at once.

    One move of a wire runs at a time: the whole move, from reading the pin to
    recording the outcome, holds the wire's lock, and a second move is refused
    at once rather than interleaved with the first."""
    try:
        with exclusive(lock_path(log_path, service)):
            return _move_locked(service, to_sha, kind=kind, ops=ops, log_path=log_path,
                                clock=clock)
    except WireBusy as exc:
        return _record(log_path, Row(clock(), service.name, kind, "unknown", to_sha, "refused",
                                     f"another move of {service.name} is running ({exc})"))


def _move_locked(service: Service, to_sha: str, *, kind: str, ops: Any, log_path: Path,
                 clock: Callable[[], str]) -> Row:
    try:
        from_sha = ops.head(service.workdir)
    except Exception as exc:  # nothing has moved yet; say so instead of vanishing
        return _record(log_path, Row(clock(), service.name, kind, "unknown", to_sha,
                                     "refused", _why(exc)))

    def row(result: str, detail: str) -> Row:
        return Row(clock(), service.name, kind, from_sha, to_sha, result, detail)

    if from_sha == to_sha:
        return row("unchanged", "already live")
    try:
        ops.switch(service.workdir, to_sha)
    except Exception as exc:
        return _record(log_path, row("refused", _why(exc)))
    ok, detail = _restart_and_verify(service, ops)
    if ok:
        return _record(log_path, row(LIVE, detail))
    back_ok, back_detail = _go_back(service, from_sha, ops)
    result = "rolled-back" if back_ok else "broken"
    return _record(log_path, row(result, f"{detail}; back on {from_sha[:12]}: {back_detail}"))


# -- rehearsing a target -------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Step:
    name: str
    ok: bool
    detail: str


@dataclasses.dataclass
class Rehearsal:
    """The steps of one rehearsal; it passed only when every step passed."""

    sha: str
    steps: list

    @property
    def ok(self) -> bool:
        return bool(self.steps) and all(step.ok for step in self.steps)

    def summary(self) -> str:
        return "; ".join(f"{step.name}: {step.detail}" for step in self.steps)

    def report(self) -> str:
        lines = [f"rehearsal of {self.sha[:12]} {'passed' if self.ok else 'FAILED'}"]
        lines += [f"  {'ok' if step.ok else 'NO'}  {step.name}: {step.detail}"
                  for step in self.steps]
        return "\n".join(lines)


def rehearsal_env(base: Mapping[str, str], home: Path) -> dict:
    """The trial wire's environment: its own home, a file CA, no proxy, no live code path."""
    env = {key: value for key, value in base.items()
           if key not in PROXY_VARS and key != "PYTHONPATH"}
    env.update(HAL_HOME=str(home), HAL_WIRE_CA_STORE="file",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def isolate_home(env: dict, throwaway: Path, *, python: str, runner: Runner) -> dict:
    """``env`` with HOME moved into ``throwaway`` and ``python``'s own user site kept.

    Code under rehearsal is untrusted until it passes, so code that finds its home
    through ``~`` must land in a throwaway folder, never the live one: on 13
    December a mutant of that lookup wrote the live stop marker. The user base is
    probed with the real HOME first, so user-site packages such as pytest stay
    importable. The test gate and the trial wire both use it (HAL#1021)."""
    probe = runner([python, "-c", "import site; print(site.getuserbase())"],
                   capture_output=True, text=True, timeout=30)
    userbase = (probe.stdout or "").strip()
    if probe.returncode == 0 and userbase:
        env["PYTHONUSERBASE"] = userbase
    env["HOME"] = str(throwaway)
    return env


def _live_state_steps(marker: Path, before: bool) -> list:
    """A failed step when the trial wire wrote the live stop marker, or when the marker
    can no longer be read (an OSError); none otherwise. It runs in rehearse()'s
    finally, while the trial wire still runs, and the cleanup runs after it whatever
    it raises, so nothing is left behind (AGORA on HAL#1026)."""
    if before:
        return []
    try:
        written = marker.exists()  # raises on Python 3.11-3.13 when unreadable
    except OSError as exc:
        return [Step("live state", False,
                     f"could not read the live stop marker {marker}: {_why(exc)}")]
    if not written:
        return []
    return [Step("live state", False,
                 f"the trial wire wrote the live stop marker {marker}, so switching is off "
                 "until: python -m lib.hal.account_switch on")]


def _switch_step(reported: Optional[str], expected: Optional[str]) -> Step:
    if reported is None or expected is None:
        return Step("account_switch", True, "not reported, so nothing to compare")
    if reported != expected:
        return Step("account_switch", False,
                    f"reads {reported!r} from the copied state; the live wire reads {expected!r}")
    return Step("account_switch", True, f"reads {reported!r}, as the live wire does")


def _probe(wire: Any, port: int, home: Path, expect_switch: Optional[str], steps: list) -> None:
    ok, health = wire.wait_health(port)
    steps.append(Step("health", ok, "answered" if ok else f"no healthy answer: {health}"))
    if not ok:
        return
    ca_cert = health.get("ca_cert") or str(Path(home) / CA_RELATIVE)
    if not Path(ca_cert).resolve().is_relative_to(Path(home).resolve()):
        steps.append(Step("isolation", False, f"not isolated: it serves the CA at {ca_cert}"))
        return
    switch = _switch_step(health.get("account_switch"), expect_switch)
    steps.append(switch)
    if not switch.ok:
        return
    reached, status = wire.e2e(port, ca_cert)
    steps.append(Step("end to end", reached, f"api.anthropic.com answered {status}"))


def _clean(files: Any, wire: Any, code: Any, home: Any, handle: Any, steps: list) -> None:
    for action, target, what in ((wire.stop, handle, "stop the trial wire"),
                                 (files.drop_home, home, "remove the state copy"),
                                 (files.remove_worktree, code, "remove the checkout")):
        if target is None:
            continue
        try:
            action(target)
        except Exception as exc:
            steps.append(Step("cleanup", False, f"could not {what}: {_why(exc)}"))


def rehearse(sha: str, *, files: Any, wire: Any, expect_switch: Optional[str] = None,
             tests: bool = False) -> Rehearsal:
    """Check out ``sha``, optionally run its wire tests, start it against a copy of
    today's state, probe it, and clean everything up whatever happened. Every error
    becomes a failed step, reading the live stop marker's included (HAL#1025)."""
    steps: list = []
    code = home = handle = marker = None
    marker_before = False
    try:
        marker = Path(files.live_marker)
        marker_before = marker.exists()  # raises on Python 3.11-3.13 when unreadable
        code = files.add_worktree(sha)
        steps.append(Step("checkout", True, str(code)))
        home = files.copy_home()
        steps.append(Step("state copy", True, str(home)))
        if tests:
            passed, detail = files.run_tests(code)
            steps.append(Step("tests", passed, detail))
            if not passed:
                return Rehearsal(sha, steps)
        port = wire.free_port()
        handle = wire.start(code, home, port)
        steps.append(Step("start", True, f"port {port}"))
        _probe(wire, port, home, expect_switch, steps)
    except Exception as exc:
        steps.append(Step("error", False, _why(exc)))
    finally:
        try:
            if handle is not None:  # checked while the trial wire still runs
                steps.extend(_live_state_steps(marker, marker_before))
        finally:
            _clean(files, wire, code, home, handle, steps)
    return Rehearsal(sha, steps)


def guarded_move(service: Service, target: str, kind: str, *,
                 rehearse_fn: Callable[[str], Rehearsal],
                 move_fn: Callable[[Service, str, str], int]) -> int:
    """Rehearse ``target`` first; touch the live wire only when the rehearsal passed."""
    rehearsal = rehearse_fn(target)
    print(rehearsal.report())
    if not rehearsal.ok:
        print(f"{kind} refused: the rehearsal of {target[:12]} failed, "
              "so the live wire was not touched")
        return 1
    return move_fn(service, target, kind)


# -- the real pieces -----------------------------------------------------------------

def _without_proxies(base: Mapping[str, str], *drop: str) -> dict:
    return {key: value for key, value in base.items()
            if key not in PROXY_VARS and key not in drop}


def _last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _git_out(run: Runner, cwd: Path, *args: str) -> str:
    done = run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(cwd), *args],
               capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise ReleaseError((done.stderr or "").strip() or f"git {args[0]} failed in {cwd}")
    return (done.stdout or "").strip()


def get_health(port: int, timeout: float = 3.0) -> dict:
    """One ``/health`` answer from a loopback wire, never through any proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=timeout) as answer:
            body = json.loads(answer.read().decode("utf-8") or "{}")
    except (OSError, ValueError) as exc:
        return {"error": _why(exc)}
    return body if isinstance(body, dict) else {"error": "the health answer was not an object"}


def wait_health(port: int, timeout: float = HEALTH_TIMEOUT_S) -> tuple:
    """Poll ``/health`` until it says ok or ``timeout`` passes."""
    deadline = time.monotonic() + timeout
    last: Any = "no answer"
    while time.monotonic() < deadline:
        answer = get_health(port)
        if answer.get("ok") is True:
            return True, answer
        last = answer.get("error", answer)
        time.sleep(0.25)
    return False, {"ok": False, "error": str(last)}


def curl_through(port: int, ca_cert: str, run: Runner = subprocess.run) -> tuple:
    """Send one request to the API through the wire on ``port``; the root answers 404."""
    done = run(["curl", "--silent", "--output", "/dev/null", "--write-out", "%{http_code}",
                "--max-time", "20", "--cacert", str(ca_cert),
                "--proxy", f"http://127.0.0.1:{port}", E2E_URL],
               capture_output=True, text=True, env=_without_proxies(os.environ), timeout=40)
    status = (done.stdout or "").strip() or "no status"
    if done.returncode != 0:  # a 404 header over a truncated or stalled reply is no pass
        return False, f"{status} (curl exit {done.returncode})"
    return status == E2E_EXPECTED, status


class LiveFiles:
    """The rehearsal's files: a throwaway checkout of the target and a copy of today's state."""

    def __init__(self, *, hal_home: Path, python: str = sys.executable,
                 runner: Runner = subprocess.run):
        self.hal_home = Path(hal_home)
        self.python = python
        self._run = runner

    def add_worktree(self, sha: str) -> Path:
        code = Path(tempfile.mkdtemp(prefix="hal-rehearsal-code-")) / "code"
        _git_out(self._run, self.hal_home, "worktree", "add", "--detach", str(code), sha)
        return code

    def remove_worktree(self, code: Path) -> None:
        try:
            _git_out(self._run, self.hal_home, "worktree", "remove", "--force", str(code))
        finally:
            shutil.rmtree(Path(code).parent, ignore_errors=True)

    def copy_home(self) -> Path:
        """A private (0700) copy of ``state/hal`` and ``config``: no CA, no locks, no bulk."""
        home = Path(tempfile.mkdtemp(prefix="hal-rehearsal-home-"))
        for relative in COPIED:
            source = self.hal_home / relative
            if source.is_dir():
                shutil.copytree(source, home / relative,
                                ignore=shutil.ignore_patterns("*.lock"))
        return home

    def drop_home(self, home: Path) -> None:
        shutil.rmtree(home)

    @property
    def live_marker(self) -> Path:
        """The live stop marker, which no rehearsal may write."""
        return self.hal_home / "state" / "hal" / OFF_MARKER

    def run_tests(self, code: Path) -> tuple:
        """The target's own wire, account, signal and limit tests, run at the target under
        the interpreter that runs the wire, so a pass means the wire's runtime passes.

        The target's code is untrusted until it passes, so its tests run with a
        throwaway HOME as well as no HAL_HOME: code that finds its home through
        ``~`` lands in the throwaway folder, never in the live one. On 13 December
        a mutant of that lookup wrote the live stop marker during a test run and
        turned switching off; a marker that appears during the gate fails it."""
        found = sorted({str(path.relative_to(code)) for pattern in GATE_PATTERNS
                        for path in (Path(code) / "tests").glob(pattern)})
        if not found:
            return False, "no wire tests exist at this commit"
        marker = self.live_marker
        marker_before = marker.exists()
        throwaway = Path(tempfile.mkdtemp(prefix="hal-gate-home-"))
        try:
            done = self._run([self.python, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                              *found], cwd=str(code), capture_output=True, text=True,
                             env=self._gate_env(throwaway), timeout=TEST_TIMEOUT_S)
        finally:
            shutil.rmtree(throwaway, ignore_errors=True)
        if marker.exists() and not marker_before:
            return False, (f"the tests wrote the live stop marker {marker}, so switching is off "
                           "until: python -m lib.hal.account_switch on")
        summary = _last_line(done.stdout) or f"pytest exit {done.returncode}"
        noun = "test file" if len(found) == 1 else "test files"
        return done.returncode == 0, f"{len(found)} {noun}: {summary}"

    def _gate_env(self, throwaway: Path) -> dict:
        return isolate_home(_without_proxies(os.environ, "HAL_HOME", "PYTHONPATH"), throwaway,
                            python=self.python, runner=self._run)


class LiveTrialWire:
    """The target code started as a wire on a spare loopback port, then stopped. Its HOME
    is a folder inside the rehearsal's state copy, removed with it (HAL#1021)."""

    def __init__(self, *, python: str, log_dir: Optional[Path] = None,
                 runner: Runner = subprocess.run):
        self.python = python
        self.last_log: Optional[Path] = None
        self._log_dir = Path(log_dir) if log_dir is not None else Path(tempfile.gettempdir())
        self._run = runner

    def free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    def start(self, code: Path, home: Path, port: int) -> subprocess.Popen:
        self.last_log = self._log_dir / f"hal-rehearsal-wire-{port}.log"
        trial_home = Path(home) / TRIAL_HOME
        trial_home.mkdir(exist_ok=True)
        env = isolate_home(rehearsal_env(os.environ, home), trial_home,
                           python=self.python, runner=self._run)
        with self.last_log.open("ab") as log:
            return subprocess.Popen(
                [self.python, "-m", WIRE_MODULE, "--port", str(port), "--no-reclaim"],
                cwd=str(code), env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def stop(self, process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

    def wait_health(self, port: int, timeout: float = HEALTH_TIMEOUT_S) -> tuple:
        return wait_health(port, timeout)

    def e2e(self, port: int, ca_cert: str) -> tuple:
        return curl_through(port, ca_cert, self._run)


class LiveMoveOps:
    """git, the service manager and the probes, for a move of a live pin."""

    def __init__(self, *, runner: Runner = subprocess.run, uid: Optional[int] = None):
        self._run = runner
        self._uid = os.getuid() if uid is None else uid

    def head(self, workdir: Path) -> str:
        return _git_out(self._run, workdir, "rev-parse", "HEAD")

    def switch(self, workdir: Path, sha: str) -> None:
        if _git_out(self._run, workdir, "status", "--porcelain", "--untracked-files=no"):
            raise ReleaseError(f"the pin at {workdir} has local changes, so it was not moved")
        _git_out(self._run, workdir, "switch", "--quiet", "--detach", sha)

    def pid(self, service: Service) -> Optional[int]:
        if service.manager == "launchd":
            done = self._run(["launchctl", "list"], capture_output=True, text=True, timeout=20)
            return parse_launchctl_pid(done.stdout or "", service.name)
        done = self._run(["systemctl", "--user", "show", "-p", "MainPID", "--value", service.name],
                         capture_output=True, text=True, timeout=20)
        value = (done.stdout or "").strip()
        return int(value) if value.isdigit() and value != "0" else None

    def restart(self, service: Service) -> None:
        done = self._run(restart_argv(service, uid=self._uid), capture_output=True, text=True,
                         timeout=60)
        if done.returncode != 0:
            raise ReleaseError((done.stderr or "").strip() or f"restart of {service.name} failed")

    def healthy(self, service: Service, old_pid: Optional[int]) -> tuple:
        """A new process, a healthy ``/health`` and one request through to the API."""
        deadline = time.monotonic() + NEW_PID_TIMEOUT_S
        new_pid = None
        while new_pid is None and time.monotonic() < deadline:
            pid = self.pid(service)
            new_pid = pid if pid is not None and pid != old_pid else None
            time.sleep(0 if new_pid else 0.5)
        if new_pid is None:
            return False, f"no new process replaced pid {old_pid}"
        ok, health = wait_health(service.port)
        if not ok:
            return False, f"pid {new_pid} did not answer /health: {health.get('error')}"
        reached, status = curl_through(service.port, str(health.get("ca_cert", "")), self._run)
        return reached, f"pid {new_pid} serves; api.anthropic.com answered {status}"


# -- finding the wires on this machine -----------------------------------------------

def hal_home() -> Path:
    return Path(os.environ.get("HAL_HOME") or Path.home() / ".hal")


def launchd_services(folder: Path) -> list:
    """Every wire among the launchd jobs in ``folder``.

    Other apps keep their own jobs here, and some are not valid XML, which
    plistlib reports as ``ExpatError``, not ``ValueError``. Those are skipped."""
    services = []
    for plist in sorted(folder.glob("*.plist")):
        try:
            with plist.open("rb") as handle:
                service = service_from_plist(plistlib.load(handle))
        except (OSError, ValueError, ExpatError):
            continue
        if service is not None:
            services.append(service)
    return services


def discover(run: Runner = subprocess.run) -> list:
    """Every wire this machine's service manager runs."""
    if platform.system() == "Darwin":
        return launchd_services(Path.home() / "Library" / "LaunchAgents")
    done = run(["systemctl", "--user", "cat", "hal-wire"], capture_output=True, text=True,
               timeout=20)
    service = service_from_unit("hal-wire", done.stdout or "") if done.returncode == 0 else None
    return [service] if service else []


def pick_service(services: Sequence[Service], home: Path, name: Optional[str], *,
                 need_pin: bool) -> Service:
    """The named wire, else the only pinned one, else (for a rehearsal) the only one."""
    if name:
        chosen = [s for s in services if s.name == name]
    else:
        pinned = [s for s in services if s.pinned(home)]
        chosen = pinned or ([] if need_pin else list(services))
    if len(chosen) != 1:
        names = ", ".join(s.name for s in services) or "none"
        raise ReleaseError(f"name one wire with --service (wires here: {names})")
    if need_pin and not chosen[0].pinned(home):
        raise ReleaseError(f"{chosen[0].name} runs from the HAL checkout itself, which other "
                           "work moves; pin it to its own worktree before a release or rollback")
    return chosen[0]


def resolve(home: Path, ref: str, run: Runner = subprocess.run) -> str:
    try:
        return _git_out(run, home, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    except ReleaseError:
        raise ReleaseError(f"{ref} is not a commit in {home}; run git fetch first if it is new")


# -- status --------------------------------------------------------------------------

def _commit_time(run: Runner, home: Path, ref: str) -> float:
    return float(_git_out(run, home, "log", "-1", "--format=%ct", ref))


def _pin_moved(run: Runner, workdir: Path) -> Optional[float]:
    token = _git_out(run, workdir, "reflog", "-n", "1", "--date=unix", "--format=%gd")
    digits = token.rpartition("{")[2].rstrip("}")
    return float(digits) if digits.isdigit() else None


def _started(run: Runner, pid: Optional[int]) -> Optional[float]:
    if pid is None:
        return None
    done = run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True,
               env=dict(os.environ, LC_ALL="C"), timeout=20)
    try:
        return parse_lstart(done.stdout)
    except ValueError:
        return None


def _utc(epoch: Optional[float]) -> str:
    if epoch is None:
        return "unknown"
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def pin_facts(service: Service, home: Path, run: Runner = subprocess.run) -> dict:
    """What one wire runs, how old it is, and where a rollback would take it."""
    ops = LiveMoveOps(runner=run)
    head = ops.head(service.workdir)
    commits = int(_git_out(run, home, "rev-list", "--count", f"{head}..origin/main") or 0)
    days = max(0.0, (_commit_time(run, home, "origin/main") - _commit_time(run, home, head)) / 86400)
    pid = ops.pid(service)
    started, moved = _started(run, pid), _pin_moved(run, service.workdir)
    healthy, health = wait_health(service.port, timeout=3.0)
    reflog = _git_out(run, service.workdir, "reflog", "-n", "50", "--format=%H %gs").splitlines()
    target, source = rollback_target(read_log(log_path(home)), service.name, head=head,
                                     reflog_previous=previous_head(reflog))
    pending = pending_state(started=started, moved=moved)
    return {"head": head, "commits": commits, "days": days, "pid": pid, "started": started,
            "pending": pending, "healthy": healthy, "switch": health.get("account_switch"),
            "target": target, "target_source": source}


def describe(service: Service, facts: Mapping[str, Any], problems: Sequence[str]) -> list:
    way_back = (f"{facts['target'][:12]}, from the {'release record' if facts['target_source'] == 'log' else 'pin history'}"
                if facts["target"] else facts["target_source"])
    lines = [f"{service.name}  {service.manager}, port {service.port}, pinned at {service.workdir}",
             f"  code      {facts['head'][:12]}; main is {facts['commits']} commits and "
             f"{_days_text(facts['days'])} days ahead (origin/main as last fetched)",
             f"  process   pid {facts['pid']}, started {_utc(facts['started'])}, "
             f"/health {'ok' if facts['healthy'] else 'NOT ok'}, account_switch {facts['switch']}",
             f"  way back  {way_back}"]
    lines += [f"  CHECK     {problem}" for problem in problems] or ["  check     ok"]
    return lines


def cmd_status(args: argparse.Namespace, home: Path) -> int:
    services = discover()
    if not services:
        print("no HAL wire service runs on this machine")
        return 1
    failing = 0
    hub = None
    if args.notify:
        from lib.hal.notification import NotificationHub
        hub = NotificationHub()
    for service in services:
        if not service.pinned(home):
            print(f"{service.name}  {service.manager}, port {service.port}, runs from the HAL "
                  "checkout itself: no pin, so moving ~/.hal changes it at its next restart")
            continue
        facts = pin_facts(service, home)
        problems = check_problems(commits=facts["commits"], days=facts["days"],
                                  pending=facts["pending"], healthy=facts["healthy"],
                                  max_commits=args.max_commits, max_days=args.max_days)
        failing += len(problems)
        print("\n".join(describe(service, facts, problems)))
        if hub is not None and notify_attention(
                service, problems, hub=hub, state=Path(home) / "state" / "hal" / NOTICE_STATE,
                today=datetime.now(timezone.utc).strftime("%Y-%m-%d")):
            print(f"  told      the operator, through HAL's notices ({ATTENTION_EVENT})")
    return 1 if args.check and failing else 0


# -- rehearse, release, rollback -----------------------------------------------------

def _package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def live_rehearsal(service: Service, sha: str, home: Path, *, tests: bool) -> Rehearsal:
    ok, health = wait_health(service.port, timeout=3.0)
    wire = LiveTrialWire(python=service.python)
    result = rehearse(sha, files=LiveFiles(hal_home=home, python=service.python), wire=wire,
                      expect_switch=health.get("account_switch") if ok else None, tests=tests)
    if wire.last_log is not None and result.ok:
        wire.last_log.unlink(missing_ok=True)
    elif wire.last_log is not None:
        result.steps.append(Step("trial wire log", False, str(wire.last_log)))
    return result


def spawn_and_wait(service: Service, target: str, kind: str, home: Path,
                   wait_s: float = MOVE_WAIT_S) -> int:
    """Run the move detached, then wait for its row in the record."""
    path = log_path(home)
    before = len(read_log(path))
    output = path.parent / MOVE_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("ab") as handle:
        subprocess.Popen([sys.executable, "-m", "lib.hal.wire_release", "_move", "--service",
                          service.name, "--to", target, "--kind", kind],
                         cwd=str(_package_root()), env=_without_proxies(os.environ),
                         stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f"the {kind} of {service.name} to {target[:12]} runs detached; output: {output}")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        mine = [r for r in read_log(path)[before:] if r.service == service.name and r.to_sha == target]
        if mine:
            print(f"{mine[-1].result}: {mine[-1].detail}")
            return 0 if mine[-1].result == LIVE else 1
        time.sleep(1.0)
    print(f"no result after {wait_s:.0f}s; run status to see where the pin is")
    return 1


def _move_target(args: argparse.Namespace, kind: str, service: Service, home: Path,
                 head: str) -> str:
    if kind == "release" or args.to:
        return resolve(home, args.ref if kind == "release" else args.to)
    reflog = _git_out(subprocess.run, service.workdir, "reflog", "-n", "50",
                      "--format=%H %gs").splitlines()
    target, why = rollback_target(read_log(log_path(home)), service.name, head=head,
                                  reflog_previous=previous_head(reflog))
    if target is None:
        raise ReleaseError(why)
    print(f"rollback target {target[:12]}, from the {'release record' if why == 'log' else 'pin history'}")
    return target


def cmd_move(args: argparse.Namespace, home: Path, kind: str) -> int:
    service = pick_service(discover(), home, args.service, need_pin=True)
    head = LiveMoveOps().head(service.workdir)
    target = _move_target(args, kind, service, home, head)
    if target == head:
        print(f"{service.name} already runs {target[:12]}; nothing to do")
        return 0
    tests = kind == "release" and not args.skip_tests
    return guarded_move(
        service, target, kind,
        rehearse_fn=lambda sha: live_rehearsal(service, sha, home, tests=tests),
        move_fn=lambda svc, sha, how: spawn_and_wait(svc, sha, how, home))


def cmd_rehearse(args: argparse.Namespace, home: Path) -> int:
    service = pick_service(discover(), home, args.service, need_pin=False)
    result = live_rehearsal(service, resolve(home, args.ref), home, tests=args.tests)
    print(result.report())
    return 0 if result.ok else 1


def cmd_internal_move(args: argparse.Namespace, home: Path) -> int:
    service = pick_service(discover(), home, args.service, need_pin=True)
    moved = move(service, args.to, kind=args.kind, ops=LiveMoveOps(), log_path=log_path(home))
    print(json.dumps(dataclasses.asdict(moved), sort_keys=True))
    return 0 if moved.result in (LIVE, "unchanged") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lib.hal.wire_release",
        description="Record, rehearse, release and roll back the HAL wire's pinned code.")
    commands = parser.add_subparsers(dest="command", required=True,
                                     metavar="{status,rehearse,release,rollback}")
    status = commands.add_parser("status", help="what each wire runs and how old it is")
    status.add_argument("--check", action="store_true", help="exit 1 when a pin needs attention")
    status.add_argument("--notify", action="store_true",
                        help="also tell the operator, once a day per wire, through HAL's notices")
    status.add_argument("--max-commits", type=int, default=MAX_COMMITS)
    status.add_argument("--max-days", type=float, default=MAX_DAYS)
    trial = commands.add_parser("rehearse", help="start REF on a spare port against a state copy")
    trial.add_argument("ref")
    trial.add_argument("--service")
    trial.add_argument("--tests", action="store_true", help="run REF's wire tests first")
    release = commands.add_parser("release", help="test, rehearse, then move the pin to REF")
    release.add_argument("ref")
    release.add_argument("--service")
    release.add_argument("--skip-tests", action="store_true")
    rollback = commands.add_parser("rollback", help="rehearse, then move back one release")
    rollback.add_argument("--to", help="a commit to go back to instead of the recorded one")
    rollback.add_argument("--service")
    internal = commands.add_parser("_move")  # the detached mover; no help line, so unlisted
    internal.add_argument("--service", required=True)
    internal.add_argument("--to", required=True)
    internal.add_argument("--kind", required=True, choices=("release", "rollback"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    home = hal_home()
    handlers = {
        "status": cmd_status,
        "rehearse": cmd_rehearse,
        "release": lambda a, h: cmd_move(a, h, "release"),
        "rollback": lambda a, h: cmd_move(a, h, "rollback"),
        "_move": cmd_internal_move,
    }
    try:
        return handlers[args.command](args, home)
    except ReleaseError as exc:
        print(f"wire_release: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
