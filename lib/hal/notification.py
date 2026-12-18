"""HAL Notification System — event-driven alerts for background operations.

Notifies users when background tasks complete, errors occur, or important
events happen. Supports multiple channels: in-process callbacks, file-based
signals, and optional webhook delivery.

Usage:
    from lib.hal.notification import NotificationHub

    hub = NotificationHub()
    hub.subscribe("task_complete", lambda n: print(n.message))
    hub.notify("task_complete", "PR #33 merged successfully")
"""
import contextlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field

from lib.hal.home import hal_home

try:
    import fcntl
except ImportError:  # Windows: saves still merge; two saves at the same instant may race
    fcntl = None


@contextlib.contextmanager
def _locked(path: str):
    """Hold an exclusive lock on ``path`` while the history is read and replaced."""
    with open(path, "a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_saved(path: str) -> list:
    """The notices already on disk; a missing or damaged file holds none."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def _key(entry: dict) -> tuple:
    return (entry.get("event"), entry.get("timestamp"), entry.get("message"))


def _merge(saved: list, mine: list) -> list:
    """Every notice on disk plus each of ``mine`` not there yet, oldest first."""
    known = {_key(entry) for entry in saved}
    # A Windows clock can give consecutive notices the same timestamp. In that
    # tie, the notice already saved by another hub is known to have reached disk
    # later than this hub's still-local notice, so keep the saved entry newer.
    merged = [entry for entry in mine if _key(entry) not in known] + saved
    return sorted(merged, key=lambda entry: entry.get("timestamp") or 0.0)


def notifications_dir() -> str:
    """``$HAL_HOME/state/hal/notifications``, resolved when called, never at
    import: a value fixed at import keeps the HAL_HOME the process started
    with, so a test that set its own would still write into that one."""
    return os.path.join(hal_home(), "state", "hal", "notifications")


@dataclass(frozen=True)
class Notification:
    """A single notification event."""
    event: str
    message: str
    severity: str = "info"  # "info", "success", "warning", "error"
    timestamp: float = 0.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event": self.event, "message": self.message,
            "severity": self.severity, "timestamp": self.timestamp or time.time(),
            "metadata": self.metadata,
        }


class NotificationHub:
    """Central notification dispatch with pub/sub."""

    def __init__(self):
        self._subscribers: dict[str, list[callable]] = {}
        self._history: list[Notification] = []
        self._max_history = 100

    def subscribe(self, event: str, callback: callable) -> None:
        """Subscribe to an event type."""
        if event not in self._subscribers:
            self._subscribers[event] = []
        self._subscribers[event].append(callback)

    def notify(self, event: str, message: str, severity: str = "info", **metadata) -> Notification:
        """Emit a notification. Calls subscribers and persists to history."""
        notification = Notification(
            event=event, message=message, severity=severity,
            timestamp=time.time(), metadata=metadata,
        )

        # Dispatch to subscribers
        for callback in self._subscribers.get(event, []):
            try:
                callback(notification)
            except Exception:
                pass  # Never let subscriber errors break the notifier

        # Also dispatch to wildcard subscribers
        for callback in self._subscribers.get("*", []):
            try:
                callback(notification)
            except Exception:
                pass

        self._history.append(notification)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        return notification

    def recent(self, limit: int = 10, event: str = "") -> list[Notification]:
        """Get recent notifications, optionally filtered by event."""
        if event:
            filtered = [n for n in self._history if n.event == event]
            return filtered[-limit:]
        return self._history[-limit:]

    def save_history(self) -> None:
        """Persist notification history to disk, merged with what is already there.

        Several hubs save into this one file: each wire process has its own, and so
        does any command that tells the operator something. A save that rewrote the
        file with only its own notices erased every other writer's, so a save now
        reads the file under a lock, adds the notices it does not hold yet, keeps
        the newest ``_max_history`` and replaces the file atomically."""
        directory = notifications_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "history.json")
        with _locked(path + ".lock"):
            merged = _merge(_read_saved(path), [n.to_dict() for n in self._history])
            handle, partial = tempfile.mkstemp(dir=directory, prefix=".history-", suffix=".json")
            with os.fdopen(handle, "w", encoding="utf-8") as f:
                json.dump(merged[-self._max_history:], f, indent=2)
            os.replace(partial, path)

    def clear(self) -> int:
        """Clear notification history. Returns count cleared."""
        count = len(self._history)
        self._history.clear()
        return count
