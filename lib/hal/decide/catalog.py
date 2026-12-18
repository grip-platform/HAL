"""The decision models HAL knows, and the providers that serve them.

Read from ``config/decision_models.yaml``; ``$HAL_DECISION_MODELS`` overrides the
path. Decision models are kept out of ``config/model_catalog.yaml`` on purpose:
that catalogue's loader keeps every entry with an address, so a decision model
listed there could be routed as a chat model (``lib/hal/models_command.py``).
"""
from __future__ import annotations

import os
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional, Tuple

from lib.hal.decide.contract import DecisionModel, ProviderSpec

CONFIG_ENV = "HAL_DECISION_MODELS"
DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "decision_models.yaml"
PIN_ALIASES = ("jev-latest", "jev-preview")


def check_pin() -> Tuple[int, list]:
    """``(exit status, one line per alias)``: 0 none moved, 1 one moved, 2 cannot tell.

    TypeSafe's free model list names each alias with a release date and no target
    version (measured 2026-10-17), so a moved alias shows as a release date other
    than the one pinned. A definite move outranks an alias that cannot be read,
    so a drift is never hidden behind an UNKNOWN beside it.
    """
    from lib.hal.decide.typesafe import model_releases

    unavailable = [f"{alias}: UNKNOWN (pin check unavailable)" for alias in PIN_ALIASES]
    try:
        providers, models = load()
        listed = model_releases(providers["typesafe"])
        verdicts = [_alias_verdict(alias, models[alias], listed.get(alias)) for alias in PIN_ALIASES]
    except Exception:  # noqa: BLE001 -- configuration errors must not leak arbitrary text
        return 2, unavailable
    codes = {code for code, _ in verdicts}
    return (1 if 1 in codes else max(codes)), [line for _, line in verdicts]


def _instant(text: Optional[str]):
    """``text`` as a timezone-aware instant, or None. "+00:00" and "Z" name the
    same instant, so the pin compares instants, not spellings (Codex on HAL#775)."""
    from datetime import datetime

    try:
        moment = datetime.fromisoformat(text) if text else None
    except ValueError:
        return None
    return moment if moment is not None and moment.tzinfo is not None else None


def _alias_verdict(alias: str, model: DecisionModel, released: Optional[str]) -> Tuple[int, str]:
    pinned, listed = _instant(model.pinned_release), _instant(released)
    if pinned is None or listed is None or model.provider != "typesafe":
        return 2, f"{alias}: UNKNOWN (pinned or listed release unavailable)"
    if listed != pinned:
        return 1, f"{alias}: DRIFT (released {released}; pinned {model.pinned_release})"
    return 0, f"{alias}: OK (released {released}, as pinned)"


class CatalogError(ValueError):
    """config/decision_models.yaml is missing, unreadable or malformed."""


def config_path() -> Path:
    """``$HAL_DECISION_MODELS``, else the repository's ``config/decision_models.yaml``."""
    override = os.environ.get(CONFIG_ENV, "").strip()
    return Path(override).expanduser() if override else DEFAULT_CONFIG


def load(path: Optional[Path] = None) -> Tuple[dict, dict]:
    """``(providers, models)``, each keyed by name. Raises CatalogError."""
    target = path if path is not None else config_path()
    try:
        import yaml  # PyYAML: a HAL runtime dependency (lib/hal/cli.py)
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 -- any read or parse failure is the same refusal
        raise CatalogError(f"cannot read {target} ({type(exc).__name__})") from exc
    if not isinstance(raw, dict):
        raise CatalogError(f"{target} is not a mapping")
    providers = {name: _provider(name, spec, target)
                 for name, spec in (raw.get("providers") or {}).items()}
    models = {mid: _model(mid, spec, providers, target)
              for mid, spec in (raw.get("models") or {}).items()}
    return providers, models


def resolve(model_id: str, path: Optional[Path] = None) -> Tuple[DecisionModel, ProviderSpec]:
    """``model_id`` and the provider serving it. KeyError when unknown; CatalogError when unusable."""
    providers, models = load(path)
    model = models[model_id]
    return model, providers[model.provider]


def _provider(name: str, spec: dict, target: Path) -> ProviderSpec:
    try:
        endpoint = str(spec["endpoint"])
        if not endpoint.startswith("https://"):
            raise ValueError("a decision endpoint must be https")
        return ProviderSpec(
            name=str(name), endpoint=endpoint, key_source=str(spec["key_source"]),
            spend_source=str(spec["spend_source"]), billing=str(spec["billing"]),
            usd_per_million_input=_usd(spec["usd_per_million_input_tokens"]),
            usd_per_million_output=_usd(spec["usd_per_million_output_tokens"]),
            max_request_bytes=int(spec["max_request_bytes"]))
    except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
        raise CatalogError(f"{target}: provider {name!r} is malformed ({exc})") from exc


def _model(mid: str, spec: dict, providers: dict, target: Path) -> DecisionModel:
    if not isinstance(spec, dict) or spec.get("provider") not in providers:
        raise CatalogError(f"{target}: model {mid!r} names no provider declared there")
    return DecisionModel(id=str(mid), provider=spec["provider"], pinned=str(spec.get("pinned") or ""),
                         pinned_release=str(spec.get("pinned_release") or ""))


def _usd(value) -> Decimal:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{value!r} is not a dollar amount")
    return amount
