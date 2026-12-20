"""Engine registry. Each module listed here exposes ENHANCER (an Enhancer instance) or SEPARATOR.
Imports are lazy + guarded so a missing optional dependency only marks that engine unavailable."""
from __future__ import annotations

import importlib
import logging
from typing import Optional

from .base import Enhancer, Separator

log = logging.getLogger(__name__)

# module name -> attribute. Add new engines here.
ENHANCER_MODULES = ["deepfilter", "resemble", "clearervoice", "classic", "dereverb"]
SEPARATOR_MODULES = ["demucs_sep"]

_enhancers: Optional[dict[str, Enhancer]] = None
_separator_cache: dict[str, Optional[Separator]] = {}


class _Broken(Enhancer):
    def __init__(self, name: str, reason: str):
        self.name, self.label, self._reason = name, name, reason

    def available(self):
        return False, self._reason

    def enhance(self, audio, sr, progress=lambda _: None):
        raise RuntimeError(self._reason)


def _load_enhancers() -> dict[str, Enhancer]:
    global _enhancers
    if _enhancers is None:
        out: dict[str, Enhancer] = {}
        for mod in ENHANCER_MODULES:
            try:
                m = importlib.import_module(f"{__name__}.{mod}")
                e = getattr(m, "ENHANCER")
                out[e.name] = e
            except ModuleNotFoundError as exc:
                if exc.name and exc.name.endswith(mod):
                    continue  # engine file not written (yet)
                out[mod] = _Broken(mod, f"import failed: {exc}")
            except Exception as exc:  # noqa: BLE001
                log.warning("engine %s failed to import: %s", mod, exc)
                out[mod] = _Broken(mod, f"import failed: {exc}")
        _enhancers = out
    return _enhancers


def list_enhancers() -> list[Enhancer]:
    return sorted(_load_enhancers().values(), key=lambda e: -e.priority)


def get_enhancer(name: str = "auto") -> Enhancer:
    engines = _load_enhancers()
    if name and name != "auto":
        if name not in engines:
            raise KeyError(f"unknown engine {name!r}")
        return engines[name]
    for e in list_enhancers():
        if e.available()[0]:
            return e
    raise RuntimeError("no enhancer available")


def get_separator() -> Optional[Separator]:
    if "s" not in _separator_cache:
        sep = None
        for mod in SEPARATOR_MODULES:
            try:
                m = importlib.import_module(f"{__name__}.{mod}")
                cand = getattr(m, "SEPARATOR")
                if cand.available()[0]:
                    sep = cand
                    break
            except Exception as exc:  # noqa: BLE001
                log.warning("separator %s unavailable: %s", mod, exc)
        _separator_cache["s"] = sep
    return _separator_cache["s"]
