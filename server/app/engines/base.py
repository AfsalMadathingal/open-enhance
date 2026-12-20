"""Shared engine interfaces. FROZEN contract — do not change signatures."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np

Progress = Callable[[float], None]  # called with 0..1 within this engine's own stage


def _noop(_: float) -> None:
    pass


class Enhancer(ABC):
    """Takes noisy/reverberant speech, returns clean (and ideally bandwidth-restored) speech."""

    name: str = "base"
    label: str = "Base"
    description: str = ""
    #: higher = preferred by "auto"
    priority: int = 0

    def available(self) -> tuple[bool, Optional[str]]:
        """(True, None) if deps + weights are usable, else (False, human readable reason). Must be cheap."""
        return True, None

    def load(self, device: str) -> None:
        """Load weights lazily (called once, before first enhance). device in {"cpu","mps","cuda"}."""

    @abstractmethod
    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop) -> tuple[np.ndarray, int]:
        """audio: float32 (channels, samples). Returns (clean_speech float32 (channels, samples), out_sr).
        Must handle long inputs (chunk internally, e.g. 30 s windows with overlap-add) without blowing RAM."""


class Separator(ABC):
    name: str = "base"

    def available(self) -> tuple[bool, Optional[str]]:
        return True, None

    def load(self, device: str) -> None:
        pass

    @abstractmethod
    def separate(self, audio: np.ndarray, sr: int, progress: Progress = _noop) -> dict[str, np.ndarray]:
        """Returns {"vocals": arr, "music": arr}, each float32 (channels, samples), same sr & length as input."""
