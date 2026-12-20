"""Runtime settings, read from environment variables (prefix OE_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.1.0"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    host: str = field(default_factory=lambda: _env("OE_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(_env("OE_PORT", "8000")))
    data_dir: Path = field(default_factory=lambda: Path(_env("OE_DATA_DIR", str(ROOT / "data"))).resolve())
    web_dir: Path = field(default_factory=lambda: Path(_env("OE_WEB_DIR", str(ROOT / "web"))).resolve())
    max_upload_mb: float = field(default_factory=lambda: float(_env("OE_MAX_UPLOAD_MB", "500")))
    max_minutes: float = field(default_factory=lambda: float(_env("OE_MAX_MINUTES", "120")))
    device: str = field(default_factory=lambda: _env("OE_DEVICE", "auto"))
    default_engine: str = field(default_factory=lambda: _env("OE_DEFAULT_ENGINE", "auto"))
    workers: int = field(default_factory=lambda: max(1, int(_env("OE_WORKERS", "1"))))
    retention_hours: float = field(default_factory=lambda: float(_env("OE_RETENTION_HOURS", "72")))
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in _env("OE_CORS_ORIGINS", "*").split(",") if o.strip()]
    )
    preview_bitrate: str = field(default_factory=lambda: _env("OE_PREVIEW_BITRATE", "160k"))
    target_lufs: float = field(default_factory=lambda: float(_env("OE_TARGET_LUFS", "-16")))
    #: re-queue unfinished jobs after a restart (else they are marked error)
    requeue_on_start: bool = field(default_factory=lambda: _bool("OE_REQUEUE_ON_START", True))
    ffmpeg: str = field(default_factory=lambda: _env("OE_FFMPEG", "ffmpeg"))
    ffprobe: str = field(default_factory=lambda: _env("OE_FFPROBE", "ffprobe"))

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"


settings = Settings()


def reload_settings() -> Settings:
    """Re-read env (used by tests)."""
    global settings
    new = Settings()
    settings.__dict__.update(new.__dict__)
    return settings


_device_cache: dict[str, str] = {}


def resolve_device(requested: str | None = None) -> str:
    """auto -> cuda > mps > cpu. torch is optional."""
    req = (requested or settings.device or "auto").lower()
    if req != "auto":
        return req
    if "auto" in _device_cache:
        return _device_cache["auto"]
    dev = "cpu"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            dev = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = "mps"
    except Exception:  # noqa: BLE001 - torch missing or broken
        dev = "cpu"
    _device_cache["auto"] = dev
    return dev
