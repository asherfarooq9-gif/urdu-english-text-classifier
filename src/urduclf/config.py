"""Runtime settings (environment variables, prefix ``URDUCLF_``).

Bad configuration must fail at startup, not on the first request, so every
field is validated here and :func:`check_startup_safety` enforces the one rule
that depends on two fields (non-loopback host requires an API key).
"""

from __future__ import annotations

import ipaddress
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when the service configuration is unsafe or invalid."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="URDUCLF_", env_file=".env", extra="ignore")

    model_path: Path = Path("models/baseline.joblib")
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    api_key: SecretStr | None = None
    abstain_threshold: float = Field(0.45, ge=0.0, le=1.0)
    max_text_chars: int = Field(1000, ge=1, le=10_000)
    max_body_bytes: int = Field(8192, ge=64, le=1_000_000)


def is_loopback(host: str) -> bool:
    """True only for ``localhost`` or a loopback IP literal. Unknown names are not trusted."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_startup_safety(settings: Settings) -> None:
    """Refuse to serve beyond loopback without an API key."""
    key = settings.api_key.get_secret_value() if settings.api_key else ""
    if not is_loopback(settings.host) and not key:
        raise ConfigError(
            f"refusing to bind {settings.host!r}: set URDUCLF_API_KEY or use a loopback host"
        )
    if settings.api_key is not None and 0 < len(key) < 16:
        raise ConfigError("URDUCLF_API_KEY must be at least 16 characters")
