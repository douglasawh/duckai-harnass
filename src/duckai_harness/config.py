"""Configuration with strict loopback-only host validation."""

from __future__ import annotations

import os
from dataclasses import dataclass

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_loopback_host(host: str) -> str:
    """Reject non-loopback bind addresses to keep this teaching harness local-only."""
    normalized = host.strip().lower()
    if normalized not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind to non-loopback host {host!r}. "
            "This harness is strictly local-only (127.0.0.1, localhost, or ::1)."
        )
    return normalized


@dataclass(frozen=True)
class Settings:
    """Runtime settings for duckai-harness."""

    host: str = "127.0.0.1"
    port: int = 8080
    provider: str = "duckai"
    min_request_interval_s: float = 3.0
    circuit_breaker_cooldown_s: float = 300.0
    request_timeout_s: float = 60.0
    headless: bool = True
    browser_profile_dir: str = "~/.duckai-harness/browser-profile"
    default_model: str = "gpt-4o-mini"
    fallback_base_url: str = "http://127.0.0.1:11434/v1"
    fallback_api_key: str = ""
    fallback_model: str = "llama3.2"

    def __post_init__(self) -> None:
        validate_loopback_host(self.host)
        if self.port < 1 or self.port > 65535:
            raise ValueError(f"Port must be between 1 and 65535, got {self.port}.")
        if self.min_request_interval_s < 0:
            raise ValueError("min_request_interval_s must be non-negative.")
        if self.circuit_breaker_cooldown_s <= 0:
            raise ValueError("circuit_breaker_cooldown_s must be positive.")
        if self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive.")
        if self.provider not in {"duckai", "fallback"}:
            raise ValueError(f"Unsupported provider {self.provider!r}; use 'duckai' or 'fallback'.")

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from environment variables with safe loopback defaults."""
        return cls(
            host=os.getenv("DUCKAI_HOST", "127.0.0.1"),
            port=int(os.getenv("DUCKAI_PORT", "8080")),
            provider=os.getenv("DUCKAI_PROVIDER", "duckai").strip().lower(),
            min_request_interval_s=float(os.getenv("DUCKAI_MIN_REQUEST_INTERVAL_S", "3.0")),
            circuit_breaker_cooldown_s=float(
                os.getenv("DUCKAI_CIRCUIT_BREAKER_COOLDOWN_S", "300.0")
            ),
            request_timeout_s=float(os.getenv("DUCKAI_REQUEST_TIMEOUT_S", "60.0")),
            headless=os.getenv("DUCKAI_HEADLESS", "true").strip().lower()
            not in {"0", "false", "no"},
            browser_profile_dir=os.getenv(
                "DUCKAI_BROWSER_PROFILE_DIR", "~/.duckai-harness/browser-profile"
            ).strip(),
            default_model=os.getenv("DUCKAI_DEFAULT_MODEL", "gpt-4o-mini").strip(),
            fallback_base_url=os.getenv(
                "DUCKAI_FALLBACK_BASE_URL", "http://127.0.0.1:11434/v1"
            ).strip(),
            fallback_api_key=os.getenv("DUCKAI_FALLBACK_API_KEY", ""),
            fallback_model=os.getenv("DUCKAI_FALLBACK_MODEL", "llama3.2").strip(),
        )
