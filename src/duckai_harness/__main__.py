"""CLI entry point enforcing loopback-only binding and self-diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import stat
import sys
from pathlib import Path

import uvicorn

from duckai_harness.config import Settings, validate_loopback_host
from duckai_harness.duckai_adapter import detect_stale_lockfiles
from duckai_harness.server import create_app

_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization:\s*bearer\s+)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:set-)?cookie:\s*)[^\r\n]+"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_KEY]"),
)


def redact_sensitive(text: str) -> str:
    """Redact tokens and authorization headers from log output."""
    redacted = text
    for pattern, replacement in _SECRET_REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class RedactingFormatter(logging.Formatter):
    """Logging formatter that strips secrets and bearer tokens before emission."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_sensitive(super().format(record))


def _configure_logging(*, debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def run_doctor(settings: Settings) -> int:
    """Run offline local diagnostics without printing secrets or hitting the network."""
    print("duckai-harness doctor")
    checks_failed = 0

    py_ok = sys.version_info >= (3, 11)
    print(f"[{'PASS' if py_ok else 'FAIL'}] Python version: {sys.version.split()[0]}")
    if not py_ok:
        checks_failed += 1

    print(f"[PASS] Loopback bind host: {settings.host}:{settings.port}")
    print(f"[PASS] Provider mode: {settings.provider}")
    print(
        f"[PASS] Single-flight spacing: min_interval={settings.min_request_interval_s}s "
        f"jitter={settings.request_jitter_s}s cooldown={settings.circuit_breaker_cooldown_s}s"
    )
    print(f"[PASS] Local bearer auth enabled: {bool(settings.api_key)}")
    print(f"[PASS] Max request size: {settings.max_request_bytes} bytes")

    pw_installed = importlib.util.find_spec("playwright") is not None
    if settings.provider == "duckai" and not pw_installed:
        print(
            "[WARN] Playwright is not installed. "
            "Install with: pip install -e '.[playwright]' && playwright install chromium"
        )
    else:
        print(f"[PASS] Playwright installed: {pw_installed}")

    profile_path = Path(settings.browser_profile_dir).expanduser()
    if profile_path.exists():
        if os.name == "posix":
            mode = stat.S_IMODE(profile_path.stat().st_mode)
            if mode & 0o077:
                print(
                    f"[WARN] Profile dir permissions {oct(mode)} are wider than 0o700; "
                    f"run: chmod 700 {profile_path}"
                )
            else:
                print(f"[PASS] Profile dir permissions: {oct(mode)}")
        stale = detect_stale_lockfiles(profile_path, cleanup=False)
        if stale:
            print(f"[WARN] Stale Chromium lockfiles detected: {', '.join(stale)}")
        else:
            print("[PASS] No stale Chromium lockfiles detected")
    else:
        print("[PASS] Profile dir not yet created (will be created with 0o700 on first launch)")

    return 1 if checks_failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="duckai-harness",
        description="Run the local loopback-only OpenAI-compatible Duck.ai teaching harness.",
    )
    parser.add_argument("--host", default=None, help="Loopback bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8080)")
    parser.add_argument(
        "--provider",
        choices=["duckai", "fallback"],
        default=None,
        help="Provider adapter mode (default: from DUCKAI_PROVIDER or 'duckai')",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging (secrets and auth headers remain redacted)",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run offline environment and security diagnostics and exit",
    )
    args = parser.parse_args()

    env = Settings.from_env()
    host = validate_loopback_host(args.host or env.host)
    port = args.port if args.port is not None else env.port
    provider = args.provider or env.provider
    debug = args.debug or env.debug

    _configure_logging(debug=debug)

    settings = Settings(
        host=host,
        port=port,
        provider=provider,
        min_request_interval_s=env.min_request_interval_s,
        request_jitter_s=env.request_jitter_s,
        circuit_breaker_cooldown_s=env.circuit_breaker_cooldown_s,
        request_timeout_s=env.request_timeout_s,
        headless=env.headless,
        browser_profile_dir=env.browser_profile_dir,
        default_model=env.default_model,
        api_key=env.api_key,
        max_request_bytes=env.max_request_bytes,
        debug=debug,
        fallback_base_url=env.fallback_base_url,
        fallback_api_key=env.fallback_api_key,
        fallback_model=env.fallback_model,
    )

    if args.doctor:
        raise SystemExit(run_doctor(settings))

    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="debug" if debug else "info")


if __name__ == "__main__":
    main()
