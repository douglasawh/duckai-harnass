"""CLI entry point enforcing loopback-only binding."""

from __future__ import annotations

import argparse
import logging

import uvicorn

from duckai_harness.config import Settings, validate_loopback_host
from duckai_harness.server import create_app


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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    env = Settings.from_env()
    host = validate_loopback_host(args.host or env.host)
    port = args.port if args.port is not None else env.port
    provider = args.provider or env.provider

    settings = Settings(
        host=host,
        port=port,
        provider=provider,
        min_request_interval_s=env.min_request_interval_s,
        circuit_breaker_cooldown_s=env.circuit_breaker_cooldown_s,
        request_timeout_s=env.request_timeout_s,
        headless=env.headless,
        browser_profile_dir=env.browser_profile_dir,
        default_model=env.default_model,
        fallback_base_url=env.fallback_base_url,
        fallback_api_key=env.fallback_api_key,
        fallback_model=env.fallback_model,
    )
    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
