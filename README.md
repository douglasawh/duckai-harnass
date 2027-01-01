# duckai-harness

**Pull requests are welcome!** Bug fixes, new tests, and clearer setup instructions are especially helpful. Please use mock responses in tests and keep credentials and session cookies private.

Educational, loopback-only (`127.0.0.1`) OpenAI-compatible API harness for [Duck.ai](https://duck.ai/), built for teaching AI engineering. It wraps a consumer web UI responsibly behind a clean `ProviderAdapter` contract while comparing it side-by-side against a native OpenAI-compatible API provider (Ollama, OpenRouter, Groq, or LiteLLM).

## 5-Minute Quickstart

```bash
# 1. Install with dev dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run offline diagnostics, policy/lint checks, and tests
duckai-harness --doctor
python3 scripts/policy_check.py
ruff check src tests scripts
ruff format --check src tests scripts
pytest

# 3. Run the offline classroom demo (no browser required)
python3 scripts/demo_harness.py
```

### Start the server locally

```bash
# Option A: Duck.ai UI adapter (requires optional Playwright + Chromium)
pip install -e ".[playwright]"
playwright install chromium
# Set DUCKAI_HEADLESS=false on the first run if you need to complete an interactive login.
duckai-harness --host 127.0.0.1 --port 8080 --provider duckai

# Option B: OpenAI-compatible fallback adapter (e.g., local Ollama)
DUCKAI_FALLBACK_BASE_URL=http://127.0.0.1:11434/v1 \
DUCKAI_FALLBACK_MODEL=llama3.2 \
duckai-harness --host 127.0.0.1 --port 8080 --provider fallback
```

### Connect with OpenAI Python SDK or LiteLLM

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="not-needed-unless-DUCKAI_API_KEY-is-set",
)
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "What is a circuit breaker?"}],
)
print(resp.choices[0].message.content)
```

For LiteLLM, point `api_base` at `http://127.0.0.1:8080/v1` with `model="openai/gpt-4o-mini"`.

## Compliance, Rate Limits & Security

- **Zero limit bypass**: No proxy rotation, no IP evasion, no fingerprint spoofing, and no retry storms on rate limits.
- **Single-flight execution**: `asyncio.Semaphore(1)` ensures at most one browser request runs at a time, with safe lock release on exceptions and cancellations.
- **Polite spacing + optional jitter**: Configurable cooldown between consecutive requests (`DUCKAI_MIN_REQUEST_INTERVAL_S=3.0`, `DUCKAI_REQUEST_JITTER_S=0.0`).
- **Fail-fast circuit breaker**: Trips immediately on HTTP `418`, HTTP `429`, or Duck.ai UI usage-limit banners. Honors upstream `Retry-After` headers (seconds or HTTP-date) and returns OpenAI-formatted HTTP `429` with `Retry-After` until cooldown expires.
- **Loopback-only & DNS-rebinding protection**: Rejects non-loopback bind hosts (`127.0.0.1`, `localhost`, `::1` only) and rejects non-loopback `Host` headers (`403 invalid_host_header`) or cross-origin state-changing `Origin` headers (`403 invalid_origin`).
- **Optional local auth & payload limits**: Set `DUCKAI_API_KEY` to require `Authorization: Bearer <token>` on `/v1/*` routes. Requests larger than `DUCKAI_MAX_REQUEST_BYTES` (default `1 MiB`) return HTTP `413`.
- **Profile & log hygiene**: Creates `~/.duckai-harness/browser-profile` with `0700` permissions on POSIX, detects and cleans stale Chromium lockfiles belonging to dead local PIDs, and redacts bearer tokens and `sk-...` keys from logs. Never commit or share the profile directory.
- **Honest feature boundaries**: Returns HTTP `400` (`unsupported_feature`) when `tools`/`functions` are sent to the Duck.ai UI adapter instead of silently dropping schemas.
- **CI policy check**: `scripts/policy_check.py` enforces zero prohibited automation-framework references, zero committed `.env` files, and zero leaked secrets.

## Endpoints & Diagnostics

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (non-streaming and SSE streaming) |
| `GET /v1/models` | List models supported by the active provider adapter |
| `GET /health` | Non-sensitive status diagnostics (circuit breaker, `session_ready`, `in_flight`, `auth_enabled`) |
| `GET /healthz` | Lightweight liveness probe (`200 {"status": "ok"}`) |
| `GET /readyz` | Readiness probe (`200` when ready, `503` + `Retry-After` while circuit breaker is open) |

Copy `.env.example` to `.env` for a full list of configurable environment variables.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `playwright_not_installed` (`503`) | Run `pip install -e ".[playwright]" && playwright install chromium` |
| `selector_not_found` (`502`) | Duck.ai's DOM changed; update selectors in `src/duckai_harness/duckai_selectors.py` |
| `418` / `429` or `503` on `/readyz` | Circuit breaker is cooling down to respect upstream limits; wait for `Retry-After` |
| `403 invalid_host_header` | Connect via `http://127.0.0.1:8080`, `http://localhost:8080`, or `http://[::1]:8080` |
| `browser_disconnected` (`503`) | Run `duckai-harness --doctor` to inspect stale lockfiles and profile permissions |

## License

MIT — see [LICENSE](LICENSE).
