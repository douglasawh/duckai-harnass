# duckai-harness

Currently, an educational, loopback-only (`127.0.0.1`) OpenAI-compatible API harness for [Duck.ai](https://duck.ai/), built for teaching AI engineering. It demonstrates how to wrap a consumer web UI responsibly behind a clean `ProviderAdapter` contract while comparing it side-by-side against a native OpenAI-compatible API provider (Ollama, OpenRouter, Groq, or LiteLLM).

I am not at all wedded to this being loopback-only. PRs very much welcome.

## Compliance & Design Principles

- **Loopback-only binding**: `config.py` rejects non-loopback hosts (`127.0.0.1`, `localhost`, `::1` only).
- **Zero limit bypass**: No proxy rotation, no IP evasion, no retry storms, no headless stealth patches.
- **Single-flight execution**: `asyncio.Semaphore(1)` ensures at most one browser interaction runs at a time.
- **Polite minimum spacing**: Configurable cooldown between consecutive requests (`DUCKAI_MIN_REQUEST_INTERVAL_S=3.0`).
- **Fail-fast circuit breaker**: Immediately halts traffic for a cooldown window on HTTP `418`, HTTP `429`, or Duck.ai UI usage-limit banners.
- **Privacy & logging hygiene**: Never logs prompt bodies, cookies, tokens, or API keys.
- **Persistent browser session**: Duck.ai cookies and local storage live in `~/.duckai-harness/browser-profile` by default, so a one-time interactive login can survive restarts. Protect this directory like a password; do not commit or share it. Override with `DUCKAI_BROWSER_PROFILE_DIR`.
- **Honest feature boundaries**: Returns HTTP `400` (`unsupported_feature`) when `tools`/`functions` are sent to the Duck.ai UI adapter, rather than silently dropping tool schemas or faking structured outputs.
- **CI policy check**: `scripts/policy_check.py` enforces zero prohibited automation-framework references (per Perforce policy), zero committed `.env` files, and zero leaked secrets.

## Architecture

```mermaid
flowchart LR
    Client["OpenAI SDK / curl / Student App"] -->|"POST /v1/chat/completions<br/>GET /v1/models, /health"| Server["FastAPI Loopback Server<br/>(127.0.0.1:8080)"]
    Server --> Protocol["ProviderAdapter Protocol"]
    Protocol --> Duck["DuckAIBrowserAdapter"]
    Protocol --> Fallback["OpenAICompatFallbackAdapter"]

    subgraph Safe["Responsible UI Harness"]
        Duck --> Limiter["SingleFlightRateLimiter<br/>Semaphore(1) + Polite Spacing"]
        Limiter --> Breaker["CircuitBreaker<br/>Fail-fast on 418 / 429 / UI Banner"]
        Breaker --> Selectors["duckai_selectors.py<br/>Isolated DOM Selectors"]
        Selectors --> Playwright["Playwright Browser -> duck.ai"]
    end

    Fallback --> Upstream["Ollama / OpenRouter / Groq / LiteLLM"]
```

## Why This Repo Exists (Teaching Notes)

### 1. Why "no limit bypass" is the right engineering green light
When evaluating consumer web UI bridges for classroom or internal demos, teams often stumble over evasion tactics (rotating proxies, retrying aggressively on `429`, spoofing fingerprints). Removing every bypass mechanism makes the contract transparent and safe to study: if Duck.ai asks you to slow down or stop (`418`, `429`, or a usage-limit banner), this harness **stops immediately** and protects the host IP and classroom network.

### 2. Why consumer-UI harnesses lack native tool calling & exact token counts
- **Tool / function calling**: Official LLM APIs accept JSON schemas (`tools`, `tool_choice`) and constrain decoding so the model emits structured `tool_calls`. A consumer chat UI only exposes a text box and rendered markdown. Pretending to support `tools` leads to brittle regex parsing and silent bugs. `DuckAIBrowserAdapter` fails loudly with HTTP `400` and `code: "unsupported_feature"`.
- **Token counts (`len // 4`)**: The web UI does not return tokenizer metadata. `transcript.py` estimates prompt and completion tokens with `max(1, len(text) // 4)` and sets `usage.estimated = true` so students see the difference between **estimated** and **provider-reported** usage.

### 3. How the circuit breaker protects the host IP
Without a circuit breaker, a misbehaving student script in a `while True` loop will hammer the upstream service after hitting a rate limit, escalating a temporary throttle into an IP ban for the whole lab. With `CircuitBreaker`:
1. The first `418`, `429`, or limit banner trips the breaker (`is_open = True`).
2. All subsequent requests fail fast locally with HTTP `429` and a `Retry-After` header — **zero** additional traffic touches Duck.ai until the cooldown expires.
3. Operators can inspect live breaker state via `GET /health` without seeing any prompt data.

## Quickstart

```bash
# 1. Create a virtual environment and install with dev dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the offline classroom demo (no browser required)
python3 scripts/demo_harness.py

# 3. Run all checks (policy, lint, compile, tests)
python3 scripts/policy_check.py
ruff check src tests scripts
python3 -m compileall -q src tests scripts
pytest
```

### Running the server locally

```bash
# Option A: Duck.ai UI adapter (requires optional Playwright + Chromium)
pip install -e ".[playwright]"
playwright install chromium
# Optional: set DUCKAI_HEADLESS=false for the first run if you need to sign in.
duckai-harness --host 127.0.0.1 --port 8080 --provider duckai

# Option B: OpenAI-compatible fallback adapter (e.g., local Ollama)
DUCKAI_FALLBACK_BASE_URL=http://127.0.0.1:11434/v1 \
DUCKAI_FALLBACK_MODEL=llama3.2 \
duckai-harness --host 127.0.0.1 --port 8080 --provider fallback
```

### Testing with `curl`

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is a circuit breaker?"}]
  }'
```

## Classroom Discussion Prompts

1. **API Contract Honesty**: When wrapping an imperfect upstream service, why is returning HTTP `400 unsupported_feature` better than silently ignoring `tools`?
2. **Failure Modes in Shared Labs**: What happens if 25 students share one NAT IP and a single script omits a circuit breaker or retries on HTTP `429`?
3. **Observability vs. Privacy**: How do you debug latency and error rates in `/health` and logs without ever recording prompt bodies, cookies, or tokens?
4. **Adapter Decoupling**: Look at `server.py`. What changes in the FastAPI layer when you swap `DuckAIBrowserAdapter` for `OpenAICompatFallbackAdapter`?
5. **Estimated vs. Exact Usage**: How would `len // 4` break down on CJK text, minified JSON, or code compared to a real BPE tokenizer?

## License

MIT — see [LICENSE](LICENSE).
