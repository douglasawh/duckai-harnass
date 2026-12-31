"""Educational, loopback-only OpenAI-compatible API harness for Duck.ai."""

from duckai_harness.adapter import (
    ProviderAdapter,
    ProviderError,
    RateLimitError,
    UnsupportedFeatureError,
)
from duckai_harness.config import Settings
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.fallback_adapter import OpenAICompatFallbackAdapter
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter
from duckai_harness.server import create_app

__all__ = [
    "CircuitBreaker",
    "DuckAIBrowserAdapter",
    "OpenAICompatFallbackAdapter",
    "ProviderAdapter",
    "ProviderError",
    "RateLimitError",
    "Settings",
    "SingleFlightRateLimiter",
    "UnsupportedFeatureError",
    "create_app",
]

__version__ = "0.1.0"
