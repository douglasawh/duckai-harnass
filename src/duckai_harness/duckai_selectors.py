"""Isolated DOM selectors and rate-limit banner detection for Duck.ai.

Keeping UI selectors in a single module makes maintenance straightforward when
a consumer web UI changes its markup, without touching rate limiting or HTTP logic.
"""

from __future__ import annotations

import re

DUCKAI_URL = "https://duck.ai/"

# Ordered fallback selectors for Duck.ai's composer and UI elements.
PROMPT_INPUT_SELECTORS: tuple[str, ...] = (
    'textarea[name="user-prompt"]',
    "textarea[placeholder*='Ask']",
    "textarea",
)

SEND_BUTTON_SELECTORS: tuple[str, ...] = (
    'button[aria-label="Send"]',
    'button[type="submit"]',
)

NEW_CHAT_SELECTORS: tuple[str, ...] = (
    'button[aria-label*="New chat"]',
    'a[href*="duck.ai"]',
)

ACCEPT_TERMS_SELECTORS: tuple[str, ...] = (
    'button:has-text("I Agree")',
    'button:has-text("Get Started")',
)

ASSISTANT_MESSAGE_SELECTORS: tuple[str, ...] = (
    '[data-testid="message-content"]',
    'div[class*="assistant"]',
    "article",
)

# Text patterns indicating Duck.ai has surfaced a rate-limit or usage-limit banner.
RATE_LIMIT_BANNER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"rate\s+limit", re.IGNORECASE),
    re.compile(r"daily\s+(?:usage\s+)?limit", re.IGNORECASE),
    re.compile(r"too\s+many\s+requests", re.IGNORECASE),
    re.compile(r"reached\s+(?:the\s+)?(?:your\s+)?(?:usage|message|chat)\s+limit", re.IGNORECASE),
    re.compile(r"try\s+again\s+(?:later|in\s+\d+)", re.IGNORECASE),
)

SUPPORTED_MODEL_IDS: tuple[str, ...] = (
    "gpt-4o-mini",
    "claude-3-haiku-20240307",
    "llama-3.3-70b",
    "mistral-small",
    "o3-mini",
)


def detect_rate_limit_banner(visible_text: str) -> str | None:
    """Return the matched limit phrase if visible UI text indicates a usage limit."""
    if not visible_text:
        return None
    for pattern in RATE_LIMIT_BANNER_PATTERNS:
        match = pattern.search(visible_text)
        if match:
            return match.group(0)
    return None
