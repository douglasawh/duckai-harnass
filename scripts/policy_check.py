#!/usr/bin/env python3
"""Repository policy and secret-hygiene check.

Enforces:
1. Zero references to the prohibited automation framework (Perforce policy).
2. Zero committed private keys, API tokens, or hardcoded bearer secrets.
3. No committed ``.env`` files (only ``.env.example`` is allowed).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Assembled dynamically so the policy script does not contain the literal token.
BANNED_TOKENS: tuple[str, ...] = (
    "".join(("open", "claw")),
    "".join(("open", "_", "claw")),
    "".join(("open", "-", "claw")),
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("GitHub personal token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{25,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

SKIP_DIRS = frozenset(
    {
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "dist",
    }
)

SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".ico"})


def scan_repository(root: Path) -> list[str]:
    """Return a list of human-readable policy violations found under ``root``."""
    violations: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.name == ".env":
            violations.append(f"{rel}: committed .env file is prohibited; use .env.example")
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        lowered = text.lower()
        for token in BANNED_TOKENS:
            if token in lowered:
                violations.append(f"{rel}: contains prohibited reference")
                break

        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                violations.append(f"{rel}: potential secret detected ({label})")

    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    violations = scan_repository(repo_root)
    if violations:
        print("Policy check FAILED:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("Policy check PASSED: zero prohibited references and zero secret leaks detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
