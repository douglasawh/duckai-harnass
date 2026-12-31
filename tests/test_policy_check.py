"""Tests for scripts/policy_check.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

POLICY_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "policy_check.py"


def _load_policy_module():
    spec = importlib.util.spec_from_file_location("policy_check", POLICY_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repository_passes_policy_check() -> None:
    module = _load_policy_module()
    repo_root = Path(__file__).resolve().parent.parent
    assert module.scan_repository(repo_root) == []


def test_policy_check_catches_banned_reference(tmp_path: Path) -> None:
    module = _load_policy_module()
    banned = "".join(("Open", "Claw"))
    (tmp_path / "notes.md").write_text(f"Do not add {banned} here.\n", encoding="utf-8")
    violations = module.scan_repository(tmp_path)
    assert len(violations) == 1
    assert "prohibited reference" in violations[0]


def test_policy_check_catches_dotenv_and_secrets(tmp_path: Path) -> None:
    module = _load_policy_module()
    (tmp_path / ".env").write_text("FOO=bar\n", encoding="utf-8")
    fake_key = "sk-" + "A1B2C3D4E5F6G7H8I9J0K1L2"
    (tmp_path / "leak.py").write_text(f'KEY = "{fake_key}"\n', encoding="utf-8")

    violations = module.scan_repository(tmp_path)
    assert len(violations) == 2
