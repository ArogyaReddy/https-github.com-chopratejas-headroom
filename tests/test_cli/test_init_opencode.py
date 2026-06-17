"""Tests for ``headroom init opencode`` command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from headroom.cli.main import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_init_opencode_project_scope(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """headroom init opencode applies to project-level ./opencode.json."""
    config = tmp_path / "opencode.json"
    config.write_text(
        json.dumps({
            "provider": {
                "mimo": {
                    "options": {"baseURL": "https://ex.com/v1", "apiKey": "sk-test"}
                }
            }
        }),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    # Suppress global config path
    from headroom.providers.opencode.install import _SCOPE_CANDIDATES

    saved = _SCOPE_CANDIDATES["project"]
    _SCOPE_CANDIDATES["project"] = [str(tmp_path / "opencode.json")]
    _SCOPE_CANDIDATES["global"] = [str(tmp_path / "_nonexistent_.json")]

    result = runner.invoke(main, ["init", "opencode"])

    _SCOPE_CANDIDATES["project"] = saved
    _SCOPE_CANDIDATES["global"] = [
        str(Path.home() / ".config" / "opencode" / "opencode.json"),
        str(Path.home() / ".config" / "opencode" / "opencode.jsonc"),
    ]

    assert result.exit_code == 0
    assert "Configured OpenCode (project scope)" in result.output

    # Verify the config was modified
    modified = json.loads(config.read_text())
    providers = modified["provider"]
    assert "anthropic" in providers, "anthropic not added"
    assert providers["anthropic"]["options"]["baseURL"].startswith("http://127.0.0.1:")
    # Mimo apiKey preserved (only baseURL was set by us)
    assert providers["mimo"]["options"]["apiKey"] is not None


def test_init_opencode_global_scope(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """headroom init opencode -g applies to global ~/.config/opencode/."""
    config_dir = tmp_path / ".config" / "opencode"
    config_dir.mkdir(parents=True)
    config = config_dir / "opencode.json"
    config.write_text(
        json.dumps({"provider": {"openai": {"options": {"baseURL": "https://api.openai.com/v1"}}}}),
        encoding="utf-8",
    )

    from headroom.providers.opencode.install import _SCOPE_CANDIDATES

    saved_project = _SCOPE_CANDIDATES["project"]
    saved_global = _SCOPE_CANDIDATES["global"]
    _SCOPE_CANDIDATES["project"] = [str(tmp_path / "_nonexistent_.json")]
    _SCOPE_CANDIDATES["global"] = [str(tmp_path / ".config" / "opencode" / "opencode.json")]

    # Override Path.home to point to tmp_path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    result = runner.invoke(main, ["init", "-g", "opencode"])

    _SCOPE_CANDIDATES["project"] = saved_project
    _SCOPE_CANDIDATES["global"] = saved_global

    assert result.exit_code == 0
    assert "Configured OpenCode (global scope)" in result.output

    modified = json.loads(config.read_text())
    providers = modified["provider"]
    assert "anthropic" in providers


def test_init_opencode_no_config_found(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """headroom init opencode with no config file shows a warning."""
    from headroom.providers.opencode.install import _SCOPE_CANDIDATES

    monkeypatch.chdir(tmp_path)
    saved_project = _SCOPE_CANDIDATES["project"]
    saved_global = _SCOPE_CANDIDATES["global"]
    _SCOPE_CANDIDATES["project"] = [str(tmp_path / "_nonexistent_.json")]
    _SCOPE_CANDIDATES["global"] = [str(tmp_path / "_nonexistent_2_.json")]

    result = runner.invoke(main, ["init", "opencode"])

    _SCOPE_CANDIDATES["project"] = saved_project
    _SCOPE_CANDIDATES["global"] = saved_global

    assert result.exit_code == 0
    assert "Nothing to configure" in result.output
