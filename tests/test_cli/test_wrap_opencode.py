"""Tests for the ``headroom wrap opencode`` command."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli.main import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


# ---------------------------------------------------------------------------
# OpenCode binary not in PATH
# ---------------------------------------------------------------------------


def test_wrap_opencode_binary_not_found(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCode not in PATH produces a clear error and exits non-zero."""
    with patch("headroom.cli.wrap.shutil.which", return_value=None):
        result = runner.invoke(main, ["wrap", "opencode"])

    assert result.exit_code != 0
    assert "not found in PATH" in result.output


# ---------------------------------------------------------------------------
# OPENCODE_CONFIG_CONTENT overlay
# ---------------------------------------------------------------------------


def test_wrap_opencode_sets_config_overlay(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OPENCODE_CONFIG_CONTENT is populated with baseURL overrides for core + discovered providers."""
    captured: dict[str, object] = {}

    def fake_launch(*, env, **kwargs) -> None:
        captured["env"] = env

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    monkeypatch.setattr("headroom.cli.wrap.has_zen_auth", lambda: False)
    # Skip context tool so the test doesn't need rtk/lean-ctx
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)

    content_raw = env.get("OPENCODE_CONFIG_CONTENT")
    assert content_raw is not None, "OPENCODE_CONFIG_CONTENT not set"

    overlay = json.loads(content_raw)
    providers = overlay["provider"]

    # Core providers always present
    for name in ("anthropic", "deepseek", "openai"):
        assert name in providers, f"{name} missing from overlay"
        bu = providers[name]["options"]["baseURL"]
        assert bu.endswith("/v1"), f"{name} baseURL missing /v1 suffix: {bu}"
        assert "127.0.0.1" in bu

    # Zen/Go omitted when no auth
    assert "opencode" not in providers, "opencode should NOT be in overlay without zen auth"


def test_wrap_opencode_includes_zen_when_authenticated(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When has_zen_auth() returns True, opencode (zen/go) provider is routed to port+1."""
    captured: dict[str, object] = {}

    def fake_launch(*, env, **kwargs) -> None:
        captured["env"] = env

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    monkeypatch.setattr("headroom.cli.wrap.has_zen_auth", lambda: True)
    monkeypatch.setattr("headroom.cli.wrap._start_proxy", lambda *a, **kw: None)
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    overlay = json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])
    providers = overlay["provider"]

    assert "opencode" in providers
    zen_bu = providers["opencode"]["options"]["baseURL"]
    assert ":8788" in zen_bu, f"Zen should be on port 8788, got: {zen_bu}"


def test_wrap_opencode_does_not_set_apikey(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The overlay must never include apiKey — OpenCode resolves keys independently."""
    captured: dict[str, object] = {}

    def fake_launch(*, env, **kwargs) -> None:
        captured["env"] = env

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    monkeypatch.setattr("headroom.cli.wrap.has_zen_auth", lambda: False)
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    overlay = json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])

    for prov in overlay.get("provider", {}):
        options = overlay["provider"][prov]["options"]
        assert "apiKey" not in options, f"{prov} should not have apiKey set by overlay"


def test_wrap_opencode_env_preserves_existing_vars(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing environment variables survive the overlay injection."""
    captured: dict[str, object] = {}

    def fake_launch(*, env, **kwargs) -> None:
        captured["env"] = env

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    monkeypatch.setenv("MY_CUSTOM_VAR", "my_value")
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    env = captured["env"]
    assert env.get("MY_CUSTOM_VAR") == "my_value"
    assert "OPENCODE_CONFIG_CONTENT" in env


# ---------------------------------------------------------------------------
# Project attribution
# ---------------------------------------------------------------------------


def test_wrap_opencode_project_prefix_before_v1(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The /p/<project> prefix sits before /v1 so split_project_path can strip it."""
    captured: dict[str, object] = {}

    def fake_launch(*, env, **kwargs) -> None:
        captured["env"] = env

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    monkeypatch.chdir("/tmp")
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    overlay = json.loads(captured["env"]["OPENCODE_CONFIG_CONTENT"])
    bu = overlay["provider"]["anthropic"]["options"]["baseURL"]

    # Prefix must be /p/<name>/v1, not /v1/p/<name>.
    assert "/p/" in bu
    idx_p = bu.index("/p/")
    idx_v1 = bu.index(":8787/v1") if ":8787/v1" in bu else len(bu)
    assert idx_p < idx_v1, f"/p/ must come before /v1 in: {bu}"


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------


def test_wrap_opencode_passes_extra_args(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extra arguments are forwarded to opencode via click.UNPROCESSED."""
    captured: dict[str, object] = {}

    def fake_launch(*, args, **kwargs) -> None:
        captured["args"] = args

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    result = runner.invoke(
        main, ["wrap", "opencode", "--no-rtk", "--", "-m", "anthropic/claude-sonnet-4-5"]
    )

    assert result.exit_code == 0
    assert captured["args"] == ("-m", "anthropic/claude-sonnet-4-5")


def test_wrap_opencode_prepare_only_exits_early(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--prepare-only skips the subprocess launch."""
    launch_called = []

    def fake_launch(**kwargs) -> None:
        launch_called.append(True)

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk", "--prepare-only"])

    assert result.exit_code == 0
    assert not launch_called, "_launch_tool should not be called with --prepare-only"


# ---------------------------------------------------------------------------
# Agent metadata
# ---------------------------------------------------------------------------


def test_wrap_opencode_sets_agent_type(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent_type kwarg passed to _launch_tool is 'opencode'."""
    captured: dict[str, object] = {}

    def fake_launch(*, agent_type, **kwargs) -> None:
        captured["agent_type"] = agent_type

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", fake_launch)
    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    assert captured["agent_type"] == "opencode"
