"""Tests for the ``headroom wrap opencode`` command."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli.main import main


class _FakePopen:
    """A mock subprocess.Popen that polls as alive."""

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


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
    """OPENCODE_CONFIG_CONTENT is populated with baseURL overrides for core providers."""
    captured: dict[str, object] = {}

    def fake_build_launch_env(port_map, environ=None, project=None):
        import os as _os

        providers = {}
        for name, port in sorted(port_map.items()):
            providers[name] = {
                "options": {"baseURL": f"http://127.0.0.1:{port}/v1"}
            }
        overlay = {"provider": providers}
        content = json.dumps(overlay, separators=(",", ":"))
        env = dict(_os.environ)
        env["OPENCODE_CONFIG_CONTENT"] = content
        return env, [f"OPENCODE_CONFIG_CONTENT=<{len(content)} bytes>"]

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr(
        "headroom.cli.wrap._launch_tool",
        lambda **kw: captured.update(kw),
    )
    monkeypatch.setattr("headroom.cli.wrap._start_proxy", lambda *a, **kw: None)
    monkeypatch.setattr(
        "headroom.providers.opencode.build_launch_env", fake_build_launch_env
    )

    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0, result.output
    env = captured.get("env", {})
    assert isinstance(env, dict)

    content_raw = env.get("OPENCODE_CONFIG_CONTENT")
    assert content_raw is not None, "OPENCODE_CONFIG_CONTENT not set"

    overlay = json.loads(content_raw)
    providers = overlay["provider"]

    for name in ("anthropic", "deepseek", "openai"):
        assert name in providers, f"{name} missing from overlay"
        bu = providers[name]["options"]["baseURL"]
        assert ":8787" in bu

    # In v2, all discovered providers appear — including opencode from auth.json.
    assert "opencode" in providers, "v2: all providers discovered from auth appear"


def test_wrap_opencode_includes_zen_when_authenticated(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2: port_map includes all providers discovered from config + auth.

    The real build_provider_upstream_map() finds opencode, opencode-go,
    anthropic, deepseek, openai, google, mimo from the user's config +
    auth.json.  Each unique upstream gets its own port.
    """
    captured_kwargs: dict[str, object] = {}

    def fake_build_env(port_map, environ=None, project=None):
        captured_kwargs["port_map"] = port_map
        providers = {}
        for name, port in sorted(port_map.items()):
            providers[name] = {
                "options": {"baseURL": f"http://127.0.0.1:{port}/v1"}
            }
        content = json.dumps({"provider": providers}, separators=(",", ":"))
        env = dict(environ or os.environ)
        env["OPENCODE_CONFIG_CONTENT"] = content
        return env, [f"OPENCODE_CONFIG_CONTENT=<{len(content)} bytes>"]

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr("headroom.cli.wrap._launch_tool", lambda **kw: None)
    monkeypatch.setattr("headroom.cli.wrap._start_proxy", lambda *a, **kw: _FakePopen())
    monkeypatch.setattr(
        "headroom.providers.opencode.build_launch_env", fake_build_env
    )

    result = runner.invoke(main, ["wrap", "opencode", "--no-rtk"])

    assert result.exit_code == 0
    port_map = captured_kwargs.get("port_map", {})
    assert isinstance(port_map, dict), f"Expected dict, got {type(port_map)}"
    # opencode (zen) should be in the port_map (user has zen auth)
    assert "opencode" in port_map, f"opencode missing from port_map: {sorted(port_map)}"
    # opencode-go should also be there
    assert "opencode-go" in port_map
    # All providers should have integer ports
    for name, port_val in port_map.items():
        assert isinstance(port_val, int), f"{name} port should be int, got {type(port_val)}"


def test_wrap_opencode_does_not_set_apikey(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The overlay must never include apiKey — OpenCode resolves keys independently."""
    captured: dict[str, object] = {}

    monkeypatch.setattr("headroom.cli.wrap.shutil.which", lambda _: "/usr/bin/opencode")
    monkeypatch.setattr(
        "headroom.cli.wrap._launch_tool",
        lambda **kw: captured.update(kw),
    )
    monkeypatch.setattr("headroom.cli.wrap._start_proxy", lambda *a, **kw: None)
    # Mock the upstream map to return only 3 providers with no apiKey
    monkeypatch.setattr(
        "headroom.providers.opencode.build_provider_upstream_map",
        lambda: {
            "anthropic": "https://api.anthropic.com/v1",
            "deepseek": "https://api.deepseek.com/v1",
            "openai": "https://api.openai.com/v1",
        },
    )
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
