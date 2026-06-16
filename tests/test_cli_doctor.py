from __future__ import annotations

import importlib.util
import json
import sys
import types

from click.testing import CliRunner

from headroom.cli import _diagnostics
from headroom.cli.main import main


def test_doctor_prints_human_report() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "Runtime" in result.output
    assert "Python" in result.output


def test_doctor_json_emits_structured_report() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert {"runtime", "native", "capabilities", "capability_summary"} <= payload.keys()


def test_doctor_reports_missing_capability_with_install_hint(monkeypatch) -> None:
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "fastapi":
            return None
        return original_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    runner = CliRunner()

    result = runner.invoke(main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    proxy = next(cap for cap in payload["capabilities"] if cap["feature"] == "proxy")
    assert proxy["available"] is False
    assert proxy["install"] == "pip install 'headroom-ai[proxy]'"


def test_doctor_human_report_shows_full_install_command(monkeypatch) -> None:
    # Guards against the table truncating install hints: the full
    # `pip install 'headroom-ai[X]'` command must render on its own line.
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "fastapi":
            return None
        return original_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    runner = CliRunner()

    result = runner.invoke(main, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "pip install 'headroom-ai[proxy]'" in result.output


def test_doctor_does_not_import_heavy_optional_modules(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "fastapi", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    runner = CliRunner()

    result = runner.invoke(main, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    assert "fastapi" not in sys.modules
    assert "torch" not in sys.modules


def test_doctor_json_exits_nonzero_for_unsupported_python(monkeypatch) -> None:
    runtime = {
        "version": "3.9.20",
        "version_info": (3, 9, 20),
        "supported": False,
        "supported_range": "3.10+",
        "platform": "test-platform",
        "executable": "/tmp/python",
        "note": "Python 3.10+ is required",
    }
    monkeypatch.setattr(_diagnostics, "python_runtime", lambda: runtime)
    monkeypatch.setattr(_diagnostics, "native_core", lambda: {"present": True, "detail": "ok"})
    monkeypatch.setattr(_diagnostics, "capabilities", lambda: [])
    monkeypatch.setattr(_diagnostics, "capability_summary", lambda caps: ["library", "wrap"])

    result = CliRunner().invoke(main, ["doctor", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["runtime"]["note"] == "Python 3.10+ is required"


def test_native_core_reports_missing_when_spec_absent(monkeypatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    result = _diagnostics.native_core()

    assert result["present"] is False
    assert "reinstall the built wheel" in str(result["detail"])


def test_native_core_reports_broken_when_marker_missing(monkeypatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    fake_core = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "headroom._core", fake_core)

    result = _diagnostics.native_core()

    assert result == {"present": False, "detail": "broken: headroom._core.hello() is missing"}


def test_native_core_reports_unexpected_marker(monkeypatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    fake_core = types.SimpleNamespace(hello=lambda: "surprise")
    monkeypatch.setitem(sys.modules, "headroom._core", fake_core)

    result = _diagnostics.native_core()

    assert result["present"] is False
    assert "unexpected marker 'surprise'" in str(result["detail"])


def test_capability_summary_reports_runnable_surfaces() -> None:
    caps = [
        {"feature": "proxy", "available": True},
        {"feature": "mcp", "available": False},
    ]

    assert _diagnostics.capability_summary(caps) == ["library", "wrap", "proxy"]
