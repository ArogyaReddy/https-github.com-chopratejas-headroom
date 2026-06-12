from __future__ import annotations

import importlib.util
import json
import sys

from click.testing import CliRunner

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
