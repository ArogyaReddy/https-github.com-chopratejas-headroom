"""OpenCode provider runtime.

Phase 1: transient wrap via ``OPENCODE_CONFIG_CONTENT`` env-var overlay.
Zero disk mutation, zero dependencies — overlay JSON is produced by stdlib
``json.dumps`` and cleaned up by process exit.

Provider routing strategy
-------------------------
OpenCode supports 75+ providers in three categories:

  **Direct-call providers** — routable via Headroom.
  The user's machine makes API calls directly to the provider. Overriding
  ``baseURL`` redirects them to the local Headroom proxy.  Examples:
  anthropic, openai, deepseek, groq, together, fireworks, xai, etc.

  **User-configured custom providers** — dynamically discovered.
  Providers explicitly configured in the user's ``opencode.json`` (like
  ``mimo``) are auto-detected at wrap time and added to the overlay so
  their traffic also flows through the proxy.  No hardcoded list needed.

  **OpenCode-managed providers** — routable through a *separate* proxy.
  Zen/Go (``opencode/*``, ``opencode-go/*``) route through OpenCode's
  own servers (``opencode.ai``).  The overlay re-points the ``opencode``
  provider to a second proxy instance (port + 1) that forwards to
  ``https://opencode.ai/zen/v1``.  Zen serves three API formats:

  ===================  ===========================  =================
  Format               Zen endpoint                 Proxy route
  ===================  ===========================  =================
  Anthropic Messages   ``.../zen/v1/messages``      ``/v1/messages``
  OpenAI Chat          ``.../zen/v1/chat/completions`` ``/v1/chat/completions``
  OpenAI Responses     ``.../zen/v1/responses``     ``/v1/responses``
  ===================  ===========================  =================

  Gemini models via zen (3/45) use ``/v1/models/*:generateContent``
  which has a known path mismatch with the proxy's ``/v1beta/models/``
  route.  These are documented as unsupported for v1.

  ``github-copilot`` and ``gitlab`` use OAuth to their respective
  hosts — they cannot be re-pointed to a local proxy.

The overlay does **not** set ``apiKey`` — OpenCode resolves keys from
``auth.json``, environment variables, and lower-precedence config files.

Per-project attribution uses a ``/p/<name>`` path prefix inserted *before*
the ``/v1`` path segment so the proxy's ``split_project_path`` can strip it:

  ``http://127.0.0.1:{port}/p/headroom/v1`` → ``.../p/headroom/v1/messages``
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit


def proxy_base_url(port: int) -> str:
    """Both Anthropic and OpenAI Vercel AI SDK providers expect baseURL with ``/v1`` suffix."""
    return f"http://127.0.0.1:{port}/v1"


# ---------------------------------------------------------------------------
# JSONC comment stripper (stdlib only — no commentjson dep for Phase 1 reading)
# ---------------------------------------------------------------------------

_JSONC_LINE_COMMENT = re.compile(r"//.*$", re.MULTILINE)
_JSONC_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_JSONC_STRING = re.compile(r'"(?:\\.|[^"\\])*"', re.DOTALL)


def _strip_jsonc_comments(text: str) -> str:
    """Remove ``//`` and ``/* */`` style comments from *text*.

    String literals are preserved — comments inside strings are left alone.
    Handles escape sequences (``\"``, ``\\``) correctly.
    """
    # Pass 1: replace all strings with placeholders so comments inside them
    # don't get stripped.
    strings: dict[str, str] = {}
    counter = 0

    def _replace(m: re.Match[str]) -> str:
        nonlocal counter
        placeholder = f"\x00JSONC_S{counter}\x00"
        strings[placeholder] = m.group(0)
        counter += 1
        return placeholder

    text = _JSONC_STRING.sub(_replace, text)

    # Pass 2: strip comments from the remaining text (no strings left).
    text = _JSONC_LINE_COMMENT.sub("", text)
    text = _JSONC_BLOCK_COMMENT.sub("", text)

    # Pass 3: restore the original string literals.
    for placeholder, original in strings.items():
        text = text.replace(placeholder, original)

    return text


# ---------------------------------------------------------------------------
# Provider discovery (stdlib read, no new dependencies)
# ---------------------------------------------------------------------------

_USER_CONFIG_PATHS = [
    Path("opencode.json"),
    Path("opencode.jsonc"),
    Path.home() / ".config" / "opencode" / "opencode.json",
    Path.home() / ".config" / "opencode" / "opencode.jsonc",
]


def discover_user_providers() -> dict[str, dict]:
    """Find all user-configured providers by reading ``opencode.json``.

    Checks the project root first, then the global config directory.
    Returns ``{provider_name: {"options": {"baseURL": url}}, ...}`` for
    every provider found in the config, or ``{}`` if no config exists
    (or the config is unparseable — corrupted JSONC is skipped silently).

    This function handles **JSONC** (JSON with ``//`` and ``/* */``
    comments) via a small stdlib comment stripper so it works without
    the ``commentjson`` optional dependency.
    """
    for candidate in _USER_CONFIG_PATHS:
        p = candidate.expanduser().resolve()
        if not p.exists():
            continue
        try:
            raw = p.read_text(encoding="utf-8")
            clean = _strip_jsonc_comments(raw)
            cfg = json.loads(clean)
        except (json.JSONDecodeError, OSError):
            continue

        providers = cfg.get("provider")
        if not isinstance(providers, dict):
            return {}

        result: dict[str, dict] = {}
        for name in providers:
            if isinstance(providers[name], dict):
                # Shell entry — will be filled with baseURL by build_overlay.
                result[name] = {"options": {}}
        return result

    return {}


def has_zen_auth() -> bool:
    """Return ``True`` if the user has an ``opencode`` or ``opencode-go``
    API key in ``auth.json`` (i.e. a Zen/Go subscription).

    Runs at wrap start to decide whether a second proxy instance (port + 1)
    should be launched to forward zen/go traffic to ``opencode.ai``.
    """
    auth_path = Path.home() / ".local" / "share" / "opencode" / "auth.json"
    if not auth_path.exists():
        return False
    try:
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    for key in ("opencode", "opencode-go"):
        entry = auth.get(key)
        if isinstance(entry, dict) and entry.get("type") == "api":
            return True
    return False


# ---------------------------------------------------------------------------
# Overlay construction
# ---------------------------------------------------------------------------

_CORE_PROVIDERS = ("anthropic", "deepseek", "openai")
_ZEN_PROVIDER = "opencode"


def build_overlay(
    port: int,
    project: str | None = None,
    zen_port: int | None = None,
) -> dict:
    """Return an opencode config overlay with baseURL overrides.

    Parameters
    ----------
    port:
        Port for direct-call providers (anthropic, deepseek, openai, and
        any user-discovered custom providers like ``mimo``).
    project:
        If given, the ``/p/<name>`` prefix is inserted *before* ``/v1`` so
        the Headroom proxy's ``split_project_path`` can strip it for
        per-project attribution.
    zen_port:
        If given, the ``opencode`` (Zen/Go) provider is included in the
        overlay and pointed at this port.  A separate proxy instance on
        *zen_port* should be configured to forward to
        ``https://opencode.ai/zen/v1``.

    Does **not** set ``apiKey`` on any provider — OpenCode resolves keys
    from ``auth.json``, environment variables, and lower-precedence config.
    """
    # ---- Build the base URL (with optional project prefix) ----
    url = proxy_base_url(port)
    if project:
        from headroom.proxy.savings_tracker import sanitize_project_name

        name = sanitize_project_name(project)
        if name is not None:
            parts = urlsplit(url)
            prefixed = f"/p/{quote(name, safe='')}{parts.path}"
            url = urlunsplit(parts._replace(path=prefixed.rstrip("/")))

    # ---- Core direct-call providers (always included) ----
    providers: dict[str, dict] = {
        name: {"options": {"baseURL": url}} for name in _CORE_PROVIDERS
    }

    # ---- User-discovered custom providers (e.g. mimo) ----
    for prov_name, prov_cfg in discover_user_providers().items():
        if prov_name not in providers:
            providers[prov_name] = {"options": {"baseURL": url}}
        # If discover_user_providers returned extra per-provider options,
        # deep-merge them (currently only baseURL is set below).
        providers[prov_name]["options"].setdefault("baseURL", url)

    # ---- Zen/Go provider (separate port when available) ----
    if zen_port is not None:
        zen_url = proxy_base_url(zen_port)
        if project:
            from headroom.proxy.savings_tracker import sanitize_project_name

            name = sanitize_project_name(project)
            if name is not None:
                parts = urlsplit(zen_url)
                prefixed = f"/p/{quote(name, safe='')}{parts.path}"
                zen_url = urlunsplit(parts._replace(path=prefixed.rstrip("/")))
        providers[_ZEN_PROVIDER] = {"options": {"baseURL": zen_url}}

    return {"provider": providers}


def build_launch_env(
    port: int,
    environ: Mapping[str, str] | None = None,
    project: str | None = None,
    zen_port: int | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return ``(env_dict, display_lines)`` for subprocess launch.

    Sets ``OPENCODE_CONFIG_CONTENT`` to a JSON overlay that deep-merges
    with the user's existing opencode config at the highest precedence.
    """
    env = dict(environ or os.environ)
    overlay = build_overlay(port, project=project, zen_port=zen_port)
    content = json.dumps(overlay, separators=(",", ":"))
    env["OPENCODE_CONFIG_CONTENT"] = content

    display: list[str] = [
        f"OPENCODE_CONFIG_CONTENT=<{len(content)} bytes>",
    ]
    providers = overlay.get("provider", {})
    for name in sorted(providers):
        bu = providers[name].get("options", {}).get("baseURL", "—")
        label = _ZEN_PROVIDER if name == _ZEN_PROVIDER else name
        display.append(f"  provider.{label}.options.baseURL = {bu}")

    return env, display
