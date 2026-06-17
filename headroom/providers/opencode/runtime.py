"""OpenCode provider runtime.

Phase 1: transient wrap via ``OPENCODE_CONFIG_CONTENT`` env-var overlay.
Zero disk mutation, zero dependencies — overlay JSON is produced by stdlib
``json.dumps`` and cleaned up by process exit.

Provider routing strategy
-------------------------
OpenCode supports 75+ providers, each requiring its own ``provider.<name>.options.baseURL``
entry. Headroom routes the three API formats the proxy can compress:

  =====================  =========================  ===========================
  Format                 Headroom proxy endpoint    Providers routed
  =====================  =========================  ===========================
  Anthropic Messages     ``/v1/messages``           ``anthropic``
  OpenAI Chat Completions ``/v1/chat/completions``  ``openai``, ``deepseek``
  Google Gemini          (Gemini passthrough)       ``google``
  =====================  =========================  ===========================

DeepSeek is included because it's the most commonly used third-party provider
with its own API key; it uses the same ``/v1/chat/completions`` endpoint as
OpenAI.  All four providers share the same ``/v1``-suffixed baseURL.

The overlay does **not** set ``apiKey`` — OpenCode resolves keys from
``auth.json``, environment variables, and lower-precedence config files.
Providers served through OpenCode Go / Zen do NOT need routing (they go
through OpenCode's own infrastructure, not the user's machine).

Per-project attribution uses a ``/p/<name>`` path prefix inserted *before*
the ``/v1`` path segment so the proxy's ``split_project_path`` can strip it:

  ``http://127.0.0.1:{port}/p/headroom/v1`` → ``.../p/headroom/v1/messages``
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from urllib.parse import quote, urlsplit, urlunsplit


def proxy_base_url(port: int) -> str:
    """Both Anthropic and OpenAI Vercel AI SDK providers expect baseURL with ``/v1`` suffix."""
    return f"http://127.0.0.1:{port}/v1"


def build_overlay(port: int, project: str | None = None) -> dict:
    """Return a minimal opencode config overlay with only baseURL overrides.

    Does *not* set ``apiKey`` — OpenCode resolves keys from ``auth.json``,
    environment variables, and lower-precedence config files independently.

    When *project* is given, the ``/p/<name>`` prefix is inserted *before*
    ``/v1`` so the Headroom proxy's ``split_project_path`` can strip it:

      ``http://127.0.0.1:8787/p/headroom/v1``
        → SDK appends ``/messages``
        → proxy strips ``/p/headroom`` → canonical ``/v1/messages``
    """
    url = proxy_base_url(port)
    if project:
        # Match the proxy-side contract: sanitize_project_name validates
        # and normalises the project name before embedding it in the URL.
        # A project name that fails sanitisation (empty after stripping,
        # non-printable characters) is silently dropped — the overlay
        # uses the bare proxy URL without a /p/ prefix.
        from headroom.proxy.savings_tracker import sanitize_project_name

        name = sanitize_project_name(project)
        if name is not None:
            parts = urlsplit(url)
            prefixed = f"/p/{quote(name, safe='')}{parts.path}"
            url = urlunsplit(parts._replace(path=prefixed.rstrip("/")))
            # Prefix must come before the API path segment so the proxy's
            # split_project_path can locate and strip it from incoming requests.

    return {
        "provider": {
            "anthropic": {"options": {"baseURL": url}},
            "deepseek": {"options": {"baseURL": url}},
            "google": {"options": {"baseURL": url}},
            "openai": {"options": {"baseURL": url}},
        }
    }


def build_launch_env(
    port: int,
    environ: Mapping[str, str] | None = None,
    project: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return ``(env_dict, display_lines)`` for subprocess launch.

    Sets ``OPENCODE_CONFIG_CONTENT`` to a JSON overlay that deep-merges
    with the user's existing opencode config at the highest precedence.
    """
    env = dict(environ or os.environ)
    overlay = build_overlay(port, project)
    content = json.dumps(overlay, separators=(",", ":"))
    env["OPENCODE_CONFIG_CONTENT"] = content
    return env, [
        f"OPENCODE_CONFIG_CONTENT=<{len(content)} bytes>",
        f"  provider.anthropic.options.baseURL = {overlay['provider']['anthropic']['options']['baseURL']}",
        f"  provider.deepseek.options.baseURL  = {overlay['provider']['deepseek']['options']['baseURL']}",
        f"  provider.google.options.baseURL    = {overlay['provider']['google']['options']['baseURL']}",
        f"  provider.openai.options.baseURL    = {overlay['provider']['openai']['options']['baseURL']}",
    ]
