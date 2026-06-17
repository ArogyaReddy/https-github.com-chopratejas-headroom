"""OpenCode provider runtime.

Phase 1: transient wrap via ``OPENCODE_CONFIG_CONTENT`` env-var overlay.
Zero disk mutation, zero dependencies — overlay JSON is produced by stdlib
``json.dumps`` and cleaned up by process exit.

Provider routing strategy
-------------------------
OpenCode supports 75+ providers, but they fall into two categories:

  **Direct-call providers** (routable via Headroom)
  The user's machine makes API calls directly to the provider. These can
  be redirected to the local Headroom proxy by overriding ``baseURL``.
  Examples: anthropic, openai, deepseek, groq, together, fireworks, xai, etc.

  **OpenCode-managed providers** (NOT routable)
  Requests go to OpenCode's servers (``opencode.ai``) which then route to
  the underlying LLM. Traffic never hits the local network, so Headroom
  cannot intercept or compress it.
  Examples: opencode/* (Zen), opencode-go/* (Go), github-copilot.

The overlay routes three direct-call providers that cover the two API
formats the Headroom proxy compresses:

  =====================  =========================  ===========================
  Provider               API format                 Headroom proxy endpoint
  =====================  =========================  ===========================
  ``anthropic``          Anthropic Messages API     ``/v1/messages``
  ``openai``             OpenAI Chat Completions    ``/v1/chat/completions``
  ``deepseek``           OpenAI-compatible          ``/v1/chat/completions``
  =====================  =========================  ===========================

``deepseek`` is included because it is the most common third-party
provider where users have their own API key. It uses the same
``/v1/chat/completions`` endpoint as ``openai`` and shares the same
``/v1``-suffixed baseURL.

The overlay does **not** set ``apiKey`` — OpenCode resolves keys from
``auth.json``, environment variables, and lower-precedence config files.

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
        f"  provider.openai.options.baseURL    = {overlay['provider']['openai']['options']['baseURL']}",
    ]
