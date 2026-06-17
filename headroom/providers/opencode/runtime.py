"""OpenCode provider runtime.

Phase 1: transient wrap via ``OPENCODE_CONFIG_CONTENT`` env-var overlay.
Zero disk mutation, zero dependencies — overlay JSON is produced by stdlib
``json.dumps`` and cleaned up by process exit.

OpenCode (v1.14+, Bun-compiled) uses the Vercel AI SDK. Both
``@ai-sdk/anthropic`` and ``@ai-sdk/openai`` append their endpoint paths to
the baseURL, so a single ``/v1``-suffixed URL works for both providers:

  ``http://127.0.0.1:{port}/v1``
    → Anthropic requests go to ``.../v1/messages``
    → OpenAI requests go to ``.../v1/chat/completions``
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping


def proxy_base_url(port: int) -> str:
    """Both Anthropic and OpenAI Vercel AI SDK providers expect baseURL with ``/v1`` suffix."""
    return f"http://127.0.0.1:{port}/v1"


def build_overlay(port: int, project: str | None = None) -> dict:
    """Return a minimal opencode config overlay with only baseURL overrides.

    Does *not* set ``apiKey`` — OpenCode resolves keys from ``auth.json``,
    environment variables, and lower-precedence config files independently.
    """
    url = proxy_base_url(port)
    if project:
        url = f"{url}/p/{project}"  # ponytail: per-project attribution via URL prefix

    return {
        "provider": {
            "anthropic": {"options": {"baseURL": url}},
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
        f"  provider.openai.options.baseURL    = {overlay['provider']['openai']['options']['baseURL']}",
    ]
