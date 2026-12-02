"""aiohttp middleware answering a config-backend outage instead of letting it end the gateway.

``ConfigBackendUnavailable`` is a ``SystemExit`` on purpose (config readers must not serve
defaults instead of the selected backend's config). Escaping an aiohttp handler task, a
``SystemExit`` stops the event loop, so a remote-config plane blip during one request took the
whole gateway down. This middleware turns it into that request's 503.
"""

from __future__ import annotations

import os
from typing import Any

from aiohttp import web

from gateway.platforms._shared import coerce_port
from hermes_cli.config_backend import ConfigBackendUnavailable


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8642


def listen_address(extra: dict[str, Any]) -> tuple[str, int]:
    """Host/port the adapter binds: config.yaml ``platforms.api_server`` wins over the env fallbacks.

    Shared with the CLI restart path, which must wait on the SAME address the replacement will
    bind — an env-only reading missed every config.yaml port (#91547).
    """
    host = extra.get("host", os.getenv("API_SERVER_HOST", DEFAULT_HOST))
    raw_port = extra.get("port")
    if raw_port is None:
        raw_port = os.getenv("API_SERVER_PORT", str(DEFAULT_PORT))
    return host, coerce_port(raw_port, DEFAULT_PORT)


@web.middleware
async def config_unavailable_middleware(request: web.Request, handler):
    try:
        return await handler(request)
    except ConfigBackendUnavailable as exc:
        return web.json_response(
            {"error": {"message": str(exc.code), "type": "server_error", "code": "config_backend_unavailable"}},
            status=503)
