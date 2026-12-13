"""Stdlib audio backend client with duration-scaled timeouts."""
from __future__ import annotations

import socket
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from .proc import http_json


class AudioBackendClient:
    """Call an audio server while preserving it across ordinary HTTP errors."""

    def __init__(self, base_url: str, on_timeout: Optional[Callable[[], None]] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.on_timeout = on_timeout or (lambda: None)

    @staticmethod
    def timeout_for(payload: dict[str, Any]) -> float:
        duration = float(payload.get("duration_sec", payload.get("length_sec", 0)) or 0)
        return min(1800.0, max(600.0, 600.0 + duration * 20.0))

    def synthesize(self, payload: dict[str, Any]) -> Any:
        timeout = self.timeout_for(payload)
        try:
            return http_json(f"{self.base_url}/synthesize", method="POST",
                             payload=payload, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except (TimeoutError, socket.timeout, urllib.error.URLError):
            self.on_timeout()
            raise
