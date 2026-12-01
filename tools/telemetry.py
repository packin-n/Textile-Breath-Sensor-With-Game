"""Local UDP telemetry so observation windows can watch a running game.

Only one program can open the belt's COM port, so the game re-broadcasts
each sensor sample it has already logged to 127.0.0.1.  Viewers
(``tools/live_monitor.py``) listen on that port.  Sending never blocks or
raises into the game; with no listener the datagrams are simply dropped.
"""

from __future__ import annotations

import json
import math
import socket

DEFAULT_PORT = 47800
HOST = "127.0.0.1"


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class TelemetrySender:
    def __init__(self, port: int = DEFAULT_PORT, host: str = HOST):
        self.address = (host, int(port))
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.sent = 0

    def send(self, fields: dict) -> None:
        try:
            payload = json.dumps({key: _clean(value) for key, value in fields.items()},
                                 separators=(",", ":")).encode("utf-8")
            self.socket.sendto(payload, self.address)
            self.sent += 1
        except (OSError, TypeError, ValueError):
            pass

    def close(self) -> None:
        try:
            self.socket.close()
        except OSError:
            pass
