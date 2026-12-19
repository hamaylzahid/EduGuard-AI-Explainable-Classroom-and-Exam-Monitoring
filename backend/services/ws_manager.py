"""
In-memory WebSocket connection manager, keyed by session_id.

This is intentionally simple (in-process dict, not Redis pub/sub) — correct
for a single-process FastAPI deployment (matches the project's existing
SQLite/single-instance scope, spec §82 "don't over-engineer"). If the app
is ever run with multiple worker processes, this would need to move to a
shared broker; documented here rather than silently wrong.

Broadcasts are best-effort: a slow/dead connection is dropped, never
allowed to block or crash the processing loop that's broadcasting.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

from fastapi import WebSocket

logger = logging.getLogger("eduguard.services.ws_manager")

# The main asyncio event loop uvicorn runs on, captured once at app startup
# (backend/main.py's startup handler, which runs ON that loop so
# asyncio.get_running_loop() is safe there). Sync endpoint handlers and
# background threads have NO current event loop of their own —
# asyncio.get_event_loop() called from those contexts raises
# "There is no current event loop" on Python 3.12+ — so they must reference
# this captured loop instead. Set once, read many times.
_main_loop: Optional[asyncio.AbstractEventLoop] = None


def set_main_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _main_loop
    _main_loop = loop


def get_main_loop() -> asyncio.AbstractEventLoop:
    if _main_loop is None:
        raise RuntimeError(
            "Main event loop not captured yet — set_main_loop() must be called "
            "from backend/main.py's startup handler before any broadcast is attempted."
        )
    return _main_loop


class ConnectionManager:
    def __init__(self):
        self._connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.setdefault(session_id, []).append(websocket)

    def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        conns = self._connections.get(session_id)
        if conns and websocket in conns:
            conns.remove(websocket)
        if conns is not None and not conns:
            self._connections.pop(session_id, None)

    async def broadcast(self, session_id: str, message: dict) -> None:
        conns = list(self._connections.get(session_id, []))
        for ws in conns:
            try:
                await ws.send_json(message)
            except Exception as exc:  # noqa: BLE001 — one dead connection must not break others
                logger.info("Dropping dead websocket for session %s: %s", session_id, exc)
                self.disconnect(session_id, ws)

    def broadcast_threadsafe(self, loop: asyncio.AbstractEventLoop, session_id: str, message: dict) -> None:
        """Call from a NON-event-loop thread (e.g. the synchronous video
        processing background task) to schedule a broadcast on the main
        event loop. Never blocks the calling thread on delivery."""
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(session_id, message), loop)
        except Exception as exc:  # noqa: BLE001 — a broadcast failure must never break processing
            logger.warning("Failed to schedule broadcast for session %s: %s", session_id, exc)


manager = ConnectionManager()
