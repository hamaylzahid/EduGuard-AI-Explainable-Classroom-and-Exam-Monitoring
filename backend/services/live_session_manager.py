"""
Live-session orchestrator cache — keyed by session_id, mirrors
backend/services/ws_manager.py's pattern (in-process dict, single-worker
scope, documented as such rather than silently wrong at scale).

A live camera session sends one frame at a time over HTTP (no video file to
loop over), but PosePrimarySessionOrchestrator's tracking/temporal state
must persist ACROSS those calls for the same session — this cache holds
one orchestrator instance per active live session so state isn't lost
between frames.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from backend.services.pose_primary_orchestrator import PosePrimarySessionOrchestrator

logger = logging.getLogger("eduguard.services.live_session_manager")


class LiveSessionManager:
    def __init__(self):
        self._orchestrators: Dict[str, PosePrimarySessionOrchestrator] = {}
        self._frame_counters: Dict[str, int] = {}

    def register(self, session_id: str, orchestrator: PosePrimarySessionOrchestrator) -> None:
        self._orchestrators[session_id] = orchestrator
        self._frame_counters[session_id] = 0

    def get(self, session_id: str) -> Optional[PosePrimarySessionOrchestrator]:
        return self._orchestrators.get(session_id)

    def next_frame_index(self, session_id: str) -> int:
        idx = self._frame_counters.get(session_id, 0)
        self._frame_counters[session_id] = idx + 1
        return idx

    def is_active(self, session_id: str) -> bool:
        return session_id in self._orchestrators

    def end(self, session_id: str) -> Optional[PosePrimarySessionOrchestrator]:
        """Removes and returns the orchestrator so the caller can finalize
        it (close any still-open events) — cache no longer holds it after
        this, so a stale/duplicate 'stop' call is a safe no-op (returns None)."""
        self._frame_counters.pop(session_id, None)
        return self._orchestrators.pop(session_id, None)


live_sessions = LiveSessionManager()
