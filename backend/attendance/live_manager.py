from __future__ import annotations
import time
from dataclasses import dataclass, field

@dataclass
class LiveAttendanceState:
    owner_id: str
    observations: dict[str, list[float]] = field(default_factory=dict)
    present: set[str] = field(default_factory=set)
    started_at: float = field(default_factory=time.time)

class LiveAttendanceManager:
    def __init__(self): self._sessions: dict[str, LiveAttendanceState] = {}
    def start(self, session_id, owner_id):
        self._sessions[session_id] = LiveAttendanceState(owner_id=owner_id); return self._sessions[session_id]
    def get(self, session_id, owner_id):
        state = self._sessions.get(session_id)
        if state is None or state.owner_id != owner_id: return None
        return state
    def stop(self, session_id, owner_id): return self._sessions.pop(session_id, None) if self.get(session_id, owner_id) else None
    def clear(self, session_id, owner_id):
        state = self.get(session_id, owner_id)
        if state: state.observations.clear(); state.present.clear()
        return state

live_attendance = LiveAttendanceManager()

@dataclass
class VideoAttendanceState:
    owner_id: str
    status: str = "UPLOADED"
    processed_frames: int = 0
    total_frames: int = 0
    processing_fps: float = 0.0
    cancel_requested: bool = False
    error: str | None = None
    timing: dict = field(default_factory=dict)
    sampled_frame_count: int = 0
    recognition_call_count: int = 0

video_attendance: dict[str, VideoAttendanceState] = {}
