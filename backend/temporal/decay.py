"""
Gradual risk decay (spec §20).

Model: simple exponential decay toward a floor, driven entirely by VIDEO
TIME deltas passed in by the caller — this module never touches the system
clock. The exponential-decay choice is an engineering convenience, not a
validated psychological/behavioral model. Treat risk_decay_half_life_seconds
as a tunable knob, not a scientific constant.
"""
from __future__ import annotations

import math


def decay_score(
    previous_score: float,
    elapsed_video_seconds: float,
    half_life_seconds: float,
    floor: float = 0.0,
) -> float:
    """Decay `previous_score` toward `floor` over `elapsed_video_seconds`
    of video time, with an exponential half-life. elapsed_video_seconds and
    half_life_seconds must both be in the same (video) time basis."""
    if elapsed_video_seconds <= 0 or half_life_seconds <= 0:
        return previous_score
    decay_factor = math.pow(0.5, elapsed_video_seconds / half_life_seconds)
    return floor + (previous_score - floor) * decay_factor
