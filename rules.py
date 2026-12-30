"""Behavioral rules for SmartTrace, kept separate from the camera and the model."""
import math
from dataclasses import dataclass, field

LOITER_SECONDS = 5.0      # stays near one spot
LOITER_RADIUS = 120       # pixels, on a 640x480 frame
LINGER_SECONDS = 20.0     # stays in view
FREQUENCY_LIMIT = 3       # alert when appearances exceed this
MIN_GAP = 0.5             # shorter dropouts are detector flicker, not a return
FORGET_AFTER = 10.0       # seconds before an unseen track is discarded


@dataclass
class Track:
    first_seen: float
    last_seen: float
    anchor: tuple
    anchor_time: float
    appearances: int = 1
    alerted: set = field(default_factory=set)


class RuleEngine:
    def __init__(self):
        self.tracks = {}

    def update(self, track_id, center, now):
        """Update one person. Returns (track, list of newly triggered rules)."""
        t = self.tracks.get(track_id)
        if t is None or now - t.last_seen > FORGET_AFTER:
            t = self.tracks[track_id] = Track(now, now, center, now)
        elif now - t.last_seen >= MIN_GAP:
            t.appearances += 1
            t.anchor, t.anchor_time = center, now  # time away is not loitering
        t.last_seen = now

        # Moving away from the anchor starts a new stationary period
        if math.dist(center, t.anchor) > LOITER_RADIUS:
            t.anchor, t.anchor_time = center, now

        checks = {
            "loitering": now - t.anchor_time >= LOITER_SECONDS,
            "lingering": now - t.first_seen >= LINGER_SECONDS,
            "frequency": t.appearances > FREQUENCY_LIMIT,
        }
        new = [name for name, met in checks.items() if met and name not in t.alerted]
        t.alerted.update(new)
        return t, new
