"""MediaPipe Pose landmark indices, plus helpers for the throwing side and lead side.

MediaPipe returns 33 landmarks per frame. We only care about the body ones, and
we always talk about them as "throwing side" vs "lead side" so the same code
works for left- and right-handed QBs.
"""
from dataclasses import dataclass

LEFT, RIGHT = "left", "right"

# (left index, right index) for each body part we use.
_PARTS = {
    "shoulder": (11, 12),
    "elbow": (13, 14),
    "wrist": (15, 16),
    "pinky": (17, 18),      # base of the pinky (knuckle area)
    "index": (19, 20),      # base of the index finger (knuckle area)
    "thumb": (21, 22),
    "hip": (23, 24),
    "knee": (25, 26),
    "ankle": (27, 28),
    "heel": (29, 30),
    "foot_index": (31, 32),  # toe
}

NOSE = 0


def idx(part: str, side: str) -> int:
    left, right = _PARTS[part]
    return left if side == LEFT else right


@dataclass(frozen=True)
class Sides:
    """Which side of the body throws, and which side strides forward."""

    throw: str
    lead: str

    @classmethod
    def for_arm(cls, arm: str) -> "Sides":
        arm = arm.strip().lower()
        if arm not in (LEFT, RIGHT):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        return cls(throw=arm, lead=LEFT if arm == RIGHT else RIGHT)

    def t(self, part: str) -> int:
        """Landmark index on the throwing side."""
        return idx(part, self.throw)

    def l(self, part: str) -> int:
        """Landmark index on the lead (front) side."""
        return idx(part, self.lead)


# Skeleton lines for drawing (face points are skipped except the nose).
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (17, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (18, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
