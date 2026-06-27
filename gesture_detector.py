"""
gesture_detector.py
Classifies each tracked hand as "Open" or "Closed" from its 21 landmarks,
with hysteresis so the state doesn't flicker frame to frame.
(Python equivalent of the original repo's gestureDetector.js)
"""
from utils import distance

FINGER_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
MIDDLE_MCP = 9


class _HandState:
    """Per-hand smoothing / hysteresis buffer."""
    __slots__ = ("state", "candidate", "confidence")

    def __init__(self):
        self.state = "Closed"
        self.candidate = "Closed"
        self.confidence = 0


class GestureDetector:
    def __init__(self, open_threshold=4, closed_threshold=1,
                 confidence_frames=4, thumb_bias=1.15):
        self.open_threshold = open_threshold
        self.closed_threshold = closed_threshold
        self.confidence_frames = confidence_frames
        self.thumb_bias = thumb_bias
        self._states = {}  # label -> _HandState

    def set_params(self, open_threshold=None, closed_threshold=None,
                   confidence_frames=None, thumb_bias=None):
        if open_threshold is not None:
            self.open_threshold = open_threshold
        if closed_threshold is not None:
            self.closed_threshold = closed_threshold
        if confidence_frames is not None:
            self.confidence_frames = max(1, confidence_frames)
        if thumb_bias is not None:
            self.thumb_bias = thumb_bias

    def _count_extended_fingers(self, pts):
        wrist = pts[WRIST]
        count = 0
        for name, tip_idx in FINGER_TIPS.items():
            pip_idx = FINGER_PIPS[name]
            tip_d = distance(wrist, pts[tip_idx])
            pip_d = distance(wrist, pts[pip_idx])
            if tip_d > pip_d * 1.1:
                count += 1
        thumb_tip_d = distance(wrist, pts[THUMB_TIP])
        thumb_ip_d = distance(wrist, pts[THUMB_IP])
        if thumb_tip_d > thumb_ip_d * self.thumb_bias:
            count += 1
        return count

    @staticmethod
    def _palm_center(pts):
        ids = (0, 5, 9, 13, 17)
        xs = sum(pts[i][0] for i in ids) / len(ids)
        ys = sum(pts[i][1] for i in ids) / len(ids)
        return (xs, ys)

    @staticmethod
    def _hand_scale(pts):
        return max(distance(pts[WRIST], pts[MIDDLE_MCP]), 1.0)

    def update(self, hand):
        label = hand["label"]
        pts = hand["landmarks"]

        finger_count = self._count_extended_fingers(pts)
        palm_center = self._palm_center(pts)
        scale = self._hand_scale(pts)

        st = self._states.setdefault(label, _HandState())

        if finger_count >= self.open_threshold:
            candidate = "Open"
        elif finger_count <= self.closed_threshold:
            candidate = "Closed"
        else:
            candidate = st.state  # ambiguous -> hold previous state

        if candidate == st.candidate:
            st.confidence += 1
        else:
            st.candidate = candidate
            st.confidence = 1

        if st.confidence >= self.confidence_frames:
            st.state = st.candidate

        return {
            "label": label,
            "state": st.state,
            "finger_count": finger_count,
            "palm_center": palm_center,
            "scale": scale,
            "raw": hand["raw"],
        }

    def prune(self, seen_labels):
        """Drop smoothing state for hands no longer visible."""
        for label in list(self._states.keys()):
            if label not in seen_labels:
                del self._states[label]