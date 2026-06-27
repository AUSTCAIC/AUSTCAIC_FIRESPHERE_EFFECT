"""
hand_tracker.py
Thin wrapper around MediaPipe's Hands solution.
(Python equivalent of the original repo's handTracker.js, which used
@mediapipe/tasks-vision HandLandmarker in the browser)
"""
import cv2
import mediapipe as mp


class HandTracker:
    def __init__(self, max_hands=2, detection_conf=0.5, tracking_conf=0.5):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.drawing = mp.solutions.drawing_utils
        self.drawing_styles = mp.solutions.drawing_styles

    def process(self, frame_bgr):
        """
        Runs detection on a BGR frame (already flipped/mirrored if desired).
        Returns a list of dicts: {label, score, landmarks (21 (x,y) px tuples), raw}
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)

        hands_out = []
        if result.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
                handedness = result.multi_handedness[idx].classification[0]
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
                hands_out.append({
                    "label": handedness.label,   # "Left" / "Right"
                    "score": handedness.score,
                    "landmarks": pts,
                    "raw": hand_landmarks,
                })
        return hands_out

    def draw_landmarks(self, frame, raw_landmarks):
        self.drawing.draw_landmarks(
            frame, raw_landmarks, self._mp_hands.HAND_CONNECTIONS,
            self.drawing_styles.get_default_hand_landmarks_style(),
            self.drawing_styles.get_default_hand_connections_style(),
        )

    def close(self):
        self._hands.close()