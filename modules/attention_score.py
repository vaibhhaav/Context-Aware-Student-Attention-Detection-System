import time
from collections import deque


class AttentionScorer:
    def __init__(self, window_seconds=10, fps=30):
        """
        Real-time attention scoring system

        window_seconds: rolling time window
        fps: expected frame rate
        """

        self.window_size = window_seconds * fps

        # Rolling buffers
        self.gaze_history = deque(maxlen=self.window_size)
        self.gaze_change_history = deque(maxlen=self.window_size)
        self.blink_timestamps = deque()

        # Previous gaze (for movement detection)
        self.prev_gaze = "center"

        # Smoothed score
        self.smoothed_score = 100

    # -----------------------------
    # Update Frame Data
    # -----------------------------
    def update(self, gaze, blink_detected):
        """
        Update metrics per frame
        """

        # Track gaze (center vs not)
        self.gaze_history.append(1 if gaze == "center" else 0)

        # Detect gaze change (random movement)
        if gaze != self.prev_gaze:
            self.gaze_change_history.append(1)
        else:
            self.gaze_change_history.append(0)

        self.prev_gaze = gaze

        # Track blink timestamps
        if blink_detected:
            self.blink_timestamps.append(time.time())

        # Remove old blink timestamps (older than window)
        current_time = time.time()
        while self.blink_timestamps and self.blink_timestamps[0] < current_time - 60:
            self.blink_timestamps.popleft()

    # -----------------------------
    # Compute Metrics
    # -----------------------------
    def compute_metrics(self):
        """
        Compute attention metrics
        """

        total_frames = len(self.gaze_history)

        if total_frames == 0:
            return 0, 0, 0

        # % time eyes on screen
        screen_focus = (sum(self.gaze_history) / total_frames) * 100

        # % random movement
        distraction = (sum(self.gaze_change_history) / total_frames) * 100

        # Blink rate (per minute)
        blink_rate = len(self.blink_timestamps)

        return screen_focus, distraction, blink_rate

    # -----------------------------
    # Compute Final Score
    # -----------------------------
    def compute_score(self):
        """
        Calculate final focus score (0–100)
        """

        screen_focus, distraction, blink_rate = self.compute_metrics()

        # Ideal blink rate ~15/min
        blink_penalty = abs(blink_rate - 15)

        # Weighted formula
        score = (
            0.5 * screen_focus
            - 0.3 * distraction
            - 0.2 * blink_penalty
        )

        # Clamp score
        score = max(0, min(100, score))

        # Smooth score (EMA)
        self.smoothed_score = 0.8 * self.smoothed_score + 0.2 * score

        return int(self.smoothed_score), screen_focus, distraction, blink_rate
    

import cv2


def draw_attention_metrics(frame, score, screen_focus, distraction, blink_rate):
    """
    Display attention metrics on screen
    """

    cv2.putText(frame, f"Focus Score: {score}%",
                (20, 360), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Screen Focus: {int(screen_focus)}%",
                (20, 390), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 0), 2)

    cv2.putText(frame, f"Eye Movement: {int(distraction)}%",
                (20, 420), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 165, 255), 2)

    cv2.putText(frame, f"Blink Rate: {blink_rate}/min",
                (20, 450), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 255), 2)

    return frame