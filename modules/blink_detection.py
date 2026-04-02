import cv2
import numpy as np
from collections import deque
import time


class BlinkDetector:
    def __init__(self):
        # Eye landmark indices (MediaPipe FaceMesh)
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        # buffers for smoothing
        self.ear_buffer = deque(maxlen=7)
        self.blink_history = deque(maxlen=20)

        # calibration values
        self.baseline_ear = None
        self.dynamic_threshold = None

        # blink tracking
        self.eye_closed_frames = 0
        self.blink_count = 0

        # timing
        self.last_blink_time = time.time()

    # -----------------------------
    # 📏 EAR CALCULATION
    # -----------------------------
    def _distance(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def calculate_ear(self, eye):
        # vertical distances
        A = self._distance(eye[1], eye[5])
        B = self._distance(eye[2], eye[4])

        # horizontal distance
        C = self._distance(eye[0], eye[3])

        ear = (A + B) / (2.0 * C + 1e-6)
        return ear

    # -----------------------------
    # 🎯 ADAPTIVE CALIBRATION
    # -----------------------------
    def calibrate(self, ear_value):
        """
        Called during first 2–3 seconds of usage.
        Learns user's normal eye openness (important for glasses users)
        """
        if self.baseline_ear is None:
            self.baseline_ear = ear_value
        else:
            # exponential moving average
            self.baseline_ear = 0.9 * self.baseline_ear + 0.1 * ear_value

        # dynamic threshold (adaptive)
        self.dynamic_threshold = self.baseline_ear * 0.75

    # -----------------------------
    # 🧠 SMOOTH EAR (Glasses robustness)
    # -----------------------------
    def smooth_ear(self, ear):
        self.ear_buffer.append(ear)
        return sum(self.ear_buffer) / len(self.ear_buffer)

    # -----------------------------
    # 👁️ MAIN UPDATE FUNCTION
    # -----------------------------
    def update(self, landmarks):
        left_eye = [landmarks[i] for i in self.LEFT_EYE]
        right_eye = [landmarks[i] for i in self.RIGHT_EYE]

        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        ear = (left_ear + right_ear) / 2.0

        # smooth for stability (important for glasses glare)
        ear = self.smooth_ear(ear)

        # calibrate in initial phase
        if self.baseline_ear is None:
            self.calibrate(ear)
            return {
                "ear": ear,
                "blink": False,
                "drowsy": False,
                "status": "Calibrating"
            }

        # fallback threshold if calibration unstable
        if self.dynamic_threshold is None:
            self.dynamic_threshold = 0.2

        # -----------------------------
        # 👁️ BLINK DETECTION
        # -----------------------------
        blink_detected = False

        if ear < self.dynamic_threshold:
            self.eye_closed_frames += 1
        else:
            if 2 <= self.eye_closed_frames <= 6:
                blink_detected = True
                self.blink_count += 1
                self.last_blink_time = time.time()

            self.eye_closed_frames = 0

        # -----------------------------
        # 😴 DROWSINESS DETECTION
        # -----------------------------
        time_since_blink = time.time() - self.last_blink_time

        drowsy = False

        # long eye closure
        if self.eye_closed_frames > 15:
            drowsy = True

        # low blink rate (fatigue indicator)
        self.blink_history.append(time_since_blink)

        avg_blink_gap = np.mean(self.blink_history)

        if avg_blink_gap > 6:  # no blink for long time
            drowsy = True

        # -----------------------------
        # 📊 OUTPUT
        # -----------------------------
        return {
            "ear": round(ear, 4),
            "blink": blink_detected,
            "blink_count": self.blink_count,
            "drowsy": drowsy,
            "threshold": round(self.dynamic_threshold, 4),
            "status": "Alert" if not drowsy else "Drowsy"
        }

    # -----------------------------
    # Legacy callback for existing code
    # -----------------------------
    def process(self, landmarks):
        """Compatibility wrapper for main.py usage."""
        report = self.update(landmarks)
        blink = report.get("blink", False)
        eyes_closed = report.get("drowsy", False)
        blink_rate = report.get("blink_count", 0)
        return blink, eyes_closed, blink_rate

    # -----------------------------
    # 👁️ Visualization
    # -----------------------------
    def draw(self, frame, blink_rate, eyes_closed):
        status = "Eyes Closed" if eyes_closed else "Eyes Open"
        color = (0, 0, 255) if eyes_closed else (0, 255, 0)

        cv2.putText(frame, f"Blink Count: {blink_rate}",
                    (20, 180), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 0), 2)

        cv2.putText(frame, f"Eye Status: {status}",
                    (20, 210), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        return frame