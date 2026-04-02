import cv2
import numpy as np


class EyeTracker:
    def __init__(self):
        """
        Eye tracking using MediaPipe Face Mesh landmarks
        Includes:
        - Gaze detection
        - Confidence estimation (for glasses handling)
        """

        # Left & Right Eye Landmark Indices (MediaPipe)
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        # Iris landmarks (refined mesh must be enabled)
        self.LEFT_IRIS = [474, 475, 476, 477]
        self.RIGHT_IRIS = [469, 470, 471, 472]

        self.prev_gaze = "center"

    # -----------------------------
    # Helper Functions
    # -----------------------------
    def _get_eye_region(self, landmarks, indices):
        return np.array([landmarks[i] for i in indices if i < len(landmarks)])

    def _get_center(self, points):
        return np.mean(points, axis=0).astype(int)

    def _distance(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    # -----------------------------
    # Confidence Estimation
    # -----------------------------
    def get_eye_confidence(self, eye_points):
        """
        Estimate reliability of eye detection
        Low confidence = possible glasses/reflection
        """
        if len(eye_points) < 6:
            return 0

        width = self._distance(eye_points[0], eye_points[3])
        height = (self._distance(eye_points[1], eye_points[5]) +
                  self._distance(eye_points[2], eye_points[4])) / 2

        if width == 0:
            return 0

        ratio = height / width

        # Normal eye ratio range ~0.2–0.4
        if 0.15 < ratio < 0.5:
            return 1.0
        else:
            return 0.3  # low confidence (glasses / occlusion)

    # -----------------------------
    # Gaze Direction Detection
    # -----------------------------
    def get_gaze_direction(self, landmarks):
        """
        Returns:
        - gaze_direction: left/right/center/down
        - confidence: reliability score
        """

        if len(landmarks) == 0:
            return "unknown", 0

        # Extract regions
        left_eye = self._get_eye_region(landmarks, self.LEFT_EYE)
        right_eye = self._get_eye_region(landmarks, self.RIGHT_EYE)

        left_iris = self._get_eye_region(landmarks, self.LEFT_IRIS)
        right_iris = self._get_eye_region(landmarks, self.RIGHT_IRIS)

        # Check if iris detected
        if len(left_iris) == 0 or len(right_iris) == 0:
            return self.prev_gaze, 0.2

        # Compute centers
        left_eye_center = self._get_center(left_eye)
        right_eye_center = self._get_center(right_eye)

        left_iris_center = self._get_center(left_iris)
        right_iris_center = self._get_center(right_iris)

        # Horizontal gaze ratio
        left_ratio = (left_iris_center[0] - left_eye[0][0]) / (
            left_eye[3][0] - left_eye[0][0] + 1e-6
        )
        right_ratio = (right_iris_center[0] - right_eye[0][0]) / (
            right_eye[3][0] - right_eye[0][0] + 1e-6
        )

        avg_ratio = (left_ratio + right_ratio) / 2

        # Vertical check
        vertical_diff = abs(left_iris_center[1] - left_eye_center[1])

        # -----------------------------
        # Gaze Classification
        # -----------------------------
        if avg_ratio < 0.35:
            gaze = "left"
        elif avg_ratio > 0.65:
            gaze = "right"
        else:
            gaze = "center"

        if vertical_diff > 10:
            gaze = "down"

        # -----------------------------
        # Confidence Handling (Glasses)
        # -----------------------------
        left_conf = self.get_eye_confidence(left_eye)
        right_conf = self.get_eye_confidence(right_eye)

        confidence = (left_conf + right_conf) / 2

        # Fallback if low confidence
        if confidence < 0.5:
            gaze = self.prev_gaze  # stabilize output

        self.prev_gaze = gaze

        return gaze, confidence

    # -----------------------------
    # Visualization
    # -----------------------------
    def draw_gaze(self, frame, gaze, confidence):
        text = f"Gaze: {gaze} ({confidence:.2f})"

        color = (0, 255, 0) if confidence > 0.5 else (0, 165, 255)

        cv2.putText(
            frame,
            text,
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        return frame