import cv2
import numpy as np
from collections import deque


class HandMovementDetector:
    def __init__(self, buffer_size=10, motion_threshold=500):
        """
        Detects hand movement using frame differencing

        buffer_size: frames to track motion over time
        motion_threshold: minimum contour area to consider movement
        """

        self.prev_gray = None
        self.motion_history = deque(maxlen=buffer_size)
        self.motion_threshold = motion_threshold

        self.writing_state = "Idle"

    def preprocess(self, frame):
        """
        Convert frame to grayscale and blur to reduce noise
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray

    def detect_motion(self, frame):
        """
        Detect motion using frame differencing
        """
        gray = self.preprocess(frame)

        if self.prev_gray is None:
            self.prev_gray = gray
            return frame, 0, False

        # Compute absolute difference
        diff = cv2.absdiff(self.prev_gray, gray)

        # Threshold the difference
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # Remove noise
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area < self.motion_threshold:
                continue

            motion_area += area

            # Draw bounding box (optional visualization)
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self.prev_gray = gray

        is_motion = motion_area > self.motion_threshold

        return frame, motion_area, is_motion

    def classify_writing(self, is_motion):
        """
        Classify writing based on motion consistency
        """
        self.motion_history.append(1 if is_motion else 0)

        motion_sum = sum(self.motion_history)

        # Writing = consistent small movement
        if motion_sum > len(self.motion_history) * 0.6:
            self.writing_state = "Writing"
        elif motion_sum > len(self.motion_history) * 0.2:
            self.writing_state = "Possible Writing"
        else:
            self.writing_state = "Idle"

        return self.writing_state

    def process(self, frame):
        """
        Full pipeline:
        - Detect motion
        - Classify writing
        """
        frame, motion_area, is_motion = self.detect_motion(frame)
        state = self.classify_writing(is_motion)

        return frame, state, motion_area

    def draw(self, frame, state, motion_area):
        """
        Draw results on frame
        """

        color = (0, 255, 0) if state == "Writing" else (0, 165, 255)

        cv2.putText(frame, f"Hand Activity: {state}",
                    (20, 210), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        cv2.putText(frame, f"Motion Area: {int(motion_area)}",
                    (20, 240), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 0), 2)

        return frame