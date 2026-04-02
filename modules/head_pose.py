import cv2
import numpy as np


class HeadPoseEstimator:
    def __init__(self):
        """
        Head Pose Estimation using 2D facial landmarks
        """

        # 3D model points (standard face model)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye left corner
            (225.0, 170.0, -135.0),   # Right eye right corner
            (-150.0, -150.0, -125.0), # Left mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ], dtype=np.float64)

    def get_head_pose(self, frame, landmarks):
        """
        Returns:
        - angles (pitch, yaw, roll)
        - direction (up, down, left, right, forward)
        """

        if len(landmarks) < 468:
            return (0, 0, 0), "unknown"

        h, w, _ = frame.shape

        # 2D image points from landmarks (MediaPipe indices)
        image_points = np.array([
            landmarks[1],    # Nose tip
            landmarks[152],  # Chin
            landmarks[33],   # Left eye corner
            landmarks[263],  # Right eye corner
            landmarks[61],   # Left mouth
            landmarks[291]   # Right mouth
        ], dtype=np.float64)

        # Camera internals
        focal_length = w
        center = (w / 2, h / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))  # no distortion

        # Solve PnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            camera_matrix,
            dist_coeffs
        )

        if not success:
            return (0, 0, 0), "unknown"

        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        # Get Euler angles
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

        pitch = angles[0] * 360
        yaw = angles[1] * 360
        roll = angles[2] * 360

        # -----------------------------
        # Direction Classification
        # -----------------------------
        if yaw < -10:
            direction = "left"
        elif yaw > 10:
            direction = "right"
        elif pitch < -10:
            direction = "down"
        elif pitch > 10:
            direction = "up"
        else:
            direction = "forward"

        return (pitch, yaw, roll), direction

    def draw_head_pose(self, frame, direction, angles):
        """
        Draw head pose info on frame
        """

        pitch, yaw, roll = angles

        text = f"Head: {direction}"
        angles_text = f"P:{int(pitch)} Y:{int(yaw)} R:{int(roll)}"

        cv2.putText(frame, text, (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.putText(frame, angles_text, (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        return frame