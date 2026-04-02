import cv2
import mediapipe as mp


class FaceMeshDetector:
    def __init__(
        self,
        static_mode=False,
        max_faces=1,
        refine_landmarks=True,
        detection_conf=0.5,
        tracking_conf=0.5
    ):
        self.static_mode = static_mode
        self.max_faces = max_faces
        self.refine_landmarks = refine_landmarks
        self.detection_conf = detection_conf
        self.tracking_conf = tracking_conf

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=self.static_mode,
            max_num_faces=self.max_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.detection_conf,
            min_tracking_confidence=self.tracking_conf
        )

    def process(self, frame):
        """
        Processes the frame and returns:
        - processed_frame
        - landmarks_list (list of (x, y) points)
        """

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        landmarks_list = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                h, w, _ = frame.shape

                for lm in face_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    landmarks_list.append((x, y))

        return frame, landmarks_list, results

    def draw_landmarks(self, frame, results):
        """
        Draw face mesh on frame
        """
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    self.mp_face_mesh.FACEMESH_CONTOURS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1)
                )
        return frame