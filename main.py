import cv2
import time

# Modules
from modules.face_mesh import FaceMeshDetector
from modules.eye_tracking import EyeTracker
from modules.blink_detection import BlinkDetector
from modules.head_pose import HeadPoseEstimator
from modules.hand_movement import HandMovementDetector
from modules.object_detection import PhoneDetector
from modules.decision_engine import DecisionEngine, draw_state
from modules.attention_score import AttentionScorer, draw_attention_metrics


def main():
    # -----------------------------
    # Initialize Modules
    # -----------------------------
    cap = cv2.VideoCapture(0)

    face_detector = FaceMeshDetector()
    eye_tracker = EyeTracker()
    blink_detector = BlinkDetector()
    head_pose = HeadPoseEstimator()
    hand_detector = HandMovementDetector()
    phone_detector = PhoneDetector()
    decision_engine = DecisionEngine()
    scorer = AttentionScorer()

    # FPS tracking
    prev_time = 0
    frame_count = 0

    # -----------------------------
    # Main Loop
    # -----------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))  # optimize performance

        # -----------------------------
        # 1. Face Mesh
        # -----------------------------
        frame, landmarks, results = face_detector.process(frame)
        frame = face_detector.draw_landmarks(frame, results)

        # Default values
        gaze = "center"
        eye_conf = 0
        blink_rate = 0
        eyes_closed = False
        blink_detected = False
        head_direction = "forward"
        writing_state = "Idle"
        phone_detected = False

        # -----------------------------
        # 2. Eye Tracking
        # -----------------------------
        if landmarks:
            gaze, eye_conf = eye_tracker.get_gaze_direction(landmarks)
            frame = eye_tracker.draw_gaze(frame, gaze, eye_conf)

        # -----------------------------
        # 3. Blink Detection
        # -----------------------------
        if landmarks:
            blink_detected, eyes_closed, blink_rate = blink_detector.process(landmarks)
            frame = blink_detector.draw(frame, blink_rate, eyes_closed)

        # -----------------------------
        # 4. Head Pose
        # -----------------------------
        if landmarks:
            angles, head_direction = head_pose.get_head_pose(frame, landmarks)
            frame = head_pose.draw_head_pose(frame, head_direction, angles)

        # -----------------------------
        # 5. Hand Movement (Writing)
        # -----------------------------
        frame, writing_state, motion_area = hand_detector.process(frame)
        frame = hand_detector.draw(frame, writing_state, motion_area)

        # -----------------------------
        # 6. Phone Detection (Run every 5 frames)
        # -----------------------------
        if frame_count % 5 == 0:
            phone_detected, phone_boxes = phone_detector.detect(frame)

        frame = phone_detector.draw(frame, phone_boxes if 'phone_boxes' in locals() else [])

        # -----------------------------
        # 7. Decision Engine
        # -----------------------------
        state = decision_engine.get_state(
            gaze=gaze,
            eye_confidence=eye_conf,
            blink_rate=blink_rate,
            eyes_closed=eyes_closed,
            head_direction=head_direction,
            writing_state=writing_state,
            phone_detected=phone_detected
        )

        frame = draw_state(frame, state)

        # -----------------------------
        # 8. Attention Score
        # -----------------------------
        scorer.update(gaze, blink_detected)
        score, screen_focus, distraction, blink_rate = scorer.compute_score()

        frame = draw_attention_metrics(
            frame,
            score,
            screen_focus,
            distraction,
            blink_rate
        )

        # -----------------------------
        # 9. FPS Display
        # -----------------------------
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-8)
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)}",
                    (500, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        # -----------------------------
        # Display
        # -----------------------------
        cv2.imshow("Attention Detection System", frame)

        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()