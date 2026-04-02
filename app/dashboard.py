import os
import sys
import streamlit as st
import cv2
import time

# Ensure project root is on sys.path for Streamlit execution from app folder
APP_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Modules
from modules.face_mesh import FaceMeshDetector
from modules.eye_tracking import EyeTracker
from modules.blink_detection import BlinkDetector
from modules.head_pose import HeadPoseEstimator
from modules.hand_movement import HandMovementDetector
from modules.object_detection import PhoneDetector
from modules.decision_engine import DecisionEngine
from modules.attention_score import AttentionScorer

# -----------------------------
# Streamlit UI Setup
# -----------------------------
st.set_page_config(page_title="Attention Tracker", layout="wide")

st.title("🎯 Student Attention Detection Dashboard")

# Layout
col1, col2 = st.columns([2, 1])

frame_placeholder = col1.empty()

with col2:
    st.subheader("📊 Metrics")
    state_text = st.empty()
    score_text = st.empty()
    screen_text = st.empty()
    movement_text = st.empty()
    blink_text = st.empty()

# -----------------------------
# Initialize Modules
# -----------------------------
face_detector = FaceMeshDetector()
eye_tracker = EyeTracker()
blink_detector = BlinkDetector()
head_pose = HeadPoseEstimator()
hand_detector = HandMovementDetector()
phone_detector = PhoneDetector()
decision_engine = DecisionEngine()
scorer = AttentionScorer()

cap = cv2.VideoCapture(0)

frame_count = 0

# -----------------------------
# Main Loop
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to access webcam")
        break

    frame = cv2.resize(frame, (640, 480))

    # -----------------------------
    # Face Mesh
    # -----------------------------
    frame, landmarks, results = face_detector.process(frame)

    # Defaults
    gaze = "center"
    eye_conf = 0
    blink_rate = 0
    eyes_closed = False
    blink_detected = False
    head_direction = "forward"
    writing_state = "Idle"
    phone_detected = False

    # -----------------------------
    # Eye Tracking
    # -----------------------------
    if landmarks:
        gaze, eye_conf = eye_tracker.get_gaze_direction(landmarks)

    # -----------------------------
    # Blink Detection
    # -----------------------------
    if landmarks:
        blink_detected, eyes_closed, blink_rate = blink_detector.process(landmarks)

    # -----------------------------
    # Head Pose
    # -----------------------------
    if landmarks:
        _, head_direction = head_pose.get_head_pose(frame, landmarks)

    # -----------------------------
    # Hand Movement
    # -----------------------------
    frame, writing_state, _ = hand_detector.process(frame)

    # -----------------------------
    # Phone Detection (every 5 frames)
    # -----------------------------
    if frame_count % 5 == 0:
        phone_detected, _ = phone_detector.detect(frame)

    # -----------------------------
    # Decision Engine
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

    # -----------------------------
    # Attention Score
    # -----------------------------
    scorer.update(gaze, blink_detected)
    score, screen_focus, distraction, blink_rate = scorer.compute_score()

    # -----------------------------
    # Update UI
    # -----------------------------
    state_text.markdown(f"### 🧠 State: **{state}**")
    score_text.markdown(f"### 🎯 Focus Score: **{score}%**")
    screen_text.markdown(f"👁️ Screen Focus: **{int(screen_focus)}%**")
    movement_text.markdown(f"🔄 Eye Movement: **{int(distraction)}%**")
    blink_text.markdown(f"👁️ Blink Rate: **{blink_rate}/min**")

    # Convert frame to RGB for Streamlit
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB")

    frame_count += 1

# Release
cap.release()