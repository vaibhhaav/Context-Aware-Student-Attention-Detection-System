class DecisionEngine:
    def __init__(self):
        """
        Combines all module outputs into final attention state
        """

        # Memory for stability (avoid flickering)
        self.prev_state = "Focused (Screen)"
        self.state_buffer = []
        self.buffer_size = 10

    def smooth_state(self, current_state):
        """
        Smooth output using majority voting
        """
        self.state_buffer.append(current_state)

        if len(self.state_buffer) > self.buffer_size:
            self.state_buffer.pop(0)

        # Majority vote
        return max(set(self.state_buffer), key=self.state_buffer.count)

    def get_state(
        self,
        gaze,
        eye_confidence,
        blink_rate,
        eyes_closed,
        head_direction,
        writing_state,
        phone_detected
    ):
        """
        Inputs:
        - gaze: left/right/center/down
        - eye_confidence: 0–1
        - blink_rate: blinks per minute
        - eyes_closed: bool
        - head_direction: forward/down/left/right/up
        - writing_state: Writing / Possible Writing / Idle
        - phone_detected: bool

        Output:
        - Final attention state
        """

        # -----------------------------
        # 1. HARD OVERRIDES
        # -----------------------------
        if phone_detected:
            state = "Distracted"

        elif eyes_closed or blink_rate > 25:
            state = "Drowsy"

        # -----------------------------
        # 2. EYE + HEAD FUSION
        # -----------------------------
        elif eye_confidence > 0.5:
            if gaze == "center" and head_direction == "forward":
                state = "Focused (Screen)"

            elif gaze == "down" and head_direction == "down":
                # Check writing vs reading
                if writing_state == "Writing":
                    state = "Focused (Writing)"
                else:
                    state = "Focused (Reading)"

            elif gaze in ["left", "right"] or head_direction in ["left", "right"]:
                state = "Distracted"

            else:
                state = "Focused (Screen)"

        # -----------------------------
        # 3. FALLBACK (Glasses / Low Confidence)
        # -----------------------------
        else:
            if head_direction == "down":
                if writing_state == "Writing":
                    state = "Focused (Writing)"
                else:
                    state = "Focused (Reading)"

            elif head_direction in ["left", "right"]:
                state = "Distracted"

            elif writing_state == "Writing":
                state = "Focused (Writing)"

            else:
                state = "Focused (Screen)"

        # -----------------------------
        # 4. SMOOTH OUTPUT
        # -----------------------------
        state = self.smooth_state(state)

        self.prev_state = state

        return state
    

import cv2

def draw_state(frame, state):
    """
    Display final attention state on screen
    """

    color_map = {
        "Focused (Screen)": (0, 255, 0),
        "Focused (Reading)": (255, 255, 0),
        "Focused (Writing)": (0, 200, 255),
        "Distracted": (0, 0, 255),
        "Drowsy": (128, 0, 128)
    }

    color = color_map.get(state, (255, 255, 255))

    cv2.putText(
        frame,
        f"State: {state}",
        (20, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    return frame