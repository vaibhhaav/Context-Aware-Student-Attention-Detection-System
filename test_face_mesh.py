import cv2
from modules.face_mesh import FaceMeshDetector

def main():
    cap = cv2.VideoCapture(0)
    detector = FaceMeshDetector()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, landmarks, results = detector.process(frame)

        # Draw landmarks
        frame = detector.draw_landmarks(frame, results)

        # Display number of landmarks
        cv2.putText(frame, f"Landmarks: {len(landmarks)}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Face Mesh Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()