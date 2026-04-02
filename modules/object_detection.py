from ultralytics import YOLO
import cv2
import torch

# Workaround for PyTorch 2.6+ safe loading behavior
try:
    from ultralytics.nn.tasks import DetectionModel
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([DetectionModel])
except Exception:
    pass

# Fallback for old/new torch where weights_only default can block model unpickle
if hasattr(torch, "load"):
    original_torch_load = torch.load

    def _torch_load_weights_only_false(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = _torch_load_weights_only_false


class PhoneDetector:
    def __init__(self, model_path="models/yolov8n.pt", conf_threshold=0.4):
        """
        YOLOv8-based object detector
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

        # COCO class ID for phone = 67
        self.PHONE_CLASS_ID = 67

    def detect(self, frame):
        """
        Detect objects and return phone detection result
        """
        results = self.model(frame, stream=True)

        phone_detected = False
        boxes_data = []

        for r in results:
            boxes = r.boxes

            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if conf < self.conf_threshold:
                    continue

                if cls_id == self.PHONE_CLASS_ID:
                    phone_detected = True

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    boxes_data.append((x1, y1, x2, y2, conf))

        return phone_detected, boxes_data

    def draw(self, frame, boxes_data):
        """
        Draw bounding boxes for detected phones
        """
        for (x1, y1, x2, y2, conf) in boxes_data:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            label = f"Phone ({conf:.2f})"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)

        return frame