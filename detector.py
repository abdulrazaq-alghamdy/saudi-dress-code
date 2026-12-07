"""Attire compliance checker shared by try_model.py, the Streamlit app and evaluation.py.

    1. YOLOv8n finds every person in the frame.
    2. Each person is cropped and passed to an EfficientNet-B0 classifier,
       which gives three probabilities: thobe, ghutra, igal.
    3. A person is COMPLIANT when every REQUIRED item is at or above its
       threshold. By default the igal is not required because it is small and
       hard to detect; its probability is still reported.
"""
import os

import cv2
from PIL import Image

# torch, torchvision and ultralytics are imported inside Checker: they take
# several seconds to load, and pages that only need NAMES or missing_items()
# (like the dashboard reading cached results) should not wait for them.

HERE = os.path.dirname(os.path.abspath(__file__))  # project folder, so default paths work from anywhere
NAMES = ["thobe", "ghutra", "igal"]                 # order of the classifier's three outputs
REQUIRED = {"thobe", "ghutra"}                      # igal is optional: small and hard to detect

DEFAULT_WEIGHTS = os.path.join(HERE, "models", "merged_best.pt")
DEFAULT_YOLO = os.path.join(HERE, "yolov8n.pt")
DEFAULT_THRESHOLD = 0.5  # an item counts as present when its probability is at least this value
DEFAULT_CONF = 0.35      # minimum YOLO confidence for a person
DEFAULT_MARGIN = 0.10    # box widening used when the training crops were made

GREEN, RED = (0, 170, 0), (0, 0, 220)  # BGR


def missing_items(probs, threshold=DEFAULT_THRESHOLD, required=REQUIRED):
    """Decision rule: the required items whose probability is below the threshold.
    threshold is one number for every item, or a dict such as {"thobe": 0.6, ...}."""
    th = threshold if isinstance(threshold, dict) else dict.fromkeys(NAMES, threshold)
    return [n for n, v in zip(NAMES, probs) if n in required and v < th[n]]


class Checker:
    """Loads both models once; call analyse() on every frame."""

    def __init__(self, weights=DEFAULT_WEIGHTS, yolo=DEFAULT_YOLO, device=None):
        import torch
        import torch.nn as nn
        from torchvision import models, transforms
        from ultralytics import YOLO

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = device

        # Build the same network used in training: EfficientNet-B0 with its last
        # layer replaced by 3 outputs, then load the trained weights.
        clf = models.efficientnet_b0(weights=None)
        clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, 3)
        clf.load_state_dict(torch.load(weights, map_location=self.dev))
        self.clf = clf.to(self.dev).eval()  # eval mode: turns off dropout and batch-norm updates

        self.det = YOLO(yolo)  # pretrained YOLOv8n (COCO); only the "person" class is used

        # Same preprocessing as validation during training: resize to 224x224
        # and normalise with the ImageNet mean and standard deviation.
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def classify(self, images):
        """Probabilities [thobe, ghutra, igal] for a list of RGB PIL images (person crops)."""
        import torch
        batch = torch.stack([self.tf(im) for im in images]).to(self.dev)
        with torch.no_grad():
            # Sigmoid (not softmax): the three items are independent.
            return torch.sigmoid(self.clf(batch)).tolist()

    def analyse(self, frame, threshold=DEFAULT_THRESHOLD, conf=DEFAULT_CONF, required=REQUIRED,
                margin=DEFAULT_MARGIN, largest_only=False):
        """Return one result per person in a BGR frame. The frame is not changed.

        Each result is a dict: box (x1, y1, x2, y2), probs [thobe, ghutra, igal],
        missing (list of required items not detected). Largest person first.
        """
        H, W = frame.shape[:2]
        boxes = []
        # Detect people only (COCO class 0).
        for b in self.det.predict(frame, classes=[0], conf=conf, imgsz=640, device=self.dev, verbose=False)[0].boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            # Widen the box so the ghutra and the bottom of the thobe are not cut
            # off. With the default margin (10% sides, 15% top, 3% bottom) the crop
            # matches the training images.
            boxes.append((max(0, int(x1 - margin * bw)), max(0, int(y1 - 1.5 * margin * bh)),
                          min(W, int(x2 + margin * bw)), min(H, int(y2 + 0.3 * margin * bh))))
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        if largest_only:
            boxes = boxes[:1]
        if not boxes:
            return []

        # OpenCV is BGR, the model expects RGB.
        crops = [Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)) for x1, y1, x2, y2 in boxes]
        return [{"box": box, "probs": probs, "missing": missing_items(probs, threshold, required)}
                for box, probs in zip(boxes, self.classify(crops))]


def label(result):
    return "COMPLIANT" if not result["missing"] else "MISSING: " + ",".join(result["missing"])


def draw(frame, results):
    """Draw a green (compliant) or red (not compliant) box and label for each person."""
    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = GREEN if not r["missing"] else RED
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label(r), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame
