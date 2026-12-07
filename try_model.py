"""Try the model on an image, a folder of images, or the webcam.

    python try_model.py --source photo.jpg
    python try_model.py --source my_photos_folder
    python try_model.py --source camera        (press q to quit)

How it works (see detector.py):
    1. YOLOv8n finds every person in the image.
    2. Each person is cropped and passed to an EfficientNet-B0 classifier,
       which gives three probabilities: thobe, ghutra, igal.
    3. If every REQUIRED item (thobe, ghutra) is above --threshold the person
       is COMPLIANT, otherwise the missing items are shown. The igal is not
       required because it is small and hard to detect; it is reported only.

Annotated images go to the --out folder. Camera frames are never saved.
For the full app with the database and dashboard: streamlit run streamlit_app.py
"""
import argparse
import os

import cv2

from detector import (DEFAULT_CONF, DEFAULT_THRESHOLD, DEFAULT_WEIGHTS, DEFAULT_YOLO, HERE,
                      Checker, draw, label)

# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--source", required=True, help="image path, folder path, or camera")
p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="trained attire classifier (EfficientNet-B0)")
p.add_argument("--yolo", default=DEFAULT_YOLO, help="person detector")
p.add_argument("--out", default=os.path.join(HERE, "results", "try"), help="where annotated images are saved")
p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
               help="an item counts as present when its probability is at least this value")
p.add_argument("--conf", type=float, default=DEFAULT_CONF,
               help="minimum YOLO confidence for a person; lower it if people are missed")
p.add_argument("--camera-id", type=int, default=0, help="webcam number; try 1 if 0 does not open")
a = p.parse_args()

checker = Checker(a.weights, a.yolo)


def analyse(frame):
    """Draw results on a BGR frame and return one result per detected person."""
    results = checker.analyse(frame, threshold=a.threshold, conf=a.conf)
    draw(frame, results)
    return results


if a.source == "camera":
    # Live webcam: analyse every frame and show it. Nothing is saved to disk.
    cap = cv2.VideoCapture(a.camera_id)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Try --camera-id 1")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        analyse(frame)
        cv2.imshow("Uniform check - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
else:
    # One image, or every image in a folder.
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    paths = ([os.path.join(a.source, f) for f in sorted(os.listdir(a.source)) if f.lower().endswith(exts)]
             if os.path.isdir(a.source) else [a.source])
    os.makedirs(a.out, exist_ok=True)
    for path in paths:
        frame = cv2.imread(path)
        if frame is None:
            print(f"{path}: could not read image")
            continue
        results = analyse(frame)

        # Print the decision and the three probabilities for each person.
        print(f"\n{os.path.basename(path)}: {len(results)} person(s)")
        if not results:
            print("  no person detected")
        for i, r in enumerate(results, 1):
            pr = r["probs"]
            print(f"  person {i}: {label(r)} | thobe={pr[0]:.2f} ghutra={pr[1]:.2f} igal={pr[2]:.2f}")

        # Save the annotated image with the same file name.
        cv2.imwrite(os.path.join(a.out, os.path.basename(path)), frame)
    print(f"\nAnnotated images saved to: {a.out}")
