import argparse
import os

import cv2

parser = argparse.ArgumentParser()
parser.add_argument(
    "--camera-index",
    type=int,
    default=0,
    help="webcam device index (default: 0)",
)
args = parser.parse_args()

DATA_DIR = "./assets2"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 3
dataset_size = 450

cap = cv2.VideoCapture(args.camera_index)
if not cap.isOpened():
    cap.release()
    raise RuntimeError(
        f"Could not open camera index {args.camera_index}. "
        "Try another index with --camera-index."
    )

try:
    for j in range(number_of_classes):
        class_dir = os.path.join(DATA_DIR, str(j))
        os.makedirs(class_dir, exist_ok=True)

        print(f"Collecting data for class {j}")

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(
                    f"Could not read a frame from camera index {args.camera_index}."
                )

            cv2.putText(
                frame,
                "Ready? Press 'Q'!",
                (100, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.imshow("frame", frame)
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break

        counter = 0
        while counter < dataset_size:
            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(
                    f"Could not read a frame from camera index {args.camera_index}."
                )

            cv2.imshow("frame", frame)
            cv2.waitKey(25)
            image_path = os.path.join(class_dir, f"{counter}.jpg")
            if not cv2.imwrite(image_path, frame):
                raise OSError(f"Could not save captured image: {image_path}")

            counter += 1
finally:
    cap.release()
    cv2.destroyAllWindows()

