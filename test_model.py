import os

import mediapipe as mp
import cv2
import matplotlib.pyplot as plt


MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        "MediaPipe Tasks model not found. Download hand_landmarker.task from "
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task and place it next to "
        "test_model.py."
    )

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
)
connection_styles = {
    connection: mp.tasks.vision.drawing_utils.DrawingSpec(
        color=style.color, thickness=8, circle_radius=style.circle_radius
    )
    for connection, style in mp.tasks.vision.drawing_styles.get_default_hand_connections_style().items()
}
landmark_styles = {
    landmark: mp.tasks.vision.drawing_utils.DrawingSpec(
        color=style.color, thickness=style.thickness, circle_radius=10
    )
    for landmark, style in mp.tasks.vision.drawing_styles.get_default_hand_landmarks_style().items()
}


DATA_DIR = "./assets"

with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
    for dir_ in os.listdir(DATA_DIR):
        for img_path in os.listdir(os.path.join(DATA_DIR, dir_))[:1]:
            img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            results = hands.detect(mp_image)
            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        img,
                        hand_landmarks,
                        mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        landmark_styles,
                        connection_styles,
                    )

                plt.figure()
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

plt.show()