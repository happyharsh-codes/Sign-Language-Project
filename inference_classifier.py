import json
import os
import pickle
import queue
import threading
import time

import cv2
import mediapipe as mp

import pyttsx3


MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
CLASSIFIER_PATH = os.path.join(os.path.dirname(__file__), "model.p")
SIGNS_PATH = os.path.join(os.path.dirname(__file__), "sign_language.json")
WINDOW_NAME = "Sign Language Classifier"
SPEECH_REPEAT_INTERVAL = 2.0

with open(CLASSIFIER_PATH, "rb") as f:
    model = pickle.load(f)["model"]

with open(SIGNS_PATH, "r", encoding="utf-8") as f:
    sign_names = json.load(f)

missing_signs = [str(label) for label in model.classes_ if str(label) not in sign_names]
if missing_signs:
    raise ValueError(
        f"Missing sign names for model classes: {', '.join(missing_signs)}"
    )

speech_queue = queue.Queue()
speech_errors = queue.Queue()
speech_ready = threading.Event()


def speak_signs():
    try:
        speech = pyttsx3.init()
    except Exception as exc:
        speech_errors.put(exc)
        speech_ready.set()
        return

    speech_ready.set()
    while True:
        sign_name = speech_queue.get()
        try:
            if sign_name is None:
                speech.stop()
                return

            speech.say(sign_name)
            speech.runAndWait()
        except Exception as exc:
            print(exc)
            speech_errors.put(exc)
            return
        finally:
            speech_queue.task_done()


speech_thread = threading.Thread(target=speak_signs, daemon=True)
speech_thread.start()
speech_ready.wait()
try:
    speech_error = speech_errors.get_nowait()
except queue.Empty:
   pass
else:
   raise RuntimeError("Could not initialize speech output.") from speech_error

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open the webcam. Check the camera index.")

last_spoken_sign = None
last_spoken_time = 0.0
try:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
        while True:
            try:
                speech_error = speech_errors.get_nowait()
            except queue.Empty:
                pass
            else:
                raise RuntimeError("Speech output failed.") from speech_error

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = hands.detect(mp_image)

            if results.hand_landmarks:
                features = []
                for landmark in results.hand_landmarks[0]:
                    features.extend((landmark.x, landmark.y))

                if len(features) != model.n_features_in_:
                    raise ValueError(
                        f"Expected {model.n_features_in_} hand features, got {len(features)}."
                    )

                class_id = str(model.predict([features])[0])
                sign_name = sign_names[class_id]
                cv2.putText(
                    frame,
                    sign_name,
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                current_time = time.monotonic()
                if (
                    sign_name != last_spoken_sign
                    or current_time - last_spoken_time >= SPEECH_REPEAT_INTERVAL
                ):
                    speech_queue.put(sign_name)
                    last_spoken_sign = sign_name
                    last_spoken_time = current_time
            else:
                last_spoken_sign = None
                last_spoken_time = 0.0

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_VISIBLE
            ) < 1:
                break
finally:
    speech_queue.put(None)
    cap.release()
    cv2.destroyAllWindows()
