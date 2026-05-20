import cv2
import numpy as np
from deepface import DeepFace
import sys
import os

img = np.zeros((100, 100, 3), dtype=np.uint8)
os.system("rm -rf ~/.deepface/weights/*")

for model in ["Emotion", "Age", "Gender", "Race", "DeepID", "OpenFace"]:
    print(f"Testing {model}...")
    try:
        if model in ["Emotion", "Age", "Gender", "Race"]:
            obj = DeepFace.analyze(img_path=img, actions=[model.lower()], enforce_detection=False)
        else:
            obj = DeepFace.represent(img_path=img, model_name=model, detector_backend="skip", enforce_detection=False)
        print(f"Success with {model}")
        sys.exit(0)
    except Exception as e:
        print(f"Exception with {model}: {e}")
