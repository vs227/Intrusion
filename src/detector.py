import cv2
import numpy as np
import tensorflow as tf
from notifier import send_alert
import os
import time
from datetime import datetime

# --- Configuration ---
IP_CAMERA_URL = "http://192.0.0.4:8080/video" 
MODEL_PATH = "models/intrusion_model.h5"
THRESHOLD = 0.8
ALERT_COOLDOWN = 10 # Seconds between alerts

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file {MODEL_PATH} not found. Train it first!")
        return None
    return tf.keras.models.load_model(MODEL_PATH)

def detect_motion(frame1, frame2):
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return len(contours) > 0

def preprocess(frame):
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def main():
    model = load_model()
    if not model: return

    cap = cv2.VideoCapture(IP_CAMERA_URL)
    ret, frame1 = cap.read()
    ret, frame2 = cap.read()

    last_alert_time = 0

    while cap.isOpened():
        if not ret: break

        # Motion pre-filter (saves ML computation)
        if detect_motion(frame1, frame2):
            # ML Verification
            input_img = preprocess(frame2)
            prediction = model.predict(input_img, verbose=0)[0][0]

            if prediction > THRESHOLD:
                current_time = time.time()
                if current_time - last_alert_time > ALERT_COOLDOWN:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{timestamp}] INTRUSION DETECTED! Prob: {prediction:.2f}")
                    
                    # Save snapshot
                    img_name = f"data/intrusion_{int(current_time)}.jpg"
                    cv2.imwrite(img_name, frame2)
                    
                    # Send Telegram Alert
                    send_alert(f"⚠️ Intrusion Detected at {timestamp}!", image_path=img_name)
                    last_alert_time = current_time

        frame1 = frame2
        ret, frame2 = cap.read()

        cv2.imshow("IIDS Detector", frame2)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
