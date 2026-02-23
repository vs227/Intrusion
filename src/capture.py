import cv2
import os
import time
from datetime import datetime

# --- Configuration ---
# Replace with your Mi Y2 IP Webcam URL (e.g., http://192.168.1.5:8080/video)
IP_CAMERA_URL = "http://192.0.0.4:8080/video" 

DATA_DIR = "data"
POS_DIR = os.path.join(DATA_DIR, "positive") # Intrusion/Person
NEG_DIR = os.path.join(DATA_DIR, "negative") # Normal/Empty Room

# Ensure directories exist
os.makedirs(POS_DIR, exist_ok=True)
os.makedirs(NEG_DIR, exist_ok=True)

def main():
    print(f"Connecting to: {IP_CAMERA_URL}")
    cap = cv2.VideoCapture(IP_CAMERA_URL)

    if not cap.isOpened():
        print("Error: Could not open video stream. Check IP/URL.")
        return

    print("\n--- Dataset Collector ---")
    print("Instructions:")
    print("Press 'p' to save as POSITIVE (Intrusion/Person)")
    print("Press 'n' to save as NEGATIVE (Normal Room)")
    print("Press 'q' to QUIT")
    print("------------------------\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Retrying...")
            time.sleep(1)
            continue

        # Display the stream
        cv2.imshow("IIDS Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        
        if key == ord('p'):
            filename = os.path.join(POS_DIR, f"pos_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved POSITIVE: {filename}")
            
        elif key == ord('n'):
            filename = os.path.join(NEG_DIR, f"neg_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved NEGATIVE: {filename}")
            
        elif key == ord('q'):
            print("Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
