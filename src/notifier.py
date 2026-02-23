import requests
import os

# --- Configuration ---
# You need to create a bot via BotFather and get your Token and Chat ID
TELEGRAM_TOKEN = "YOUR_BOT_TOKEN"
CHAT_ID = "YOUR_CHAT_ID"

def send_alert(message, image_path=None):
    """Sends a message and optionally an image to the Telegram chat."""
    if TELEGRAM_TOKEN == "YOUR_BOT_TOKEN":
        print("[Notifier] Token not set. Skipping Telegram alert.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message}
    
    try:
        if image_path and os.path.exists(image_path):
            img_url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
            with open(image_path, "rb") as photo:
                requests.post(img_url, data={"chat_id": CHAT_ID, "caption": message}, files={"photo": photo})
        else:
            requests.post(url, data=payload)
    except Exception as e:
        print(f"[Notifier] Error sending alert: {e}")
