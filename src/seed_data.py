import os
import requests
import time

# --- Configuration ---
DATA_DIR = "data"
POS_DIR = os.path.join(DATA_DIR, "positive")
NEG_DIR = os.path.join(DATA_DIR, "negative")

# Sample Unsplash search terms for high-quality indoor surveillance-like images
# We use direct URLs to ensure stability. These are representative of "Intruder" and "Empty Room"
POSITIVE_SAMPLES = [
    "https://images.unsplash.com/photo-1558223108-637ef5061a72?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1543269865-cbf427effbad?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1552058544-f2b08422138a?auto=format&fit=crop&w=400&q=80",
    "https://images.unsplash.com/photo-1542744173-8e7e53415bb0?auto=format&fit=crop&w=400&q=80", # Office person
    "https://images.unsplash.com/photo-1573497019940-1c28c88b4f3e?auto=format&fit=crop&w=400&q=80", # Person sitting
    "https://images.unsplash.com/photo-1531427186611-ecfd6d936c79?auto=format&fit=crop&w=400&q=80", # Profile
    "https://images.unsplash.com/photo-1554151228-14d9def656e4?auto=format&fit=crop&w=400&q=80", # Face
    "https://images.unsplash.com/photo-1521119989659-a83eee488004?auto=format&fit=crop&w=400&q=80", # Man in room
]

NEGATIVE_SAMPLES = [
    "https://images.unsplash.com/photo-1497366216548-37526070297c?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1497366811353-6870744d04b2?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1524758631624-e2822e304c36?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1505691938895-1758d7eaa511?auto=format&fit=crop&w=400&q=80", 
    "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&w=400&q=80",
    "https://images.unsplash.com/photo-1493663284031-b7e3aefcae8e?auto=format&fit=crop&w=400&q=80", # Kitchen
    "https://images.unsplash.com/photo-1517705008128-361805f42e8a?auto=format&fit=crop&w=400&q=80", # Empty corridor
    "https://images.unsplash.com/photo-1495433324511-bf8e92934d90?auto=format&fit=crop&w=400&q=80", # Living area
    "https://images.unsplash.com/photo-1516450360452-9312f5e86fc7?auto=format&fit=crop&w=400&q=80", # Studio room
    "https://images.unsplash.com/photo-1481277542470-605612bd2d61?auto=format&fit=crop&w=400&q=80", # Hallway
]

def download_images(urls, target_dir, prefix):
    os.makedirs(target_dir, exist_ok=True)
    for i, url in enumerate(urls):
        try:
            print(f"Downloading {prefix}_{i}...")
            response = requests.get(url, stream=True, timeout=10)
            if response.status_code == 200:
                with open(os.path.join(target_dir, f"{prefix}_{i}.jpg"), 'wb') as f:
                    f.write(response.content)
            time.sleep(1) # Be nice to Unsplash
        except Exception as e:
            print(f"Failed to download {url}: {e}")

def main():
    print("🚀 Seeding dataset with reliable sample images...")
    download_images(POSITIVE_SAMPLES, POS_DIR, "pos_sample")
    download_images(NEGATIVE_SAMPLES, NEG_DIR, "neg_sample")
    print("✅ Seeding complete. You can now run train.py!")

if __name__ == "__main__":
    main()
