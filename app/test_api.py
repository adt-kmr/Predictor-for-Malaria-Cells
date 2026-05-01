import requests
import os
import glob
import time
import subprocess

API_URL = "http://127.0.0.1:8000/predict"
HEALTH_URL = "http://127.0.0.1:8000/health"

def test_api():
    print("Testing API Health...")
    try:
        r = requests.get(HEALTH_URL)
        print(r.json())
    except Exception as e:
        print(f"API not running: {e}")
        return

    # find 5 images in dataset
    images = glob.glob("../cell_images/Parasitized/*.png")[:3] + glob.glob("../cell_images/Uninfected/*.png")[:2]
    
    if len(images) == 0:
        print("No test images found.")
        return

    print(f"\nSending {len(images)} test images to API:")
    for img_path in images:
        filename = os.path.basename(img_path)
        with open(img_path, 'rb') as f:
            files = {'file': (filename, f, 'image/png')}
            start_time = time.time()
            response = requests.post(API_URL, files=files)
            end_time = time.time()
            
            if response.status_code == 200:
                data = response.json()
                print(f"File: {filename} | Latency: {(end_time - start_time)*1000:.1f}ms")
                print(f"  -> Prediction: {data['prediction']} ({data['confidence']:.1f}%)")
                print(f"  -> Zone: {data['triage_zone']} | Action: {data['triage_action']}\n")
            else:
                print(f"Error for {filename}: {response.status_code} - {response.text}")

if __name__ == "__main__":
    test_api()
