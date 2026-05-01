import urllib.request
import zipfile
import os
import sys

def report_hook(count, block_size, total_size):
    if count % 5000 == 0:
        percent = int(count * block_size * 100 / total_size)
        print(f"Downloading: {percent}%")
        sys.stdout.flush()

url = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
zip_path = "cell_images.zip"

print(f"Starting download from {url}...")
urllib.request.urlretrieve(url, zip_path, reporthook=report_hook)
print("Finished downloading. Checking size...")
print("Size in bytes:", os.path.getsize(zip_path))

print("\nExtracting dataset... This may take a while.")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(".")
print("Extracted successfully.")
os.remove(zip_path)
