import os

folders = ["happy", "sad", "angry", "neutral"]
base_dir = "dataset"

for folder in folders:
    os.makedirs(os.path.join(base_dir, folder), exist_ok=True)