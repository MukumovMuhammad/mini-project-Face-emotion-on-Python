import os
from PIL import Image
import pillow_heif

dataset_path = "dataset/val/"

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        file_path = os.path.join(root, file)
        try:
            img = Image.open(file_path)
        except:
            # Try HEIC/AVIF
            try:
                img = pillow_heif.read_heif(file_path)
            except Exception as e:
                print(f"Cannot read {file_path}: {e}")
                continue

        img = img.convert("RGB")
        new_filename = os.path.splitext(file)[0] + ".jpeg"
        new_path = os.path.join(root, new_filename)
        img.save(new_path, "JPEG")
        if file_path != new_path:
            os.remove(file_path)
        print(f"Converted: {file_path} -> {new_path}")