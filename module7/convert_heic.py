import os

from pillow_heif import register_heif_opener
from PIL import Image

register_heif_opener()

for folder in ["left", "right"]:
    for f in os.listdir(folder):
        if f.lower().endswith(".heic"):
            src = os.path.join(folder, f)
            dst = os.path.join(folder, os.path.splitext(f)[0] + ".jpg")
            Image.open(src).convert("RGB").save(dst, quality=95)
            print("Converted", src)