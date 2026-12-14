"""
Curates and imports real-world camera photos from the user's dataset
(C:\\Users\\ashwi\\Downloads\\archive\\Datasets) into the web application sample gallery.
Ensures images are horizontally oriented and normalized.
"""

import os
import glob
import cv2

DATASET_ROOT = r'C:\Users\ashwi\Downloads\archive\Datasets'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.path.join(BASE_DIR, 'static', 'samples', 'real_dataset')
os.makedirs(TARGET_DIR, exist_ok=True)

SELECTED_SAMPLES = [
    {"class": "five_hundred", "denom": "500", "idx": 0, "name": "Real ₹500 Note (Dataset Photo 1)"},
    {"class": "five_hundred", "denom": "500", "idx": 1, "name": "Real ₹500 Note (Dataset Photo 2)"},
    {"class": "two_thousand", "denom": "2000", "idx": 0, "name": "Real ₹2000 Note (Dataset Photo 1)"},
    {"class": "two_thousand", "denom": "2000", "idx": 2, "name": "Real ₹2000 Note (Dataset Photo 2)"},
    {"class": "two_hundred", "denom": "200", "idx": 0, "name": "Real ₹200 Note (Dataset Photo 1)"},
    {"class": "two_hundred", "denom": "200", "idx": 1, "name": "Real ₹200 Note (Dataset Photo 2)"},
    {"class": "hundred_new", "denom": "100", "idx": 0, "name": "Real ₹100 Note (Dataset Photo 1)"},
    {"class": "hundred_new", "denom": "100", "idx": 1, "name": "Real ₹100 Note (Dataset Photo 2)"},
    {"class": "fifty_new", "denom": "50", "idx": 0, "name": "Real ₹50 Note (Dataset Photo 1)"},
    {"class": "twenty_new", "denom": "20", "idx": 0, "name": "Real ₹20 Note (Dataset Photo 1)"},
    {"class": "ten_new", "denom": "10", "idx": 0, "name": "Real ₹10 Note (Dataset Photo 1)"}
]

def import_real_samples():
    imported = []

    for item in SELECTED_SAMPLES:
        out_filename = f"real_{item['class']}_{item['idx']}.jpg"
        out_path = os.path.join(TARGET_DIR, out_filename)
        folder = os.path.join(DATASET_ROOT, item["class"])

        if os.path.exists(folder):
            img_files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
            if img_files:
                idx = min(item["idx"], len(img_files) - 1)
                src_path = img_files[idx]
                out_filename = f"real_{item['class']}_{idx}.jpg"
                out_path = os.path.join(TARGET_DIR, out_filename)

                img = cv2.imread(src_path)
                if img is not None:
                    h, w = img.shape[:2]
                    # Auto-rotate if vertical (smartphone camera orientation)
                    if h > w:
                        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                        h, w = img.shape[:2]

                    # Resize to standard preview max dimension if exceptionally huge
                    if max(h, w) > 1200:
                        scale = 1200.0 / max(h, w)
                        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

                    cv2.imwrite(out_path, img)

        if os.path.exists(out_path):
            imported.append({
                "id": f"real_{item['class']}_{item['idx']}",
                "name": item["name"],
                "denomination": item["denom"],
                "is_authentic": True,
                "filename": f"real_dataset/{out_filename}",
                "url": f"/static/samples/real_dataset/{out_filename}",
                "badge": "Genuine Camera",
                "description": f"Real-world camera photograph of authentic Indian Rupee from user dataset ({item['class']})."
            })

    print(f"Successfully imported {len(imported)} real banknote photos to {TARGET_DIR}")
    return imported

if __name__ == '__main__':
    import_real_samples()
