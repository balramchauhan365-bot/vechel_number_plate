"""
Vehicle Number Plate Detector & Reader
----------------------------------------
Ye script kisi bhi image se vehicle ki number plate detect karke
uska text (number) OCR ke through read karta hai.

Requirements:
    pip install -r requirements.txt
    Tesseract-OCR engine bhi system me install hona chahiye.
    (Install instructions README.md me diye gaye hain)

Usage:
    python plate_reader.py path/to/image.jpg
    python plate_reader.py path/to/image.jpg -o output_folder
"""

import cv2
import pytesseract
import argparse
import os
import sys


def detect_and_read_plate(image_path, output_dir="output"):
    if not os.path.exists(image_path):
        print(f"[ERROR] File not found: {image_path}")
        return None

    os.makedirs(output_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print("[ERROR] Image read nahi ho payi. File corrupt ya unsupported format ho sakta hai.")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # OpenCV ke built-in Haar Cascade se plate-like region detect karte hain
    cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
    plate_cascade = cv2.CascadeClassifier(cascade_path)

    plates = plate_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 20)
    )

    if len(plates) == 0:
        print("[INFO] Koi number plate detect nahi hui. Clear/close-up image try karein.")
        return []

    results = []

    for i, (x, y, w, h) in enumerate(plates):
        # Thoda padding add karte hain taaki poora plate cover ho jaye
        pad = 5
        y1, y2 = max(0, y - pad), min(gray.shape[0], y + h + pad)
        x1, x2 = max(0, x - pad), min(gray.shape[1], x + w + pad)

        plate_img = gray[y1:y2, x1:x2]

        # OCR accuracy improve karne ke liye preprocessing
        plate_img_resized = cv2.resize(
            plate_img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC
        )
        plate_img_filtered = cv2.bilateralFilter(plate_img_resized, 11, 17, 17)
        _, plate_thresh = cv2.threshold(
            plate_img_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Tesseract OCR - sirf alphanumeric characters allow karte hain
        custom_config = (
            "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        text = pytesseract.image_to_string(plate_thresh, config=custom_config)
        text = "".join(ch for ch in text if ch.isalnum()).strip()

        results.append(text)

        # Original image par rectangle aur text draw karte hain
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img, text if text else "?", (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
        )

        crop_path = os.path.join(output_dir, f"plate_{i + 1}.png")
        cv2.imwrite(crop_path, plate_img)

        print(f"[RESULT] Plate {i + 1}: {text if text else '(read nahi ho paya)'}  -> crop saved: {crop_path}")

    out_path = os.path.join(output_dir, "detected.png")
    cv2.imwrite(out_path, img)
    print(f"\n[DONE] Annotated image saved at: {out_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Image se vehicle number plate detect aur read karo"
    )
    parser.add_argument("image", help="Input image ka path (jpg/png)")
    parser.add_argument(
        "-o", "--output", default="output",
        help="Output folder jaha result save hoga (default: output)"
    )
    args = parser.parse_args()

    detect_and_read_plate(args.image, args.output)
