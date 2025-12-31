import os
import cv2
import pytesseract
import numpy as np
import re

# ==========================================================
# CONFIGURATION (ABSOLUTE PATHS)
# ==========================================================

BASE_DIR = r"C:\xampp74\htdocs\VidyarthiMitra_Website\epapers\Notification_Collector"

INPUT_ROOT = os.path.join(BASE_DIR, "newspapers", "output")
OUTPUT_ROOT = os.path.join(BASE_DIR, "newspapers", "detected_boxes")

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ==========================================================
# DETECTION PARAMETERS
# ==========================================================

MIN_W, MIN_H = 300, 150

# ----------------------------
# POSITIVE KEYWORD GROUPS
# ----------------------------

EDUCATION_KEYWORDS = [
    "admission", "apply", "application", "entrance",
    "exam", "examination", "test", "interview",
    "course", "programme", "program", "degree",
    "btech", "mtech", "mba", "bsc", "msc", "phd",
    "diploma", "certificate",
    "eligibility", "qualification",
    "university", "college", "institute", "school",
    "faculty", "student", "scholarship", "fellowship",
    "last date", "how to apply", "online application"
]

JOB_KEYWORDS = [
    "vacancy", "recruitment", "appointment",
    "post of", "posts", "salary", "pay scale",
    "walk-in", "selection", "employment",
    "contract basis", "permanent", "temporary"
]

EXAM_KEYWORDS = [
    "neet", "jee", "gate", "ugc", "net",
    "ctet", "cet", "entrance test"
]

# ----------------------------
# HARD EXCLUSION KEYWORDS
# ----------------------------

EXCLUDE_KEYWORDS = [
    "railway", "nwr", "tender notice",
    "supply of", "procurement",
    "bid submission", "emd", "gst",
    "contractor", "corrigendum",
    "stores department"
]

# ==========================================================
# OCR CONFIG
# ==========================================================

OCR_CONFIG = "--psm 6"
OCR_LANGS = "eng+hin+mar+guj"

# ==========================================================
# CORE FUNCTIONS
# ==========================================================

def detect_boxes(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dil = cv2.dilate(thr, kernel, iterations=2)

    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        aspect = w / float(h)
        if w > MIN_W and h > MIN_H and 0.3 < aspect < 4.0:
            boxes.append((x, y, w, h))

    return boxes


def has_strong_border(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    border_strength = (
        np.sum(edges[:5, :]) +
        np.sum(edges[-5:, :]) +
        np.sum(edges[:, :5]) +
        np.sum(edges[:, -5:])
    )
    return border_strength > 8000


def looks_like_photo(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return np.std(hsv[:, :, 1]) > 20


def extract_text(crop):
    return pytesseract.image_to_string(
        crop,
        lang=OCR_LANGS,
        config=OCR_CONFIG
    ).lower()


def keyword_score(text):
    score = 0

    for k in EDUCATION_KEYWORDS:
        if k in text:
            score += 3

    for k in JOB_KEYWORDS:
        if k in text:
            score += 2

    for k in EXAM_KEYWORDS:
        if k in text:
            score += 4

    for bad in EXCLUDE_KEYWORDS:
        if bad in text:
            score -= 5

    return score


def text_density_ok(text):
    return len(text) > 250


def process_page(img_path, output_dir):
    img = cv2.imread(img_path)
    if img is None:
        return

    base = os.path.splitext(os.path.basename(img_path))[0]
    boxes = detect_boxes(img)

    count = 0
    for x, y, w, h in boxes:
        crop = img[y:y+h, x:x+w]

        if looks_like_photo(crop):
            continue

        if not has_strong_border(crop):
            continue

        text = extract_text(crop)

        if not text_density_ok(text):
            continue

        score = keyword_score(text)

        # 🔥 KEY DECISION THRESHOLD
        if score < 7:
            continue

        out_name = f"{base}_notice_{count}.png"
        cv2.imwrite(os.path.join(output_dir, out_name), crop)
        count += 1


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():
    print("\n📦 Starting high-precision notification extraction...\n")

    for newspaper in os.listdir(INPUT_ROOT):
        newspaper_dir = os.path.join(INPUT_ROOT, newspaper)
        if not os.path.isdir(newspaper_dir):
            continue

        print(f"📰 {newspaper}")
        out_dir = os.path.join(OUTPUT_ROOT, newspaper)
        os.makedirs(out_dir, exist_ok=True)

        for file in os.listdir(newspaper_dir):
            if file.lower().endswith(".png"):
                process_page(os.path.join(newspaper_dir, file), out_dir)

        print(f"✔ Done {newspaper}\n")

    print("🚀 Extraction completed.")


if __name__ == "__main__":
    main()
