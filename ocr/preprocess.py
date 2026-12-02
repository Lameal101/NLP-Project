# ocr/preprocess.py
import cv2
import numpy as np


def upscale_if_needed(img: np.ndarray, min_width: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    if w < min_width:
        scale = min_width / float(w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return img


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    # Morphological closing removes dark text/lines without shifting shadow edges outward
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(closed, (51, 51), 0)
    # Illumination division preserves ink contrast inside shadows
    return cv2.divide(gray, bg, scale=255)


def deskew(gray: np.ndarray) -> np.ndarray:
    # Invert text to white on black to find dominant text angle
    inv = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Ignore tiny jitter and extreme 90-deg misdetections
    if abs(angle) < 0.5 or abs(angle) > 15:
        return gray

    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    img = upscale_if_needed(img_bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    no_shadow = remove_shadows(gray)
    # Mild contrast boost (CLAHE) keeps faint lab text readable
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(no_shadow)
    aligned = deskew(enhanced)
    # Return 3-channel BGR since RapidOCR expects standard image channels
    return cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)