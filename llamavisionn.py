"""
Menu/Text reader using ollama llama3.2-vision + translation.
- One-shot: capture best frame once, auto-crop menu area, OCR+translate, then speak once and exit.
"""

import cv2
import ollama
from PIL import Image
from deep_translator import GoogleTranslator
from gemini_tts import speak_arabic as speak
import numpy as np
import time


# ----------------------------
# 1) OCR + Translate
# ----------------------------
def llama_ocr_and_translate(frame_bgr) -> dict:
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(img_rgb)

    import io
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    prompt = (
        "Extract ALL text from this image in English ONLY. "
        "This is a restaurant menu. "
        "Ignore layout, but keep lines readable. "
        "Do NOT add explanations, return only the extracted text."
    )

    response = ollama.chat(
        model="llama3.2-vision",
        messages=[{"role": "user", "content": prompt, "images": [img_bytes]}]
    )

    english_text = (response.get("message", {}) or {}).get("content", "").strip()

    arabic_text = ""
    if english_text:
        # ترجمة واحدة
        arabic_text = GoogleTranslator(source="en", target="ar").translate(english_text)

    return {"english": english_text, "arabic": arabic_text}


# ----------------------------
# 2) Helpers: best frame + crop menu
# ----------------------------
def _sharpness_score(frame_bgr) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def _capture_best_frame(cap, warmup_frames=10, sample_frames=12) -> np.ndarray:
    # Warm up camera (auto exposure/focus)
    for _ in range(warmup_frames):
        cap.read()

    best = None
    best_score = -1.0

    for _ in range(sample_frames):
        ret, frame = cap.read()
        if not ret:
            continue
        score = _sharpness_score(frame)
        if score > best_score:
            best_score = score
            best = frame

    return best

def _order_points(pts):
    # pts: (4,2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect

def _four_point_transform(image, pts):
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    if maxWidth < 50 or maxHeight < 50:
        return None

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def crop_menu_auto(frame_bgr) -> np.ndarray:
    """
    Auto-detect the menu/document region and return a cropped/warped image.
    If detection fails, returns a safe center crop.
    """
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # Resize for contour detection speed
    target_w = 900
    scale = target_w / float(w) if w > target_w else 1.0
    small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale != 1.0 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 180)

    # Close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best_quad = None
    for c in contours[:10]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area < 0.15 * (small.shape[0] * small.shape[1]):
                continue
            best_quad = approx.reshape(4, 2).astype("float32")
            break

    if best_quad is not None:
        # Scale points back to original image coords
        if scale != 1.0:
            best_quad = best_quad / scale

        warped = _four_point_transform(img, best_quad)
        if warped is not None:
            # Extra trim margins a bit (optional)
            hh, ww = warped.shape[:2]
            pad = int(min(hh, ww) * 0.02)
            warped = warped[pad:hh - pad, pad:ww - pad]
            return warped

    # Fallback: center crop (safe)
    x1 = int(w * 0.08)
    x2 = int(w * 0.92)
    y1 = int(h * 0.08)
    y2 = int(h * 0.92)
    return img[y1:y2, x1:x2]


# ----------------------------
# 3) One-shot run_menu_mode
# ----------------------------
def run_menu_mode(cam_index=0, show_window=True, speak_result=True, max_seconds=None) -> None:
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        speak("الكاميرا مش شغالة.")
        return

    speak("تمام. هاقرأ المنيو دلوقتي. ثبّت النظارة على المنيو لحظة.")

    start = time.time()
    frame = None

    # Try a few times to get a good frame (in case camera needs focus)
    while True:
        frame = _capture_best_frame(cap, warmup_frames=8, sample_frames=10)
        if frame is not None:
            break

        if max_seconds is not None and (time.time() - start) > max_seconds:
            break

    if frame is None:
        cap.release()
        speak("مش قادر ألقط صورة واضحة. حاول تاني.")
        return

    # Auto crop menu region
    cropped = crop_menu_auto(frame)

    if show_window:
        cv2.imshow("Menu Cropped", cropped)
        cv2.waitKey(300)  # show briefly

    # OCR + translate once
    try:
        out = llama_ocr_and_translate(cropped)
        ar = (out.get("arabic") or "").strip()
        if ar and speak_result:
            speak(ar[:900])  # ممكن تزودي/تقللي حسب رغبتك
        elif speak_result:
            speak("مش لاقي كلام واضح في الصورة. قرب المنيو أو زبط الإضاءة.")
    except Exception as e:
        print("Menu OCR error:", e)
        speak("في مشكلة في قراءة المنيو. حاول تقرب الكاميرا أو تزبط الإضاءة.")

    cap.release()
    cv2.destroyAllWindows()
    speak("خلصت قراءة المنيو.")