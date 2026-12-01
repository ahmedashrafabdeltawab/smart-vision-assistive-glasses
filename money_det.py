"""
Money detection (EGP) using YOLO:
- ONE-SHOT: capture best frame once, detect, speak once, then exit.
- No keyboard required.
- Optional crop/zoom to detected money area (for display only).
"""

import cv2
import time
import numpy as np
from ultralytics import YOLO
from gemini_tts import speak_arabic as speak

MONEY_LABELS = {
    10: "5 Pounds", 1: "5 Pounds",
    0: "10 Pounds", 3: "10 Pounds",
    9: "20 Pounds", 5: "20 Pounds",
    8: "50 Pounds", 2: "50 Pounds",
    4: "100 Pounds", 11: "100 Pounds",
    6: "200 Pounds", 7: "200 Pounds"
}

def _summarize(sorted_money_positions, total_money: int) -> str:
    if total_money <= 0:
        return "مش شايف فلوس بوضوح دلوقتي."

    vals = [lbl for _, lbl in sorted_money_positions]
    if len(vals) == 1:
        v = vals[0].split()[0]
        return f"معاك ورقة واحدة بقيمة {v} جنيه. الإجمالي {total_money} جنيه."
    else:
        pieces = "، ".join(v for v in vals)  # right-to-left
        return f"معاك {len(vals)} ورق. الإجمالي {total_money} جنيه. من اليمين لليسار: {pieces}."

def _sharpness_score(frame_bgr) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def _capture_best_frame(cap, warmup_frames=10, sample_frames=12):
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

def _detect_money(model, frame_bgr, conf=0.4):
    model_frame = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    results = model.predict(source=model_frame, conf=conf, verbose=False, save=False)

    total_money = 0
    money_positions = []
    boxes_xyxy = []  # for cropping

    if results and results[0].boxes is not None and results[0].boxes.cls is not None and results[0].boxes.cls.numel() > 0:
        for box, confidence, cls in zip(results[0].boxes.xyxy, results[0].boxes.conf, results[0].boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            cls_index = int(cls.item())
            label = MONEY_LABELS.get(cls_index)
            if not label:
                continue

            total_money += int(label.split()[0])
            money_positions.append((x1, label))
            boxes_xyxy.append((x1, y1, x2, y2, float(confidence), label))

    sorted_positions = sorted(money_positions, key=lambda it: it[0], reverse=True)
    return total_money, sorted_positions, boxes_xyxy

def _crop_to_money(frame_bgr, boxes_xyxy, pad_ratio=0.08):
    """
    Crop around all detected boxes to zoom in on money region.
    If no boxes -> return original frame.
    """
    if not boxes_xyxy:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    xs1 = [b[0] for b in boxes_xyxy]
    ys1 = [b[1] for b in boxes_xyxy]
    xs2 = [b[2] for b in boxes_xyxy]
    ys2 = [b[3] for b in boxes_xyxy]

    x1 = max(0, min(xs1))
    y1 = max(0, min(ys1))
    x2 = min(w - 1, max(xs2))
    y2 = min(h - 1, max(ys2))

    # padding
    pad = int(min(w, h) * pad_ratio)
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w - 1, x2 + pad)
    y2 = min(h - 1, y2 + pad)

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return frame_bgr
    return crop

def run_money_mode(
    model_path="models/best_15e.pt",
    cam_index=0,
    conf=0.4,
    show_window=True,
    max_seconds=None
) -> None:
    # load model
    model = YOLO(model_path)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        speak("الكاميرا مش شغالة.")
        return

    speak("تمام. هاقرأ الفلوس دلوقتي. ثبّت الفلوس قدام الكاميرا لحظة.")

    start = time.time()
    frame = None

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

    # detect once
    total_money, sorted_positions, boxes = _detect_money(model, frame, conf=conf)

    # Draw boxes on a copy for display
    vis = frame.copy()
    for (x1, y1, x2, y2, c, label) in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"{label} {c:.2f}", (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 250, 0), 2)

    if total_money > 0:
        cv2.putText(vis, f"Total: {total_money} EGP", (10, 40),
                    cv2.FONT_HERSHEY_TRIPLEX, 1, (0, 250, 0), 2)

    # Crop/zoom for user view (optional)
    zoom = _crop_to_money(vis, boxes)

    # Speak once
    speak(_summarize(sorted_positions, total_money))

    if show_window:
        cv2.imshow("Money (Zoomed)", zoom)
        cv2.waitKey(900)  # يظهر لحظة وبعدين يقفل

    cap.release()
    cv2.destroyAllWindows()
    speak("خلصت قراءة الفلوس.")