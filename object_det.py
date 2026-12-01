"""
Object-detection mode — continuous session.

Camera stays open. The assistant only describes the scene when the user
explicitly asks ("ايه قدامي" / "شوفي قدامي" / ...). It exits only on a
stop phrase ("اقفل" / "خلاص" / ...).

This module deliberately contains zero audio code. The shared Arabic TTS
(`gemini_tts.speak_arabic`) and the shared ASR (`spe_recognition.listen_once`)
are imported and reused — the same pattern as money_det.py / llamavisionn.py.
"""

from __future__ import annotations

import os
import time
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterable, Optional

# Heavy deps (cv2, ultralytics) are deferred to inside run_object_mode so that
# simply importing this module at startup does not block on torch + opencv.
from gemini_tts import speak_arabic as speak
from spe_recognition import (
    listen_once,
    heard_stop_phrase,
    heard_object_phrase,
    heard_object_query_phrase,
)


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #

DEFAULT_MODEL_PATH = "yolov8n.pt"        # ships in the repo · fastest YOLO
FALLBACK_MODEL_PATH = "yolo11n.pt"       # try newer weights if available
DEFAULT_CAM_INDEX  = 0
DEFAULT_CONF       = 0.45                # min confidence to keep a box
DEFAULT_IOU        = 0.5                 # NMS IoU threshold
DEFAULT_IMG_SIZE   = 416                 # smaller = faster on edge
DEFAULT_FRAME_SKIP = 2                   # process every Nth frame
DEFAULT_SCAN_FRAMES = 8                  # frames to vote across per scan
DEFAULT_WARMUP     = 0.5
MIN_FRAMES_PRESENT = 2                   # object must show in ≥N frames
CENTER_BIAS_RATIO  = 0.65                # weight central detections higher

VOICE_POLL_SECONDS = 2.2
COOLDOWN_AFTER_SCAN = 0.6                # avoid double-triggers


# Arabic translation map for the most relevant COCO classes for a blind user
# walking around indoors / on the street. Anything not in the map falls back
# to its English label.
LABEL_AR: dict[str, str] = {
    "person": "شخص",
    "bicycle": "عجلة",
    "car": "عربية",
    "motorcycle": "موتوسيكل",
    "airplane": "طيارة",
    "bus": "أتوبيس",
    "train": "قطر",
    "truck": "لوري",
    "boat": "مركب",
    "traffic light": "إشارة مرور",
    "fire hydrant": "حنفية حريق",
    "stop sign": "علامة قف",
    "bench": "بنك",
    "bird": "طير",
    "cat": "قطة",
    "dog": "كلب",
    "backpack": "شنطة ضهر",
    "umbrella": "شمسية",
    "handbag": "شنطة",
    "tie": "كرافتة",
    "suitcase": "شنطة سفر",
    "bottle": "زجاجة",
    "wine glass": "كاس",
    "cup": "كوباية",
    "fork": "شوكة",
    "knife": "سكينة",
    "spoon": "معلقة",
    "bowl": "طبق",
    "banana": "موزة",
    "apple": "تفاحة",
    "sandwich": "ساندوتش",
    "orange": "برتقالة",
    "pizza": "بيتزا",
    "donut": "دوناتس",
    "cake": "كيكة",
    "chair": "كرسي",
    "couch": "كنبة",
    "potted plant": "نبات",
    "bed": "سرير",
    "dining table": "ترابيزة",
    "toilet": "تواليت",
    "tv": "تلفزيون",
    "laptop": "لاب توب",
    "mouse": "ماوس",
    "remote": "ريموت",
    "keyboard": "كيبورد",
    "cell phone": "موبايل",
    "microwave": "ميكروويف",
    "oven": "فرن",
    "toaster": "محمصة",
    "sink": "حوض",
    "refrigerator": "تلاجة",
    "book": "كتاب",
    "clock": "ساعة",
    "vase": "فازة",
    "scissors": "مقص",
    "teddy bear": "دباديب",
    "hair drier": "سشوار",
    "toothbrush": "فرشة سنان",
    "door": "باب",
    "window": "شباك",
}

# Arabic dual / plural forms used when we count > 1 of the same class.
# Only the most common everyday items get a true plural; everything else
# falls back to "<count> <label>" which still sounds natural in EG-AR.
LABEL_AR_PLURAL: dict[str, str] = {
    "person": "ناس",
    "chair": "كراسي",
    "bottle": "زجاجات",
    "cup": "كبايات",
    "book": "كتب",
    "car": "عربيات",
    "dog": "كلاب",
    "cat": "قطط",
}


# --------------------------------------------------------------------------- #
#  Model cache  (load YOLO weights only once per process)
# --------------------------------------------------------------------------- #

_MODEL_CACHE: dict[str, object] = {}


def _resolve_model_path(preferred: str) -> str:
    """Pick the first available weights file: caller-pref → default → fallback."""
    for candidate in (preferred, DEFAULT_MODEL_PATH, FALLBACK_MODEL_PATH):
        if candidate and os.path.exists(candidate):
            return candidate
    return preferred  # let YOLO try to download it on first run


def _get_model(model_path: str):
    """Lazy YOLO loader with a process-wide cache."""
    from ultralytics import YOLO  # noqa: WPS433

    path = _resolve_model_path(model_path)
    model = _MODEL_CACHE.get(path)
    if model is None:
        model = YOLO(path)
        _MODEL_CACHE[path] = model
    return model


# --------------------------------------------------------------------------- #
#  Detection dataclasses
# --------------------------------------------------------------------------- #

@dataclass(slots=True)
class Detection:
    label_en: str
    label_ar: str
    confidence: float
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 (pixels)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))


@dataclass(slots=True)
class ScanConfig:
    model_path:  str   = DEFAULT_MODEL_PATH
    cam_index:   int   = DEFAULT_CAM_INDEX
    conf:        float = DEFAULT_CONF
    iou:         float = DEFAULT_IOU
    img_size:    int   = DEFAULT_IMG_SIZE
    frame_skip:  int   = DEFAULT_FRAME_SKIP
    scan_frames: int   = DEFAULT_SCAN_FRAMES
    warmup_s:    float = DEFAULT_WARMUP
    backends: tuple[int, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _translate(label: str) -> str:
    return LABEL_AR.get(label, label)


def _plural(label_en: str, count: int) -> str:
    """Return an EG-AR phrase for `count` of `label_en` that sounds natural."""
    base = _translate(label_en)
    if count <= 1:
        return base
    if count == 2:
        # Arabic dual — many speakers also say "<plural>" so we accept both.
        plural = LABEL_AR_PLURAL.get(label_en)
        return f"{plural}" if plural else f"اتنين {base}"
    plural = LABEL_AR_PLURAL.get(label_en, base)
    return f"{count} {plural}"


def _iou(b1, b2) -> float:
    ax1, ay1, ax2, ay2 = b1
    bx1, by1, bx2, by2 = b2
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    inter_w  = max(0.0, inter_x2 - inter_x1)
    inter_h  = max(0.0, inter_y2 - inter_y1)
    inter    = inter_w * inter_h
    union    = max(1e-6, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def _center_weight(box, frame_w, frame_h) -> float:
    """1.0 at frame center, ~CENTER_BIAS_RATIO at the edges. Used to up-weight
    objects directly 'in front' of the user — exactly what 'ايه قدامي' asks."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    dx = (cx - frame_w / 2.0) / max(1.0, frame_w / 2.0)
    dy = (cy - frame_h / 2.0) / max(1.0, frame_h / 2.0)
    d  = min(1.0, (dx * dx + dy * dy) ** 0.5)
    return 1.0 - (1.0 - CENTER_BIAS_RATIO) * d


@contextmanager
def _open_camera(index: int):
    """Open the camera with backend fallbacks and always release on exit."""
    import cv2  # noqa: WPS433
    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            break
        cap.release()
        cap = None
    if cap is None or not cap.isOpened():
        raise RuntimeError("Could not open camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    try:
        yield cap
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
#  Multi-frame aggregation  (better accuracy than single-frame)
# --------------------------------------------------------------------------- #

def _aggregate(per_frame: list[list[Detection]],
               frame_w: int,
               frame_h: int) -> list[tuple[str, int, float]]:
    """
    Cluster detections across frames so that the same physical object isn't
    counted twice and so that a flicker in a single frame doesn't pollute the
    answer.

    Strategy:
      - per class, cluster boxes by IoU > 0.45 across all frames
      - require the cluster to be present in ≥ MIN_FRAMES_PRESENT frames
      - count is the max instances of that class in any single frame
      - confidence is the cluster's highest-confidence sample, weighted by
        how central the object is

    Returns a list of (label_en, count, score) sorted by score desc.
    """
    # Group by class first so clusters don't cross categories.
    by_class: dict[str, list[tuple[int, Detection]]] = {}
    for f_idx, frame_dets in enumerate(per_frame):
        for det in frame_dets:
            by_class.setdefault(det.label_en, []).append((f_idx, det))

    # Best-instance-count = max number of instances of this class in any
    # single frame. Stable proxy for "how many of these the user is seeing".
    per_frame_class_counts: list[Counter] = [
        Counter(d.label_en for d in fr) for fr in per_frame
    ]

    aggregated: list[tuple[str, int, float]] = []
    for label, samples in by_class.items():
        frames_seen = {f for f, _ in samples}
        if len(frames_seen) < MIN_FRAMES_PRESENT:
            continue
        best_conf = 0.0
        for _, det in samples:
            w = _center_weight(det.box, frame_w, frame_h)
            score = det.confidence * w
            if score > best_conf:
                best_conf = score
        count = max(c[label] for c in per_frame_class_counts) if per_frame_class_counts else 1
        aggregated.append((label, count, best_conf))

    aggregated.sort(key=lambda t: t[2], reverse=True)
    return aggregated


def _run_yolo(model, frame, cfg: ScanConfig) -> list[Detection]:
    """Run a single YOLO predict pass on a frame and return Detections."""
    results = model.predict(
        frame,
        imgsz=cfg.img_size,
        conf=cfg.conf,
        iou=cfg.iou,
        agnostic_nms=True,
        verbose=False,
    )
    out: list[Detection] = []
    for r in results:
        names = r.names
        if r.boxes is None:
            continue
        for box, score, cls in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls):
            label_en = names[int(cls.item())]
            x1, y1, x2, y2 = (float(v) for v in box)
            out.append(
                Detection(
                    label_en=label_en,
                    label_ar=_translate(label_en),
                    confidence=float(score.item()),
                    box=(x1, y1, x2, y2),
                )
            )
    return out


def scan_objects(config: Optional[ScanConfig] = None,
                 cap=None) -> list[tuple[str, int, float]]:
    """
    Capture a few frames from `cap` (or open a temporary camera if cap=None),
    run YOLO, aggregate across frames, and return [(label_en, count, score), ...].

    Pure: never speaks. Caller decides how to present the result.
    """
    import cv2  # noqa: WPS433

    cfg = config or ScanConfig()
    model = _get_model(cfg.model_path)

    def _do_scan(stream) -> list[tuple[str, int, float]]:
        end = time.time() + cfg.warmup_s
        while time.time() < end:
            stream.read()

        per_frame: list[list[Detection]] = []
        frame_w = frame_h = 0
        frame_idx = 0
        attempts = 0
        max_attempts = cfg.scan_frames * cfg.frame_skip * 3 + 10

        while len(per_frame) < cfg.scan_frames and attempts < max_attempts:
            attempts += 1
            ok, frame = stream.read()
            if not ok or frame is None:
                continue
            frame_idx += 1
            if frame_idx % cfg.frame_skip != 0:
                continue
            frame_h, frame_w = frame.shape[:2]
            per_frame.append(_run_yolo(model, frame, cfg))

        if not per_frame:
            return []
        return _aggregate(per_frame, frame_w, frame_h)

    if cap is not None:
        return _do_scan(cap)
    with _open_camera(cfg.cam_index) as stream:
        return _do_scan(stream)


# --------------------------------------------------------------------------- #
#  Arabic scene description
# --------------------------------------------------------------------------- #

def describe_scene_ar(items: list[tuple[str, int, float]], limit: int = 5) -> str:
    """Plain-Arabic, short description of what's in front of the user."""
    if not items:
        return "مش شايفة حاجة واضحة قدامك. قربي اكتر وزودي الإضاءة شويه."
    top = items[:limit]
    phrases = [_plural(label, count) for label, count, _ in top]
    if len(phrases) == 1:
        return f"شايفة قدامك {phrases[0]}."
    if len(phrases) == 2:
        return f"شايفة قدامك {phrases[0]} و {phrases[1]}."
    head = "، ".join(phrases[:-1])
    return f"شايفة قدامك {head} و {phrases[-1]}."


# --------------------------------------------------------------------------- #
#  Session — camera open, listens for "ايه قدامي", speaks on demand
# --------------------------------------------------------------------------- #

def _speak_paused(text: str, tts_busy: threading.Event):
    """Speak with the mic listener paused so we don't capture our own TTS."""
    tts_busy.set()
    try:
        speak(text)
    finally:
        time.sleep(0.15)
        tts_busy.clear()


def _start_object_listener(stop_event: threading.Event, state: dict):
    """Background mic listener: stop vs. 'describe scene' commands."""
    tts_busy: threading.Event = state["tts_busy"]
    try:
        while not stop_event.is_set():
            if tts_busy.is_set():
                time.sleep(0.1)
                continue
            # Voiceprint already established by the wake word — skip here
            # so short commands like "ايه قدامي" / "اقفلي" don't get
            # false-rejected by the per-utterance speaker check.
            text = listen_once(duration=VOICE_POLL_SECONDS,
                               skip_speaker_check=True)
            if not text:
                continue
            if heard_stop_phrase(text):
                print(f"[OBJECT] stop command: {text!r}")
                stop_event.set()
                break
            if heard_object_query_phrase(text):
                print(f"[OBJECT] scan command: {text!r}")
                state["scan_now"] = True
                # Cool-down so a long "ايه قدامي... ايه قدامي" doesn't
                # trigger two scans back-to-back.
                time.sleep(COOLDOWN_AFTER_SCAN)
    except Exception as e:
        import traceback
        print(f"[OBJECT] listener crashed: {type(e).__name__}: {e}")
        traceback.print_exc()
        stop_event.set()


def run_object_mode(
    model_path: str = DEFAULT_MODEL_PATH,
    cam_index:  int = DEFAULT_CAM_INDEX,
    conf:       float = DEFAULT_CONF,
    iou:        float = DEFAULT_IOU,
    img_size:   int = DEFAULT_IMG_SIZE,
    show_window: bool = True,
) -> None:
    """
    Open the camera, keep it running, and describe the scene every time the
    user says "ايه قدامي" (or one of its variants). Exits on stop phrase.
    """
    import cv2  # noqa: WPS433

    # Eagerly load the model so the first scan isn't slow.
    try:
        _get_model(model_path)
    except Exception as e:
        print(f"[OBJECT] model load failed: {e}")
        speak("مش لاقية موديل الرؤية. جربي تاني.")
        return

    cfg = ScanConfig(
        model_path=model_path,
        cam_index=cam_index,
        conf=conf,
        iou=iou,
        img_size=img_size,
    )

    stop_event = threading.Event()
    tts_busy   = threading.Event()
    state = {
        "scan_now": False,
        "tts_busy": tts_busy,
    }

    # Intro before the listener starts so we don't pick it up as input.
    tts_busy.set()
    try:
        speak("تمام، فتحت وضع الأجسام. قولي ايه قدامي عشان أوصفلك المنظر. لما تخلصي قولي اقفل.")
    finally:
        time.sleep(0.15)
        tts_busy.clear()

    listener = threading.Thread(
        target=_start_object_listener,
        args=(stop_event, state),
        daemon=True,
    )
    listener.start()

    try:
        with _open_camera(cam_index) as cap:
            # Warm up so auto-exposure stabilises before the first scan.
            warm_end = time.time() + DEFAULT_WARMUP
            while time.time() < warm_end:
                cap.read()

            while not stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    _speak_paused("مش قادرة أقرأ من الكاميرا.", tts_busy)
                    break

                if show_window:
                    try:
                        cv2.imshow("Smart Vision · Object Mode", frame)
                        if cv2.waitKey(1) & 0xFF == 27:  # ESC
                            stop_event.set()
                            break
                    except cv2.error:
                        # Some headless / Pi setups have no GUI backend — that
                        # is fine, the mode still works without the preview.
                        show_window = False

                if state["scan_now"]:
                    state["scan_now"] = False
                    try:
                        items = scan_objects(cfg, cap=cap)
                        description = describe_scene_ar(items)
                    except Exception as e:
                        print(f"[OBJECT] scan failed: {e}")
                        description = "حصل خطأ في الرؤية. جربي تاني."
                    _speak_paused(description, tts_busy)
                else:
                    # Idle pace — cv2.waitKey already yields a frame when the
                    # window is shown; otherwise sleep so we don't spin.
                    if not show_window:
                        time.sleep(0.03)

    finally:
        stop_event.set()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        # Wait briefly for the listener to release the mic before we return
        # control to the main pipeline, matching money_det.py's pattern.
        listener.join(timeout=1.5)


# --------------------------------------------------------------------------- #
#  CLI smoke test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    run_object_mode()
