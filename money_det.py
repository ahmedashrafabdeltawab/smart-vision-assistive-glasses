"""
Money mode — continuous session.

Camera stays open, detector keeps tracking bills, but the assistant only
speaks when the user explicitly asks ("اقرا", "قولي", "احسب", "معايا كام").
Mode exits only when the user says a stop phrase ("اقفل", "خلاص", ...).
"""

import time
import math
import threading
from collections import Counter

# Heavy deps (cv2, ultralytics) are imported lazily inside run_money_mode so
# that simply importing this module — as the main pipeline does at startup —
# does not block on loading torch + opencv when the user only wants menu mode.
from gemini_tts import speak_arabic as speak
from spe_recognition import listen_once, heard_stop_phrase, heard_read_phrase

_MODEL_CACHE = {}

VOICE_POLL_SECONDS = 2.2

money_label = {
    10: "خمسة جنيه", 1: "خمسة جنيه",
    0: "عشرة جنيه", 3: "عشرة جنيه",
    9: "عشرين جنيه", 5: "عشرين جنيه",
    8: "خمسين جنيه", 2: "خمسين جنيه",
    4: "مية جنيه", 11: "مية جنيه",
    6: "ميتين جنيه", 7: "ميتين جنيه",
}

money_value = {
    10: 5, 1: 5,
    0: 10, 3: 10,
    9: 20, 5: 20,
    8: 50, 2: 50,
    4: 100, 11: 100,
    6: 200, 7: 200,
}

SMOOTH_ALPHA = 0.65
MAX_MISSING = 8
MATCH_DISTANCE = 180
MIN_HITS_TO_SHOW = 2
CLASS_HISTORY = 5
# Auto-speak settings (only used when auto_speak=True)
AUTO_SPEAK_STABLE_FRAMES = 8
AUTO_SPEAK_COOLDOWN = 6.0


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def center_distance(box1, box2):
    c1 = box_center(box1)
    c2 = box_center(box2)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def smooth_box(old_box, new_box, alpha=0.65):
    return [
        int(alpha * old_box[0] + (1 - alpha) * new_box[0]),
        int(alpha * old_box[1] + (1 - alpha) * new_box[1]),
        int(alpha * old_box[2] + (1 - alpha) * new_box[2]),
        int(alpha * old_box[3] + (1 - alpha) * new_box[3]),
    ]


def get_stable_class(class_history):
    return Counter(class_history).most_common(1)[0][0]


def summarize_money(total_money, money_positions):
    if total_money <= 0:
        return "مش شايف فلوس بوضوح. قرب الفلوس من الكاميرا وزود الإضاءة."

    sorted_money_positions = sorted(money_positions, key=lambda item: item[0], reverse=True)
    labels = [label for _, label in sorted_money_positions]

    if len(labels) == 1:
        return f"معاك ورقة واحدة: {labels[0]}. الإجمالي {total_money} جنيه."

    return f"معاك {len(labels)} ورقات. من اليمين للشمال: {'، '.join(labels)}. الإجمالي {total_money} جنيه."


def start_money_command_listener(stop_event: threading.Event, state: dict):
    """
    Background listener that distinguishes stop vs read commands.

    Critical: while TTS is playing the listener pauses (state["tts_busy"] is
    set), otherwise it would record the assistant's own voice and either
    transcribe garbage OR keep the mic busy past the user's next "اقرا".
    """
    tts_busy: threading.Event = state["tts_busy"]
    try:
        while not stop_event.is_set():
            if tts_busy.is_set():
                # Don't open the mic while we're speaking. Cheap poll.
                time.sleep(0.1)
                continue
            # Wake word already authenticated the user — short money-mode
            # commands like "اقرا" / "اقفلي" should not be re-verified.
            text = listen_once(duration=VOICE_POLL_SECONDS,
                               skip_speaker_check=True)
            if not text:
                continue
            # Stop takes precedence so "خلاص بس" exits cleanly.
            if heard_stop_phrase(text):
                print(f"[MONEY] stop command detected: {text!r}")
                stop_event.set()
                break
            if heard_read_phrase(text):
                print(f"[MONEY] read command detected: {text!r}")
                state["speak_now"] = True
    except Exception as e:
        # Listener must never die silently — that's exactly what was hiding
        # the previous bugs. Surface the error and stop the mode cleanly.
        import traceback
        print(f"[MONEY] listener crashed: {type(e).__name__}: {e}")
        traceback.print_exc()
        stop_event.set()


def _speak_paused(text: str, tts_busy: threading.Event):
    """Speak with the mic listener paused so we don't capture our own TTS."""
    tts_busy.set()
    try:
        speak(text)
    finally:
        # Tiny settle so the tail of TTS audio doesn't bleed into the next
        # mic window when the listener resumes.
        time.sleep(0.15)
        tts_busy.clear()


def run_money_mode(
    model_path="models/best_15e.pt",
    cam_index=0,
    conf=0.35,
    show_window=True,
    auto_speak=False,
):
    # Lazy-load heavy deps the first time money mode actually runs.
    import cv2  # noqa: WPS433
    from ultralytics import YOLO  # noqa: WPS433

    # Cache the model so a second money session in the same process is instant.
    model = _MODEL_CACHE.get(model_path)
    if model is None:
        model = YOLO(model_path)
        _MODEL_CACHE[model_path] = model

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)

    if not cap.isOpened():
        speak("مش قادرة أفتح الكاميرا.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracks = {}
    next_track_id = 0

    stop_event = threading.Event()
    tts_busy = threading.Event()
    state = {
        "speak_now": False,
        "last_summary": "",
        "last_total": 0,
        "tts_busy": tts_busy,
    }

    # Speak the intro BEFORE starting the listener so the intro doesn't get
    # picked up as input in any case.
    tts_busy.set()
    try:
        speak("تمام، فتحت وضع الفلوس. وريني الفلوس وقولي اقرا. لما تخلصي قولي اقفل.")
    finally:
        time.sleep(0.15)
        tts_busy.clear()

    listener_thread = threading.Thread(
        target=start_money_command_listener,
        args=(stop_event, state),
        daemon=True,
    )
    listener_thread.start()

    last_spoken_text = ""
    stable_counter = 0
    last_auto_speak_time = 0.0

    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                _speak_paused("مش قادرة أقرأ من الكاميرا.", tts_busy)
                break

            model_frame = cv2.GaussianBlur(frame, (5, 5), 0)
            results = model.predict(source=model_frame, conf=conf, verbose=False, save=False)

            detections = []
            if (
                results
                and results[0].boxes is not None
                and results[0].boxes.cls is not None
                and results[0].boxes.cls.numel() > 0
            ):
                for box, score, cls in zip(
                    results[0].boxes.xyxy,
                    results[0].boxes.conf,
                    results[0].boxes.cls,
                ):
                    cls_index = int(cls.item())
                    if cls_index not in money_label or cls_index not in money_value:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    detections.append({
                        "box": [x1, y1, x2, y2],
                        "conf": float(score.item()),
                        "cls": cls_index,
                    })

            for track_id in tracks:
                tracks[track_id]["matched"] = False

            candidate_pairs = []
            for det_idx, det in enumerate(detections):
                for track_id, track in tracks.items():
                    dist = center_distance(det["box"], track["box"])
                    if dist < MATCH_DISTANCE:
                        candidate_pairs.append((dist, det_idx, track_id))

            candidate_pairs.sort(key=lambda x: x[0])

            matched_dets = set()
            matched_tracks = set()

            for dist, det_idx, track_id in candidate_pairs:
                if det_idx in matched_dets or track_id in matched_tracks:
                    continue

                det = detections[det_idx]
                track = tracks[track_id]

                track["box"] = smooth_box(track["box"], det["box"], SMOOTH_ALPHA)
                track["conf"] = 0.7 * track["conf"] + 0.3 * det["conf"]
                track["class_history"].append(det["cls"])
                if len(track["class_history"]) > CLASS_HISTORY:
                    track["class_history"].pop(0)
                track["stable_cls"] = get_stable_class(track["class_history"])
                track["missed"] = 0
                track["hits"] += 1
                track["matched"] = True

                matched_dets.add(det_idx)
                matched_tracks.add(track_id)

            for det_idx, det in enumerate(detections):
                if det_idx in matched_dets:
                    continue

                tracks[next_track_id] = {
                    "box": det["box"],
                    "conf": det["conf"],
                    "class_history": [det["cls"]],
                    "stable_cls": det["cls"],
                    "missed": 0,
                    "hits": 1,
                    "matched": True,
                }
                next_track_id += 1

            to_delete = []
            for track_id, track in tracks.items():
                if not track["matched"]:
                    track["missed"] += 1
                if track["missed"] > MAX_MISSING:
                    to_delete.append(track_id)
            for track_id in to_delete:
                del tracks[track_id]

            total_money = 0
            money_positions = []

            for track_id, track in tracks.items():
                if track["hits"] < MIN_HITS_TO_SHOW:
                    continue

                stable_cls = track["stable_cls"]
                if stable_cls not in money_label or stable_cls not in money_value:
                    continue

                x1, y1, x2, y2 = track["box"]
                label = money_label[stable_cls]
                value = money_value[stable_cls]

                total_money += value
                money_positions.append((x1, label))

                if show_window:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{label} Acc: {track['conf']:.2f}",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )

            if total_money > 0 and show_window:
                cv2.putText(
                    frame,
                    f"Total Money: {total_money} EGP",
                    (10, 40),
                    cv2.FONT_HERSHEY_TRIPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            current_text = summarize_money(total_money, money_positions)
            # Always keep latest snapshot in state so the read-command can use it.
            state["last_summary"] = current_text
            state["last_total"] = total_money

            # 1) Explicit read on demand
            if state["speak_now"]:
                state["speak_now"] = False
                _speak_paused(current_text, tts_busy)
                last_spoken_text = current_text
                stable_counter = 0
                last_auto_speak_time = time.time()

            # 2) Optional auto-speak (off by default)
            elif auto_speak and total_money > 0:
                if current_text == last_spoken_text:
                    stable_counter += 1
                else:
                    stable_counter = 1
                    last_spoken_text = current_text

                now = time.time()
                if (
                    stable_counter >= AUTO_SPEAK_STABLE_FRAMES
                    and (now - last_auto_speak_time) > AUTO_SPEAK_COOLDOWN
                ):
                    _speak_paused(current_text, tts_busy)
                    last_auto_speak_time = now
                    stable_counter = 0
            else:
                if total_money <= 0:
                    stable_counter = 0
                    last_spoken_text = ""

            if show_window:
                cv2.imshow("Egyptian Currency Detection - Stable", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # Esc to bail out
                    stop_event.set()
                    break

    finally:
        stop_event.set()
        # CRITICAL: wait for the listener to release the microphone before we
        # return to new_pipeline, otherwise its next listen_once() collides
        # with the still-running sd.rec() and the wake word goes unheard.
        listener_thread.join(timeout=5.0)
        if listener_thread.is_alive():
            print("[MONEY] warning: listener thread did not exit in time")
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        # Give the audio device a moment to settle before the parent loop
        # opens it again for the wake-word listen.
        time.sleep(0.2)
        speak("قفلت وضع الفلوس.")
