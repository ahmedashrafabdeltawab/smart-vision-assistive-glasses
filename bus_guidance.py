"""
Bus / destination guidance mode for Smart Vision.

Flow:
    user says       →  "يا نظارة عايزة أروح العباسية"
    extract dest    →  "العباسية"
    search CSVs     →  bus numbers serving that destination
    speak result    →  "الباصات اللي بتروح العباسية: 1001، L40، 446."
    watch camera    →  detect bus → OCR number → match expected
    speak match     →  "الأتوبيس اللي رايح العباسية جاي أهو، رقمه 1001."

Heavy deps (cv2, ultralytics, ollama, pandas) are imported lazily so this
module is cheap to import — money/menu users don't pay for it.
"""

from __future__ import annotations

import ast
import csv
import os
import re
import threading
import time
from pathlib import Path

from gemini_tts import speak_arabic as speak
from spe_recognition import (
    listen_once,
    heard_stop_phrase,
    heard_bus_status_query,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ROUTES_CSV = "cta_routes_cleaned.csv"
STOPS_CSV  = "super_cleaned_bus_stops.csv"

WATCH_TIMEOUT_SECONDS   = 60 * 5      # stop watching after 5 min of nothing
OCR_THROTTLE_SECONDS    = 3.0         # one Gemini OCR call per ~3 s max
YOLO_FRAME_SKIP         = 5           # run YOLO every Nth captured frame
                                       # (was 3 — bumped to 5 for less lag)
MIN_BUS_BBOX_AREA_RATIO   = 0.08      # real bus must cover >= 8% of frame
MIN_PHONE_BBOX_AREA_RATIO = 0.03      # phone-screen test: smaller threshold,
                                       # because a hand-held phone screen is
                                       # naturally smaller than a real bus.
CROP_MARGIN_RATIO       = 0.15        # expand bbox by 15% on each side before
                                       # sending to OCR so we never clip a
                                       # route number that sits near the edge
                                       # of a phone screen.

# Class-aware confidence floors. The original 0.55 floor was too low for
# COCO class 67 (cell phone) — YOLO confuses books, magazines, remotes,
# and dark rectangles for phones at 0.55–0.70. Real phones easily exceed
# 0.75, so this kills the false-positive class without losing the
# phone-on-phone-screen test workflow.
YOLO_BUS_CONF   = 0.55
YOLO_PHONE_CONF = 0.75
MIN_DEST_LEN            = 2
MAX_ROUTES_TO_SPEAK     = 6

VOICE_POLL_SECONDS      = 2.2

# These describe the wake / intent grammar that should be stripped before
# the destination is extracted. Order matters — strip multi-word patterns
# first so we don't half-strip them.
_DEST_PREFIXES = [
    "عايز اروح ل", "عايزه اروح ل", "عايزة اروح ل", "عاوز اروح ل",
    "عايز اروح", "عايزه اروح", "عايزة اروح", "عاوز اروح", "عاوزه اروح",
    "هروح ل", "هروح",
    "اقرب مترو ل", "أقرب مترو ل", "اقرب مترو", "أقرب مترو",
    "اقرب اتوبيس ل", "اقرب اتوبيس", "اقرب موقف", "اقرب محطه", "اقرب محطة",
    "مواصلات ل", "مواصلات",
    "اتوبيس ل", "اتوبيس", "أتوبيس", "اوتوبيس",
    "مترو ل", "مترو",
    "اروح ل", "أروح ل", "اروح", "أروح", "روح ل", "روح",
    "موقف", "محطه", "محطة",
    "مكان",
    "يا نظاره", "يا نظارة", "يا نضاره", "يا نضارة", "يا ندار", "يا ندارة",
]

_DEST_SUFFIXES = [
    "ازاي", "ازاى", "إزاي", "إزاى",
    "كده", "بقى", "لو سمحت", "من فضلك", "لو سمحتى",
    "ممكن", "بلاش", "هلا",
]


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
_TASHKEEL_RE = re.compile(r"[ً-ْٰ]")
_PUNCT_RE = re.compile(r"[?؟!.,،;:\(\)\[\]\{\}\"'`\-–—_/]+")


def normalize_arabic_text(text: str) -> str:
    """
    Lowercase + strip tashkeel + alef/yeh/teh-marbuta normalize +
    punctuation → space. Used for both destination extraction and matching.
    """
    t = (text or "").strip().lower()
    t = _TASHKEEL_RE.sub("", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    t = _PUNCT_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _strip_destination_affixes(token: str) -> str:
    """Strip 'لل' / 'ل' / 'ال' from the start of a token: 'للتحرير' → 'تحرير'."""
    if token.startswith("لل") and len(token) > 3:
        token = token[2:]
    elif token.startswith("ل") and len(token) > 2 and not token.startswith("لا"):
        token = token[1:]
    if token.startswith("ال") and len(token) > 3:
        token = token[2:]
    return token


# ---------------------------------------------------------------------------
# Destination extraction
# ---------------------------------------------------------------------------
# Two-Arabic-letter words we never treat as destinations on their own.
_DEST_STOPWORDS = {
    "ال", "هو", "هي", "ده", "دي", "في", "من", "علي", "علا",
    "ولا", "اه", "اي", "ايه", "كده", "ها", "يا",
}


def _post_clean_place(text: str) -> str:
    """Drop fillers, strip ال / لـ prefixes, drop tiny tokens. Returns "" if empty."""
    if not text:
        return ""
    toks = [t for t in text.split() if t and t not in _DEST_STOPWORDS]
    toks = [_strip_destination_affixes(t) for t in toks]
    toks = [t for t in toks if len(t) >= MIN_DEST_LEN]
    return " ".join(toks)


_ORIGIN_MARKERS = ("واقفه في", "واقفة في", "واقف في", "في")
_GO_VERBS = ("اروح", "أروح", "روح")
# Match a trailing "and-(want|need|will-go) ..." segment so we can drop it
# from the origin phrase. Handles both attached و (وعايزة) and free و (و عايزة).
_TRAILING_INTENT_RE = re.compile(
    r"\s+و(?:\s+|عايز|عاوز|محتاج|هروح|اروح|أروح|روح).*$"
)


def _origin_from_phrase(phrase: str) -> str:
    """Pull an origin out of a left-side phrase like 'انا واقفه في رمسيس وعايزه'."""
    p = (phrase or "").strip()
    if not p:
        return ""
    for marker in _ORIGIN_MARKERS:
        idx = p.find(marker)
        if idx == -1:
            continue
        after = p[idx + len(marker):].strip()
        # Cut off trailing 'و عايزة …' / 'و …' so we don't pull intent text.
        after = _TRAILING_INTENT_RE.sub("", after).strip()
        return _post_clean_place(after)
    return ""


def extract_origin_destination(text: str):
    """
    Returns a (origin, destination) tuple. Either side may be "" if missing.
    Handles patterns:
      • "من X لـ Y" / "من X الى Y"
      • "انا (واقف..) في X و عايز اروح Y"
      • "في X و عايز اروح Y"
      • plain destination only → ("", dest)
    """
    if not text:
        return "", ""

    norm = normalize_arabic_text(text)

    # 1) "من X (ل|لـ|الى|إلى) Y"
    m = re.search(
        r"\bمن\s+(?P<o>.+?)\s+(?:ل|لـ|الى|إلى|للـ)\s*(?P<d>.+?)\s*$",
        norm,
    )
    if m:
        o = _post_clean_place(m.group("o"))
        d = _post_clean_place(m.group("d"))
        if o and d:
            return o, d

    # 2) Sentence has a "go" verb — split around it.
    for go in _GO_VERBS:
        if go in norm:
            idx = norm.find(go)
            before = norm[:idx]
            after = norm[idx + len(go):]
            origin = _origin_from_phrase(before)
            # Reuse extract_destination on the right-hand side so suffixes
            # like "ازاي" / "كده" get stripped consistently.
            dest = extract_destination(after) or _post_clean_place(after)
            if origin or dest:
                return origin, dest

    # 3) Fallback: whatever extract_destination can pull, no origin.
    return "", extract_destination(text)


def extract_destination(text: str) -> str:
    """
    Pull the destination noun-phrase out of an utterance like:
       "يا نظارة عايزة أروح العباسية" → "العباسية"
       "يا نظارة اروح مدينة نصر ازاي" → "مدينة نصر"
       "يا نظارة مواصلات للتحرير"     → "التحرير"
       "يا نظارة عايز اروح"            → ""    (caller must ask)
    """
    if not text:
        return ""

    t = normalize_arabic_text(text)

    # Greedily strip the longest matching prefix until none match.
    changed = True
    while changed:
        changed = False
        for p in _DEST_PREFIXES:
            pn = normalize_arabic_text(p)
            if t.startswith(pn + " ") or t == pn:
                t = t[len(pn):].strip()
                changed = True
                break

    # Strip trailing question / politeness words.
    changed = True
    while changed:
        changed = False
        for s in _DEST_SUFFIXES:
            sn = normalize_arabic_text(s)
            if t.endswith(" " + sn) or t == sn:
                t = t[: len(t) - len(sn)].strip()
                changed = True
                break

    # If anything is left, return it (with original Arabic letters by
    # rebuilding from the original text where possible).
    if not t:
        return ""

    # Drop stopwords from the start.
    toks = [x for x in t.split() if x and x not in _DEST_STOPWORDS]
    if not toks:
        return ""

    # Strip definite-article prefixes from each token — keeps "مدينة نصر"
    # but turns "للتحرير" into "تحرير".
    toks = [_strip_destination_affixes(x) for x in toks]
    toks = [x for x in toks if len(x) >= MIN_DEST_LEN]
    if not toks:
        return ""

    return " ".join(toks)


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
_BUS_DATA_CACHE: list = None
_DESTINATION_INDEX_CACHE: list = None
_AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_LATIN_DIGITS = "0123456789"
_AR_TO_LATIN = str.maketrans(_AR_DIGITS, _LATIN_DIGITS)


def _here() -> Path:
    return Path(__file__).resolve().parent


def _maybe_parse_list(s: str):
    """Some columns are repr-style Python lists; gracefully decode them."""
    if not s:
        return []
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
        except Exception:
            pass
    # Pipe-separated fallback.
    if "|" in s:
        return [x.strip() for x in s.split("|") if x.strip()]
    return [s]


def load_bus_data(routes_csv: str = ROUTES_CSV, stops_csv: str = STOPS_CSV) -> list:
    """
    Load both CSVs and merge into a single normalized list of routes:
        [
          {
            "bus_number":   "1001",        # latin digits if available
            "bus_number_ar": "١٠٠١",
            "from":         "تحرير",
            "to":           "التجمع الاول تحرير",
            "stops":        ["تحرير", "إسعاف", "رمسيس", ...],
            "_source":      "routes" | "stops",
            "_norm_to":     "تحرير",
            "_norm_from":   "تحرير",
            "_norm_stops":  ["تحرير", "اسعاف", "رمسيس", ...],
          },
          ...
        ]
    Cached across calls.
    """
    global _BUS_DATA_CACHE
    if _BUS_DATA_CACHE is not None:
        return _BUS_DATA_CACHE

    routes_path = _here() / routes_csv
    stops_path  = _here() / stops_csv

    out = []
    seen_keys = set()

    def _row_key(bus_number, frm, to):
        return (str(bus_number).strip(), (frm or "").strip(), (to or "").strip())

    if routes_path.exists():
        with open(routes_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bus_en = (row.get("bus_number_en") or "").strip()
                bus_ar = (row.get("bus_number_ar") or "").strip()
                bus_number = bus_en or bus_ar.translate(_AR_TO_LATIN) or bus_ar
                frm = (row.get("from") or "").strip()
                to  = (row.get("to") or "").strip()
                stops = _maybe_parse_list(row.get("stops_list") or row.get("all_stops") or "")
                if not stops:
                    stops = _maybe_parse_list(row.get("passed_by_pipe") or "")
                key = _row_key(bus_number, frm, to)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                out.append({
                    "bus_number": bus_number,
                    "bus_number_ar": bus_ar,
                    "from": frm,
                    "to": to,
                    "stops": stops,
                    "_source": "routes",
                    "_norm_to": normalize_arabic_text(to),
                    "_norm_from": normalize_arabic_text(frm),
                    "_norm_stops": [normalize_arabic_text(s) for s in stops],
                })

    if stops_path.exists():
        with open(stops_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bus_number = (row.get("bus_number") or "").strip()
                stops = _maybe_parse_list(row.get("stations") or row.get("full_stops") or "")
                if not stops:
                    continue
                # The 'to' for these rows is implicitly the last stop;
                # 'from' is the first.
                frm = stops[0] if stops else ""
                to  = stops[-1] if stops else ""
                # Normalize the bus number
                bus_norm = bus_number.translate(_AR_TO_LATIN)
                key = _row_key(bus_norm, frm, to)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                out.append({
                    "bus_number": bus_norm,
                    "bus_number_ar": bus_number,
                    "from": frm,
                    "to": to,
                    "stops": stops,
                    "_source": "stops",
                    "_norm_to": normalize_arabic_text(to),
                    "_norm_from": normalize_arabic_text(frm),
                    "_norm_stops": [normalize_arabic_text(s) for s in stops],
                })

    _BUS_DATA_CACHE = out
    print(f"[BUS] loaded {len(out)} routes (routes={sum(1 for r in out if r['_source']=='routes')}, "
          f"stops={sum(1 for r in out if r['_source']=='stops')})")
    return out


def _build_destination_index(routes: list) -> list:
    """Build a list of unique known destinations (for fuzzy fallback)."""
    global _DESTINATION_INDEX_CACHE
    if _DESTINATION_INDEX_CACHE is not None:
        return _DESTINATION_INDEX_CACHE
    s = set()
    for r in routes:
        if r["_norm_to"]:
            s.add(r["_norm_to"])
        if r["_norm_from"]:
            s.add(r["_norm_from"])
        for st in r["_norm_stops"]:
            if st:
                s.add(st)
    _DESTINATION_INDEX_CACHE = sorted(s)
    return _DESTINATION_INDEX_CACHE


# ---------------------------------------------------------------------------
# Route search
# ---------------------------------------------------------------------------
def _destination_match_score(query_norm: str, route: dict) -> float:
    """0.0 if no match, otherwise higher = better."""
    if not query_norm:
        return 0.0

    # Accept both whole-string and tokenized matching against several fields.
    q_tokens = set(query_norm.split())

    score = 0.0

    # Exact final-destination match is the strongest signal.
    if route["_norm_to"] == query_norm:
        score = max(score, 1.0)
    if query_norm in route["_norm_to"]:
        score = max(score, 0.85)
    if any(tok in route["_norm_to"] for tok in q_tokens if len(tok) >= 3):
        score = max(score, 0.75)

    # Stop-list match — bus passes through the destination. Require both
    # sides of any substring match to be at least 3 chars so single-letter
    # stops like "ز" don't accidentally satisfy random queries.
    for st in route["_norm_stops"]:
        if not st or len(st) < 3:
            continue
        if st == query_norm:
            score = max(score, 0.9)
        elif len(query_norm) >= 3 and (query_norm in st or st in query_norm):
            score = max(score, 0.7)
        elif any(tok in st for tok in q_tokens if len(tok) >= 3):
            score = max(score, 0.55)

    # Origin-match (less useful but still relevant).
    if (route["_norm_from"]
            and len(query_norm) >= 3
            and query_norm in route["_norm_from"]):
        score = max(score, 0.5)

    return score


def find_routes_to_destination(destination: str, routes: list = None,
                               limit: int = 12, origin: str = "") -> list:
    """
    Returns routes that serve `destination` (and `origin` if given), sorted
    best-match first. When origin is provided, only routes that score
    positively for BOTH origin and destination are returned. If that yields
    nothing, the function falls back to destination-only matching.
    """
    if not destination:
        return []
    routes = routes if routes is not None else load_bus_data()
    q_d = normalize_arabic_text(destination)
    q_o = normalize_arabic_text(origin) if origin else ""

    scored = []
    for r in routes:
        ds = _destination_match_score(q_d, r)
        if ds <= 0:
            continue
        if q_o:
            os_ = _destination_match_score(q_o, r)
            if os_ <= 0:
                continue
            combined = 0.55 * ds + 0.45 * os_
        else:
            os_ = 0.0
            combined = ds
        scored.append((combined, ds, os_, r))

    if q_o and not scored:
        # Nothing serves both — caller can fall back to a generic transport
        # watch. We DON'T silently widen to destination-only so the caller
        # can surface the real "no direct route" message.
        return []

    scored.sort(key=lambda x: (-x[0], x[3]["bus_number"]))

    out = []
    seen = set()
    for s, ds, os_, r in scored:
        bn = r["bus_number"]
        if bn in seen:
            continue
        seen.add(bn)
        out.append({
            "bus_number": bn,
            "from": r["from"],
            "to": r["to"],
            "stops": r["stops"],
            "score": s,
            "destination_score": ds,
            "origin_score": os_,
        })
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# Speech formatting
# ---------------------------------------------------------------------------
def format_route_answer(destination: str, routes: list, origin: str = "") -> str:
    """Egyptian-Arabic spoken sentence describing what we found."""
    if not destination:
        return "ما عرفتش الوجهة. قوليلي بتروحي فين."

    if not routes:
        if origin:
            return (
                f"للأسف مش لاقية أتوبيس واضح من {origin} لـ {destination} في الداتا اللي عندي."
            )
        return f"ما لقيتش أتوبيس بيروح {destination} في البيانات اللي عندي."

    nums = [r["bus_number"] for r in routes[:MAX_ROUTES_TO_SPEAK] if r["bus_number"]]
    if not nums:
        return f"لقيت خطوط بتعدي على {destination}، بس الأرقام مش واضحة."

    prefix = f"من {origin} لـ {destination}، " if origin else ""

    if len(nums) == 1:
        return prefix + (
            f"لقيت أتوبيس رقم {nums[0]} ممكن تركبيه. "
            "هاراقب الطريق ولما أشوفه هاقولك."
        )
    nums_str = "، ".join(nums)
    return prefix + (
        f"لقيت {len(nums)} اختيار: {nums_str}. "
        "هابدأ أراقب الأتوبيسات الجاية وأقولك لما أشوف أي واحد منهم."
    )


_NO_DIRECT_FALLBACK_HINT = (
    "الأفضل لما يعدي ميكروباص أو أتوبيس قريب، هاقولك إن في عربية جاية، "
    "وتشاوريله وتسأليه بيروح {destination} ولا لأ."
)


def _build_unclear_bus_message(destination: str = "") -> str:
    """Calm 'I see a bus but can't read the number' phrasing — destination-aware."""
    if destination:
        return (
            "في أتوبيس جاي، بس مش شايفة رقمه كويس. "
            f"ممكن توقفيه وتسأليه رايح {destination} ولا لأ؟"
        )
    return (
        "في أتوبيس جاي، بس مش شايفة رقمه كويس. "
        "ممكن توقفيه وتسأليه رايح المكان اللي عايزاه؟"
    )


def speak_unclear_bus_warning(destination: str = "") -> None:
    """
    Public helper — speaks the calm 'unclear bus number' warning.
    Caller is responsible for the cooldown so this isn't repeated every
    frame (`start_bus_watching` enforces a 10 s cooldown around it).
    """
    speak(_build_unclear_bus_message(destination))


# How long after a sighting we still consider the state "fresh" when
# answering a status query like "في أتوبيس ولا لسه؟".
_STATE_FRESHNESS_SECONDS = 8.0


def _build_status_response(state: dict, destination: str = "") -> str:
    """
    Compose an Arabic answer to "في أتوبيس ولا لسه؟" based on the latest
    state recorded by the watch loop. Four cases:

      1) A bus number is in view (within freshness window):
         "فيه أتوبيس جاي، رقمه N."
      2) A bus is visible but its number was readable AND didn't match:
         "في أتوبيس جاي، بس مش هو اللي رايح <destination>."
      3) A bus is visible but its number isn't readable:
         "في أتوبيس جاي، بس مش شايفة رقمه كويس. ممكن تشاورله ..."
      4) No bus visible right now:
         "لسه مش شايفة أتوبيس واضح. أول ما يجي هاقولك."
    """
    now = time.time()
    seen_at  = state.get("last_seen_at", 0.0)
    match    = state.get("last_matching_number")
    match_at = state.get("last_match_at", 0.0)
    detected = state.get("last_detected_number")
    ocr_at   = state.get("last_ocr_at", 0.0)

    fresh = (now - seen_at) <= _STATE_FRESHNESS_SECONDS
    fresh_ocr = (now - ocr_at) <= _STATE_FRESHNESS_SECONDS
    fresh_match = (now - match_at) <= _STATE_FRESHNESS_SECONDS

    # 1) Matching bus — use the same short phrasing as the live announcement.
    if match and fresh_match:
        return f"فيه أتوبيس جاي، رقمه {match}."

    if fresh:
        # 2) Bus visible, number readable, no match
        if detected and fresh_ocr and not match:
            if destination:
                return f"في أتوبيس جاي، بس مش هو اللي رايح {destination}."
            return "في أتوبيس جاي، بس مش هو اللي عايزاه."

        # 3) Bus visible, number unclear
        return _build_unclear_bus_message(destination)

    # 4) No bus
    return "لسه مش شايفة أتوبيس واضح. أول ما يجي هاقولك."


# ---------------------------------------------------------------------------
# Camera + bus detection helpers
# ---------------------------------------------------------------------------
_BUS_MODEL = None  # ultralytics YOLO model, lazily loaded


# COCO classes we treat as "public transport" candidates:
#   2 = car, 3 = motorcycle, 5 = bus, 7 = truck (microbus / van often classed here)
#  67 = cell phone — included in BOTH bus and transport detection so the
#       system works when a phone screen is held up to the camera showing a
#       photo of a bus. Crucial for testing without being on the actual
#       street: YOLO flags the phone, Gemini Vision then reads any route
#       number off the photo (or returns empty, which is handled silently).
_BUS_COCO_CLASSES = [5, 67]
_TRANSPORT_COCO_CLASSES = [2, 3, 5, 7, 67]


def _detect_classes_in_frame(frame, conf: float, classes: list):
    """Shared helper: returns list of (x1,y1,x2,y2,conf,class) or [None] on YOLO miss."""
    global _BUS_MODEL
    try:
        from ultralytics import YOLO  # noqa: WPS433
        if _BUS_MODEL is None:
            _BUS_MODEL = YOLO("yolov8n.pt")
        results = _BUS_MODEL.predict(
            source=frame, conf=conf, classes=classes, verbose=False, save=False,
        )
        out = []
        if results and results[0].boxes is not None:
            for box, cf, cls in zip(
                results[0].boxes.xyxy,
                results[0].boxes.conf,
                results[0].boxes.cls,
            ):
                x1, y1, x2, y2 = map(int, box)
                out.append((x1, y1, x2, y2, float(cf), int(cls)))
        return out
    except Exception as e:
        print(f"[BUS] YOLO unavailable, falling back to whole-frame OCR ({e})")
        return [None]


def detect_bus_in_frame(frame, conf: float = 0.55):
    """Bus-only detection (COCO class 5). Returns boxes or [None] sentinel.
    Confidence is bumped to 0.55 so noise (chairs, backpacks, hands at a
    distance) no longer trips the bus-coming flow."""
    return _detect_classes_in_frame(frame, conf, _BUS_COCO_CLASSES)


def detect_transport_in_frame(frame, conf: float = 0.4):
    """
    Generic public-transport detection: bus + truck + car + motorcycle.
    Used for the no-direct-route fallback so we can still alert the user
    that *some* vehicle is approaching, without claiming it's the right one.
    """
    return _detect_classes_in_frame(frame, conf, _TRANSPORT_COCO_CLASSES)


# --------------------------------------------------------------------------- #
#  Bus-number OCR — Gemini 2.5 Flash with a narrow prompt.
#
#  Why Gemini Vision instead of Ollama GLM-Vision (the previous default):
#    - The image is small, often blurred, and contains exactly one piece of
#      information we want (the route number). Gemini 2.5 Flash gives us
#      cleaner digit-only answers and handles motion blur much better.
#    - It naturally handles the test case where the "bus" the system is
#      looking at is actually a photo on a phone screen — the model just
#      describes what it sees, no extra logic needed.
#  Falls back to the existing GLM-Vision path if Gemini is unavailable.
# --------------------------------------------------------------------------- #

_BUS_GEMINI_CLIENT = None
_BUS_VISION_MODEL = "gemini-2.5-flash"

# Cool-down state machine (same pattern as ASR/TTS): after a transient
# Gemini Vision failure we skip the API for an exponentially-growing
# window, then transparently retry. A single success clears the counter.
# Replaces the old `_BUS_GEMINI_DISABLED = True` permanent kill-switch
# that locked OCR to the Ollama fallback for the whole session.
_BUS_NO_KEY = False
_BUS_FAIL_STREAK = 0
_BUS_NEXT_RETRY_AT = 0.0
_BUS_BASE_COOLDOWN = 15.0
_BUS_MAX_COOLDOWN = 300.0


def _read_bus_number_via_gemini(frame_or_crop) -> str:
    global _BUS_GEMINI_CLIENT, _BUS_NO_KEY
    global _BUS_FAIL_STREAK, _BUS_NEXT_RETRY_AT

    if _BUS_NO_KEY:
        return ""
    if time.time() < _BUS_NEXT_RETRY_AT:
        return ""

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        _BUS_NO_KEY = True
        return ""

    try:
        import cv2  # noqa: WPS433
        from google import genai  # noqa: WPS433

        # JPEG-encode at quality 90 — small enough for fast upload, good
        # enough for digit OCR.
        ok, jpg = cv2.imencode(".jpg", frame_or_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return ""

        if _BUS_GEMINI_CLIENT is None:
            _BUS_GEMINI_CLIENT = genai.Client(api_key=api_key)

        # Prompt rewritten to focus the model on the two-source case
        # (real bus / phone-screen photo of a bus) and to forbid any
        # narrative output around the digits.
        prompt = (
            "You will be shown a photo containing a public bus. The photo "
            "may be a real bus on a street, OR a phone screen displaying "
            "an image of a bus — both are valid. Read the painted route "
            "number on the bus and respond with ONLY those digits, no "
            "other words, no Arabic, no punctuation. If you cannot see a "
            "route number clearly, respond with an empty string. "
            "Examples of valid responses: '1100', '357', '4'."
        )
        resp = _BUS_GEMINI_CLIENT.models.generate_content(
            model=_BUS_VISION_MODEL,
            contents=[{
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {
                        "mime_type": "image/jpeg",
                        "data": jpg.tobytes(),
                    }},
                ],
            }],
        )
        parts = (resp.candidates[0].content.parts or []) if resp.candidates else []
        text = "".join((p.text or "") for p in parts if hasattr(p, "text")).strip()
        # Success — clear the cool-down so the next call can retry Gemini.
        if _BUS_FAIL_STREAK > 0:
            print("[BUS] Gemini Vision recovered — cool-down cleared.")
        _BUS_FAIL_STREAK = 0
        _BUS_NEXT_RETRY_AT = 0.0
        return text
    except Exception as e:
        _BUS_FAIL_STREAK += 1
        cool = min(
            _BUS_BASE_COOLDOWN * (2 ** (_BUS_FAIL_STREAK - 1)),
            _BUS_MAX_COOLDOWN,
        )
        _BUS_NEXT_RETRY_AT = time.time() + cool
        print(
            f"[BUS] Gemini Vision failed (streak {_BUS_FAIL_STREAK}, "
            f"{type(e).__name__}: {str(e)[:120]}) — "
            f"falling back to Ollama for the next {cool:.0f} s."
        )
        return ""


def read_bus_number_from_frame(frame_or_crop) -> str:
    """
    OCR helper. Tries Gemini 2.5 Flash first (best for noisy/angled bus
    numbers and works on phone-screen test images), falls back to Ollama
    GLM-Vision if Gemini is unavailable or offline.

    Returns the raw model text. Caller should pass through
    normalize_bus_number() to extract digits.
    """
    text = _read_bus_number_via_gemini(frame_or_crop)
    if text:
        return text

    # Offline / Gemini disabled — use the existing local OCR backbone.
    try:
        from llamavisionn import glm_ocr_only  # noqa: WPS433
        return glm_ocr_only(frame_or_crop) or ""
    except Exception as e:
        print(f"[BUS] OCR fallback also failed: {type(e).__name__}: {e}")
        return ""


def normalize_bus_number(text: str) -> str:
    """
    Squeeze `text` down to a digit-only string, mapping Arabic-Indic digits
    to Latin first. Returns "" if there are no digits.
    """
    if not text:
        return ""
    t = text.translate(_AR_TO_LATIN)
    digits = re.findall(r"\d+", t)
    if not digits:
        return ""
    # Take the longest digit run (most likely the bus number).
    return max(digits, key=len)


def match_bus_number(detected_number: str, expected_numbers: list) -> str:
    """
    Returns the matching expected number (verbatim) or "".
    Comparison is digit-only on both sides so '١٠٠١' == '1001' == ' 1001 '.
    """
    if not detected_number or not expected_numbers:
        return ""
    d = normalize_bus_number(detected_number)
    if not d:
        return ""
    for exp in expected_numbers:
        e = normalize_bus_number(str(exp))
        if not e:
            continue
        if d == e:
            return str(exp)
        # Tolerate one extra ASR/OCR digit in either direction.
        if e in d or d in e:
            return str(exp)
    return ""


# ---------------------------------------------------------------------------
# Bus watching loop
# ---------------------------------------------------------------------------
def _open_camera(cam_index: int = 0):
    """Same convention as menu mode — full-res preview + OCR."""
    import cv2  # noqa: WPS433
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def _bus_command_listener(stop_event: threading.Event, state: dict):
    """Background listener — sets state['exit_now'] on a stop phrase."""
    tts_busy: threading.Event = state["tts_busy"]
    try:
        while not stop_event.is_set():
            if tts_busy.is_set():
                time.sleep(0.1)
                continue
            # In-session listener — voiceprint already enrolled by wake word.
            text = listen_once(duration=VOICE_POLL_SECONDS,
                               skip_speaker_check=True)
            if not text:
                continue
            # ALWAYS log what was heard so the user can see WHY a stop
            # phrase didn't fire. If you say «اقفلي» and the line below
            # shows e.g. «اغفلي» or «اقفل لي» that tells us what ASR
            # transcribed the command as.
            print(f"[BUS heard]: {text!r}")
            if heard_stop_phrase(text):
                print(f"[BUS] stop command detected: {text!r}")
                state["exit_now"] = True
                stop_event.set()
                return
    except Exception as e:
        import traceback
        print(f"[BUS] listener crashed: {type(e).__name__}: {e}")
        traceback.print_exc()
        stop_event.set()


def _crop(frame, bbox, margin: float = CROP_MARGIN_RATIO):
    """
    Crop the frame to `bbox` plus a percentage margin so text near the
    edge of a phone screen (or the side of a real bus) isn't clipped.
    `margin=0.15` expands the bbox by 15% in every direction.
    """
    if bbox is None:
        return frame
    x1, y1, x2, y2 = bbox[:4]
    h, w = frame.shape[:2]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = int(bw * margin)
    my = int(bh * margin)
    x1 = max(0, x1 - mx); y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx); y2 = min(h, y2 + my)
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


def _enhance_for_screen_ocr(crop_bgr):
    """
    Light contrast + sharpen pass for OCR on phone screens. Returns the
    enhanced BGR array. The original colour image is preserved — we only
    normalize lighting differences between glossy / glare-prone screens.
    """
    try:
        import cv2  # noqa: WPS433
        # CLAHE on L channel pulls dim screen content up without blowing
        # out highlights.
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        # Mild unsharp mask for the painted-digit edges.
        blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.4)
        sharp = cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)
        return sharp
    except Exception:
        return crop_bgr


def _grayscale_equalize(crop_bgr):
    """Last-resort: convert to grayscale and histogram-equalize. Useful for
    very low-contrast phone screens where the colour version of OCR fails."""
    try:
        import cv2  # noqa: WPS433
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    except Exception:
        return crop_bgr


_WATCH_WINDOW = "Smart Vision - Bus Watch"


def _draw_ascii_hud(disp, hud_line: str):
    """OpenCV's default font can't render Arabic — use ASCII only on the HUD.
    Arabic narration goes through TTS instead."""
    import cv2  # noqa: WPS433
    h, w = disp.shape[:2]
    cv2.rectangle(disp, (0, 0), (w, 40), (15, 15, 25), -1)
    cv2.rectangle(disp, (0, 38), (w, 40), (139, 92, 246), -1)
    cv2.putText(disp, hud_line, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)


def start_bus_watching(expected_bus_numbers: list, destination: str,
                       routes: list = None, cam_index: int = 0,
                       show_window: bool = True,
                       max_seconds: float = WATCH_TIMEOUT_SECONDS):
    """
    Open the camera, watch for buses, OCR the number, announce when one of
    `expected_bus_numbers` is recognized.

    Loop ends on:
      • any stop phrase  (اقفل/اقفلي/اقفلى/اطلع/اطلعي/خلاص/وقف/وقفي/خروج/اخرج)
      • Q / ESC keyboard
      • watch timeout

    The voice listener is a CLOSURE that shares state with this loop, so
    asking "في أتوبيس ولا لسه؟" returns an answer derived from the latest
    detection / OCR / match results.
    """
    import cv2  # noqa: WPS433

    cap = _open_camera(cam_index)
    if not cap.isOpened():
        speak("الكاميرا مش شغالة.")
        return

    stop_event = threading.Event()
    tts_busy = threading.Event()

    # State shared between the camera loop (writer) and the voice listener
    # (reader, status queries). All writes happen on the main thread.
    state = {
        "exit_now": False,
        "tts_busy": tts_busy,
        # Bus presence + OCR / match snapshot for status queries.
        "last_bus_present":     False,
        "last_seen_at":         0.0,
        "last_detected_number": None,
        "last_ocr_confident":   False,
        "last_ocr_at":          0.0,
        "last_matching_number": None,
        "last_match_at":        0.0,
    }

    def _say(text: str):
        tts_busy.set()
        try:
            speak(text)
        finally:
            time.sleep(0.15)
            tts_busy.clear()

    def _listener():
        """Continuous voice listener — handles stop and status queries."""
        try:
            while not stop_event.is_set():
                if tts_busy.is_set():
                    time.sleep(0.1)
                    continue
                # In-session listener — voiceprint already enrolled by wake word.
                text = listen_once(duration=VOICE_POLL_SECONDS,
                                   skip_speaker_check=True)
                if not text:
                    continue
                print(f"[BUS] voice heard: {text!r}")
                if heard_stop_phrase(text):
                    print("[BUS] stop command detected")
                    state["exit_now"] = True
                    stop_event.set()
                    return
                if heard_bus_status_query(text):
                    print("[BUS] status query detected")
                    _say(_build_status_response(state, destination))
        except Exception as e:
            import traceback
            print(f"[BUS] listener crashed: {type(e).__name__}: {e}")
            traceback.print_exc()
            stop_event.set()

    listener = threading.Thread(target=_listener, daemon=True)
    listener.start()

    _say(
        "هابدأ أراقب الأتوبيسات. لو شفت أتوبيس مناسب هاقولك. "
        "تقدري تسأليني في أي وقت 'في أتوبيس ولا لسه'. قولي اقفلي لما تخلصي."
    )

    last_ocr_at = 0.0
    last_announced = ""
    announced_unclear_at = 0.0
    started = time.time()

    if show_window:
        try:
            cv2.namedWindow(_WATCH_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(_WATCH_WINDOW, 1280, 720)
        except Exception:
            pass

    # Async OCR plumbing: Gemini Vision can take 2-4 s per call. If we run it
    # on the main loop the camera freezes for the duration of the API
    # round-trip. We spawn a one-shot daemon thread per OCR, the main loop
    # just polls `state["ocr_result"]` and consumes it when ready.
    state["ocr_in_flight"] = False
    state["ocr_result"] = None    # set to (raw, digits) by the worker

    def _spawn_ocr(crop_snapshot):
        state["ocr_in_flight"] = True

        def _worker():
            try:
                import cv2 as _cv2  # noqa: WPS433

                # 1. Save the captured crop to disk so the user can SEE
                # exactly what we're sending to Gemini. Folder is created
                # on first use; filename includes a millisecond stamp so
                # the user can pair logs with images.
                cap_dir = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "bus_captures",
                )
                os.makedirs(cap_dir, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                ms = int((time.time() * 1000) % 1000)
                cap_path = os.path.join(cap_dir, f"bus_{stamp}_{ms:03d}.jpg")
                try:
                    _cv2.imwrite(cap_path, crop_snapshot,
                                 [int(_cv2.IMWRITE_JPEG_QUALITY), 90])
                    print(f"[BUS] captured frame -> {cap_path}")
                except Exception as ie:
                    print(f"[BUS] could not save capture: "
                          f"{type(ie).__name__}: {ie}")

                # 2. Attempt 1 — lightly enhanced colour crop (handles
                # glossy phone screens and dim bus paint).
                print("[BUS] sending crop to Gemini Vision (colour pass) ...")
                enhanced = _enhance_for_screen_ocr(crop_snapshot)
                raw_ = read_bus_number_from_frame(enhanced) or ""
                digits_ = normalize_bus_number(raw_)
                print(f"[BUS] Gemini returned: raw={raw_[:80]!r}  "
                      f"digits={digits_!r}")

                # 3. Attempt 2 — if colour pass came back empty, retry on
                # a grayscale-equalized version of the same crop.
                if not digits_:
                    print("[BUS] empty result -> retrying with grayscale "
                          "+ histogram equalisation ...")
                    gray = _grayscale_equalize(crop_snapshot)
                    raw2 = read_bus_number_from_frame(gray) or ""
                    digits2 = normalize_bus_number(raw2)
                    print(f"[BUS] grayscale retry returned: "
                          f"raw={raw2[:80]!r}  digits={digits2!r}")
                    if digits2:
                        raw_, digits_ = raw2, digits2
                state["ocr_result"] = (raw_, digits_)
            except Exception as ex:
                print(f"[BUS] async OCR error: {type(ex).__name__}: {ex}")
                state["ocr_result"] = ("", "")
            finally:
                state["ocr_in_flight"] = False

        threading.Thread(target=_worker, daemon=True).start()

    # Persistent state across frame-skip cycles. We hold onto the most
    # recent detections so the OpenCV preview keeps drawing boxes even on
    # frames where YOLO didn't run.
    cached_boxes: list = [None]
    frame_count = 0

    try:
        while not stop_event.is_set():
            if time.time() - started > max_seconds:
                _say("خلصت وقت المراقبة. لو لسه محتاجة، قولي يا نظارة تاني.")
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            frame_count += 1
            frame_h, frame_w = frame.shape[:2]
            frame_area = max(1, frame_w * frame_h)

            # 1) Detect buses — but only every Nth frame to keep the camera
            # responsive. On skipped frames we re-use `cached_boxes` so the
            # preview overlay stays continuous.
            #
            # Two class-aware filters per detection:
            #   (a) class-specific CONFIDENCE floor — buses pass at 0.55,
            #       but phones must clear 0.75 to count. Kills the
            #       false-positive class (books / dark rectangles / remotes
            #       that YOLO weakly calls "phone" at 0.55-0.70).
            #   (b) class-specific bbox AREA floor — buses must cover >=8%
            #       of frame, phones >=3% (a hand-held phone is naturally
            #       smaller than a real bus).
            if frame_count % YOLO_FRAME_SKIP == 0:
                # Pull raw detections at the lower of the two floors so we
                # can apply the per-class threshold ourselves below.
                detected = detect_bus_in_frame(frame, conf=YOLO_BUS_CONF)
                cached_boxes = []
                for b in detected:
                    if b is None:
                        continue
                    x1, y1, x2, y2, conf_, cls_ = b
                    # Per-class confidence threshold.
                    needed_conf = (
                        YOLO_PHONE_CONF if cls_ == 67 else YOLO_BUS_CONF
                    )
                    if conf_ < needed_conf:
                        continue
                    # Per-class bbox-area threshold.
                    bbox_area = max(0, (x2 - x1)) * max(0, (y2 - y1))
                    area_ratio = bbox_area / frame_area
                    min_ratio = (
                        MIN_PHONE_BBOX_AREA_RATIO
                        if cls_ == 67
                        else MIN_BUS_BBOX_AREA_RATIO
                    )
                    if area_ratio < min_ratio:
                        continue
                    cached_boxes.append(b)
                if not cached_boxes:
                    cached_boxes = [None]
            boxes = cached_boxes
            disp = frame.copy() if show_window else None

            now = time.time()
            saw_bbox = any(b is not None for b in boxes)
            if saw_bbox:
                state["last_bus_present"] = True
                state["last_seen_at"] = now
            else:
                # Age-out so "في أتوبيس ولا لسه؟" honestly answers "لسه".
                if (now - state.get("last_seen_at", 0)) > _STATE_FRESHNESS_SECONDS:
                    state["last_bus_present"] = False
                    state["last_detected_number"] = None
                    state["last_matching_number"] = None
                    state["last_ocr_confident"] = False

            # Draw boxes on every frame — cheap, keeps the preview crisp.
            # Phone detections are intentionally relabeled as "BUS" because
            # in this project a phone in front of the camera IS our stand-in
            # for a bus (it shows the bus image we want OCR'd). The whole
            # downstream flow already treats both classes identically.
            if disp is not None:
                for bbox in boxes:
                    if bbox is None:
                        continue
                    x1, y1, x2, y2, conf_, cls_ = bbox
                    cv2.rectangle(disp, (x1, y1), (x2, y2), (139, 92, 246), 2)
                    cv2.putText(disp, f"BUS {conf_:.2f}",
                                (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (139, 92, 246), 2)

            # 2) Spawn an OCR call ONLY when we have a fresh, sufficiently-
            # large bus detection AND the per-call throttle has elapsed
            # AND no other OCR is already running. This is the single most
            # important rule for the "stop being noisy" fix.
            primary_bbox = next((b for b in boxes if b is not None), None)
            should_ocr = (
                primary_bbox is not None
                and (now - last_ocr_at) >= OCR_THROTTLE_SECONDS
                and not state["ocr_in_flight"]
            )
            if should_ocr:
                last_ocr_at = now
                state["last_ocr_at"] = now
                # Phone-class detections are treated as buses by design —
                # the user holds a phone showing a bus, the phone IS the bus
                # for our purposes. Single uniform log line.
                print(f"[BUS] bus detected (conf={primary_bbox[4]:.2f}) "
                      f"-> Gemini OCR")
                _spawn_ocr(_crop(frame, primary_bbox).copy())

            # 3) Consume an OCR result if a background worker finished.
            result = state["ocr_result"]
            if result is not None:
                state["ocr_result"] = None
                raw, digits = result
                if digits:
                    state["last_detected_number"] = digits
                    state["last_ocr_confident"] = True
                    # Match status is still tracked for the "في أتوبيس ولا
                    # لسه؟" status query but no longer gates the spoken
                    # announcement — the user wants to hear every read
                    # number with the same short phrase.
                    matched = match_bus_number(digits, expected_bus_numbers)
                    state["last_matching_number"] = matched if matched else None
                    if matched:
                        state["last_match_at"] = now

                    # Announce every NEW detected number (de-dup against
                    # the most recently announced so we don't repeat the
                    # same one on every OCR cycle).
                    if digits != last_announced:
                        last_announced = digits
                        msg = f"فيه أتوبيس جاي، رقمه {digits}."
                        print(f"[BUS] OCR digits: {digits!r}  raw={raw[:80]!r}"
                              + (f"  (MATCH {matched})" if matched else ""))
                        print(f"[BUS] TTS: {msg}")
                        _say(msg)
                    else:
                        print(f"[BUS] OCR digits: {digits!r} (same as last — "
                              f"not repeating announcement)")
                else:
                    # Bus visible but OCR returned no digits. Stay silent —
                    # the user only wants to hear the number, not a
                    # generic "vehicle visible" alert.
                    state["last_ocr_confident"] = False
                    print(f"[BUS] big bus visible but OCR empty (raw={raw[:80]!r}) "
                          f"— staying silent")

            if disp is not None:
                # ASCII-only HUD (Arabic via TTS, never via OpenCV).
                # Top line shows the watch status, bottom line shows the
                # last digits Gemini read — so the user can see, live,
                # that the capture -> OCR -> number pipeline is firing.
                _draw_ascii_hud(disp, "Watching for buses... (say 'iqfili' to exit)")
                last_digits = state.get("last_detected_number") or ""
                last_match  = state.get("last_matching_number") or ""
                if last_digits:
                    badge = (f"Last read: {last_digits}"
                             + (f"  (MATCH {last_match})" if last_match else ""))
                    h, w = disp.shape[:2]
                    cv2.rectangle(disp, (0, h - 38), (w, h), (15, 15, 25), -1)
                    cv2.putText(disp, badge, (15, h - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (220, 240, 255), 2)
                if state.get("ocr_in_flight"):
                    h, w = disp.shape[:2]
                    cv2.putText(disp, "Reading number ...",
                                (w - 280, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (34, 211, 238), 2)
                cv2.imshow(_WATCH_WINDOW, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("[BUS] keyboard exit during bus watch")
                    state["exit_now"] = True
                    stop_event.set()
                    break
            else:
                time.sleep(0.05)
    finally:
        stop_event.set()
        print("[BUS] releasing camera")
        listener.join(timeout=3.0)
        cap.release()
        try:
            cv2.destroyWindow(_WATCH_WINDOW)
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # flush queued window events on Windows
        except Exception:
            pass
        print("[BUS] exited bus mode")


def start_transport_watching(destination: str, cam_index: int = 0,
                             show_window: bool = True,
                             max_seconds: float = WATCH_TIMEOUT_SECONDS):
    """
    Generic-transport fallback when no specific bus number matches.
    Detects any large vehicle (bus / truck / car / motorcycle via YOLO COCO)
    and asks the user to flag it down + ask the driver if it's going to
    `destination`. Stays calm — at most one alert every 10 s.

    The user can also press SPACE / say "شوف" to force a manual capture.
    """
    import cv2  # noqa: WPS433

    cap = _open_camera(cam_index)
    if not cap.isOpened():
        speak("الكاميرا مش شغالة.")
        return

    stop_event = threading.Event()
    tts_busy = threading.Event()
    state = {"exit_now": False, "tts_busy": tts_busy, "force_check": False}

    def _say(text: str):
        tts_busy.set()
        try:
            speak(text)
        finally:
            time.sleep(0.15)
            tts_busy.clear()

    def _listener():
        try:
            while not stop_event.is_set():
                if tts_busy.is_set():
                    time.sleep(0.1)
                    continue
                # In-session listener — skip voiceprint per-utterance check.
                t = listen_once(duration=VOICE_POLL_SECONDS,
                                skip_speaker_check=True)
                if not t:
                    continue
                if heard_stop_phrase(t):
                    print(f"[BUS] stop command detected: {t!r}")
                    state["exit_now"] = True
                    stop_event.set()
                    return
                if "شوف" in t or "شوفي" in t or "بصي" in t:
                    state["force_check"] = True
        except Exception as e:
            import traceback
            print(f"[BUS] transport listener crashed: {e}")
            traceback.print_exc()
            stop_event.set()

    listener = threading.Thread(target=_listener, daemon=True)
    listener.start()

    _say(_NO_DIRECT_FALLBACK_HINT.format(destination=destination))

    last_alert_at = 0.0
    last_ocr_at = 0.0
    last_quiet_at = time.time()
    last_announced_number = ""
    started = time.time()

    # Async OCR plumbing (same pattern as start_bus_watching).
    state["ocr_in_flight"] = False
    state["ocr_result"] = None

    def _spawn_ocr_transport(crop_snapshot):
        state["ocr_in_flight"] = True

        def _worker():
            try:
                raw_ = read_bus_number_from_frame(crop_snapshot) or ""
                digits_ = normalize_bus_number(raw_)
                state["ocr_result"] = (raw_, digits_)
            except Exception as ex:
                print(f"[BUS] transport async OCR error: {type(ex).__name__}: {ex}")
                state["ocr_result"] = ("", "")
            finally:
                state["ocr_in_flight"] = False

        threading.Thread(target=_worker, daemon=True).start()

    if show_window:
        try:
            cv2.namedWindow(_WATCH_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(_WATCH_WINDOW, 1280, 720)
        except Exception:
            pass

    try:
        while not stop_event.is_set():
            if time.time() - started > max_seconds:
                _say("خلصت وقت المراقبة. لو لسه محتاجة، قولي يا نظارة تاني.")
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            boxes = detect_transport_in_frame(frame, conf=0.45)
            disp = frame.copy() if show_window else None

            saw_real_bbox = any(b is not None for b in boxes)

            now = time.time()
            cooldown_ok = (now - last_alert_at) > 10.0  # ≥10s cooldown
            user_forced = state["force_check"]

            # Spawn an async OCR pass when we have a fresh detection (or the
            # user forced it via SPACE / "شوف"). No blocking — the camera
            # keeps running while Gemini works in the background.
            should_spawn_ocr = (
                (saw_real_bbox or user_forced)
                and (now - last_ocr_at) >= OCR_THROTTLE_SECONDS
                and not state["ocr_in_flight"]
            )
            if should_spawn_ocr:
                state["force_check"] = False
                last_ocr_at = now
                best_box = next((b for b in boxes if b is not None), None)
                snapshot = (
                    _crop(frame, best_box).copy()
                    if best_box is not None
                    else frame.copy()
                )
                _spawn_ocr_transport(snapshot)

            # Consume any OCR result that finished since the last iteration.
            ocr_announcement = ""
            result = state["ocr_result"]
            if result is not None:
                state["ocr_result"] = None
                raw, digits = result
                if digits and digits != last_announced_number:
                    last_announced_number = digits
                    ocr_announcement = (
                        f"في عربية مواصلات رقمها {digits}، "
                        f"ممكن تشاوري وتسأليها رايحة {destination}؟"
                    )
                    print(f"[BUS] transport OCR digits: {digits!r}  raw={raw[:80]!r}")
                elif not digits:
                    # NEW: explicitly log when YOLO detected a vehicle / phone
                    # but Gemini Vision could not read a route number.
                    print(
                        f"[BUS] transport: vehicle visible but OCR returned "
                        f"no digits.  raw={raw[:80]!r}"
                    )

            if ocr_announcement and cooldown_ok:
                last_alert_at = now
                _say(ocr_announcement)
            elif (saw_real_bbox or user_forced) and cooldown_ok:
                last_alert_at = now
                _say(f"في عربية مواصلات جاية، ممكن تشاوري وتسأليها رايحة {destination}؟")
            elif (not saw_real_bbox and (now - last_quiet_at) > 30.0):
                # Very rarely (every 30 s of no detection), reassure the user
                # softly. Do NOT spam.
                last_quiet_at = now
                _say("مش شايفة مواصلات واضحة دلوقتي.")

            if disp is not None:
                for b in boxes:
                    if b is None:
                        continue
                    x1, y1, x2, y2 = b[:4]
                    cv2.rectangle(disp, (x1, y1), (x2, y2), (96, 165, 250), 2)
                    cv2.putText(disp, f"VEH {b[4]:.2f}",
                                (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (96, 165, 250), 2)
                _draw_ascii_hud(disp, "Watching for transport... (SPACE/shoof = check, Q = exit)")
                cv2.imshow(_WATCH_WINDOW, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("[BUS] keyboard exit during transport watch")
                    state["exit_now"] = True
                    stop_event.set()
                    break
                if key == 32:  # SPACE
                    state["force_check"] = True
            else:
                time.sleep(0.05)
    finally:
        stop_event.set()
        listener.join(timeout=3.0)
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[BUS] exiting bus mode")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _ask_loop(prompt: str, max_tries: int = 3, allow_pair: bool = False):
    """
    Speak `prompt`, then listen for an answer. If `allow_pair` is True we
    also try to extract (origin, destination) — useful if the user
    volunteers both at once after a single prompt.
    Returns either a string (single answer) or a (origin, destination)
    tuple when allow_pair=True. Either component can be "".
    """
    speak(prompt)
    time.sleep(0.15)
    for _ in range(max_tries):
        # Asking the user a question inside an active session — wake word
        # already authenticated them; per-utterance voiceprint check would
        # only false-reject short answers.
        text = listen_once(duration=4.5, skip_speaker_check=True)
        if not text:
            continue
        if heard_stop_phrase(text):
            return ("", "") if allow_pair else ""
        if allow_pair:
            o, d = extract_origin_destination(text)
            if o or d:
                return (o, d)
        else:
            single = extract_destination(text) or _post_clean_place(normalize_arabic_text(text))
            if single and len(single) >= MIN_DEST_LEN:
                return single
        speak("مفهمتش، قوليلي تاني.")
        time.sleep(0.15)
    return ("", "") if allow_pair else ""


def run_bus_guidance_mode(initial_query: str = None, cam_index: int = 0,
                          show_window: bool = True):
    """
    Entry point called by new_pipeline. `initial_query` is the original
    wake-word utterance (e.g. "يا نظارة عايزة أروح العباسية"). We try to
    pull origin + destination out of it; whichever side is missing we ask
    the user about explicitly.
    """
    print(f"[BUS] entering bus mode (initial_query={initial_query!r})")
    speak("تمام، فتحت وضع المواصلات.")
    time.sleep(0.15)

    origin, destination = "", ""
    if initial_query:
        origin, destination = extract_origin_destination(initial_query)

    # Ask for whatever is missing.
    if not destination:
        # If the user might give both at once when asked, accept that too.
        ans = _ask_loop("عايزة تروحي فين؟", allow_pair=True)
        if isinstance(ans, tuple):
            o2, d2 = ans
            destination = d2 or destination
            if o2 and not origin:
                origin = o2
        elif isinstance(ans, str) and ans:
            destination = ans

    if not destination:
        speak("ما قدرتش أعرف الوجهة. قولي يا نظارة لما تكوني جاهزة.")
        speak("قفلت وضع المواصلات.")
        return

    if not origin:
        origin = _ask_loop("انتي واقفة فين دلوقتي؟", allow_pair=False)
        # Origin is optional — if user can't / won't provide it, proceed
        # without origin filtering.

    print(f"[BUS] origin={origin!r}  destination={destination!r}")

    routes = load_bus_data()
    matches = find_routes_to_destination(destination, routes=routes,
                                         origin=origin)
    print(f"[BUS] matched {len(matches)} routes "
          f"(origin={origin!r}, dest={destination!r})")

    if matches:
        speak(format_route_answer(destination, matches, origin=origin))
        time.sleep(0.15)
        expected_numbers = [m["bus_number"] for m in matches if m.get("bus_number")]
        try:
            start_bus_watching(
                expected_numbers, destination, routes=matches,
                cam_index=cam_index, show_window=show_window,
            )
        finally:
            time.sleep(0.2)
            speak("تمام، خرجت من وضع المواصلات.")
            print("[MAIN] returned from bus mode")
        return

    # No direct route — speak the apology + suggestion, then enter the
    # generic transport-watch fallback so the user can still flag down a
    # passing vehicle and ask the driver.
    speak(format_route_answer(destination, matches, origin=origin))
    time.sleep(0.15)

    try:
        start_transport_watching(
            destination, cam_index=cam_index, show_window=show_window,
        )
    finally:
        time.sleep(0.2)
        speak("تمام، خرجت من وضع المواصلات.")
        print("[MAIN] returned from bus mode")
