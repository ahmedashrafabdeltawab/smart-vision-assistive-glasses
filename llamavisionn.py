"""
Menu mode — session.

Captures a single sharp frame of a menu, runs OCR (GLM-Vision via Ollama),
parses items into a small structured cache and then answers follow-up
questions ("ايه ارخص حاجة؟", "الشاي بكام؟", "ايه المشروبات؟", ...) from
that cache without re-running OCR each time. Refresh on demand. Exit only
on stop phrase ("اقفل").
"""

import re
import threading
import time

# Heavy deps (cv2, ollama, deep_translator) are imported lazily inside the
# functions that need them so importing this module at startup stays fast.
from gemini_tts import speak_arabic as speak
from spe_recognition import (
    listen_once,
    heard_stop_phrase,
    heard_refresh_menu_phrase,
    heard_capture_phrase,
)


# ----------------------------
# Config
# ----------------------------
GLM_VISION_MODEL = "glm-ocr"  # change to your installed Ollama vision model
JPEG_QUALITY = 70
MAX_SPOKEN_CHARS = 900

WARMUP_FRAMES = 6
SAMPLE_FRAMES = 6
MAX_SECONDS = 12

QUERY_LISTEN_SECONDS = 4.0


# ----------------------------
# OCR (GLM Vision via Ollama)
# ----------------------------
# Disclaimer phrases that some vision models return when they're uncertain.
# We treat any of these in the response as "no usable OCR" so we don't
# read the apology back to the user as if it were the menu.
_OCR_DISCLAIMER_PATTERNS = (
    "no_text",
    "i cannot",
    "i can't",
    "i'm unable",
    "unable to",
    "no text",
    "no visible",
    "no menu",
    "cannot see",
    "can't see",
    "don't see",
    "do not see",
    "not able to",
    "sorry",
    "غير قادر",
    "لا أستطيع",
    "لا يمكنني",
    "لا يوجد",
)


def _looks_like_disclaimer(text: str) -> bool:
    """True if the OCR output is likely the model apologising rather than text."""
    t = (text or "").strip().lower()
    if not t:
        return True
    if len(t) < 25 and any(p in t for p in _OCR_DISCLAIMER_PATTERNS):
        return True
    # Long disclaimers (rare): only flag if more than half the text is one of them.
    if any(p in t for p in _OCR_DISCLAIMER_PATTERNS) and len(t) < 80:
        return True
    return False


def glm_ocr_only(frame_bgr) -> str:
    import cv2  # noqa: WPS433
    import ollama  # noqa: WPS433

    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        print("[MENU] OCR error: jpeg encode failed")
        return ""

    img_bytes = buf.tobytes()

    # More directive prompt: tell the model exactly what we want, in what
    # format, in what language, and how to behave when it can't read.
    prompt = (
        "You are an OCR engine for a restaurant / cafe menu.\n"
        "Read the image and output every visible menu line, one per line.\n"
        "If a line has a price, format it strictly as: NAME - PRICE\n"
        "Keep Arabic in Arabic. Keep English in English. Do NOT translate.\n"
        "Do NOT add commentary, headers, or explanations.\n"
        "If the image contains no readable menu text, output exactly: NO_TEXT"
    )

    print(f"[MENU] OCR started (model={GLM_VISION_MODEL!r}, image={len(img_bytes)} bytes)")
    try:
        resp = ollama.chat(
            model=GLM_VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [img_bytes]}],
        )
    except Exception as e:
        print(f"[MENU] OCR call failed: {type(e).__name__}: {e}")
        return ""

    raw = ((resp.get("message") or {}).get("content") or "").strip()
    # Truncate the print so the terminal stays readable.
    preview = raw if len(raw) <= 400 else raw[:400] + "...[truncated]"
    print(f"[MENU OCR RAW] {preview!r}")

    if _looks_like_disclaimer(raw) or raw.strip().upper() == "NO_TEXT":
        return ""
    return raw


# ----------------------------
# Translate (GoogleTranslator) — cached so each item is translated at most once
# per session, and refreshes don't re-pay the network cost for repeats.
# ----------------------------
_TRANSLATION_CACHE: dict = {}


def translate_to_ar(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    if text in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[text]

    try:
        from deep_translator import GoogleTranslator  # noqa: WPS433
        translated = GoogleTranslator(source="auto", target="ar").translate(text)
        translated = (translated or text).strip()
    except Exception as exc:
        print(f"[MENU] translation failed for {text!r}: {exc}")
        translated = text

    _TRANSLATION_CACHE[text] = translated
    return translated


# ----------------------------
# Frame helpers
# ----------------------------
def _sharpness_score(frame_bgr) -> float:
    import cv2  # noqa: WPS433
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def capture_best_frame(cap, warmup_frames=WARMUP_FRAMES, sample_frames=SAMPLE_FRAMES):
    for _ in range(warmup_frames):
        cap.read()

    best = None
    best_score = -1.0
    for _ in range(sample_frames):
        ok, frame = cap.read()
        if not ok:
            continue
        score = _sharpness_score(frame)
        if score > best_score:
            best_score = score
            best = frame
    return best


def crop_document_light(frame_bgr):
    import cv2  # noqa: WPS433

    img = frame_bgr
    h, w = img.shape[:2]

    target_w = 720
    scale = target_w / float(w) if w > target_w else 1.0
    small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale != 1.0 else img

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 160)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        if area > 0.18 * (small.shape[0] * small.shape[1]):
            if scale != 1.0:
                x = int(x / scale); y = int(y / scale)
                ww = int(ww / scale); hh = int(hh / scale)

            pad = int(min(ww, hh) * 0.03)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + ww + pad)
            y2 = min(h, y + hh + pad)
            return img[y1:y2, x1:x2]

    x1 = int(w * 0.08); x2 = int(w * 0.92)
    y1 = int(h * 0.08); y2 = int(h * 0.92)
    return img[y1:y2, x1:x2]


# ----------------------------
# Menu parsing + cache
# ----------------------------
# Coarse Arabic-keyword categorization. Designed to be lenient because OCR
# output is noisy; we only need a useful answer to "ايه المشروبات".
_CATEGORY_KEYWORDS = {
    "مشروبات": [
        "شاي", "قهوه", "قهوة", "نسكافيه", "كابتشينو", "اسبريسو", "لاتيه",
        "عصير", "ميلك", "شيك", "كاكاو", "هوت", "كولا", "بيبسي", "سفن",
        "مياه", "صودا", "سحلب", "كركديه", "ينسون", "نعناع", "جنزبيل",
        "لبن", "حليب",
        "tea", "coffee", "espresso", "latte", "cappuccino", "mocha",
        "juice", "milk", "shake", "cola", "water", "soda",
    ],
    "حلويات": [
        "كيك", "تشيز", "براوني", "كوكيز", "ايس كريم", "ايس", "كريم",
        "حلواني", "كنافه", "بسبوسه", "أم علي", "ام علي", "كريب", "وافل",
        "cake", "brownie", "cookie", "ice cream", "dessert", "waffle", "crepe",
    ],
    "أكل": [
        "ساندوتش", "بيتزا", "برجر", "هامبرجر", "شاورما", "كباب", "كفته",
        "فراخ", "دجاج", "لحم", "كبده", "فول", "طعميه", "طعمية", "كشري",
        "مكرونه", "مكرونة", "سلطه", "سلطة", "حساء", "شوربه", "شوربة",
        "pizza", "burger", "sandwich", "salad", "soup", "pasta", "chicken",
    ],
}


def _tokens(text: str):
    return [t for t in re.split(r"[\s\-_/،,]+", (text or "").strip().lower()) if t]


def classify_menu_category(name: str) -> str:
    if not name:
        return "أكل"
    toks = _tokens(name)
    if not toks:
        return "أكل"
    # Match a keyword only when it equals a whole token. Substring matches
    # are too lax (e.g. "كولا" inside "شوكولاته" wrongly tagged مشروبات).
    for cat, kws in _CATEGORY_KEYWORDS.items():
        for kw in kws:
            kw_l = kw.lower()
            if " " in kw_l:
                # Multi-word keyword (e.g. "ايس كريم"): substring on full name.
                if kw_l in name.strip().lower():
                    return cat
            else:
                if kw_l in toks:
                    return cat
    return "أكل"


# Match either "Name ... 25" or "25 ... Name" on a single line.
# Currency symbols ($ £ €) count as separators so e.g. "Tea $15.99" parses.
_PRICE_RE = re.compile(
    r"(?P<a>[^\d\n\r]+?)[\s\.\-_:|–—\$£€]+(?P<p1>\d{1,4}(?:[.,]\d{1,2})?)"
    r"|(?P<p2>\d{1,4}(?:[.,]\d{1,2})?)[\s\.\-_:|–—\$£€]+(?P<b>[^\d\n\r]+)"
)


_JUNK_NAME_TOKENS = {
    "menu", "menus", "page", "copyright", "all", "rights", "reserved",
    "address", "phone", "tel", "fax", "www", "http", "https",
    "open", "closed", "today", "tomorrow",
    "وي فاي", "فيس بوك",
}


def _clean_item_name(name: str) -> str:
    if not name:
        return ""
    n = name.strip()
    # Strip trailing currency tokens / dots / dashes / currency symbols.
    n = re.sub(r"[\.\-_:|–—\$£€]+$", "", n).strip()
    n = re.sub(r"^[\.\-_:|–—\$£€]+", "", n).strip()
    n = re.sub(r"\b(egp|le|usd|dollars?|pounds?|جنيه|ج\.م|جم|دولار)\b", "", n, flags=re.IGNORECASE).strip()
    n = re.sub(r"\s{2,}", " ", n)
    return n


def _is_likely_menu_item(name: str, price: float) -> bool:
    """Heuristic guard against header text + year/phone numbers parsed as items."""
    if price <= 0 or price > 9999:
        return False
    # Reject obvious year ranges as prices (no real menu prices land here).
    if 1900 <= price <= 2100:
        return False

    n = (name or "").strip().lower()
    if not n or len(n) < 2:
        return False

    # Reject single-token English junk headers.
    toks = [t for t in re.split(r"\s+", n) if t]
    if all(t in _JUNK_NAME_TOKENS for t in toks):
        return False
    return True


# Matches a line that is essentially JUST a price (optionally with a leading
# currency symbol or trailing currency word). Used for the line-pair pattern
# where the OCR puts the item name on one line and the price on the next.
_PRICE_ONLY_RE = re.compile(
    r"^[\s\-_:|.–—]*"
    r"(?:[\$£€]\s*)?"
    r"(?P<p>\d{1,4}(?:[.,]\d{1,2})?)"
    r"\s*(?:egp|le|usd|\$|دولار|جنيه|ج\.م|جم|pounds?|dollars?)?\s*$",
    re.IGNORECASE,
)


def _line_is_price_only(line: str):
    """If the whole line is only a price token, return the digits string; else None."""
    if not line.strip():
        return None
    m = _PRICE_ONLY_RE.match(line)
    if not m:
        return None
    return m.group("p")


def _line_is_name_candidate(line: str) -> bool:
    """True if a line could be an item name on its own — has letters but no digits."""
    s = (line or "").strip()
    if not s:
        return False
    if not re.search(r"[A-Za-z؀-ۿ]", s):
        return False
    if re.search(r"\d", s):
        return False
    return True


def _looks_like_description_line(line: str) -> bool:
    """
    Heuristic: does this line look like an ingredient/description line that
    belongs to the item directly above it?

    True when the line is non-trivial, doesn't contain a price, doesn't look
    like a section header / disclaimer, and isn't dominated by digits.
    """
    if not line or len(line) < 4:
        return False
    if _PRICE_RE.search(line) or _line_is_price_only(line) is not None:
        return False
    if _looks_like_disclaimer(line):
        return False
    # Headers like "STARTERS", "MAINS", "DRINKS" usually all-caps short tokens.
    if line.isupper() and len(line.split()) <= 2:
        return False
    # Anything that's mostly digits/punctuation is junk.
    letters = sum(1 for c in line if c.isalpha())
    if letters < max(3, len(line) // 3):
        return False
    return True


def _attach_description(items: list, lines: list, start_idx: int) -> int:
    """
    Starting at `start_idx`, pull up to 3 successive description lines and
    append them as item["description"] on the most-recently-added item.

    Returns the index of the first un-consumed line so the outer loop can
    resume cleanly.
    """
    if not items:
        return start_idx
    collected: list[str] = []
    j = start_idx
    while j < len(lines) and len(collected) < 3:
        nxt = (lines[j] or "").strip()
        if not nxt:
            break
        if not _looks_like_description_line(nxt):
            break
        collected.append(nxt)
        j += 1
    if collected:
        existing = (items[-1].get("description") or "").strip()
        joined = " ".join(collected).strip()
        items[-1]["description"] = (existing + " " + joined).strip() if existing else joined
    return j


# Arabic-Indic and Persian digits → ASCII. Without this, the price regex
# DOES match "١٥" (Python 3 `\d` is Unicode-aware) but `float("١٥")` raises
# ValueError — so every Arabic-priced item silently fails parsing and the
# function returns []. This is the entirety of the Arabic-menu bug fix.
_ARABIC_DIGITS_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def parse_menu_items(raw_text: str) -> list:
    """
    Parse menu items + prices from OCR text. Handles:
      - "Name 25" / "Name - 25" / "Name ........ 25" / "Name $14.99"
      - "25 Name" (price-then-name)
      - line-pair pattern:  "Item Name" \\n "$15.99"
      - **ingredient/description lines following an item** — these are
        captured and stored in item["description"] so that menu Q&A can
        speak both the price AND the ingredients when the user asks about
        a specific dish.
    Ignores junk header tokens (Menu, Page, Copyright, ...) and obvious
    non-prices (years 1900-2100, > 9999).

    Arabic menus: Arabic-Indic / Persian digits are translated to ASCII
    at the top so the same regex + float() machinery works on prices like
    "شاي ١٥" or "قهوة ٢٠ ج.م". No other parser changes.
    """
    if not raw_text:
        return []

    # ONE-LINE fix for Arabic menus: translate Arabic-Indic + Persian digits
    # to ASCII so the existing parser can handle them.
    raw_text = raw_text.translate(_ARABIC_DIGITS_TO_ASCII)

    items: list = []
    seen = set()
    pending_name = None  # last name-only line, waiting for a price-only line

    lines = raw_text.splitlines()
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        line = raw_line.strip()
        if not line:
            pending_name = None
            i += 1
            continue

        # 1) Same-line "name + price" or "price + name" pattern.
        m = _PRICE_RE.search(line)
        if m:
            if m.group("a") is not None:
                name = _clean_item_name(m.group("a"))
                price_s = m.group("p1")
            else:
                name = _clean_item_name(m.group("b"))
                price_s = m.group("p2")
            try:
                price = float(price_s.replace(",", "."))
            except ValueError:
                pending_name = None
                i += 1
                continue
            if _is_likely_menu_item(name, price):
                key = (name.lower(), price)
                if key not in seen:
                    seen.add(key)
                    items.append({
                        "name": name,
                        "price": price,
                        "category": classify_menu_category(name),
                        "description": "",
                    })
                    # Try to collect ingredient/description lines below.
                    i = _attach_description(items, lines, i + 1)
                    pending_name = None
                    continue
            pending_name = None
            i += 1
            continue

        # 2) Price-only line — pair with the previous name-only line.
        price_s = _line_is_price_only(line)
        if price_s is not None:
            if pending_name:
                try:
                    price = float(price_s.replace(",", "."))
                except ValueError:
                    pending_name = None
                    i += 1
                    continue
                name = _clean_item_name(pending_name)
                if _is_likely_menu_item(name, price):
                    key = (name.lower(), price)
                    if key not in seen:
                        seen.add(key)
                        items.append({
                            "name": name,
                            "price": price,
                            "category": classify_menu_category(name),
                            "description": "",
                        })
                        i = _attach_description(items, lines, i + 1)
                        pending_name = None
                        continue
            pending_name = None
            i += 1
            continue

        # 3) Name-only candidate — remember it for the next price-only line.
        if _line_is_name_candidate(line):
            pending_name = line
        else:
            # Anything else (junk separators, headers etc.) breaks the pair.
            pending_name = None
        i += 1

    return items


# ----------------------------
# Bilingual matching: enrich each item with name_ar + aliases so an Arabic
# question ("البيتزا بكام؟") matches an English-OCR'd item ("Margherita Pizza").
# ----------------------------

# English food keyword → Arabic aliases. Used when GoogleTranslator is offline
# / refuses, OR as additional cross-language hints on top of translation.
FOOD_ALIAS_MAP: dict = {
    # Common ASR transliterations are added on purpose so e.g. "سوب"/"صوب"
    # both reach the soup item without depending on translation.
    "pizza":      ["بيتزا", "بيزا"],
    "soup":       ["شوربة", "شوربه", "سوب", "صوب", "سب"],
    "mushroom":   ["مشروم", "ماشروم", "مشرم", "فطر"],
    "coffee":     ["قهوة", "قهوه"],
    "espresso":   ["اسبريسو", "قهوة"],
    "cappuccino": ["كابتشينو", "قهوة", "قهوه"],
    "latte":      ["لاتيه", "قهوة"],
    "mocha":      ["موكا", "قهوة"],
    "tea":        ["شاي"],
    "chicken":    ["فراخ", "دجاج"],
    "beef":       ["لحمة", "لحم"],
    "burger":     ["برجر"],
    "sandwich":   ["ساندوتش", "ساندويتش"],
    "wrap":       ["راب"],
    "pasta":      ["مكرونة", "مكرونه", "باستا"],
    "salad":      ["سلطة", "سلطه"],
    "fish":       ["سمك"],
    "rice":       ["رز", "أرز", "ارز"],
    "juice":      ["عصير"],
    "water":      ["مياه", "ماء"],
    "milk":       ["لبن", "حليب"],
    "shake":      ["ميلك شيك", "شيك"],
    "cake":       ["كيك"],
    "brownie":    ["براوني"],
    "cookie":     ["كوكيز"],
    "ice":        ["ايس", "آيس"],
    "cream":      ["كريم", "ايس كريم"],
    "stir":       ["فراي", "ستير"],
    "fry":        ["فراي", "مقلي"],
    "vegetable":  ["خضار"],
    "margherita": ["مارجريتا"],
    "cola":       ["كولا", "كوكاكولا"],
    "pepsi":      ["بيبسي"],
    "lemon":      ["ليمون"],
    "orange":     ["برتقال"],
    "apple":      ["تفاح"],
    "mango":      ["مانجا", "مانجو"],
    "strawberry": ["فراولة", "فراوله"],
    "chocolate":  ["شوكولاته", "شيكولاته"],
    "vanilla":    ["فانيليا"],
    "cheese":     ["جبنة", "جبنه"],
    "egg":        ["بيض"],
    "bread":      ["عيش", "خبز"],
    "fries":      ["بطاطس"],
}


def _has_arabic(s: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", s or ""))


def _build_item_aliases(name_en: str, name_ar: str) -> list:
    """Build a deduplicated alias list for fuzzy bilingual matching."""
    aliases = set()

    # English name tokens (lowercased, len>=3 to avoid noise like "of"/"a").
    for tok in re.split(r"[\s\-_/&,]+", (name_en or "").lower()):
        tok = tok.strip(".:|–—\"'()[]{}")
        if len(tok) >= 3:
            aliases.add(tok)

    # Arabic name tokens (normalized).
    for tok in re.split(r"\s+", _normalize_query(name_ar or "")):
        tok = tok.strip()
        if len(tok) >= 2:
            aliases.add(tok)

    # Manual cross-language map: any English token that matches a key.
    for tok in re.split(r"[\s\-_/&,]+", (name_en or "").lower()):
        tok = tok.strip(".:|–—\"'()[]{}")
        if not tok:
            continue
        for kw, ar_list in FOOD_ALIAS_MAP.items():
            if kw == tok or kw in tok:
                aliases.add(kw)
                for a in ar_list:
                    aliases.add(_normalize_query(a))

    return sorted(a for a in aliases if a)


def enrich_items_with_arabic(items: list, raw_text: str = "") -> list:
    """
    For every parsed item, attach:
      - currency  ($ if OCR had $, else EGP)
      - name_ar   (translated, blank if translation didn't give us Arabic)
      - aliases   (English tokens + Arabic tokens + manual-map Arabic aliases)
    Also stamps a `category` if missing. Idempotent — safe to call twice.
    """
    if not items:
        return items

    currency = "$" if (raw_text and ("$" in raw_text)) else "EGP"

    for it in items:
        # Don't re-translate if we already enriched this item before.
        if "name_ar" in it and "aliases" in it:
            continue

        name = it.get("name", "") or ""
        if "category" not in it:
            it["category"] = classify_menu_category(name)

        # Translate (cached). Keep name_ar empty if translation didn't return Arabic.
        ar = translate_to_ar(name) if name else ""
        it["name_ar"] = ar if _has_arabic(ar) else ""
        it["currency"] = currency
        it["aliases"] = _build_item_aliases(name, it["name_ar"])

        print(
            f"[MENU] enriched item: {name!r} -> ar={it['name_ar']!r}, aliases={it['aliases']}"
        )

    return items


# ----------------------------
# Per-menu searchable index — built once after extraction, cached by hash.
# Runtime question answering uses it for fast (<300 ms) local matching.
# ----------------------------
import hashlib
import json as _json
from difflib import SequenceMatcher

_INDEX_CACHE: dict = {}
# Set this env var to "1" to enable an optional one-shot LLM enrichment of
# aliases per menu (uses the existing GEMINI_API_KEY). Off by default to
# avoid paid quota during normal demos.
_USE_LLM_INDEX = (lambda: __import__("os").getenv("MENU_INDEX_USE_LLM", "0") == "1")


def _menu_hash(items: list, raw_text: str = "") -> str:
    parts = [f"{it.get('name','')}|{it.get('price','')}" for it in (items or [])]
    parts.append((raw_text or "")[:2000])
    blob = "\n".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha256(blob).hexdigest()


_LLM_DISABLED_FLAG = {"value": False}


def _llm_generate_aliases(items: list, raw_text: str = ""):
    """
    Optional one-shot LLM call to enrich aliases / language variants per item.
    Returns a list of dicts ({name, aliases, keywords, variants}) or None on failure.
    Failures disable further attempts for the rest of the session.
    """
    if _LLM_DISABLED_FLAG["value"]:
        return None
    if not _USE_LLM_INDEX():
        return None
    import os
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or not items:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        listing = "\n".join(f"- {it.get('name','')} (price: {it.get('price','')})" for it in items)
        prompt = (
            "You are a menu indexing assistant. For each item below, output a JSON "
            "array of objects with keys: name, aliases, keywords, variants. "
            "`aliases` should include 3-6 likely Arabic / Egyptian-Arabic / "
            "Arabized-English ways a customer might say the item. `keywords` are "
            "core tokens. `variants` are likely speech-recognition outputs "
            "(including common ASR errors). Reply with JSON ONLY, no commentary.\n\n"
            f"Items:\n{listing}\n"
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (resp.candidates[0].content.parts[0].text or "").strip()
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            return None
        return _json.loads(m.group(0))
    except Exception as e:
        print(f"[MENU INDEX] LLM alias generation failed: {e}")
        _LLM_DISABLED_FLAG["value"] = True
        return None


def build_menu_index(items: list, raw_text: str = "") -> dict:
    """
    Build a per-menu searchable index. Cached by hash of (items, raw_text)
    so repeated refreshes of the same menu return instantly.

    Schema returned:
      {
        "hash": "<sha256>",
        "items": [
            {
              "item_id": "i_0",
              "original_name": "Mushroom Soup",
              "normalized_name": "mushroom soup",
              "category": "أكل",
              "description": "",
              "price": 5.99,
              "currency": "$",
              "aliases": [...],
              "normalized_aliases": [...],
              "keywords": [...],
              "language_variants": [...],
              "confidence_notes": "",
            },
            ...
        ],
      }
    """
    h = _menu_hash(items, raw_text)
    cached = _INDEX_CACHE.get(h)
    if cached is not None:
        return cached

    llm_entries = _llm_generate_aliases(items, raw_text) or []
    by_name = {}
    for entry in llm_entries:
        n = (entry.get("name") or entry.get("original_name") or "").strip().lower()
        if n:
            by_name[n] = entry

    indexed = []
    for i, it in enumerate(items or []):
        name = it.get("name", "") or ""
        norm_name = _normalize_query(name)
        static_aliases = it.get("aliases") or []

        llm_entry = by_name.get(name.strip().lower(), {})
        llm_aliases = list(llm_entry.get("aliases") or [])
        llm_keywords = list(llm_entry.get("keywords") or [])
        llm_variants = list(llm_entry.get("variants") or llm_entry.get("language_variants") or [])

        all_aliases = sorted({a for a in (static_aliases + llm_aliases) if a})
        normalized_aliases = {_normalize_query(a) for a in all_aliases}
        normalized_aliases.discard("")
        normalized_aliases = sorted(normalized_aliases)

        kw_set = {_normalize_query(k) for k in llm_keywords}
        kw_set |= {_normalize_query(t) for t in name.split()}
        kw_set.discard("")
        keywords = sorted(kw_set)

        lv_set = {_normalize_query(v) for v in llm_variants}
        lv_set.discard("")
        language_variants = sorted(lv_set)

        indexed.append({
            "item_id": f"i_{i}",
            "original_name": name,
            "normalized_name": norm_name,
            "category": it.get("category", "") or "",
            "description": it.get("description", "") or "",
            "price": it.get("price", 0),
            "currency": it.get("currency", "EGP"),
            "aliases": all_aliases,
            "normalized_aliases": normalized_aliases,
            "keywords": keywords,
            "language_variants": language_variants,
            "confidence_notes": "",
        })

    index = {"hash": h, "items": indexed}
    _INDEX_CACHE[h] = index
    print(f"[MENU INDEX] built index hash={h[:8]}... items={len(indexed)} (llm={'on' if llm_entries else 'off'})")
    return index


def _score_item_against_query(item: dict, q_norm: str, q_tokens: list) -> float:
    """Return a 0.0–1.0 confidence that `item` is what the user asked about."""
    candidates = set()
    if item.get("normalized_name"):
        candidates.add(item["normalized_name"])
    candidates.update(item.get("normalized_aliases") or [])
    candidates.update(item.get("keywords") or [])
    candidates.update(item.get("language_variants") or [])
    candidates.discard("")
    if not candidates:
        return 0.0

    q_clean = " ".join(q_tokens).strip()

    # 1) Exact match.
    if q_clean and q_clean in candidates:
        return 1.0

    # 2) Substring match on the (filler-stripped) full query.
    haystack = q_clean if q_clean else q_norm
    for c in candidates:
        if c and len(c) >= 2 and c in haystack:
            return 0.9

    # 3) Token overlap.
    item_tokens = set()
    for c in candidates:
        item_tokens.update(c.split())
    item_tokens.discard("")
    if q_tokens and item_tokens:
        common = item_tokens & set(q_tokens)
        if common:
            overlap = len(common) / max(1, len(q_tokens))
            return min(0.85, 0.55 + 0.30 * overlap)

    # 4) Fuzzy similarity against the best candidate.
    best = 0.0
    target = q_clean if q_clean else q_norm
    if target:
        for c in candidates:
            if not c:
                continue
            ratio = SequenceMatcher(None, target, c).ratio()
            if ratio > best:
                best = ratio
    if best >= 0.6:
        # Map 0.60–1.00 into 0.40–0.75 so fuzzy never claims "exact".
        return 0.40 + 0.35 * (best - 0.60) / 0.40
    return 0.0


def find_item_for_query(query: str, index: dict):
    """Return (best_item, confidence). best_item is None if nothing scored."""
    if not index or not index.get("items"):
        return None, 0.0
    q_norm = _normalize_query(query)
    q_tokens = _query_tokens(query)
    best, best_score = None, 0.0
    for it in index["items"]:
        s = _score_item_against_query(it, q_norm, q_tokens)
        if s > best_score:
            best_score = s
            best = it
    return best, best_score


# ----------------------------
# Query answering (cache-only)
# ----------------------------
_CHEAPEST_TRIGGERS = ["ارخص", "أرخص", "اقل سعر", "أقل سعر", "ارخص حاجه", "ارخص حاجة"]
_EXPENSIVE_TRIGGERS = ["اغلى", "أغلى", "اعلى سعر", "أعلى سعر", "اغلى حاجه", "اغلى حاجة"]
_DRINKS_TRIGGERS = ["مشروبات", "مشروب", "حاجه ساقعه", "حاجة ساقعة", "حاجه سخنه", "drinks"]
_DESSERTS_TRIGGERS = ["حلويات", "حلو", "تحليه", "تحلية", "dessert"]
_FOOD_TRIGGERS = ["اكل", "أكل", "وجبات", "ساندويتشات", "ساندوتشات", "food"]
_LIST_ALL_TRIGGERS = ["كل المنيو", "كل القائمه", "كل القائمة", "كل الحاجات", "اقري المنيو كله"]


# Arabic diacritics (tashkeel) range: U+064B–U+0652, plus U+0670 small alef.
_TASHKEEL_RE = re.compile(r"[ً-ْٰ]")
# Common punctuation in both Arabic and ASCII contexts.
_PUNCT_RE = re.compile(r"[?؟!.,،;:\(\)\[\]\{\}\"'`\-–—_/]+")

# Egyptian-Arabic filler / function words that an ASR query may include and
# which we should drop before scoring against item aliases.
_FILLER_WORDS = {
    # pronouns / demonstratives
    "هو", "هي", "ده", "دي", "ديه", "دا", "هاي", "ذي", "ها", "يا",
    # "you have"
    "عندكم", "عندكوا", "عندكو", "عندك", "عندنا",
    # price words
    "بكام", "بكم", "كام", "كم", "سعر", "سعره", "سعرها", "السعر", "تمن", "ثمن",
    # "I want / would like"
    "عايز", "عايزة", "عايزه", "عاوز", "عاوزة", "عاوزه",
    "محتاج", "محتاجه", "اريد", "اريده", "ممكن", "اطلب",
    # "what / which"
    "ايه", "ايش", "ايها", "اي",
    # generic fillers
    "حاجه", "حاجة", "طبق", "صنف", "اكل", "اكله",
    # particles / conjunctions
    "من", "في", "علي", "عن", "مع", "هل",
    # menu words themselves are noise inside a menu query
    "المنيو", "منيو", "قائمه", "القائمه", "ال",
}


def _normalize_query(text: str) -> str:
    """
    Aggressive Arabic-friendly normalizer:
      - lowercase
      - strip tashkeel (diacritics)
      - أ / إ / آ → ا
      - ى → ي
      - ة → ه
      - punctuation → space, collapse whitespace
    Returns a single-line lowercase string suitable for substring & token matching.
    """
    t = (text or "").strip().lower()
    t = _TASHKEEL_RE.sub("", t)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ى", "ي").replace("ة", "ه")
    t = _PUNCT_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _strip_al_prefix(token: str) -> str:
    """Strip the definite article 'ال' from longer tokens ('المشروم' → 'مشروم')."""
    if token.startswith("ال") and len(token) > 4:
        return token[2:]
    return token


def _query_tokens(text: str) -> list:
    """Normalize, drop fillers, strip 'ال' from each long token. Returns list."""
    norm = _normalize_query(text)
    out = []
    for tok in norm.split():
        if not tok or tok in _FILLER_WORDS:
            continue
        tok = _strip_al_prefix(tok)
        if tok and tok not in _FILLER_WORDS:
            out.append(tok)
    return out


def _norm_list(items):
    return [_normalize_query(x) for x in items]


def _items_in_category(items, category):
    return [it for it in items if it.get("category") == category]


def _currency_word(it: dict) -> str:
    """Return the spoken currency for a single item (defaults to جنيه)."""
    cur = (it or {}).get("currency", "")
    if cur == "$" or "usd" in cur.lower() or "dollar" in cur.lower():
        return "دولار"
    return "جنيه"


def _format_price(price: float, item: dict = None) -> str:
    word = _currency_word(item) if item is not None else "جنيه"
    if abs(price - int(price)) < 1e-6:
        return f"{int(price)} {word}"
    return f"{price:g} {word}"


def _format_items_brief(items, limit=8):
    parts = []
    for it in items[:limit]:
        parts.append(f"{it['name']} بـ {_format_price(it['price'], it)}")
    return "، ".join(parts)


def answer_menu_query(query: str, menu_cache: dict) -> str:
    items = (menu_cache or {}).get("items") or []
    if not items:
        raw = (menu_cache or {}).get("translated_text") or (menu_cache or {}).get("raw_text") or ""
        if raw:
            return f"المنيو فيه: {raw[:MAX_SPOKEN_CHARS]}"
        return "لسه مفيش منيو متخزن. قولي حدثي المنيو."

    q = _normalize_query(query)

    if any(t in q for t in _norm_list(_CHEAPEST_TRIGGERS)):
        cheapest = min(items, key=lambda it: it["price"])
        return f"ارخص حاجة هي {cheapest['name']} بـ {_format_price(cheapest['price'], cheapest)}."

    if any(t in q for t in _norm_list(_EXPENSIVE_TRIGGERS)):
        priciest = max(items, key=lambda it: it["price"])
        return f"اغلى حاجة هي {priciest['name']} بـ {_format_price(priciest['price'], priciest)}."

    if any(t in q for t in _norm_list(_DRINKS_TRIGGERS)):
        drinks = _items_in_category(items, "مشروبات")
        if not drinks:
            return "مفيش مشروبات واضحة في المنيو."
        return f"المشروبات: {_format_items_brief(drinks)}."

    if any(t in q for t in _norm_list(_DESSERTS_TRIGGERS)):
        sweets = _items_in_category(items, "حلويات")
        if not sweets:
            return "مفيش حلويات واضحة في المنيو."
        return f"الحلويات: {_format_items_brief(sweets)}."

    if any(t in q for t in _norm_list(_FOOD_TRIGGERS)):
        meals = _items_in_category(items, "أكل")
        if not meals:
            return "مفيش أكل واضح في المنيو."
        return f"الأكل: {_format_items_brief(meals)}."

    if any(t in q for t in _norm_list(_LIST_ALL_TRIGGERS)):
        return f"المنيو كله: {_format_items_brief(items, limit=20)}."

    # Index-based lookup with confidence tiers (no LLM call per question).
    index = (menu_cache or {}).get("index")
    if not index:
        index = build_menu_index(items, (menu_cache or {}).get("raw_text", ""))
        if menu_cache is not None:
            menu_cache["index"] = index

    item, score = find_item_for_query(query, index)
    if item is None or score <= 0.0:
        return "ملقتش الحاجة دي في المنيو. جربي تسأليني عن الأرخص أو المشروبات."

    # Look up the live item dict (with currency etc.) by item_id mapping back.
    live = items[int(item["item_id"].split("_")[1])] if item.get("item_id", "").startswith("i_") else item
    name = item["original_name"]
    price_str = _format_price(item["price"], live)
    # Prefer the description captured during OCR-parse; fall back to the
    # indexed item's stored description if the live item lost it.
    description = (live.get("description") or item.get("description") or "").strip()
    ingredients_clause = f" فيها {description}." if description else ""

    if score >= 0.85:
        return f"{name} بـ {price_str}.{ingredients_clause}"
    if score >= 0.55:
        return f"تقصد {name}؟ سعره {price_str}.{ingredients_clause}"
    if score >= 0.40:
        return f"مش متأكدة، يمكن تقصد {name}؟ قولي اسم الصنف بشكل أوضح."
    return "ملقتش الحاجة دي في المنيو. جربي تسأليني عن الأرخص أو المشروبات."


# ----------------------------
# Camera / OCR step
# ----------------------------
def _open_camera(cam_index):
    import cv2  # noqa: WPS433
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if cap.isOpened():
        # Bigger frame = clearer preview + better OCR. Camera will fall back
        # to its native size if it can't honour the request.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


CAMERA_PREVIEW_SECONDS = 30
PREVIEW_WINDOW = "Smart Vision - Menu Preview"


def _preview_listener(stop_event: threading.Event, state: dict):
    """Background voice listener for the menu preview window.

    Sets capture_now / restart_timer / exit_now flags in `state`.
    Pauses while state["tts_busy"] is set so we don't capture our own TTS.

    Two reliability fixes for the "I say جاهز and it doesn't hear me" bug:

      1. Listener window is 4.0 s — single-word Egyptian Arabic commands
         like "جاهز" / "تمام" / "يلا" land on a beat that a 2.5 s window
         kept missing.

      2. skip_speaker_check=True. The wake word ("يا نظارة منيو") already
         locked the session to this user; re-verifying short single-word
         commands like "جاهز" against that multi-word reference embedding
         produces frequent false rejections (cosine sim 0.55-0.62, just
         under the 0.60 threshold). Inside an established session the
         user has already been authenticated.

      3. Live debug — if a transcription comes back but matches NO trigger,
         we surface it as "[MENU PREVIEW heard but ignored]" so the user
         can see exactly what wav2vec2 / Gemini interpreted, and tell us
         the right new phrase to add.
    """
    try:
        while not stop_event.is_set():
            if state["tts_busy"].is_set():
                time.sleep(0.1)
                continue
            text = listen_once(duration=4.0, skip_speaker_check=True)
            if not text:
                print("[MENU PREVIEW] (silent / empty window)")
                continue
            # ALWAYS log what we heard so the user can see why a phrase
            # didn't trigger capture. If you say جاهز and the line below
            # shows e.g. 'جايز' or 'هاد' that's the mis-transcription.
            print(f"[MENU PREVIEW heard]: {text!r}")
            if heard_stop_phrase(text):
                print(f"[MENU] preview voice exit: {text!r}")
                state["exit_now"] = True
                return
            if heard_capture_phrase(text):
                print(f"[MENU] manual capture command detected: {text!r}")
                state["capture_now"] = True
                return
            if heard_refresh_menu_phrase(text):
                print(f"[MENU] preview restart-timer command: {text!r}")
                state["restart_timer"] = True
                continue
            # Belt-and-braces fuzzy fallback for the single most-important
            # capture command «جاهز» — if the transcription contains any
            # of the 3-letter root sub-strings the dialect-fine-tuned ASR
            # commonly produces for it, trigger capture anyway.
            if any(s in text for s in ("جاه", "هاز", "ج ه ز", "جاهظ")):
                print(f"[MENU] fuzzy match for جاهز in: {text!r}")
                state["capture_now"] = True
                return
    except Exception as e:
        import traceback
        print(f"[MENU] preview listener crashed: {type(e).__name__}: {e}")
        traceback.print_exc()


def _preview_and_capture(cap, show_window: bool = True,
                         preview_seconds: int = CAMERA_PREVIEW_SECONDS):
    """
    Show a live preview for up to `preview_seconds`. The user can:
      voice  →  جاهز / صور / التقط / اقرا   = capture now
      voice  →  اقفل / خلاص                 = exit menu mode
      voice  →  حدثي / جربي تاني           = restart the 30 s timer
      keys   →  SPACE = capture, R = restart, Q / ESC = exit

    Returns the captured BGR frame at full camera resolution, or None if
    the user explicitly exited (or the camera failed).

    The display copy is resized for clarity ONLY for `imshow`. The frame
    sent to OCR / saved to disk is always the original full resolution.
    """
    import cv2  # noqa: WPS433

    print("[MENU] preview started")
    print(f"[MENU] waiting {preview_seconds} seconds before capture")

    # Speak the menu-preview intro. The user-requested phrasing.
    speak(
        "هفتح وضع المنيو، ثبت المنيو قدام الكاميرا، "
        f"هبدأ اصور بعد {preview_seconds} ثانية، "
        "لو جاهز قول جاهز وهبدأ اصور المنيو."
    )
    time.sleep(0.15)

    state = {
        "capture_now": False,
        "restart_timer": False,
        "exit_now": False,
        "tts_busy": threading.Event(),
    }
    stop_event = threading.Event()
    listener_thread = threading.Thread(
        target=_preview_listener, args=(stop_event, state), daemon=True,
    )
    listener_thread.start()

    if show_window:
        try:
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(PREVIEW_WINDOW, 1280, 720)
        except Exception:
            pass

    start = time.time()
    last_frame = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            last_frame = frame  # always keep the freshest full-res frame

            elapsed = time.time() - start
            remaining = max(0, preview_seconds - elapsed)

            if show_window:
                # Draw HUD on a COPY only — the OCR frame stays untouched.
                disp = frame.copy()
                h, w = disp.shape[:2]
                banner_h = 50
                cv2.rectangle(disp, (0, 0), (w, banner_h), (15, 15, 25), -1)
                cv2.rectangle(disp, (0, banner_h - 2), (w, banner_h),
                              (246, 92, 139), -1)
                cv2.putText(disp, f"Capturing in {int(remaining)}s",
                            (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                            (255, 255, 255), 2)
                cv2.putText(disp,
                            "say 'jahez'  |  SPACE=capture  R=restart  Q/ESC=exit",
                            (260, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (200, 200, 220), 1)
                cv2.imshow(PREVIEW_WINDOW, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("[MENU] keyboard exit during preview")
                    state["exit_now"] = True
                    break
                if key in (ord("r"), ord("R")):
                    print("[MENU] keyboard restart timer")
                    start = time.time()
                if key == 32:  # SPACE
                    print("[MENU] keyboard capture")
                    state["capture_now"] = True
                    break
            else:
                # Headless / test path
                time.sleep(0.05)

            if state["exit_now"]:
                break
            if state["capture_now"]:
                break
            if state["restart_timer"]:
                state["restart_timer"] = False
                start = time.time()
                state["tts_busy"].set()
                try:
                    speak("تمام، هاستنى تاني.")
                finally:
                    time.sleep(0.15)
                    state["tts_busy"].clear()

            if elapsed >= preview_seconds:
                print("[MENU] auto capture after timeout")
                break

    finally:
        stop_event.set()
        listener_thread.join(timeout=3.0)
        if show_window:
            try:
                cv2.destroyWindow(PREVIEW_WINDOW)
            except Exception:
                pass

    if state["exit_now"]:
        return None

    # Grab a couple of fresh frames at the moment of capture so we don't ship
    # a stale buffered frame from earlier in the preview.
    fresh = []
    for _ in range(4):
        ok, f = cap.read()
        if ok and f is not None:
            fresh.append(f)
    if fresh:
        try:
            captured = max(fresh, key=_sharpness_score)
        except Exception:
            captured = fresh[-1]
    else:
        captured = last_frame

    if captured is None:
        return None

    # Save full-resolution debug image (NOT the resized display copy).
    try:
        cv2.imwrite("debug_last_menu_capture.jpg", captured)
        print("[MENU] saved debug_last_menu_capture.jpg")
    except Exception as e:
        print(f"[MENU] failed to save debug image: {e}")

    return captured


def _capture_and_ocr(cap, show_window: bool = True):
    """
    User-paced capture + OCR. Returns a 4-tuple:
        (raw_text, translated_text, items, exited)
    `exited` is True iff the user explicitly said اقفل / pressed Q during
    the preview — the session should then bail out cleanly.
    """
    frame = _preview_and_capture(cap, show_window=show_window)
    if frame is None:
        # Either the user exited or the camera failed.
        return "", "", [], True

    h, w = frame.shape[:2]
    print(f"[MENU] frame captured: {w}x{h}")

    try:
        # OCR uses the FULL camera frame — no crop, no resize.
        raw_text = glm_ocr_only(frame)
    except Exception as e:
        print(f"[MENU] OCR raised: {type(e).__name__}: {e}")
        return "", "", [], False

    if not raw_text:
        print("[MENU] OCR returned empty / disclaimer — staying in session")
        return "", "", [], False

    arabic_text = (translate_to_ar(raw_text) or "").strip()
    items = parse_menu_items(raw_text)
    if not items and arabic_text:
        items = parse_menu_items(arabic_text)

    # Enrich every parsed item with name_ar + aliases so Arabic questions
    # match English-OCR'd item names.
    items = enrich_items_with_arabic(items, raw_text=raw_text)

    print(f"[MENU] parsed items: {len(items)}")
    return raw_text, arabic_text, items, False


# ----------------------------
# Session entrypoint
# ----------------------------
def _speak_settled(text: str):
    """Menu mode is single-threaded, so we just need a tiny post-TTS settle
    so the very next listen_once() doesn't capture our own tail audio."""
    speak(text)
    time.sleep(0.15)


def _store_menu(menu_cache: dict, raw_text: str, ar_text: str, items: list) -> None:
    menu_cache["raw_text"] = raw_text or ""
    menu_cache["translated_text"] = ar_text or ""
    menu_cache["items"] = items or []
    # Invalidate the cached index — the next answer_menu_query call will
    # rebuild it from the new items (and reuse it across questions).
    menu_cache["index"] = None


# Short hint spoken AFTER the full menu has been read aloud, never before.
_POST_READ_HINT = (
    "بعد كده تقدري تسأليني عن الأرخص أو الأغلى أو سعر حاجة معينة."
)


def _detect_currency(raw_text: str) -> str:
    """Pick the spoken currency word for the whole menu from OCR raw text."""
    t = (raw_text or "").lower()
    if "$" in t or "usd" in t or "dollar" in t or "دولار" in t:
        return "دولار"
    return "جنيه"  # default for Egyptian context (also covers EGP / LE / جنيه)


def _sanitize_for_speech(s: str) -> str:
    """Strip newlines/tabs and collapse whitespace so TTS never reads '\\n'."""
    s = re.sub(r"[\r\n\t]+", " ", s or "")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _format_price_number(price: float) -> str:
    if abs(price - int(price)) < 1e-6:
        return f"{int(price)}"
    return f"{price:g}"


def format_menu_for_speech(items: list, raw_text: str = "") -> str:
    """
    Build a single clean Arabic sentence listing every item + price.

    - If `items` is non-empty, returns:
        "المنيو اللي لقيته: <name> بـ <price> <currency>، <name> بـ <price> <currency>...."
      Currency is auto-detected from `raw_text` ($ → دولار, otherwise جنيه).
      No newlines, no tabs, no double spaces.

    - If `items` is empty but `raw_text` has content, returns the raw text
      cleaned for speech (no '\\n', collapsed whitespace, truncated).

    - Otherwise returns "".
    """
    if items:
        currency = _detect_currency(raw_text)
        parts = []
        for it in items:
            name = _sanitize_for_speech(str(it.get("name", "")))
            if not name:
                continue
            parts.append(f"{name} بـ {_format_price_number(it['price'])} {currency}")
        if parts:
            return "المنيو اللي لقيته: " + "، ".join(parts) + "."

    if raw_text:
        return _sanitize_for_speech(raw_text)[:MAX_SPOKEN_CHARS]

    return ""


def _read_full_menu(menu_cache: dict, opener: str, refreshed: bool = False) -> None:
    """
    Read the full menu we just OCR'd, then a short hint about what they can
    ask. Never auto-answers cheapest / most-expensive / categories — that
    only happens when the user explicitly asks afterwards.

    `opener` is the short ack ("تمام، خزنت المنيو..." / "تمام، حدّثت المنيو...").
    """
    items = menu_cache.get("items") or []
    raw_text = menu_cache.get("raw_text") or ""
    ar_text = menu_cache.get("translated_text") or ""

    if items:
        _speak_settled(f"{opener}.")
        _speak_settled(format_menu_for_speech(items, raw_text=raw_text))
        _speak_settled(_POST_READ_HINT)
        return

    # No structured items: read the cleanest raw text we have, prefer Arabic.
    fallback_text = ar_text or raw_text
    if fallback_text:
        if refreshed:
            _speak_settled("حدّثت المنيو، الأسعار لسه مش واضحة بس هاقولك النص اللي شفته.")
        else:
            _speak_settled("خزنت المنيو، الأسعار لسه مش واضحة بس هاقولك النص اللي شفته.")
        _speak_settled(_sanitize_for_speech(fallback_text)[:MAX_SPOKEN_CHARS])
        _speak_settled(_POST_READ_HINT)


def _announce_menu_state(menu_cache: dict) -> None:
    """Speak the right thing based on what (if anything) we have in the cache."""
    items = menu_cache.get("items") or []
    ar_text = menu_cache.get("translated_text") or ""
    raw_text = menu_cache.get("raw_text") or ""

    if items or ar_text:
        # Read the full menu first, hint last. No "اسأليني..." before the read.
        _read_full_menu(menu_cache, opener="تمام، خزنت المنيو", refreshed=False)
    elif raw_text:
        _speak_settled("شفت كلام بس مش واضح. قولي حدثي المنيو وهاجرّب تاني.")
    else:
        # Most common failure mode — what the user reported.
        _speak_settled(
            "مش شايفة المنيو كويس. قربي المنيو من الكاميرا، نوّري المكان، "
            "وقولي حدثي المنيو عشان أجرب تاني."
        )


def run_menu_session(cam_index=0, show_window=True):
    """
    Open camera, OCR a menu once into a cache, then answer follow-up
    questions until the user says a stop phrase. The session NEVER exits
    just because OCR failed — only "اقفل" / stop phrases close it.
    """
    import cv2  # noqa: WPS433

    print("[MENU] opening camera...")
    cap = _open_camera(cam_index)
    if not cap.isOpened():
        print("[MENU] camera failed to open")
        speak("الكاميرا مش شغالة.")
        return
    print("[MENU] camera opened OK")

    menu_cache = {"raw_text": "", "translated_text": "", "items": []}

    try:
        _speak_settled("تمام، فتحت وضع المنيو.")

        # First capture — user-paced 30 s preview. Failure is allowed, the
        # session stays alive. `exited` is True if the user said اقفل during
        # the preview itself.
        raw_text, ar_text, items, exited = _capture_and_ocr(cap, show_window=show_window)
        if exited:
            return
        _store_menu(menu_cache, raw_text, ar_text, items)
        _announce_menu_state(menu_cache)

        # Query / refresh loop. Only "اقفل" exits.
        while True:
            # Keep the OpenCV window responsive without blocking.
            if show_window:
                try:
                    cv2.waitKey(1)
                except Exception:
                    pass

            # In-session listener — wake word already authenticated the
            # user; skipping voiceprint here prevents short questions like
            # "البيتزا بكام" from being false-rejected.
            text = listen_once(duration=QUERY_LISTEN_SECONDS,
                               skip_speaker_check=True)
            if not text:
                continue

            if heard_stop_phrase(text):
                print(f"[MENU] stop command detected: {text!r}")
                break

            if heard_refresh_menu_phrase(text):
                print(f"[MENU] refresh command detected: {text!r}")
                _speak_settled("تمام، هاعيد قراءة المنيو.")
                raw_text, ar_text, items, exited = _capture_and_ocr(cap, show_window=show_window)
                if exited:
                    break
                _store_menu(menu_cache, raw_text, ar_text, items)
                if items or ar_text:
                    # Read the new full menu first, hint last — same UX as
                    # the initial success path.
                    _read_full_menu(menu_cache, opener="تمام، حدّثت المنيو", refreshed=True)
                else:
                    _speak_settled(
                        "لسه مش شايفة منيو واضح. قربي الورقة من الكاميرا، نوّري المكان، "
                        "وقولي حدثي المنيو."
                    )
                continue

            # Plain question against the cache.
            print(f"[MENU] query: {text!r}")
            answer = answer_menu_query(text, menu_cache)
            _speak_settled(answer)

    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        time.sleep(0.2)
        speak("قفلت وضع المنيو.")


def run_menu_mode(cam_index=0, show_window=True, speak_result=True, max_seconds=MAX_SECONDS):
    """Backwards-compatible wrapper — delegates to the session implementation."""
    return run_menu_session(cam_index=cam_index, show_window=show_window)
