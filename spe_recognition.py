"""
Egyptian Arabic Speech Recognition (one-shot) + phrase helpers.

Public API:
  listen_once(duration)         -> text (legacy / most callers)
  listen_once_audio(duration)   -> (text, raw_audio)  ← used for voiceprint enrol
  set_active_speaker(profile)   -> gate ASR to this speaker only
  clear_active_speaker()        -> release the lock
  heard_*_phrase(text)          -> phrase classifiers (unchanged signatures)

Speech-quality pipeline applied to every recording (in this order):
  1. silence gate                 — drop near-empty captures cheaply
  2. spectral noise reduction     — noisereduce, prop_decrease=0.65 (gentle)
  3. speaker voiceprint check     — reject other speakers in the room (lazy)
  4. adaptive energy-VAD trim     — keep voiced span + 220 ms pad (gentle)
  5. minimum-voice gate           — drop captures with <120 ms of voice
  6. wav2vec2 transcription       — Egyptian-Arabic ASR

Env-var overrides:
  SV_SPEECH_RAW=1   → skip steps 2, 4, 5 (raw audio straight to wav2vec2)
  SV_SPEECH_NO_NR=1 → skip only the noise reduction step
  SV_SPEAKER_OFF=1  → disable voiceprint gating (see speaker_id.py)
  SV_SPEAKER_LOOSE=1→ permanently relax voiceprint threshold
"""

from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
import noisereduce as nr
import sounddevice as sd
from transformers import pipeline


_MODEL_NAME = "IbrahimAmin/egyptian-arabic-wav2vec2-xlsr-53"
_asr = None

DEBUG_ASR = True   # toggle to silence the [ASR] prints later if desired


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


_RAW_AUDIO_MODE   = _env_on("SV_SPEECH_RAW")
_SKIP_NOISE_REDUCE = _env_on("SV_SPEECH_NO_NR") or _RAW_AUDIO_MODE

# When True, the new Gemini-first hearing path is skipped and we fall
# straight through to the legacy wav2vec2 cascade. Useful for offline
# testing or for benchmarking.
_GEMINI_ASR_OFF   = _env_on("SV_GEMINI_ASR_OFF")

# --------------------------------------------------------------------------- #
# Gemini ASR offline backoff.
#
# Old behaviour: 2 consecutive failures -> permanently disable Gemini for
# the rest of the session. Bad: when the network comes back, the user has
# to restart the whole process.
#
# New behaviour: exponential cool-down. Each failure increases the cool-down
# window; while inside that window we skip Gemini and go straight to the
# wav2vec2 cascade. After the window expires we transparently retry. A
# single success resets the cool-down to zero.
#
#   cool-down sequence: 15s, 30s, 60s, 120s, 240s, capped at 300s.
# --------------------------------------------------------------------------- #
_GEMINI_HANDLER = None
_GEMINI_FAIL_STREAK = 0
_GEMINI_NEXT_RETRY_AT = 0.0   # epoch seconds; 0 means "try now"
_GEMINI_BASE_COOLDOWN = 15.0
_GEMINI_MAX_COOLDOWN = 300.0


def _get_gemini_handler():
    """Lazy AudioHandler singleton. Returns None if the module can't be loaded
    or no API key is present."""
    global _GEMINI_HANDLER
    if _GEMINI_HANDLER is None:
        try:
            from audio_handler import AudioHandler  # noqa: WPS433
            _GEMINI_HANDLER = AudioHandler(verbose=False)
        except Exception as e:
            if DEBUG_ASR:
                print(f"[ASR] Gemini handler unavailable: {type(e).__name__}: {e}")
            _GEMINI_HANDLER = False  # sentinel: don't try again this session
    return _GEMINI_HANDLER if _GEMINI_HANDLER else None


def _gemini_in_cooldown() -> bool:
    """True if we're inside an active backoff window."""
    import time as _t
    return _t.time() < _GEMINI_NEXT_RETRY_AT


def _gemini_record_success() -> None:
    """Network came back — clear the backoff state."""
    global _GEMINI_FAIL_STREAK, _GEMINI_NEXT_RETRY_AT
    if _GEMINI_FAIL_STREAK > 0 and DEBUG_ASR:
        print("[ASR] Gemini network recovered — cool-down cleared.")
    _GEMINI_FAIL_STREAK = 0
    _GEMINI_NEXT_RETRY_AT = 0.0


def _gemini_record_failure(exc: Exception) -> None:
    """Schedule the next Gemini retry, doubling the cool-down up to the cap."""
    global _GEMINI_FAIL_STREAK, _GEMINI_NEXT_RETRY_AT
    import time as _t
    _GEMINI_FAIL_STREAK += 1
    cool = min(
        _GEMINI_BASE_COOLDOWN * (2 ** (_GEMINI_FAIL_STREAK - 1)),
        _GEMINI_MAX_COOLDOWN,
    )
    _GEMINI_NEXT_RETRY_AT = _t.time() + cool
    if DEBUG_ASR:
        print(
            f"[ASR] Gemini path failed (streak {_GEMINI_FAIL_STREAK}, "
            f"{type(exc).__name__}: {str(exc)[:120]}) — "
            f"falling back to wav2vec2 for {cool:.0f} s before retrying."
        )


def _try_gemini_asr(audio: "np.ndarray", fs: int) -> str:
    """Online Egyptian-Arabic transcription via Gemini 2.5 Flash. Returns ''
    on any error so the caller transparently falls back to wav2vec2.

    Offline behaviour: inside an exponential cool-down window we skip the
    Gemini call entirely (no DNS-timeout penalty per utterance). When the
    window expires we retry; success clears the cool-down; failure doubles
    it (capped). Means the user gets seamless offline-online transitions
    without restarting the pipeline."""
    if _GEMINI_ASR_OFF:
        return ""
    if _gemini_in_cooldown():
        return ""

    handler = _get_gemini_handler()
    if handler is None:
        return ""
    try:
        # Resample if the global sample rate ever diverges from 16 kHz.
        if fs != handler.sample_rate:
            return ""  # skip rather than degrade; legacy path will handle it
        text = handler.transcribe_with_gemini(audio)
        if text:
            _gemini_record_success()
            cleaned = _clean_text(text)
            if DEBUG_ASR:
                print(f"[ASR] heard (gemini-2.5-flash): {cleaned!r}")
            return cleaned
        # Empty transcription from Gemini = silent input. Not a network
        # failure — let the wav2vec2 cascade also try.
        _gemini_record_success()
        return ""
    except Exception as e:
        _gemini_record_failure(e)
        return ""

# --------------------------------------------------------------------------- #
#  Active speaker (set by main pipeline after wake-word enrolment)
# --------------------------------------------------------------------------- #

_ACTIVE_SPEAKER = None    # SpeakerProfile | None — set externally


def set_active_speaker(profile) -> None:
    """Install a voice profile that gates the next listen_once() calls."""
    global _ACTIVE_SPEAKER
    _ACTIVE_SPEAKER = profile


def clear_active_speaker() -> None:
    global _ACTIVE_SPEAKER
    _ACTIVE_SPEAKER = None


def get_active_speaker():
    return _ACTIVE_SPEAKER


# --------------------------------------------------------------------------- #
#  ASR model — lazy-loaded
# --------------------------------------------------------------------------- #

def _get_asr():
    global _asr
    if _asr is None:
        print("جاري تحميل نموذج اللهجة المصرية... (أول مرة بس - انتظر 15-30 ثانية)")
        _asr = pipeline(
            "automatic-speech-recognition",
            model=_MODEL_NAME,
            device=-1,
        )
    return _asr


# --------------------------------------------------------------------------- #
#  Text normalization
# --------------------------------------------------------------------------- #

def _clean_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    # Normalize common Arabic letter variants so phrase matching is robust.
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


# --------------------------------------------------------------------------- #
#  Audio quality helpers
# --------------------------------------------------------------------------- #

def _record_audio(duration: float, fs: int) -> np.ndarray:
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def _vad_trim(audio: np.ndarray,
              fs: int,
              frame_ms: int = 20,
              factor: float = 1.3,
              pad_ms: int = 300) -> np.ndarray:
    """
    Adaptive energy-based VAD: estimate the noise floor from the quietest
    30% of frames and keep everything above (factor × noise_floor) plus a
    small padding on each side.

    Returns the trimmed slice. If nothing voiced is found, returns the
    original audio so the silence-gate upstream can decide.
    """
    if audio.size == 0:
        return audio
    frame = max(1, int(fs * frame_ms / 1000))
    if audio.size < frame * 4:
        return audio

    n_frames = audio.size // frame
    frames = audio[: n_frames * frame].reshape(n_frames, frame).astype(np.float32)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)

    noise_floor = float(np.quantile(rms, 0.3)) + 1e-6
    voiced = rms > (factor * noise_floor)
    if not voiced.any():
        return audio

    first = int(np.argmax(voiced))
    last = n_frames - int(np.argmax(voiced[::-1]))
    pad = max(1, int(pad_ms / frame_ms))
    first = max(0, first - pad)
    last = min(n_frames, last + pad)
    return audio[first * frame : last * frame]


# --------------------------------------------------------------------------- #
#  Main recording + ASR entrypoint
# --------------------------------------------------------------------------- #

def _transcribe(asr, audio: np.ndarray, fs: int, label: str = "") -> str:
    """One wav2vec2 pass. Returns the normalized text (or '').

    When DEBUG_ASR is on, also prints the RAW model output (before
    normalization) so we can tell when a non-empty wav2vec2 result is being
    discarded by `_clean_text` — that's the difference between "mic heard
    nothing" and "mic heard something we didn't understand".
    """
    if audio is None or audio.size == 0:
        return ""
    result = asr({"raw": audio, "sampling_rate": fs})
    raw_text = (result.get("text", "") if isinstance(result, dict) else str(result)) or ""
    cleaned = _clean_text(raw_text)
    if DEBUG_ASR and raw_text.strip() and not cleaned:
        tag = f" ({label})" if label else ""
        print(f"[ASR raw{tag}]: {raw_text.strip()!r}  →  normalized to ''")
    return cleaned


def _amplify_to_peak(audio: np.ndarray, target_peak: float = 0.6) -> np.ndarray:
    """Boost a quiet recording to a known peak. Last-chance rescue for
    very-low-volume utterances that wav2vec2 ignored at native amplitude."""
    if audio is None or audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return audio
    return np.clip(audio * (target_peak / peak), -1.0, 1.0).astype(np.float32)


def listen_once_audio(
    duration: float = 3.0,
    fs: int = 16000,
    silence_threshold: float = 0.003,
    skip_speaker_check: bool = False,
) -> tuple[str, Optional[np.ndarray]]:
    """
    Record `duration` seconds, run the quality pipeline + ASR, return
    `(transcript, cleaned_audio)`.

    Capture quality discipline (very permissive — recovery beats rejection):
      1. Record a fixed window with `sd.rec`.
      2. Cheap silence gate (0.003 peak — basically only truly empty buffers).
      3. Optional voiceprint check.
      4. PRIMARY attempt   : noise-reduced + energy-VAD-trimmed → wav2vec2.
      5. FALLBACK attempt 1: raw audio → wav2vec2.
      6. FALLBACK attempt 2: peak-amplified raw audio → wav2vec2.
    """
    try:
        asr = _get_asr()
        audio = _record_audio(duration, fs)
        if audio.size == 0 or float(np.max(np.abs(audio))) < silence_threshold:
            return "", audio

        # 1. Very gentle noise reduction (skippable via SV_SPEECH_NO_NR=1).
        if _SKIP_NOISE_REDUCE:
            clean = audio
        else:
            try:
                clean = nr.reduce_noise(y=audio, sr=fs, prop_decrease=0.3)
            except Exception:
                clean = audio

        # 2. Speaker voiceprint gate.
        if (
            not skip_speaker_check
            and _ACTIVE_SPEAKER is not None
            and _ACTIVE_SPEAKER.enrolled
        ):
            ok, sim = _ACTIVE_SPEAKER.matches(clean, fs=fs)
            if not ok:
                if DEBUG_ASR:
                    print(
                        f"[ASR] rejected · different speaker "
                        f"(sim={sim:.2f} < {_ACTIVE_SPEAKER.effective_threshold:.2f}"
                        f"{' · warming up' if _ACTIVE_SPEAKER.is_warming_up else ''})"
                    )
                return "", clean

        # 2.5. Primary ASR via Gemini 2.5 Flash (online).
        # Gemini understands Egyptian Arabic dialect natively and outperforms
        # the local wav2vec2 cascade on noisy or fast-spoken utterances. Any
        # failure here is silent: we just fall through to the wav2vec2 cascade
        # below. After `_GEMINI_OFFLINE_THRESHOLD` consecutive failures the
        # network is presumed down and Gemini is skipped for the rest of the
        # session. The cascade below is now the offline-only path.
        text_gemini = _try_gemini_asr(audio, fs)
        if text_gemini:
            return text_gemini, clean

        # 3. Primary ASR — VAD-trimmed cleaned audio.
        if _RAW_AUDIO_MODE:
            voiced = clean
        else:
            voiced = _vad_trim(clean, fs)
            if voiced.size < int(fs * 0.04):
                voiced = clean

        text_primary = _transcribe(asr, voiced, fs, label="cleaned")
        if text_primary:
            if DEBUG_ASR:
                print(f"[ASR] heard: {text_primary!r}")
            return text_primary, clean

        # 4. Fallback 1 — raw audio, no preprocessing.
        text_raw = _transcribe(asr, audio, fs, label="raw")
        if text_raw:
            if DEBUG_ASR:
                print(f"[ASR] heard (raw fallback): {text_raw!r}")
            return text_raw, clean

        # 5. Fallback 2 — amplify the recording and try again. Rescues
        # whispered / far-mic utterances that wav2vec2 ignored at native
        # volume. This is the last try before giving up on this window.
        text_amp = _transcribe(asr, _amplify_to_peak(audio), fs, label="amplified")
        if text_amp:
            if DEBUG_ASR:
                print(f"[ASR] heard (amplified fallback): {text_amp!r}")
            return text_amp, clean

        if DEBUG_ASR:
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            print(f"[ASR] silent / unrecognised (all 3 passes · peak={peak:.3f})")
        return "", clean

    except Exception as e:
        if DEBUG_ASR:
            print(f"[ASR] error: {type(e).__name__}: {e}")
        return "", None


def listen_once(
    duration: float = 3.0,
    fs: int = 16000,
    silence_threshold: float = 0.003,
    skip_speaker_check: bool = False,
) -> str:
    """Text-only convenience wrapper around `listen_once_audio`.

    `skip_speaker_check=True` bypasses the voiceprint gate. Use this for
    in-session command listeners (menu preview, money read trigger, object
    re-scan, etc.) where the wake-word lock already proved identity and the
    voiceprint check would only false-reject short single-word commands.
    """
    text, _ = listen_once_audio(
        duration=duration,
        fs=fs,
        silence_threshold=silence_threshold,
        skip_speaker_check=skip_speaker_check,
    )
    return text


# --------------------------------------------------------------------------- #
#  Phrase helpers (unchanged behaviour — only the file gained new helpers
#  for object-detection mode, plus the wake-word ASR pipeline above)
# --------------------------------------------------------------------------- #

def heard_money_phrase(text: str) -> bool:
    """Match phrases that should route to / trigger money mode."""
    text = _clean_text(text)
    triggers = [
        "معايا كام",
        "الفلوس كام",
        "معي كام",
        "كام معايا",
        "قد ايه معايا",
        "قديه معايا",
        "شوف الفلوس",
        "احسب الفلوس",
        "فلوس",
        "نقود",
    ]
    return any(t in text for t in triggers)


def heard_menu_phrase(text: str) -> bool:
    """Match phrases that should route to menu mode."""
    text = _clean_text(text)
    triggers = [
        "منيو",
        "مينو",
        "منيم",
        "مني",
        "مليو",
        "قائمه",
        "قائمة",  # also normalized form via _clean_text
        "اقرا المنيو",
        "اقرأ المنيو",
        "menu",
    ]
    return any(t in text for t in triggers)


def heard_stop_phrase(text: str) -> bool:
    """Match phrases that should close the current mode (any mode).

    The list is intentionally wide: short Egyptian Arabic commands like
    «اقفلي» get transcribed by ASR in many forms (اغفلي, قفلي, اقفل لي,
    اقفلوا, …). A final fuzzy fallback also accepts any utterance that
    contains the verb root «قفل» — that catches anything the explicit
    list missed.
    """
    text = _clean_text(text)
    stops = [
        # core close phrases (canonical + common ASR drift)
        "اقفل", "أقفل", "اقفلي", "اقفلو", "اقفلوا",
        "قفل", "قفلي", "قفلو",
        "اغفل", "اغفلي",        # ق <-> غ confusion
        "اقفل لي", "اقفل بقي", "اقفل خلاص",
        # leave / get out
        "اطلع", "أطلع", "اطلعي",
        "اخرج", "أخرج", "اخرجي", "خروج",
        # done / enough
        "خلاص", "خلصت", "بس كده", "كده بس",
        "كفايه", "كفاية", "كفي",
        # stop verbs
        "وقف", "وقفي", "اوقف", "أوقف",
        # negative commands the user falls back on
        "بطل", "بطلي", "متكملش",
        # explicit "end"
        "نهايه", "انهي", "انهائها",
    ]
    if any(s.lower() in text for s in stops):
        return True
    # Last-resort fuzzy fallback: any utterance containing the verb root
    # «قفل» is treated as a stop. This catches surprise ASR variants like
    # «اقفله» or «قفلهالي» that the explicit list doesn't enumerate.
    if "قفل" in text:
        return True
    return False


def heard_read_phrase(text: str) -> bool:
    """
    Match an explicit 'read current snapshot' command for money mode.
    Kept separate from heard_money_phrase so we don't auto-read on the very
    utterance that opened money mode.
    """
    text = _clean_text(text)
    reads = [
        "اقرا",
        "اقرأ",
        "اقري",
        "قولي",
        "احسب",
        "احسبي",
        "معايا كام",
        "كام معايا",
    ]
    return any(r in text for r in reads)


def heard_bus_status_query(text: str) -> bool:
    """
    Match phrases the user uses INSIDE bus mode to ask 'is a bus here yet?'.
    Distinct from heard_bus_phrase (which routes INTO bus mode).
    """
    text = _clean_text(text)
    triggers = [
        "في اتوبيس ولا لسه",
        "في أتوبيس ولا لسه",
        "في اتوبيس",
        "في أتوبيس",
        "في عربيه",
        "في عربية",
        "في عربيات",
        "وصل الاتوبيس",
        "وصل الأتوبيس",
        "وصل اتوبيس",
        "لسه",
        "شايفه اتوبيس",
        "شايفة اتوبيس",
        "شايفه أتوبيس",
        "شايفة أتوبيس",
        "شايف اتوبيس",
        "شايف أتوبيس",
        "جه الاتوبيس",
        "جه الأتوبيس",
    ]
    return any(t in text for t in triggers)


def heard_object_phrase(text: str) -> bool:
    """
    Match phrases that should route to / scan in object-detection mode.
    Canonical Arabic keyword: "ايه قدامي" (what's in front of me).
    """
    text = _clean_text(text)
    triggers = [
        "ايه قدامي",
        "اي قدامي",
        "قدامي",
        "قدام",
        "ايه اللي قدامي",
        "ايه قدام",
        "ايه القدام",
        "ايه قدامى",
        "ايه قدامنا",
        "ايه قدامك",
        "ايه قداميه",
        "ايه يا قدامي",
        "شوفي قدامي",
        "شوف قدامي",
        "شوفي اللي قدامي",
        "شوف اللي قدامي",
        "وصفي اللي قدامي",
        "وصف اللي قدامي",
        "وصفي قدامي",
        "وصف قدامي",
        "ايه شايفه",
        "ايه شايف",
        "حاجات",
        "اجسام",
        "اشياء",
        "objects",
        "object",
    ]
    return any(t in text for t in triggers)


def heard_object_query_phrase(text: str) -> bool:
    """
    In-session 're-scan / describe the scene now' command for object mode.
    Includes the open phrase plus shorter variants a user repeats inside.
    """
    if heard_object_phrase(text):
        return True
    text = _clean_text(text)
    extra = [
        "اقرا", "اقرأ", "اقري",
        "قولي",
        "ايه ده", "ايه ده اللي قدامي",
        "كرر", "كرري",
        "تاني",
    ]
    return any(t in text for t in extra)


def heard_bus_phrase(text: str) -> bool:
    """
    Match phrases that should route to bus / destination guidance mode.
    The destination itself (if present) is extracted later by
    bus_guidance.extract_destination — this function only gates the routing.
    """
    text = _clean_text(text)
    triggers = [
        "مكان",
        "مواصلات",
        "اتوبيس", "اوتوبيس", "أتوبيس", "اتوبس",
        "اروح", "أروح", "روح",
        "عايز اروح", "عايزه اروح", "عايزة اروح", "عاوز اروح", "عاوزه اروح",
        "هروح",
        "اقرب مترو", "أقرب مترو", "مترو",
        "موقف", "محطه", "محطة",
    ]
    return any(t in text for t in triggers)


def heard_capture_phrase(text: str) -> bool:
    """
    Match phrases that should trigger an immediate menu capture during the
    pre-capture preview (menu mode only).

    Egyptian Arabic is highly conversational here — users naturally say
    one of about a dozen different things when they mean "ready" or
    "take the picture now". The list below covers the most-observed
    variants from real testing, including common ASR drift forms.
    """
    text = _clean_text(text)
    triggers = [
        # canonical "ready"
        "جاهز", "جاهزه", "جاهزة", "جاهزين",
        # "okay / done / ready" alternatives
        "تمام", "اوكي", "اوكيه", "اوكيي", "اوك",
        "حاضر", "حاضرة", "حاضره",
        "خلاص", "خلصت", "خلصنا",
        "ماشي", "ماشي تمام",
        # "go ahead / start"
        "يلا", "يلا بينا", "يالا",
        "ابدا", "ابدأ", "ابدئي", "ابدا تصوير",
        "هاتي", "هات", "هاتيها",
        # "photograph / capture" verbs
        "صور", "صوري", "صور دلوقتي", "صور الان", "صوريها",
        "التقط", "التقطي", "صورها",
        "خد صوره", "خد الصوره", "خدي صوره", "خدي الصوره",
        # "read" verbs (user mentally lumps them with "do it")
        "اقرا", "اقري", "اقرأ", "اقرئي",
        # short positive cues
        "ايوه", "ايوة", "اه", "نعم",
    ]
    return any(t in text for t in triggers)


def heard_refresh_menu_phrase(text: str) -> bool:
    """Match 'refresh / re-read the menu' for menu mode."""
    text = _clean_text(text)
    refreshes = [
        "حدثي المنيو",
        "حدث المنيو",
        "حدثي القائمه",
        "اقري المنيو تاني",
        "اقرا المنيو تاني",
        "اقرأ المنيو تاني",
        "اقري تاني",
        "اقرا تاني",
        "اقرأ تاني",
        "جربي تاني",
        "جرب تاني",
        "جرب مره تانيه",
        "جربي مره تانيه",
        "اعيدي القراءه",
        "اعيد القراءه",
        "المنيو تاني",
        "تاني المنيو",
        "ريفريش",
        "refresh",
    ]
    return any(p in text for p in refreshes)
