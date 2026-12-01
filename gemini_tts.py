
"""
Single TTS entry point for the whole project.

Chain (each layer is independent of the next):
  1. Gemini TTS  — best Egyptian voice, requires GEMINI_API_KEY (paid quota).
  2. Edge TTS    — free, online, native ar-EG voices (Salma / Shakir).
  3. pyttsx3     — offline last resort. Quality depends on installed SAPI5
                   voices; if no Arabic voice is available the text is
                   pronounced poorly (or only printed) but the assistant
                   never crashes.

Public function:
    speak_arabic(text: str, quiet: bool = True)
"""

from __future__ import annotations

import logging
import os

# Silence noisy Google/grpc retry logs.
logging.getLogger("google").setLevel(logging.ERROR)
logging.getLogger("grpc").setLevel(logging.ERROR)

MODEL_TTS = "gemini-3.1-flash-tts-preview"

# Pinned female voice — "Aoede" (breezy, conversational).
# Override at runtime without code changes:   $env:GEMINI_TTS_VOICE = "Kore"
DEFAULT_VOICE = "Aoede"

# Gemini is the PRIMARY TTS — every call tries it first. The fallbacks
# (Edge, then pyttsx3) cover three failure modes:
#
#   1. No API key                   -> session-wide skip (no point retrying).
#   2. A single transient blip      -> covered by the per-call try/except.
#   3. Sustained network outage     -> covered by an exponential cool-down
#                                      (same pattern as the ASR side). Inside
#                                      the cool-down we skip Gemini outright,
#                                      so the assistant does NOT pay the DNS
#                                      timeout cost on every spoken line.
#
# Cool-down sequence: 15s, 30s, 60s, 120s, 240s, capped at 300s. A single
# success clears it.
_gemini_no_key = False
_gemini_client = None
_pyttsx_engine = None
_gemini_fail_streak = 0
_gemini_next_retry_at = 0.0
_GEMINI_TTS_BASE_COOLDOWN = 15.0
_GEMINI_TTS_MAX_COOLDOWN = 300.0


def _get_voice_name() -> str:
    return os.getenv("GEMINI_TTS_VOICE", DEFAULT_VOICE).strip() or DEFAULT_VOICE


def _get_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _gemini_tts_in_cooldown() -> bool:
    import time as _t
    return _t.time() < _gemini_next_retry_at


def _gemini_tts_record_success() -> None:
    global _gemini_fail_streak, _gemini_next_retry_at
    if _gemini_fail_streak > 0:
        print("[TTS] Gemini network recovered — cool-down cleared.")
    _gemini_fail_streak = 0
    _gemini_next_retry_at = 0.0


def _gemini_tts_record_failure(exc: Exception) -> None:
    global _gemini_fail_streak, _gemini_next_retry_at
    import time as _t
    _gemini_fail_streak += 1
    cool = min(
        _GEMINI_TTS_BASE_COOLDOWN * (2 ** (_gemini_fail_streak - 1)),
        _GEMINI_TTS_MAX_COOLDOWN,
    )
    _gemini_next_retry_at = _t.time() + cool
    print(
        f"[TTS] Gemini failed (streak {_gemini_fail_streak}, "
        f"{type(exc).__name__}: {str(exc)[:120]}) — "
        f"using Edge/pyttsx3 for the next {cool:.0f} s before retrying."
    )


def _try_gemini(text: str, quiet: bool) -> bool:
    """Attempt Gemini TTS. Returns True on success.

    Inside an active cool-down window we skip the API call entirely; outside
    it we try once and either reset (on success) or extend the cool-down
    (on failure). This keeps the assistant responsive across offline-online
    transitions without per-utterance DNS-timeout penalty.
    """
    global _gemini_no_key, _gemini_client
    if _gemini_no_key:
        return False
    if _gemini_tts_in_cooldown():
        return False

    api_key = _get_api_key()
    if not api_key:
        _gemini_no_key = True
        return False

    try:
        if _gemini_client is None:
            from google import genai
            _gemini_client = genai.Client(api_key=api_key)

        import simpleaudio as sa

        # Two controls together pin the voice character every call:
        #   • voice_name (Aoede)  → same female speaker every time
        #   • Arabic style prefix → forces Egyptian-Cairene accent + warm tone
        full_prompt = (
            "انطق النص ده بلهجة مصرية قاهرية طبيعية وواضحة، "
            "صوت بنت شابة هادية وودودة:\n"
            f"{text}"
        )
        resp = _gemini_client.models.generate_content(
            model=MODEL_TTS,
            contents=full_prompt,
            config={
                "response_modalities": ["AUDIO"],
                "speech_config": {
                    "voice_config": {
                        "prebuilt_voice_config": {
                            "voice_name": _get_voice_name(),
                        }
                    }
                },
            },
        )
        audio_bytes = resp.candidates[0].content.parts[0].inline_data.data

        wave_obj = sa.WaveObject(
            audio_bytes,
            num_channels=1,
            bytes_per_sample=2,
            sample_rate=24000,
        )
        play_obj = wave_obj.play()
        play_obj.wait_done()
        _gemini_tts_record_success()
        return True

    except Exception as e:
        # Failure — fall through to Edge for THIS utterance and enter the
        # exponential cool-down. The next call will skip Gemini until the
        # cool-down window expires, then retry transparently.
        _gemini_tts_record_failure(e)
        return False


def _try_edge(text: str, quiet: bool) -> bool:
    """Attempt Edge TTS (free, online, ar-EG). Returns True on success."""
    try:
        from edge_fallback_tts import speak_edge
        return speak_edge(text)
    except Exception as e:
        if not quiet:
            print("Edge TTS failed:", str(e)[:120])
        return False


def _try_pyttsx3(text: str, quiet: bool) -> bool:
    """Offline last resort. Reuses a single engine instance."""
    global _pyttsx_engine
    try:
        if _pyttsx_engine is None:
            import pyttsx3
            _pyttsx_engine = pyttsx3.init()
            _pyttsx_engine.setProperty("rate", 185)

            # Prefer an Arabic voice if Windows has one installed.
            try:
                voices = _pyttsx_engine.getProperty("voices") or []
                arabic = None
                for v in voices:
                    name = (getattr(v, "name", "") or "").lower()
                    langs = getattr(v, "languages", []) or []
                    lang_str = " ".join(
                        (l.decode("utf-8", "ignore") if isinstance(l, bytes) else str(l)).lower()
                        for l in langs
                    )
                    if "arab" in name or "ar-" in lang_str or "arabic" in lang_str:
                        arabic = v
                        break
                if arabic is not None:
                    _pyttsx_engine.setProperty("voice", arabic.id)
            except Exception:
                pass

        _pyttsx_engine.say(text)
        _pyttsx_engine.runAndWait()
        return True
    except Exception as e:
        if not quiet:
            print("pyttsx3 failed:", str(e)[:120])
        return False


def speak_arabic(text: str, quiet: bool = True):
    """
    Speak `text` using the best available TTS backend.
    Always returns; never raises. Order: Gemini → Edge → pyttsx3 → print.
    """
    text = (text or "").strip()
    if not text:
        return

    if _try_gemini(text, quiet):
        return
    if _try_edge(text, quiet):
        return
    if _try_pyttsx3(text, quiet):
        return

    # Absolute last resort — keep the assistant alive.
    print("[TTS]", text)
