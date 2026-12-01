"""
Free Egyptian Arabic TTS via Microsoft Edge's online voices.

- No API key needed.
- Requires `edge-tts` (pip install edge-tts) and internet access.
- Default voice: ar-EG-SalmaNeural (Egyptian Arabic, female).
- Override with EDGE_TTS_VOICE env var (e.g. "ar-EG-ShakirNeural" for male).
- Playback uses pygame.mixer (more reliable on Windows than playsound).

Public function:
    speak_edge(text: str) -> bool
        Returns True if speech was actually played, False on any failure.
        Never raises; the main assistant must keep running even if TTS fails.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import uuid

DEFAULT_VOICE = "ar-EG-SalmaNeural"
DEFAULT_RATE = "+0%"

# Egyptian Arabic voices known to work with Edge TTS:
#   ar-EG-SalmaNeural   (female)
#   ar-EG-ShakirNeural  (male)
# Generic Arabic fallbacks if EG voice ever drops out:
#   ar-SA-ZariyahNeural (female, Saudi — closest fallback)
#   ar-SA-HamedNeural   (male, Saudi)
_FALLBACK_VOICES = [
    DEFAULT_VOICE,
    "ar-EG-ShakirNeural",
    "ar-SA-ZariyahNeural",
    "ar-SA-HamedNeural",
]


def _get_voice() -> str:
    return os.getenv("EDGE_TTS_VOICE", DEFAULT_VOICE).strip() or DEFAULT_VOICE


_pygame_initialized = False


def _ensure_pygame():
    """Init pygame.mixer once, lazily. Returns True on success."""
    global _pygame_initialized
    if _pygame_initialized:
        return True
    try:
        import pygame  # noqa
        # Hide pygame banner.
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        pygame.mixer.init()
        _pygame_initialized = True
        return True
    except Exception:
        return False


def _play_mp3(path: str) -> bool:
    if not _ensure_pygame():
        return False
    try:
        import pygame
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        # Block until playback finishes; small sleep keeps CPU low.
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
        # Release the file handle so we can delete it.
        pygame.mixer.music.unload()
        return True
    except Exception:
        return False


async def _synthesize(text: str, voice: str, rate: str, out_path: str) -> bool:
    try:
        import edge_tts  # type: ignore
    except Exception:
        return False
    try:
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        await communicate.save(out_path)
        return os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception:
        return False


def _run_async(coro):
    """Run a coroutine even if a loop is already running in this thread."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def speak_edge(text: str, voice: str | None = None, rate: str = DEFAULT_RATE) -> bool:
    """
    Speak `text` via Edge TTS. Returns True on success, False otherwise.
    Never raises — the assistant keeps running on any failure.
    """
    text = (text or "").strip()
    if not text:
        return False

    primary = voice or _get_voice()
    candidates = [primary] + [v for v in _FALLBACK_VOICES if v != primary]

    out_path = os.path.join(tempfile.gettempdir(), f"yanazara_{uuid.uuid4().hex}.mp3")
    try:
        for v in candidates:
            ok = _run_async(_synthesize(text, v, rate, out_path))
            if not ok:
                continue
            if _play_mp3(out_path):
                return True
        return False
    finally:
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
        except Exception:
            pass


# Compatibility alias so callers can import either name.
def speak_arabic(text: str) -> bool:
    return speak_edge(text)


if __name__ == "__main__":
    # Manual smoke test.
    ok = speak_edge("جاهزة. قولي يا نظارة.")
    print("edge tts ok:", ok)
