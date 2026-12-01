"""
Main pipeline — wake-word + intent routing.

Top-level loop only handles the wake word and an initial intent classification.
Once a mode opens it owns its own input loop (mic + camera) until the user
says a stop phrase. Then we return here and wait for the wake word again.

Hearing path (transparent to every mode):
  online  -> Gemini 2.5 Flash via audio_handler.AudioHandler
             (spe_recognition.listen_once_audio routes through it first)
  offline -> local wav2vec2 EG-AR cascade
             (3-pass: cleaned -> raw -> amplified)

Run modes:
  python new_pipeline.py                # normal wake-loop session
  python new_pipeline.py --test-audio   # 5-s mic test through Gemini, then exit
  python new_pipeline.py --check        # boot diagnostics only, then exit
"""

import os
import re
import sys
import time
from pathlib import Path


def _load_env_file():
    """Lightweight .env loader (no python-dotenv dep). Sets vars only if not
    already set in the environment."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception:
        pass


_load_env_file()

from gemini_tts import speak_arabic as speak
from spe_recognition import (
    listen_once,
    listen_once_audio,
    set_active_speaker,
    clear_active_speaker,
    heard_money_phrase,
    heard_menu_phrase,
    heard_bus_phrase,
    heard_object_phrase,
)
from speaker_id import SpeakerProfile, is_available as speaker_available

# The shared hearing module — used directly for the --test-audio path and for
# the startup health check. The actual mode-time hearing already flows through
# spe_recognition.listen_once_audio, which calls audio_handler internally.
from audio_handler import AudioHandler

# spe_recognition exposes which backend served each utterance via this counter
# triple. We snapshot it before/after each listen_once_audio call to surface
# whether the wake-word turn was served by Gemini (online) or the local
# wav2vec2 cascade (offline). Cheap module-level read, never raises.
import spe_recognition as _sr


def _backend_label_now() -> str:
    """Quick human-readable hint about which hearing backend is currently in
    play. Reflects state set by spe_recognition's most recent call."""
    if getattr(_sr, "_GEMINI_ASR_OFF", False):
        return "wav2vec2 (Gemini forced off via SV_GEMINI_ASR_OFF)"
    # Use the cool-down predicate so we always show the live truth.
    try:
        if _sr._gemini_in_cooldown():
            remaining = max(0.0, _sr._GEMINI_NEXT_RETRY_AT - time.time())
            return (
                f"wav2vec2 (Gemini cooling down, retry in {remaining:.0f}s, "
                f"streak={_sr._GEMINI_FAIL_STREAK})"
            )
    except Exception:
        pass
    return "Gemini 2.5 Flash"

# Mode modules — kept as cheap top-level imports because each one already
# defers its heavy deps (cv2 / torch / ollama / pandas) to the function call.
import money_det
import llamavisionn
import bus_guidance
import object_det


WAKE_WORDS = [
    "يا ندار", "يا نظاره", "يا نضاره", "يا نظارة",
    "يا نار","يا","يا نضارة", "يا نداره", "يا نذارة","نضاره","نداره","نضار","نضارة","ندارة"
]


def _norm(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t


def heard_wake(text: str) -> bool:
    t = _norm(text)
    return any(w in t for w in WAKE_WORDS)


def classify_choice(text: str):
    # Money / menu first because their phrases are the most specific.
    if heard_money_phrase(text):
        return "money"
    if heard_menu_phrase(text):
        return "menu"
    # Object detection — "ايه قدامي" — checked before bus because the bus
    # phrase list contains broad words like "اروح" that should not steal a
    # clear "ايه قدامي" request.
    if heard_object_phrase(text):
        return "object"
    # Bus comes last because phrases like "أروح" are broad enough that we
    # don't want them to win over a clear "فلوس" or "منيو".
    if heard_bus_phrase(text):
        return "bus"
    return None


def ask_choice():
    speak("ازاي اقدر اساعدك؟ قول فلوس، منيو، مكان، أو ايه قدامي.")
    for _ in range(4):
        # Voiceprint already enrolled by the wake word; skip per-utterance
        # re-verification on the short answer that names the mode.
        txt = listen_once(duration=5, skip_speaker_check=True)
        if txt:
            c = classify_choice(txt)
            if c:
                return c, txt
            speak("مفهمتش. قول فلوس، منيو، مكان، أو ايه قدامي.")
    return None, ""


def _enter_mode(choice, *, initial_query: str = None):
    print(f"[MAIN] entering {choice} mode")
    if choice == "money":
        money_det.run_money_mode(show_window=True)
    elif choice == "menu":
        llamavisionn.run_menu_session(cam_index=0, show_window=True)
    elif choice == "bus":
        # Pass the original utterance so the destination can be extracted
        # from "يا نظارة عايزة أروح العباسية" without a second prompt.
        bus_guidance.run_bus_guidance_mode(
            initial_query=initial_query,
            cam_index=0,
            show_window=True,
        )
    elif choice == "object":
        object_det.run_object_mode(cam_index=0, show_window=True)
    print(f"[MAIN] returned from {choice} mode")
    # Belt-and-braces settle: even after the mode joined its listener and
    # closed its windows, give the audio device a moment before the wake
    # loop opens it again. This prevents the very next "يا نظارة" from
    # being silently dropped by a still-locked mic.
    time.sleep(0.3)


def _lock_to_speaker(audio):
    """
    Enrol the voiceprint of whoever just said the wake word and install it
    as the active speaker. From this moment on, the shared listen_once
    pipeline ignores audio that doesn't match this voice — even if someone
    in the same room shouts "يا نظارة".

    Soft-fail: if Resemblyzer isn't installed, or the wake-word clip is too
    short to embed, we return an *unenrolled* profile. The ASR layer treats
    that as "no lock" and accepts every speaker, so the assistant never
    locks the legitimate user out of their own glasses.
    """
    if not speaker_available():
        print("[MAIN] voiceprint disabled (resemblyzer not installed)")
        return None
    profile = SpeakerProfile()
    ok = profile.enroll(audio) if audio is not None else False
    set_active_speaker(profile)
    if ok:
        print("[MAIN] voiceprint locked onto active speaker")
    else:
        print("[MAIN] wake-word clip too short to enrol — accepting all speakers")
    return profile


def _release_speaker(profile):
    clear_active_speaker()
    if profile is not None:
        profile.reset()


def _boot_diagnostics() -> dict:
    """
    Print a one-screen startup banner showing which subsystems are reachable.

    Returned dict can be inspected by --check; nothing is fatal here — every
    subsystem has a soft-fail path so the pipeline runs even if a check
    reports red.
    """
    status = {
        "gemini_api_key": False,
        "audio_handler":  False,
        "voiceprint":     False,
        "tts_chain":      False,
    }

    print()
    print("=" * 62)
    print("  SMART VISION - boot diagnostics")
    print("=" * 62)

    # Gemini API key
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    status["gemini_api_key"] = bool(key)
    print(f"  Gemini API key   : "
          f"{'present (len=' + str(len(key)) + ')' if key else 'MISSING'}")

    # Audio handler (Gemini 2.5 Flash hearing path)
    try:
        handler = AudioHandler(verbose=False)
        status["audio_handler"] = True
        print(f"  AudioHandler     : ready  (model={handler.model_name})")
    except Exception as e:
        print(f"  AudioHandler     : FAILED ({type(e).__name__}: {e})")

    # Voiceprint (speaker lock)
    status["voiceprint"] = speaker_available()
    print(f"  Voiceprint lock  : "
          f"{'available (resemblyzer)' if status['voiceprint'] else 'disabled (resemblyzer not installed)'}")

    # TTS chain — only check that the module imports; the actual chain is
    # self-recovering per utterance.
    try:
        import gemini_tts  # noqa: F401
        status["tts_chain"] = True
        print("  TTS chain        : Gemini -> Edge -> pyttsx3  (per-call retry)")
    except Exception as e:
        print(f"  TTS chain        : FAILED ({type(e).__name__}: {e})")

    print("=" * 62)
    print("  Hearing route:")
    print("    online  -> Gemini 2.5 Flash (audio_handler.AudioHandler)")
    print("    offline -> wav2vec2 EG-AR 3-pass cascade (auto-fallback)")
    print("=" * 62)
    print()
    return status


def _run_audio_test(duration: float = 5.0) -> None:
    """
    --test-audio entry point. Records a single 5-second mic window, sends it
    through the full Gemini-first hearing stack, prints what came back, and
    exits without entering the wake loop. Useful for verifying the pipeline
    end-to-end before a real session.
    """
    print(f"[TEST] recording {duration:.0f} seconds — say something "
          f"in Egyptian Arabic NOW")
    handler = AudioHandler(verbose=True)
    text = handler.listen_and_understand(duration=duration)
    print()
    print("=" * 62)
    print(f"  Backend used : {handler.last_backend}")
    print(f"  Heard        : {text!r}")
    print("=" * 62)
    # Round-trip through TTS so we can also confirm the speaking side works.
    if text:
        try:
            speak(f"سمعتك بتقول: {text}")
        except Exception as e:
            print(f"[TEST] TTS playback failed: {type(e).__name__}: {e}")


def main():
    diagnostics = _boot_diagnostics()
    if not diagnostics["gemini_api_key"]:
        print("[MAIN] Note: no GEMINI_API_KEY found. The pipeline will run, but "
              "hearing will use the local wav2vec2 cascade only and speech "
              "will use the offline TTS fallback.")
        print()

    print("[MAIN] starting wake-word loop")
    speak("جاهزة. قول يا نظارة. اقدر أساعدك في الفلوس، المنيو، المواصلات، أو أوصفلك اللي قدامك.")
    time.sleep(0.15)

    while True:
        print("[MAIN] waiting for wake word")
        # Capture the audio of the wake-word utterance so we can enrol the
        # voiceprint of the legitimate speaker. skip_speaker_check is True
        # here because nobody is locked in yet — anybody can wake the device.
        # listen_once_audio internally tries Gemini 2.5 Flash first; if the
        # network is down it transparently falls back to the wav2vec2 cascade.
        txt, wake_audio = listen_once_audio(duration=4.5, skip_speaker_check=True)
        if not txt:
            continue

        if not heard_wake(txt):
            continue

        print(f"[MAIN] wake word detected in: {txt!r}  "
              f"(hearing backend: {_backend_label_now()})")
        profile = _lock_to_speaker(wake_audio)
        try:
            # If the wake-word utterance also carried the intent, jump straight in.
            direct = classify_choice(txt)
            if direct:
                _enter_mode(direct, initial_query=txt)
                speak("لو محتاج حاجة تانية قولي يا نظارة.")
                time.sleep(0.15)
                continue

            result = ask_choice()
            if not result or not result[0]:
                speak("تمام. قول يا نظارة تاني لما تحتاجيني.")
                time.sleep(0.15)
                continue

            choice, follow_up = result
            _enter_mode(choice, initial_query=follow_up)
            speak("لو محتاج حاجة تانية قولي يا نظارة.")
            time.sleep(0.15)
        finally:
            # Release the lock no matter how the mode exited so the next
            # wake-word utterance can come from a different person.
            _release_speaker(profile)


if __name__ == "__main__":
    args = set(sys.argv[1:])
    if "--help" in args or "-h" in args:
        print(__doc__)
        sys.exit(0)
    if "--check" in args:
        _boot_diagnostics()
        sys.exit(0)
    if "--test-audio" in args:
        _boot_diagnostics()
        _run_audio_test(duration=5.0)
        sys.exit(0)
    main()
