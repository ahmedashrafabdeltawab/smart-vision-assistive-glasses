"""Voice input for Smart Vision.

Exposes ``listen_once(duration)`` used by ``new_pipeline.py``: records one
utterance from the default microphone and returns the Egyptian-Arabic
transcript (Google Web Speech API, requires internet). Returns an empty
string when nothing intelligible was heard.
"""
import logging

import speech_recognition as sr

LANGUAGE = "ar-EG"
_recognizer = sr.Recognizer()
_recognizer.dynamic_energy_threshold = True


def listen_once(duration: float = 4.0, language: str = LANGUAGE) -> str:
    """Listen for up to ``duration`` seconds and return the recognized text."""
    try:
        with sr.Microphone() as source:
            _recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = _recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
        return _recognizer.recognize_google(audio, language=language).strip()
    except (sr.WaitTimeoutError, sr.UnknownValueError):
        return ""
    except sr.RequestError as exc:
        logging.warning("Speech service unavailable: %s", exc)
        return ""


if __name__ == "__main__":
    print("Say something…")
    print(repr(listen_once()))
