"""
audio_handler.py
================

Real-time microphone capture + Egyptian-Arabic speech understanding
through Google Gemini 2.5 Flash, with a clean offline fallback hook
for the project's legacy on-device ASR.

Public API
----------
    handler = AudioHandler()                          # uses GEMINI_API_KEY from .env
    text = handler.listen_and_understand(duration=5)  # → Egyptian-Arabic text

The class is standalone — import it from any orchestration script.
The offline fallback lives in `process_audio_offline_legacy(audio)`;
paste the existing local ASR call inside that function (see comment).

Online behaviour: Gemini 2.5 Flash with a strong Egyptian-Cairene
system instruction transcribes the user's voice in the natural dialect
(no MSA, no English translation).

Offline behaviour: any failure on the Gemini path — missing key, no
network, timeout, quota error, malformed response — automatically
routes the same recording into `process_audio_offline_legacy`.

Dependencies (all already in the project venv):
    sounddevice, numpy, google-genai
"""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd


# ============================================================================
# .env loader — no python-dotenv dependency
# ============================================================================

def _load_env_file() -> None:
    """Read the project's .env into os.environ if present."""
    here = Path(__file__).resolve().parent
    env_path = here / ".env"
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
        # Never let a malformed .env block import-time.
        pass


_load_env_file()


# ============================================================================
# Egyptian-Cairene system instruction — pinned for every Gemini call
# ============================================================================

EGYPTIAN_ARABIC_SYSTEM_INSTRUCTION = (
    "انت مساعد ذكي بيتكلم باللهجة المصرية القاهرية بطلاقة كاملة.\n"
    "\n"
    "دورك تفهم اللي المستخدم بيقوله بالظبط حتى لو استخدم:\n"
    "  - كلمات عامية مصرية (عايز، عاوز، ايه، ازاي، امتى، ليه، فين، ده، دي).\n"
    "  - اختصارات شارع (مش، مالوش، خلاص، بس، طب، اوكي، يلا).\n"
    "  - مصطلحات وتعبيرات شعبية.\n"
    "  - خلط بين العربي والانجليزي (Code-switching) لو حصل.\n"
    "\n"
    "قواعد التفريغ (transcription):\n"
    "  1. اكتب الكلام بالظبط زي ما اتقال — باللهجة المصرية، مش الفصحى.\n"
    "  2. ما تترجمش لانجليزي، وما تحوّلش لـ Modern Standard Arabic.\n"
    "  3. لو الصوت فاضي أو مفيش كلام مفهوم، رجّع نص فاضي تماماً.\n"
    "  4. ما تخترعش كلام، وما تضيفش شرح أو علامات ترقيم زيادة.\n"
    "  5. ما تكتبش شي مثل «المستخدم قال:» — اكتب الكلام نفسه على طول.\n"
    "\n"
    "هدفك الأساسي: تفريغ دقيق وأمين للهجة المصرية الطبيعية."
)


# ============================================================================
# AudioHandler — the importable class
# ============================================================================

class AudioHandler:
    """
    Capture microphone audio and understand it via Gemini 2.5 Flash, with
    automatic fallback to a local legacy ASR when the API is unreachable.

    Parameters
    ----------
    model_name : str
        Which Gemini model to call. Default `"gemini-2.5-flash"`.
    sample_rate : int
        Microphone sampling rate in Hz. Default 16 000.
    channels : int
        Microphone channel count. Default 1 (mono).
    api_key : str | None
        Optional override for the Gemini API key. If omitted, the key is
        read from the GEMINI_API_KEY (or GOOGLE_API_KEY) environment
        variable populated from `.env`.

    Typical usage from the main orchestrator:
        handler = AudioHandler()
        utterance = handler.listen_and_understand(duration=5)
        if utterance:
            ...route to mode...
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        sample_rate: int = 16000,
        channels: int = 1,
        api_key: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.channels = channels
        self.verbose = verbose
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        self._client = None  # lazy — only constructed on first call
        # Stats useful for orchestrators that want to display network status.
        self.last_backend: str = "uninitialized"  # "gemini" / "legacy" / "error"
        self.consecutive_failures: int = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def listen(self, duration: float = 5.0) -> np.ndarray:
        """
        Block-record `duration` seconds of audio.

        Returns
        -------
        np.ndarray
            float32 mono signal in the range [-1, 1].
        """
        if self.verbose:
            print(f"[AUDIO] recording {duration:.1f}s @ {self.sample_rate} Hz ...")
        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
        )
        sd.wait()
        return audio.flatten()

    def listen_and_understand(self, duration: float = 5.0) -> str:
        """
        Record from the microphone, send to Gemini 2.5 Flash, return text.

        On ANY failure (missing key, no network, timeout, malformed
        response), the same captured audio is forwarded to
        `process_audio_offline_legacy()`, which is the integration point
        for the project's local wav2vec2 cascade.

        Returns
        -------
        str
            The recognized Egyptian-Arabic text, or `""` on silent input.
        """
        # ---- 1. capture --------------------------------------------------
        try:
            audio = self.listen(duration)
        except Exception as exc:
            print(f"[AUDIO] microphone capture failed: "
                  f"{type(exc).__name__}: {exc}")
            self.last_backend = "error"
            return process_audio_offline_legacy(None)

        # Silence gate — never burn a Gemini call on an empty buffer.
        if audio.size == 0 or float(np.max(np.abs(audio))) < 0.005:
            if self.verbose:
                print("[AUDIO] silent buffer — returning empty.")
            return ""

        # ---- 2. try Gemini ----------------------------------------------
        try:
            text = self.transcribe_with_gemini(audio)
            self.consecutive_failures = 0
            self.last_backend = "gemini"
            if self.verbose:
                print(f"[AUDIO] (gemini) -> {text!r}")
            return text
        except Exception as exc:
            self.consecutive_failures += 1
            self.last_backend = "legacy"
            print(f"[AUDIO] Gemini path failed "
                  f"({type(exc).__name__}: {str(exc)[:120]})")
            print("[AUDIO] >>> switching to offline legacy fallback <<<")
            return process_audio_offline_legacy(audio)

    # ------------------------------------------------------------------ #
    # Gemini call
    # ------------------------------------------------------------------ #

    def transcribe_with_gemini(self, audio: np.ndarray) -> str:
        """
        Send the recorded audio to Gemini 2.5 Flash and return the
        transcription in Egyptian-Arabic dialect.

        Raises
        ------
        RuntimeError
            If no API key is available in the environment.
        Exception
            Any underlying networking / SDK error is propagated so the
            caller (`listen_and_understand`) can route it to the offline
            fallback.
        """
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set; cannot use Gemini path."
            )

        # Lazy SDK import keeps module-import-time light.
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        from google.genai import types  # noqa: WPS433

        wav_bytes = self._encode_wav(audio)

        resp = self._client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(
                    data=wav_bytes,
                    mime_type="audio/wav",
                ),
                # Short user-turn instruction; the heavy lifting is in
                # the system_instruction above.
                "فرّغ الصوت ده باللهجة المصرية القاهرية، نص واحد فقط من غير "
                "أي شرح. لو الصوت فاضي أو مش واضح رجّع نص فاضي.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=EGYPTIAN_ARABIC_SYSTEM_INSTRUCTION,
                temperature=0.0,        # deterministic for ASR
                response_modalities=["TEXT"],
            ),
        )
        return (resp.text or "").strip()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _encode_wav(self, audio: np.ndarray) -> bytes:
        """
        Encode a float32 mono numpy array as 16-bit PCM WAV bytes that
        Gemini's audio input modality accepts.
        """
        pcm16 = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)               # 16-bit
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()


# ============================================================================
# OFFLINE FALLBACK
#
# This is the function that runs whenever the Gemini path cannot be reached
# (no internet, missing key, quota error, API timeout, ...). The point of
# keeping it as a top-level function is so you can paste the existing local
# Egyptian-Arabic ASR call here in one place and every importer of this
# module immediately picks up the change.
#
# HOW TO PLUG IN THE LEGACY ON-DEVICE ASR:
# ----------------------------------------
#   1. Make sure `spe_recognition.py` (the project's wav2vec2 cascade) is
#      importable from wherever you call AudioHandler from.
#   2. Replace the body of this function with:
#
#         from spe_recognition import listen_once_audio
#         if audio is None:
#             # Capture path failed — let the legacy module record its
#             # own window.
#             text, _ = listen_once_audio(
#                 duration=4.0, skip_speaker_check=True,
#             )
#             return text
#         # Otherwise pipe the already-captured audio through the cascade.
#         # (Add a helper in spe_recognition that accepts pre-captured audio
#         # if you do not have one yet — the 3-pass cascade is fine to
#         # expose via a new public function.)
#         from spe_recognition import _transcribe, _get_asr
#         return _transcribe(_get_asr(), audio, fs=16000, label="legacy")
#
# Until you make that change, the function just logs and returns "" so
# you can wire the whole pipeline end-to-end without internet access.
# ============================================================================

def process_audio_offline_legacy(audio: Optional[np.ndarray]) -> str:
    """
    Offline fallback called whenever Gemini cannot be reached.

    Parameters
    ----------
    audio : np.ndarray | None
        The already-captured audio. May be `None` if the microphone
        capture itself failed before we got any samples.

    Returns
    -------
    str
        The recognized Egyptian-Arabic text, or `""` if the legacy
        backend cannot recognize anything.
    """
    print("[AUDIO] >>> OFFLINE FALLBACK ENGAGED <<<")
    print("[AUDIO] paste your legacy ASR call here (see comment above).")
    if audio is not None:
        print(f"[AUDIO] (legacy would process {audio.size} samples "
              f"= {audio.size / 16000:.2f} s)")
    return ""


# ============================================================================
# Stand-alone smoke test
# ============================================================================

if __name__ == "__main__":
    print("AudioHandler standalone test")
    print(f"  model     : gemini-2.5-flash")
    print(f"  API key   : {'present' if os.getenv('GEMINI_API_KEY') else 'MISSING'}")
    print()
    print("Speak in Egyptian Arabic for 5 seconds ...")
    handler = AudioHandler()
    text = handler.listen_and_understand(duration=5.0)
    print()
    print("=" * 60)
    print(f"Recognized: {text!r}")
    print(f"Backend used: {handler.last_backend}")
    print("=" * 60)
