"""
Speaker voice-lock — only the person who said the wake word "يا نظارة" is
heard until the mode exits. Built on top of Resemblyzer (lazy import).

If Resemblyzer isn't installed, the module degrades gracefully:
  - is_available() returns False
  - SpeakerProfile.enroll() returns False
  - SpeakerProfile.matches() returns (True, 1.0) so the rest of the system
    keeps working without any voice gating.

This module never speaks, never opens a mic. It only operates on raw float32
audio that the speech-recognition layer already captures.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np

# Resemblyzer pulls in `webrtcvad`, which still uses the deprecated
# `pkg_resources` API. The warning is noisy at startup but harmless — squelch
# it before the transitive import fires.
warnings.filterwarnings(
    "ignore",
    message=r".*pkg_resources is deprecated.*",
    category=UserWarning,
)

try:
    from resemblyzer import VoiceEncoder, preprocess_wav  # type: ignore
    _RESEMBLYZER_AVAILABLE = True
except Exception:
    _RESEMBLYZER_AVAILABLE = False
    VoiceEncoder = None     # type: ignore
    preprocess_wav = None   # type: ignore


_ENCODER: Optional["VoiceEncoder"] = None


def _encoder():
    """Lazy singleton — load the encoder only the first time we actually need it."""
    global _ENCODER
    if _ENCODER is None and _RESEMBLYZER_AVAILABLE:
        _ENCODER = VoiceEncoder("cpu", verbose=False)
    return _ENCODER


def is_available() -> bool:
    """True iff Resemblyzer is importable in this environment."""
    return _RESEMBLYZER_AVAILABLE


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a)) + 1e-9
    nb = float(np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / (na * nb))


def _env_off(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


class SpeakerProfile:
    """
    Rolling voiceprint for the active speaker.

    After enrollment, .matches(audio) returns (ok, similarity). The profile
    keeps a rolling mean over the last `max_samples` accepted embeddings, so
    moderate drift (cough, whisper, mic distance change) doesn't lock the
    user out of their own glasses.

    Two safety mechanisms make this usable in real rooms:

      1. **Warming-up phase**: for the first `warmup_accepts` utterances after
         enrollment we use a looser threshold and aggressively update the
         rolling mean. A 1-second wake-word clip gives a noisy initial
         embedding; the warm-up lets the profile stabilize on real command
         audio before the strict threshold kicks in.

      2. **Soft-fail**: if Resemblyzer isn't installed, the clip is too short
         to embed, or the embedding pass raised — accept the utterance.
         False rejects are worse than false accepts for a blind user alone
         in a room.

    Env-var overrides (read at construction time):
      - SV_SPEAKER_OFF=1   → disable the lock entirely (matches always True)
      - SV_SPEAKER_LOOSE=1 → force the loose warm-up threshold permanently
    """

    def __init__(
        self,
        threshold: float = 0.60,           # was 0.72 — too strict in real rooms
        warmup_threshold: float = 0.50,    # used during first N accepted utterances
        warmup_accepts: int = 3,           # warm-up length
        min_audio_sec: float = 0.5,        # short wake words still enrol
        max_samples: int = 7,              # rolling mean over last N
        update_on_match: bool = True,
        borderline_margin: float = 0.05,   # |sim - threshold| within this = "borderline"
        relax_after_rejects: int = 3,      # after N consecutive rejects, relax
        relax_step: float = 0.05,          # each relaxation lowers threshold by
        relax_floor: float = 0.40,         # never let threshold drop below this
    ):
        self._force_off   = _env_off("SV_SPEAKER_OFF")
        self._force_loose = _env_off("SV_SPEAKER_LOOSE")
        self.threshold = threshold
        self.warmup_threshold = warmup_threshold
        self.warmup_accepts = warmup_accepts
        self.min_audio_sec = min_audio_sec
        self.max_samples = max_samples
        self.update_on_match = update_on_match
        self.borderline_margin = borderline_margin
        self.relax_after_rejects = relax_after_rejects
        self.relax_step = relax_step
        self.relax_floor = relax_floor
        self._embeddings: list[np.ndarray] = []
        self._mean: Optional[np.ndarray] = None
        self._accepts: int = 0
        self._consecutive_rejects: int = 0
        self.last_similarity: float = 0.0

    @property
    def enrolled(self) -> bool:
        return self._mean is not None

    @property
    def is_warming_up(self) -> bool:
        return self._accepts < self.warmup_accepts

    @property
    def effective_threshold(self) -> float:
        if self._force_loose:
            return self.warmup_threshold
        return self.warmup_threshold if self.is_warming_up else self.threshold

    def _embed(self, audio: np.ndarray, fs: int) -> Optional[np.ndarray]:
        if not _RESEMBLYZER_AVAILABLE or audio is None or audio.size == 0:
            return None
        if audio.size / float(fs) < self.min_audio_sec:
            return None
        try:
            wav = preprocess_wav(audio.astype(np.float32), source_sr=fs)
            return _encoder().embed_utterance(wav)
        except Exception as e:
            print(f"[speaker_id] embed failed: {type(e).__name__}: {e}")
            return None

    def enroll(self, audio: np.ndarray, fs: int = 16000) -> bool:
        """Lock onto the speaker that produced this audio. Re-enrolling resets
        the warm-up counter, the reject counter, and any threshold relaxation
        so the profile re-stabilizes cleanly."""
        if self._force_off:
            return False
        emb = self._embed(audio, fs)
        if emb is None:
            return False
        self._embeddings = [emb]
        self._mean = emb.copy()
        self._accepts = 0
        self._consecutive_rejects = 0
        return True

    def matches(self, audio: np.ndarray, fs: int = 16000) -> tuple[bool, float]:
        """
        Returns (accepted, similarity).

        Two safety nets in addition to the warming-up phase:

          1. Borderline accept: if similarity is within `borderline_margin`
             of the current effective threshold AND the user has been
             rejected at least twice in a row, accept the utterance and let
             it drag the rolling mean toward the user's current voice.
             This recovers from drift the user themselves caused (cough,
             mic distance change, different posture).

          2. Auto-relax: after `relax_after_rejects` consecutive rejects,
             permanently lower the threshold by `relax_step` (with floor
             `relax_floor`). Never strands the legitimate user.
        """
        if self._force_off or not self.enrolled or not _RESEMBLYZER_AVAILABLE:
            return True, 1.0
        emb = self._embed(audio, fs)
        if emb is None:
            return True, 0.0

        sim = _cosine(self._mean, emb)
        self.last_similarity = sim
        thresh = self.effective_threshold

        # Strict accept path.
        if sim >= thresh:
            if self.update_on_match:
                self._push(emb)
                self._accepts += 1
            self._consecutive_rejects = 0
            return True, sim

        # Borderline-accept path: within `borderline_margin` of threshold AND
        # the user has been rejected twice already → almost-certainly the
        # legitimate user with mic-distance / posture drift. Accept and let
        # the rolling mean adapt.
        if (
            self._consecutive_rejects >= 2
            and (thresh - sim) <= self.borderline_margin
            and self.update_on_match
        ):
            print(
                f"[speaker_id] borderline accept "
                f"(sim={sim:.2f} ~ threshold {thresh:.2f}, "
                f"after {self._consecutive_rejects} rejects)"
            )
            self._push(emb)
            self._accepts += 1
            self._consecutive_rejects = 0
            return True, sim

        # Hard reject — but bump the counter and consider relaxing.
        self._consecutive_rejects += 1
        if (
            self._consecutive_rejects >= self.relax_after_rejects
            and self.threshold > self.relax_floor
        ):
            old = self.threshold
            self.threshold = max(self.relax_floor, self.threshold - self.relax_step)
            print(
                f"[speaker_id] threshold auto-relaxed "
                f"{old:.2f} -> {self.threshold:.2f} "
                f"after {self._consecutive_rejects} consecutive rejects"
            )
            self._consecutive_rejects = 0   # give the new threshold a chance
        return False, sim

    def _push(self, emb: np.ndarray) -> None:
        self._embeddings.append(emb)
        if len(self._embeddings) > self.max_samples:
            self._embeddings.pop(0)
        self._mean = np.mean(np.stack(self._embeddings, axis=0), axis=0)

    def reset(self) -> None:
        self._embeddings.clear()
        self._mean = None
        self._accepts = 0
        self._consecutive_rejects = 0
        self.last_similarity = 0.0
