"""Local text-to-speech synthesis via Kokoro (ONNX, ~82 MB auto-download).

Kokoro downloads its model weights automatically on first use from HuggingFace.
No API key or internet connection is required after the first run.

Available English voices (used for two-host dialogue):
  af_heart  — American female  (Host A)
  am_adam   — American male    (Host B)
"""

from __future__ import annotations

import io
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_SAMPLE_RATE = 24_000
_HOST_A_VOICE = "af_heart"   # American female
_HOST_B_VOICE = "am_adam"    # American male
_SILENCE_SECS = 0.35         # gap between dialogue turns


def _wav_bytes(audio: np.ndarray, sample_rate: int = _SAMPLE_RATE) -> bytes:
    """Encode a float32 numpy array as 16-bit PCM WAV bytes."""
    import soundfile as sf  # noqa: PLC0415

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


class Speaker:
    """Wraps a Kokoro KPipeline for single-voice TTS."""

    def __init__(
        self,
        voice: str = _HOST_A_VOICE,
        lang_code: str = "a",
        speed: float = 1.0,
    ) -> None:
        self._voice = voice
        self._lang_code = lang_code
        self._speed = speed
        self._pipeline = None

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from kokoro import KPipeline  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "kokoro is required for TTS. Install with:  pip install kokoro soundfile"
            ) from exc
        logger.info("Loading Kokoro TTS pipeline (lang=%s) …", self._lang_code)
        self._pipeline = KPipeline(lang_code=self._lang_code)
        logger.info("Kokoro TTS ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def synthesize(self, text: str, voice: Optional[str] = None) -> bytes:
        """Return 24 kHz WAV bytes for *text*."""
        self._load()
        v = voice or self._voice
        chunks: list[np.ndarray] = []
        for _, _, audio in self._pipeline(text, voice=v, speed=self._speed):
            chunks.append(audio)
        combined = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return _wav_bytes(combined)


def synthesize_dialogue(lines: list[tuple[str, str]]) -> bytes:
    """Synthesize a two-host dialogue into a single WAV file.

    Parameters
    ----------
    lines:
        List of ``(speaker_label, text)`` pairs produced by
        ``rag.qa_chain.generate_podcast_script``.
        Even-indexed lines → HOST_A voice; odd-indexed → HOST_B voice.

    Returns
    -------
    bytes
        Raw WAV bytes ready for ``st.audio(data, format="audio/wav")``.
    """
    try:
        from kokoro import KPipeline  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "kokoro is required for TTS. Install with:  pip install kokoro soundfile"
        ) from exc

    pipeline = KPipeline(lang_code="a")
    silence = np.zeros(int(_SAMPLE_RATE * _SILENCE_SECS), dtype=np.float32)
    all_audio: list[np.ndarray] = []

    for i, (_, text) in enumerate(lines):
        voice = _HOST_A_VOICE if i % 2 == 0 else _HOST_B_VOICE
        chunks: list[np.ndarray] = []
        for _, _, audio in pipeline(text, voice=voice, speed=1.0):
            chunks.append(audio)
        if chunks:
            all_audio.append(np.concatenate(chunks))
            all_audio.append(silence)

    combined = np.concatenate(all_audio) if all_audio else np.zeros(0, dtype=np.float32)
    return _wav_bytes(combined)
