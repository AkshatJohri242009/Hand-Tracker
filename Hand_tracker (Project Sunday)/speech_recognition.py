from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from audio_utils import AudioConfig, denoise_audio, normalize_audio, record_until_silence


@dataclass(frozen=True)
class TranscriptionResult:
    ok: bool
    text: str
    message: str


class WhisperTranscriber:
    def __init__(self, model_name: str = "base"):
        self.model_name = model_name
        self._backend = None
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return

        # Primary: openai-whisper (import whisper)
        try:
            import whisper  # type: ignore

            self._model = whisper.load_model(self.model_name)
            self._backend = "openai-whisper"
            return
        except Exception:
            pass

        # Optional fallback: faster-whisper (not in requirements by default)
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._model = WhisperModel(self.model_name)
            self._backend = "faster-whisper"
            return
        except Exception as e:
            raise RuntimeError(
                "No Whisper backend available. Install `openai-whisper` (and its deps like torch + ffmpeg) "
                "or install `faster-whisper`."
            ) from e

    def transcribe_audio(
        self, audio: np.ndarray, cfg: AudioConfig, *, apply_denoise: bool = False
    ) -> TranscriptionResult:
        try:
            self._ensure_model()
            y = np.asarray(audio, dtype=np.float32).reshape(-1)
            if apply_denoise and y.size > 0:
                y = denoise_audio(y, cfg.samplerate)
            y = normalize_audio(y).astype(np.float32).reshape(-1)

            if y.size == 0:
                return TranscriptionResult(ok=False, text="", message="No audio captured")

            if self._backend == "openai-whisper":
                # whisper expects 16kHz float32 mono
                result = self._model.transcribe(y, fp16=False)
                text = (result.get("text") or "").strip()
                if not text:
                    return TranscriptionResult(ok=False, text="", message="No speech detected")
                return TranscriptionResult(ok=True, text=text, message="OK")

            if self._backend == "faster-whisper":
                segments, _info = self._model.transcribe(y, language="en")
                text = " ".join((s.text or "").strip() for s in segments).strip()
                if not text:
                    return TranscriptionResult(ok=False, text="", message="No speech detected")
                return TranscriptionResult(ok=True, text=text, message="OK")

            return TranscriptionResult(ok=False, text="", message="Unknown transcription backend")
        except Exception as e:
            return TranscriptionResult(ok=False, text="", message=f"Transcription failed: {e}")


def record_and_transcribe(
    transcriber: WhisperTranscriber,
    cfg: AudioConfig,
    *,
    max_duration_s: float = 12.0,
    silence_duration_s: float = 1.0,
    silence_rms_threshold: float = 0.012,
    start_rms_threshold: float = 0.015,
    apply_denoise: bool = True,
) -> tuple[np.ndarray, TranscriptionResult]:
    audio = record_until_silence(
        cfg,
        max_duration_s=max_duration_s,
        silence_duration_s=silence_duration_s,
        silence_rms_threshold=silence_rms_threshold,
        start_rms_threshold=start_rms_threshold,
    )
    return audio, transcriber.transcribe_audio(audio, cfg, apply_denoise=apply_denoise)

