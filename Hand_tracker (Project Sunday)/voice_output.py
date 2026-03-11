from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SpeakResult:
    ok: bool
    message: str


class Speaker:
    def __init__(self, *, rate: Optional[int] = None, volume: Optional[float] = None, voice_id: Optional[str] = None):
        self._lock = threading.Lock()
        self._engine = None
        self._rate = rate
        self._volume = volume
        self._voice_id = voice_id

    def _ensure_engine(self):
        if self._engine is not None:
            return
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        if self._rate is not None:
            engine.setProperty("rate", self._rate)
        if self._volume is not None:
            engine.setProperty("volume", self._volume)
        if self._voice_id is not None:
            engine.setProperty("voice", self._voice_id)
        self._engine = engine

    def speak_blocking(self, text: str) -> SpeakResult:
        text = (text or "").strip()
        if not text:
            return SpeakResult(ok=False, message="Nothing to speak")
        try:
            with self._lock:
                self._ensure_engine()
                self._engine.say(text)
                self._engine.runAndWait()
            return SpeakResult(ok=True, message="OK")
        except Exception as e:
            return SpeakResult(ok=False, message=f"TTS failed: {e}")

    def speak_async(self, text: str) -> None:
        threading.Thread(target=self.speak_blocking, args=(text,), daemon=True).start()

