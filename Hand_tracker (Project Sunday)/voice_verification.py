from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from audio_utils import AudioConfig, cosine_sim, extract_voiceprint, record_fixed
from voice_enrollment import load_voice_profile


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    score: float
    message: str


def verify_voice(
    profile_path: str | Path,
    *,
    sample_duration_s: float = 2.5,
    threshold: float = 0.70,
    cfg: AudioConfig = AudioConfig(),
) -> VerificationResult:
    enrolled, msg = load_voice_profile(profile_path)
    if enrolled is None:
        return VerificationResult(ok=False, score=0.0, message=msg)

    try:
        audio = record_fixed(sample_duration_s, cfg)
        vp = extract_voiceprint(audio, cfg)
        score = cosine_sim(enrolled, vp)
        ok = score >= float(threshold)
        return VerificationResult(ok=ok, score=float(score), message=("Voice recognized" if ok else "Voice not recognized"))
    except Exception as e:
        return VerificationResult(ok=False, score=0.0, message=f"Verification failed: {e}")

