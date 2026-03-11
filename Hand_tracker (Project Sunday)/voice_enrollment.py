from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from audio_utils import AudioConfig, extract_voiceprint, record_fixed


@dataclass(frozen=True)
class EnrollmentResult:
    ok: bool
    message: str
    voiceprint: Optional[np.ndarray] = None


def enroll_voice(
    profile_path: str | Path,
    *,
    duration_s: float = 4.0,
    cfg: AudioConfig = AudioConfig(),
) -> EnrollmentResult:
    """
    Records a short enrollment clip and stores a simple voiceprint locally.
    """
    profile_path = Path(profile_path)
    try:
        audio = record_fixed(duration_s, cfg)
        vp = extract_voiceprint(audio, cfg)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        with profile_path.open("wb") as f:
            pickle.dump(
                {
                    "samplerate": cfg.samplerate,
                    "channels": cfg.channels,
                    "voiceprint": vp,
                },
                f,
            )
        return EnrollmentResult(ok=True, message=f"Voice enrolled and saved to {profile_path}", voiceprint=vp)
    except Exception as e:
        return EnrollmentResult(ok=False, message=f"Enrollment failed: {e}")


def load_voice_profile(profile_path: str | Path) -> Tuple[Optional[np.ndarray], str]:
    profile_path = Path(profile_path)
    if not profile_path.exists():
        return None, f"Voice profile not found at {profile_path}"
    try:
        with profile_path.open("rb") as f:
            data = pickle.load(f)
        vp = data.get("voiceprint")
        if vp is None:
            return None, "Voice profile is missing voiceprint data"
        vp = np.asarray(vp, dtype=np.float32).reshape(-1)
        return vp, "OK"
    except Exception as e:
        return None, f"Failed to load voice profile: {e}"

