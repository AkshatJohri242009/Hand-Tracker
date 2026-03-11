from __future__ import annotations

import dataclasses
import time
from typing import Optional, Tuple

import numpy as np


@dataclasses.dataclass(frozen=True)
class AudioConfig:
    samplerate: int = 16_000
    channels: int = 1
    dtype: str = "float32"


def normalize_audio(audio: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < eps:
        return audio
    return audio / peak


def rms(audio: np.ndarray, eps: float = 1e-12) -> float:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio * audio) + eps))


def denoise_audio(
    audio: np.ndarray,
    sr: int,
    *,
    high_pass_hz: float = 80.0,
    gate_threshold: float = 0.008,
    gate_ratio: float = 0.1,
) -> np.ndarray:
    """
    Lightweight noise reduction: high-pass filter (removes rumble) + noise gate
    (attenuates samples below gate_threshold). Does not require complete silence.
    """
    from scipy import signal as scipy_signal

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio

    # High-pass filter to remove low-frequency rumble and DC
    nyq = 0.5 * sr
    high = high_pass_hz / nyq
    if high >= 1.0:
        high = 0.99
    b, a = scipy_signal.butter(2, high, btype="high")
    audio = scipy_signal.filtfilt(b, a, audio).astype(np.float32)

    # Noise gate: attenuate samples below threshold so background counts as silence
    peak = np.max(np.abs(audio))
    if peak < 1e-9:
        return audio
    threshold = float(gate_threshold)
    ratio = float(gate_ratio)
    mask = np.abs(audio) > threshold
    out = np.where(mask, audio, audio * ratio)
    return out.astype(np.float32)


def record_fixed(duration_s: float, cfg: AudioConfig) -> np.ndarray:
    import sounddevice as sd

    frames = int(max(1, round(duration_s * cfg.samplerate)))
    audio = sd.rec(frames, samplerate=cfg.samplerate, channels=cfg.channels, dtype=cfg.dtype, blocking=True)
    audio = np.asarray(audio, dtype=np.float32)
    return audio.reshape(-1)


def record_until_silence(
    cfg: AudioConfig,
    *,
    max_duration_s: float = 12.0,
    min_duration_s: float = 0.8,
    silence_duration_s: float = 1.0,
    start_rms_threshold: float = 0.012,
    silence_rms_threshold: float = 0.010,
    block_s: float = 0.05,
) -> np.ndarray:
    """
    Records until:
    - voice is detected (RMS >= start_rms_threshold), then
    - enough trailing silence is seen (RMS <= silence_rms_threshold for silence_duration_s),
    OR max_duration_s is reached.
    """
    import sounddevice as sd

    block_frames = int(max(1, round(block_s * cfg.samplerate)))
    max_frames = int(max_duration_s * cfg.samplerate)
    min_frames = int(min_duration_s * cfg.samplerate)
    silence_frames_needed = int(silence_duration_s * cfg.samplerate)

    chunks: list[np.ndarray] = []
    total_frames = 0
    started = False
    trailing_silence = 0

    with sd.InputStream(samplerate=cfg.samplerate, channels=cfg.channels, dtype=cfg.dtype, blocksize=block_frames) as stream:
        while total_frames < max_frames:
            block, _overflowed = stream.read(block_frames)
            block = np.asarray(block, dtype=np.float32).reshape(-1)
            chunks.append(block)
            total_frames += block.size

            level = rms(block)
            if not started:
                if level >= start_rms_threshold:
                    started = True
                    trailing_silence = 0
            else:
                if level <= silence_rms_threshold:
                    trailing_silence += block.size
                else:
                    trailing_silence = 0

                if total_frames >= min_frames and trailing_silence >= silence_frames_needed:
                    break

    audio = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)
    return audio.reshape(-1)


def extract_voiceprint(
    audio: np.ndarray,
    cfg: AudioConfig,
    *,
    n_mfcc: int = 13,
) -> np.ndarray:
    """
    Returns a fixed-length voiceprint vector based on MFCC + delta + delta2,
    aggregated by (mean, std) over time.
    """
    import librosa

    y = normalize_audio(audio)
    if y.size == 0:
        return np.zeros((n_mfcc * 3 * 2,), dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=y, sr=cfg.samplerate, n_mfcc=n_mfcc)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.vstack([mfcc, d1, d2])  # (n_mfcc*3, T)

    mean = np.mean(feats, axis=1)
    std = np.std(feats, axis=1)
    vp = np.concatenate([mean, std], axis=0).astype(np.float32)
    return vp


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + eps)
    if denom <= eps:
        return 0.0
    return float(np.dot(a, b) / denom)

