"""Checks that a pseudo-forgery cannot be recognised without comparing streams."""

from __future__ import annotations

import numpy as np
import torch

from src.engine.metrics import auroc_from_scores


def echo_score(audio: np.ndarray, sample_rate: int, min_ms: float, max_ms: float) -> float:
    """Strongest cepstral peak in a delay range, relative to its background.

    A track mixed with a delayed copy of itself has a sharp peak at that delay.
    """
    size = 2 * len(audio)
    power = np.abs(np.fft.rfft(audio, size)) ** 2
    cepstrum = np.abs(np.fft.irfft(np.log(power + 1e-8 * power.max() + 1e-20)))
    low, high = int(min_ms * sample_rate / 1000), int(max_ms * sample_rate / 1000)
    band = cepstrum[max(1, low - 8):high + 8]
    return float(band.max() / (np.median(band) + 1e-12))


def dominant_lag_ms(reference: np.ndarray, audio: np.ndarray, sample_rate: int,
                    max_ms: float) -> float:
    """Displacement at which audio best matches the synchronized original."""
    size = len(reference) + len(audio)
    correlation = np.fft.irfft(np.fft.rfft(audio, size) * np.conj(np.fft.rfft(reference, size)), size)
    reach = int(max_ms * sample_rate / 1000)
    window = np.concatenate([correlation[-reach:], correlation[:reach + 1]])
    return (int(window.argmax()) - reach) * 1000 / sample_rate


def summarize_audio(pairs, sample_rate: int, max_offset_ms: float) -> dict:
    """pairs holds (synchronized audio, manipulated audio, expected |lag| ms)."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no audio manipulation was sampled")
    limits = (40.0, max_offset_ms + 40.0)
    real = [torch.tensor([echo_score(a, sample_rate, *limits)]) for a, _, _ in pairs]
    fake = [torch.tensor([echo_score(b, sample_rate, *limits)]) for _, b, _ in pairs]
    lags = [abs(dominant_lag_ms(a, b, sample_rate, limits[1])) for a, b, _ in pairs]
    displaced = [abs(lag - expected) <= 1.0 for lag, (_, _, expected) in zip(lags, pairs)]
    return {"n_audio": len(pairs), "displaced_share": float(np.mean(displaced)),
            "still_synchronized_share": float(np.mean([lag <= 1.0 for lag in lags])),
            "echo_auroc_audio_only": auroc_from_scores(fake, real)}
