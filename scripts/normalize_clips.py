"""Cut the window with most speech and re-encode it at a constant frame rate.

Every clip of an external dataset passes through the same command, whatever its
label. The result starts at time zero in both streams, so the readers used by
the registered protocols work on it without changes. Needs ffmpeg, not torch.
"""

from __future__ import annotations

import subprocess
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

# Late streams are padded from the start of the recording: their offset is real.
AUDIO_FILTER = "aresample={rate}:async=1:first_pts=0"


def _ffmpeg(*arguments) -> bytes:
    command = ["ffmpeg", "-y", "-nostdin", "-loglevel", "error", *map(str, arguments)]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip()[-300:] or "ffmpeg failed")
    return result.stdout


def read_audio(path: Path, rate: int) -> np.ndarray:
    raw = _ffmpeg("-i", path, "-map", "0:a:0", "-af", AUDIO_FILTER.format(rate=rate), "-ac", 1, "-f", "s16le", "-")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0


def window_start(audio: np.ndarray, rate: int, rule: dict) -> float:
    """Start, in seconds, of the loudest window; the earliest one on ties."""
    step = round(rule["level_frame_s"] * rate)
    frames = audio[:len(audio) // step * step].reshape(-1, step)
    level = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    if not len(level) or level.max() <= -119:
        raise RuntimeError("silent audio track")
    total = np.concatenate([[0.0], np.cumsum(np.maximum(level - level.max(), rule["level_floor_db"]))])
    width, hop = (round(rule[name] / rule["level_frame_s"]) for name in ("duration_s", "grid_s"))
    last = len(level) - width - round(rule["context_s"] / rule["level_frame_s"])
    starts = np.arange(0, max(last, 0) + 1, hop)
    if len(starts) == 1:
        return 0.0
    mean = np.round((total[starts + width] - total[starts]) / width, 6)
    return float(starts[int(mean.argmax())] * rule["level_frame_s"])


def normalize(source: Path, target: Path, rule: dict, encoding: dict) -> float:
    """Write the chosen window to target (Matroska, whatever its suffix)."""
    rate, fps = encoding["sample_rate"], encoding["fps"]
    start = window_start(read_audio(source, rate), rate, rule)
    target.parent.mkdir(parents=True, exist_ok=True)
    _ffmpeg("-ss", f"{start:.3f}", "-i", source, "-t", rule["duration_s"] + rule["context_s"],
            "-map", "0:v:0", "-map", "0:a:0", "-ac", 1, "-af", AUDIO_FILTER.format(rate=rate),
            "-vf", f"fps={fps}:start_time=0,crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", encoding["crf"], "-pix_fmt", "yuv420p", "-threads", 1,
            "-c:a", "pcm_s16le", "-f", "matroska", target)
    return start


def normalize_all(rows: list[dict], source_root: Path, target_root: Path, rule: dict, encoding: dict,
                  workers: int) -> tuple[list[dict], list[dict]]:
    """Write every row at its relative path; returns usable and failed rows."""
    def one(row):
        try:
            return {**row, "window_start_s": normalize(source_root / row.get("source_path", row["relative_path"]),
                                                       target_root / row["relative_path"], rule, encoding)}
        except RuntimeError as error:
            return {**row, "reason": f"normalization: {error}"}

    done = []
    with ThreadPool(workers) as pool:
        for number, row in enumerate(pool.imap(one, rows), 1):
            done.append(row)
            if number % 200 == 0 or number == len(rows):
                print(f"METRIC normalized={number}/{len(rows)}", flush=True)
    return [row for row in done if "reason" not in row], [row for row in done if "reason" in row]
