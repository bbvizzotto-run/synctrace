"""
SyncTrace — Controlled-Severity Pseudo-Forgery Generator
=========================================================
Generates identity-preserving pseudo-forgeries from authentic videos with a
CONTINUOUS severity label (0.0 .. 1.0), enabling:
  (a) self-supervised contrastive training without synthetic deepfake labels
  (b) severity regression (novel contribution)
  (c) automatic ground truth for localization evaluation (per-region masks)

Manipulation modes:
  1. VISUAL: region-level identity-preserving replacement (donor face region
     blended into the source frame with severity-controlled alpha)
  2. AUDIO:  donor-audio blend with a controlled temporal offset. The
     training dataset uses the source clip itself as donor by default.

LEGACY (v1): with the default same-clip donor, the audio blend keeps the original
synchronized voice and adds a delayed copy, i.e. an echo, for every severity
below 1. This module is preserved only to reproduce the frozen v1 campaign.
New training must use src/data/displacement.py (policy displacement_v2).

Backends: "opencv" (Haar cascade, fast, coarse) or "mediapipe" (478-landmark
FaceMesh, precise region masks for lips / lower_face / full_face).
"""

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ForgeryRecipe:
    """Describes one pseudo-forgery with controllable severity."""
    visual_severity: float = 0.0   # 0.0 = untouched, 1.0 = full region replaced
    audio_severity: float = 0.0    # 0.0 = original audio, 1.0 = swapped audio
    audio_offset_ms: int = 0       # signed extra lip-sync jitter in ms
    visual_offset_frames: int = 0  # temporal donor offset for facial regions
    region: str = "lips"           # "lips" | "lower_face" | "full_face"
    donor_video_path: str | None = None
    rng_seed: int | None = None

    @property
    def combined_severity(self) -> float:
        return min(1.0, self.visual_severity + self.audio_severity)


@dataclass
class GeneratedForgery:
    """Output of one generation step with automatic ground truth."""
    frames: np.ndarray            # (T, H, W, 3) RGB
    audio: np.ndarray             # raw waveform
    severity: float               # ground-truth combined severity
    visual_gt_masks: np.ndarray   # (T, H, W) bool — replaced pixels
    temporal_gt: np.ndarray       # (T,) bool — manipulated frames
    region: str
    recipe: ForgeryRecipe


def _feathered_region_mask(h: int, w: int, box: tuple[float, float, float, float],
                           region: str) -> np.ndarray:
    """Builds a smooth mask for the requested facial region box."""
    x, y, bw, bh = box
    mask = np.zeros((h, w), dtype=np.float32)
    if region in ("lips", "lower_face"):
        # lips ≈ upper-middle band of the lower face; lower_face = below nose
        if region == "lips":
            top, bottom = y + bh * 0.15, y + bh * 0.60
        else:
            top, bottom = y + bh * 0.45, y + bh
        mask[int(top):int(bottom), int(x):int(x + bw)] = 1.0
    elif region == "full_face":
        mask[int(y):int(y + bh), int(x):int(x + bw)] = 1.0
    else:
        raise ValueError(f"unknown region {region}")
    return cv2.GaussianBlur(mask, (21, 21), 0)


class PseudoForgeryGenerator:
    """Deterministic (seeded) pseudo-forgery generator with region masks."""

    BACKENDS = ("opencv", "mediapipe")

    def __init__(self, backend: str = "opencv", seed: int = 42):
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}")
        self.backend = backend
        self.rng = random.Random(seed)
        self._detector = None

    def _get_mediapipe_detector(self):
        """Create FaceMesh lazily so datasets remain picklable on Windows."""
        if self._detector is None:
            from src.data.facemesh_backend import FaceMeshDetector
            self._detector = FaceMeshDetector()
        return self._detector

    # ------------------------------------------------------------------
    # 1. FACE LOCALIZATION
    # ------------------------------------------------------------------
    def _face_box(self, frame: np.ndarray) -> tuple[float, float, float, float] | None:
        """Returns (x, y, w, h) in pixels or None.

        Uses OpenCV's bundled frontal-face Haar cascade as a dependency-free
        fallback when MediaPipe is not selected.
        """
        if self.backend == "opencv":
            if not hasattr(self, "_face_detector") or self._face_detector is None:
                model = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                if not Path(model).is_file():
                    return None
                self._face_detector = cv2.CascadeClassifier(model)
            if self._face_detector.empty():
                return None
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            faces = self._face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            if len(faces) == 0:
                return None
            x, y, bw, bh = max(faces, key=lambda box: box[2] * box[3])
            return float(x), float(y), float(bw), float(bh)

        region = self._get_mediapipe_detector().detect(frame)
        if region is None:
            return None
        return region.x, region.y, region.w, region.h

    def _region_box(self, frame: np.ndarray, region: str):
        """Returns the region box via MediaPipe when available."""
        if self.backend == "mediapipe":
            r = self._get_mediapipe_detector().detect(frame)
            if r is None:
                return None
            boxes = {"lips": r.lips_box, "lower_face": r.lower_face_box,
                     "full_face": (r.x, r.y, r.w, r.h)}
            return boxes[region]
        face = self._face_box(frame)
        if face is None:
            return None
        x, y, w, h = face
        boxes = {
            "lips": (x + 0.20 * w, y + 0.60 * h, 0.60 * w, 0.22 * h),
            "lower_face": (x + 0.08 * w, y + 0.45 * h, 0.84 * w, 0.50 * h),
            "full_face": face,
        }
        return boxes[region]

    # ------------------------------------------------------------------
    # 2. VISUAL MANIPULATION
    # ------------------------------------------------------------------
    def apply_visual_manipulation(self, frame_src: np.ndarray,
                                  frame_donor: np.ndarray,
                                  recipe: ForgeryRecipe) -> tuple[np.ndarray, np.ndarray]:
        """Blend donor's facial region into src with severity-weighted alpha.

        Returns (manipulated_frame, binary_gt_mask).
        """
        h, w = frame_src.shape[:2]
        if recipe.visual_severity <= 0.0:
            return frame_src, np.zeros((h, w), dtype=bool)

        box = self._region_box(frame_src, recipe.region)
        if box is None:
            return frame_src, np.zeros((h, w), dtype=bool)

        donor_box = self._region_box(frame_donor, recipe.region)
        if donor_box is None:
            return frame_src, np.zeros((h, w), dtype=bool)

        src_crop = self._crop_box(frame_src, box)
        donor_crop = self._crop_box(frame_donor, donor_box)
        if src_crop.size == 0 or donor_crop.size == 0:
            return frame_src, np.zeros((h, w), dtype=bool)
        donor_crop = cv2.resize(donor_crop, (src_crop.shape[1], src_crop.shape[0]))

        alpha = float(np.clip(recipe.visual_severity, 0.0, 1.0))
        # Feathered region mask keeps blending boundaries realistic.
        crop_h, crop_w = src_crop.shape[:2]
        local_mask = np.zeros((crop_h, crop_w), dtype=np.float32)
        cv2.ellipse(
            local_mask, (crop_w // 2, crop_h // 2),
            (max(1, crop_w // 2 - 1), max(1, crop_h // 2 - 1)),
            0, 0, 360, 1.0, -1)
        kernel = 15 if recipe.region == "lips" else 21
        local_mask = cv2.GaussianBlur(local_mask, (kernel, kernel), 0)
        region_alpha = (local_mask * alpha)[..., None]

        blended = (src_crop * (1 - region_alpha) +
                   donor_crop * region_alpha).astype(np.uint8)

        out = frame_src.copy()
        x, y = max(0, int(box[0])), max(0, int(box[1]))
        out[y:y + src_crop.shape[0], x:x + src_crop.shape[1]] = blended

        # Ground truth marks every modified pixel, independently of opacity.
        gt = local_mask > 0.01
        full_gt = np.zeros((h, w), dtype=bool)
        full_gt[y:y + gt.shape[0], x:x + gt.shape[1]] = gt
        return out, full_gt

    @staticmethod
    def _crop_box(frame: np.ndarray, box):
        x, y, bw, bh = box
        height, width = frame.shape[:2]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(width, int(x + bw)), min(height, int(y + bh))
        return frame[y0:y1, x0:x1]

    # ------------------------------------------------------------------
    # 3. AUDIO MANIPULATION
    # ------------------------------------------------------------------
    @staticmethod
    def apply_audio_manipulation(original_audio: np.ndarray,
                                 swapped_audio: np.ndarray,
                                 sample_rate: int,
                                 recipe: ForgeryRecipe) -> np.ndarray:
        """Cross-fade original with swapped track scaled by audio severity
        and inject a lip-sync jitter proportional to severity."""
        if recipe.audio_severity <= 0.0 or swapped_audio is None:
            return original_audio

        n = len(original_audio)
        a = original_audio.astype(np.float64)
        s = np.zeros(n, dtype=np.float64)
        donor_length = min(n, len(swapped_audio))
        s[:donor_length] = swapped_audio[:donor_length]
        alpha = float(np.clip(recipe.audio_severity, 0.0, 1.0))

        shift = int(recipe.audio_offset_ms * sample_rate / 1000.0)
        # Circular displacement avoids a zero-padded edge that could become
        # an unintended shortcut for the detector.
        shifted = np.roll(s, shift)
        mixed = (1 - alpha) * a + alpha * shifted
        return mixed.astype(original_audio.dtype)

    # ------------------------------------------------------------------
    # 4. FULL CLIP GENERATION (video frames + audio)
    # ------------------------------------------------------------------
    def generate(self, src_frames: np.ndarray, src_audio: np.ndarray,
                 donor_frames: np.ndarray, donor_audio: np.ndarray,
                 sample_rate: int, recipe: ForgeryRecipe,
                 manipulate_frames_ratio: float = 0.6) -> GeneratedForgery:
        """Generate one pseudo-forgery clip with automatic GT.

        manipulate_frames_ratio: fraction of frames that receive the visual
        manipulation (the rest remain authentic, giving the evaluator a
        temporal localization signal).
        """
        t = len(src_frames)
        frames, gt_masks = [], []
        temporal_gt = np.zeros(t, dtype=bool)

        # deterministic frame selection for manipulation
        if recipe.rng_seed is not None:
            rng = random.Random(recipe.rng_seed)
        else:
            rng = self.rng
        n_manip = max(1, int(t * manipulate_frames_ratio))
        manipulated = sorted(rng.sample(range(t), n_manip))

        # A non-zero offset creates an identity-preserving lip-motion
        # mismatch when donor_frames come from the source clip itself.
        donor_idx = [
            (i + recipe.visual_offset_frames) % len(donor_frames)
            for i in range(t)
        ]

        for i in range(t):
            frame = src_frames[i].copy()
            mask = np.zeros(frame.shape[:2], dtype=bool)
            if i in manipulated:
                frame, mask = self.apply_visual_manipulation(
                    frame, donor_frames[donor_idx[i]], recipe)
            temporal_gt[i] = bool(mask.any())
            frames.append(frame)
            gt_masks.append(mask)

        audio = self.apply_audio_manipulation(
            src_audio, donor_audio, sample_rate, recipe)
        if recipe.audio_severity > 0.0:
            temporal_gt[:] = True

        visual_applied = any(mask.any() for mask in gt_masks)
        actual_visual_severity = recipe.visual_severity if visual_applied else 0.0
        actual_severity = min(1.0, actual_visual_severity + recipe.audio_severity)
        return GeneratedForgery(
            frames=np.stack(frames), audio=audio,
            severity=actual_severity,
            visual_gt_masks=np.stack(gt_masks),
            temporal_gt=temporal_gt, region=recipe.region, recipe=recipe,
        )

    # ------------------------------------------------------------------
    # 5. DATASET-LEVEL BUILDER (batch generation with recipe grid)
    # ------------------------------------------------------------------
    @staticmethod
    def default_recipe_grid(n_per_clip: int = 3,
                            severities=(0.0, 0.3, 0.6, 1.0),
                            regions=("lips", "lower_face"),
                            with_audio_swap: bool = True):
        """Produces a deterministic grid of ForgeryRecipes for a clip pair."""
        recipes = []
        for sev in severities:
            for region in regions:
                # visual-only recipes
                recipes.append(ForgeryRecipe(visual_severity=sev, region=region))
                # audio-only recipes (severity on audio side)
                if with_audio_swap:
                    recipes.append(ForgeryRecipe(audio_severity=sev))
                # combined recipe for the highest severity
                if sev == severities[-1]:
                    recipes.append(ForgeryRecipe(
                        visual_severity=sev, audio_severity=sev, region=region))
        return recipes[:n_per_clip * len(severities) * len(regions)]
