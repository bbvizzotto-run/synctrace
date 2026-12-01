"""Small independent audio/video towers for explicit local synchrony learning.

This pilot architecture is distinct from the v1 global-centroid detector.
GroupNorm avoids dependence on batch composition at train/inference time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.encoder.mamba_ssm import MambaBlock
from src.encoder.sync_encoder import AudioStem, VisionStem


def replace_batch_norm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            setattr(module, name, nn.GroupNorm(min(8, child.num_features), child.num_features))
        else:
            replace_batch_norm(child)


class LocalAlignmentEncoder(nn.Module):
    def __init__(self, stem_embed=64, embedding_dim=128, teacher_dim=1024, d_state=8):
        super().__init__()
        self.visual_stem = VisionStem(embed=stem_embed).features
        self.visual_stem[-2] = nn.AdaptiveAvgPool2d((4, 4))
        self.frame_projection = nn.Sequential(nn.Linear(stem_embed * 16, stem_embed),
                                               nn.LayerNorm(stem_embed), nn.GELU())
        self.audio_stem = AudioStem(in_features=13, embed=stem_embed)
        replace_batch_norm(self.visual_stem)
        replace_batch_norm(self.audio_stem)
        self.video_temporal = MambaBlock(stem_embed, d_state=d_state, use_official_kernel=False)
        self.audio_temporal = MambaBlock(stem_embed, d_state=d_state, use_official_kernel=False)
        self.video_head = nn.Sequential(nn.LayerNorm(stem_embed), nn.Linear(stem_embed, embedding_dim))
        self.audio_head = nn.Sequential(nn.LayerNorm(stem_embed), nn.Linear(stem_embed, embedding_dim))
        # Shared map preserves a common audio/video target coordinate system.
        # It is used only for training and is absent from inference computation.
        self.teacher_projection = nn.Linear(embedding_dim, teacher_dim, bias=False)

    def frame_tokens(self, video_frames):
        return self.frame_projection(self.visual_stem(video_frames))

    def video_from_tokens(self, tokens):
        return F.normalize(self.video_head(self.video_temporal(tokens).mean(dim=1)), dim=-1)

    def encode_video(self, windows):
        batch, frames, channels, height, width = windows.shape
        tokens = self.frame_tokens(windows.reshape(batch * frames, channels, height, width))
        return self.video_from_tokens(tokens.reshape(batch, frames, -1))

    def encode_audio(self, mfcc_windows):
        return F.normalize(self.audio_head(self.audio_temporal(self.audio_stem(mfcc_windows)).mean(dim=1)), dim=-1)

    def encode_clip(self, frames, mfcc, batch_size=32):
        """Reuse frame CNN features across overlapping five-frame windows."""
        count = min(len(frames) - 5, 1 + (mfcc.shape[-1] - 20) // 4)
        if count < 1 or batch_size < 1:
            raise ValueError("insufficient clip support or invalid batch size")
        tokens = torch.cat([self.frame_tokens(frames[start:start + batch_size])
                            for start in range(0, len(frames), batch_size)])
        video, audio = [], []
        for offset in range(0, count, batch_size):
            starts = range(offset, min(count, offset + batch_size))
            video.append(self.video_from_tokens(torch.stack([tokens[t:t + 5] for t in starts])))
            audio.append(self.encode_audio(torch.stack([mfcc[:, t * 4:t * 4 + 20] for t in starts])))
        return torch.cat(video), torch.cat(audio)


def alignment_objective(model, video, audio_candidates, teacher_video, teacher_audio,
                        positive_index, temperature=0.1, distillation_weight=0.0):
    if temperature <= 0 or distillation_weight < 0:
        raise ValueError("temperature must be positive and distillation weight nonnegative")
    batch, candidates, bins, steps = audio_candidates.shape
    if not 0 <= positive_index < candidates:
        raise ValueError("positive index outside candidate range")
    zv = model.encode_video(video)
    za = model.encode_audio(audio_candidates.reshape(batch * candidates, bins, steps)).reshape(batch, candidates, -1)
    logits = torch.einsum("bd,bkd->bk", zv, za) / temperature
    target = torch.full((batch,), positive_index, device=video.device, dtype=torch.long)
    alignment = F.cross_entropy(logits, target)
    projected_video = F.normalize(model.teacher_projection(zv), dim=-1)
    projected_audio = F.normalize(model.teacher_projection(za), dim=-1)
    distillation = 0.5 * (
        (projected_video - F.normalize(teacher_video.detach(), dim=-1)).square().sum(-1).mean() +
        (projected_audio - F.normalize(teacher_audio.detach(), dim=-1)).square().sum(-1).mean())
    return {"loss": alignment + distillation_weight * distillation,
            "alignment_loss": alignment.detach(), "distillation_loss": distillation.detach(),
            "alignment_accuracy": (logits.argmax(-1) == target).float().mean().detach()}
