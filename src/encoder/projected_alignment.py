"""Independent student projections permit visual adaptation with fixed audio."""

import torch
import torch.nn.functional as F
from torch import nn

from src.encoder.local_alignment import LocalAlignmentEncoder


class ProjectedAudio(nn.Module):
    def __init__(self, model_config, mean, std):
        super().__init__()
        if (mean.shape != (13,) or std.shape != (13,) or not torch.isfinite(mean).all()
                or not torch.isfinite(std).all() or (std <= 0).any()):
            raise ValueError("invalid frozen audio normalization")
        source = LocalAlignmentEncoder(**model_config)
        self.audio_stem, self.audio_temporal = source.audio_stem, source.audio_temporal
        self.audio_head, self.teacher_projection = source.audio_head, source.teacher_projection
        self.register_buffer("mfcc_mean", mean.clone())
        self.register_buffer("mfcc_std", std.clone())

    def load_student(self, state):
        own = self.state_dict()
        self.load_state_dict({key: (value if key in {"mfcc_mean", "mfcc_std"} else state[key])
                              for key, value in own.items()}, strict=True)

    def forward(self, raw_mfcc_windows):
        normalized = (raw_mfcc_windows - self.mfcc_mean[None, :, None]) / self.mfcc_std[None, :, None]
        tokens = self.audio_temporal(self.audio_stem(normalized)).mean(dim=1)
        latent = F.normalize(self.audio_head(tokens), dim=-1)
        return F.normalize(self.teacher_projection(latent), dim=-1)

    def encode_clip(self, mfcc, count, batch_size=32):
        return torch.cat([self(torch.stack([mfcc[:, t * 4:t * 4 + 20]
                                            for t in range(start, min(count, start + batch_size))]))
                          for start in range(0, count, batch_size)])


class ProjectedVisual(nn.Module):
    input_key = "rgb112"

    def __init__(self, model_config):
        super().__init__()
        source = LocalAlignmentEncoder(**model_config)
        self.visual_stem, self.frame_projection = source.visual_stem, source.frame_projection
        self.video_temporal, self.video_head = source.video_temporal, source.video_head
        self.teacher_projection = source.teacher_projection

    def load_student(self, state):
        self.load_state_dict({key: state[key] for key in self.state_dict()}, strict=True)

    def frame_tokens(self, frames):
        return self.frame_projection(self.visual_stem(frames))

    def from_tokens(self, tokens):
        latent = F.normalize(self.video_head(self.video_temporal(tokens).mean(dim=1)), dim=-1)
        return F.normalize(self.teacher_projection(latent), dim=-1)

    def forward(self, windows):
        batch, frames, channels, height, width = windows.shape
        tokens = self.frame_tokens(windows.reshape(batch * frames, channels, height, width))
        return self.from_tokens(tokens.reshape(batch, frames, -1))

    def encode_clip(self, frames, count, batch_size=32):
        normalized = frames.float().div(127.5).sub(1)
        tokens = torch.cat([self.frame_tokens(normalized[start:start + batch_size])
                            for start in range(0, len(frames), batch_size)])
        return torch.cat([self.from_tokens(torch.stack([tokens[t:t + 5]
                                                       for t in range(start, min(count, start + batch_size))]))
                          for start in range(0, count, batch_size)])
