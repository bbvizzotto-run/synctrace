"""Matched-objective architecture controls, not reproductions of SOTA systems.

All controls share SyncTrace's audio and video convolutional stems, input
contract, embedding width and CML training head. No external pretraining or
deepfake labels are introduced. They isolate temporal/fusion choices.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.encoder.sync_encoder import AudioStem, VisionStem


class _AVTokens(nn.Module):
    def __init__(self, stem_embed=128, frame_size=112):
        super().__init__()
        self.audio_stem = AudioStem(embed=stem_embed)
        self.video_stem = VisionStem(embed=stem_embed, frame_size=frame_size)

    def tokens(self, audio, video):
        audio = self.audio_stem(audio)
        video = self.video_stem(video)
        audio = F.interpolate(audio.transpose(1, 2), size=video.size(1),
                              mode="linear", align_corners=False).transpose(1, 2)
        return audio, video


class AVCNN(_AVTokens):
    """Independent convolutional stems, mean pooling and late MLP fusion."""

    def __init__(self, embed_dim=256, stem_embed=128, frame_size=112, **_kwargs):
        super().__init__(stem_embed, frame_size)
        self.fusion = nn.Sequential(nn.LayerNorm(2 * stem_embed),
                                    nn.Linear(2 * stem_embed, embed_dim), nn.GELU())

    def forward(self, audio, video):
        audio, video = self.tokens(audio, video)
        return self.fusion(torch.cat([audio.mean(1), video.mean(1)], dim=-1))


class CNNLSTMTransformer(_AVTokens):
    """CNN tokens -> aligned fusion -> bidirectional LSTM -> Transformer."""

    def __init__(self, embed_dim=256, stem_embed=128, frame_size=112,
                 num_frames=16, **_kwargs):
        super().__init__(stem_embed, frame_size)
        self.align = nn.Linear(2 * stem_embed, stem_embed)
        self.lstm = nn.LSTM(stem_embed, stem_embed // 2,
                            batch_first=True, bidirectional=True)
        self.position = nn.Parameter(torch.zeros(1, num_frames, stem_embed))
        layer = nn.TransformerEncoderLayer(stem_embed, 4, 2 * stem_embed,
                                           dropout=0.0, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(stem_embed), nn.Linear(stem_embed, embed_dim))

    def forward(self, audio, video):
        audio, video = self.tokens(audio, video)
        joint = self.align(torch.cat([audio, video], dim=-1))
        # cuDNN's inference-mode RNN does not retain the state needed for
        # Grad-CAM backpropagation. Use native autograd for explanation only.
        if joint.is_cuda and not self.training and torch.is_grad_enabled():
            with torch.backends.cudnn.flags(enabled=False):
                joint, _ = self.lstm(joint)
        else:
            joint, _ = self.lstm(joint)
        joint = self.transformer(joint + self.position)
        return self.output(joint.mean(1))


class CrossModalTransformer(_AVTokens):
    """Bidirectional cross attention followed by a joint temporal Transformer."""

    def __init__(self, embed_dim=256, stem_embed=128, frame_size=112,
                 num_frames=16, **_kwargs):
        super().__init__(stem_embed, frame_size)
        self.audio_projection = nn.LayerNorm(stem_embed)
        self.video_projection = nn.LayerNorm(stem_embed)
        self.audio_position = nn.Parameter(torch.zeros(1, num_frames, stem_embed))
        self.video_position = nn.Parameter(torch.zeros(1, num_frames, stem_embed))
        self.audio_cross = nn.MultiheadAttention(stem_embed, 4, batch_first=True)
        self.video_cross = nn.MultiheadAttention(stem_embed, 4, batch_first=True)
        layer = nn.TransformerEncoderLayer(stem_embed, 4, 2 * stem_embed,
                                           dropout=0.0, activation="gelu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(stem_embed), nn.Linear(stem_embed, embed_dim))

    def forward(self, audio, video):
        audio, video = self.tokens(audio, video)
        audio = self.audio_projection(audio) + self.audio_position
        video = self.video_projection(video) + self.video_position
        audio_cross, _ = self.audio_cross(audio, video, video, need_weights=False)
        video_cross, _ = self.video_cross(video, audio, audio, need_weights=False)
        joint = torch.cat([audio + audio_cross, video + video_cross], dim=1)
        return self.output(self.transformer(joint).mean(1))
