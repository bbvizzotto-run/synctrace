"""SyncNet reference architectures and equivalent dense visual inference.

Architecture adapted from joonson/syncnet_python at
907c0b579c2e2d83f0eae1b2ac9e720cde4e5623.
Copyright (c) 2016-present Joon Son Chung. MIT: third_party/SYNCNET_NOTICE.md.
No pretrained weights are distributed with this module.
"""

import torch
from torch import nn


class SyncNetVisual(nn.Module):
    input_key = "bgr224"

    def __init__(self):
        super().__init__()
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, (5, 7, 7), (1, 2, 2)), nn.BatchNorm3d(96), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
            nn.Conv3d(96, 256, (1, 5, 5), (1, 2, 2), (0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
            nn.Conv3d(256, 512, (1, 6, 6)), nn.BatchNorm3d(512), nn.ReLU())
        self.netfclip = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 1024))

    def forward(self, windows):
        return self.netfclip(self.netcnnlip(windows).flatten(1))

    def encode_clip(self, frames, count, batch_size=16):
        if self.training:
            raise ValueError("dense reference visual inference requires eval-mode BatchNorm")
        if count < 1 or count + 4 > len(frames) or batch_size < 1:
            raise ValueError("invalid dense visual support")
        outputs = []
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            # All layers after the first temporal kernel have temporal width 1.
            # In eval mode this equals independent five-frame windows.
            span = frames[start:stop + 4].float().permute(1, 0, 2, 3).unsqueeze(0)
            features = self.netcnnlip(span)[0, :, :, 0, 0].transpose(0, 1)
            outputs.append(self.netfclip(features))
        return torch.cat(outputs)


class SyncNetAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(1, 1),
            nn.Conv2d(64, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True), nn.MaxPool2d(3, (1, 2)),
            nn.Conv2d(192, 384, 3, padding=1), nn.BatchNorm2d(384), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 512, (5, 4)), nn.BatchNorm2d(512), nn.ReLU())
        self.netfcaud = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 1024))

    def forward(self, mfcc_windows):
        return self.netfcaud(self.netcnnaud(mfcc_windows.unsqueeze(1)).flatten(1))

    def encode_clip(self, mfcc, count, batch_size=32):
        return torch.cat([self(torch.stack([mfcc[:, t * 4:t * 4 + 20]
                                            for t in range(start, min(count, start + batch_size))]))
                          for start in range(0, count, batch_size)])
