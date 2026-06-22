from __future__ import annotations

import torch
import torch.nn as nn


class FrameFeatureExtractor(nn.Module):
    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Linear(64, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)
        x = x.flatten(start_dim=1)
        x = self.projection(x)
        return x


class SimpleVideoClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, feature_dim: int = 128) -> None:
        super().__init__()
        self.frame_encoder = FrameFeatureExtractor(feature_dim=feature_dim)
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, C, H, W]
        batch_size, time_steps, channels, height, width = x.shape
        x = x.view(batch_size * time_steps, channels, height, width)
        frame_features = self.frame_encoder(x)  # [B*T, feature_dim]
        frame_features = frame_features.view(batch_size, time_steps, -1)
        video_features = frame_features.mean(dim=1)  # temporal average pooling
        logits = self.classifier(video_features)
        return logits
