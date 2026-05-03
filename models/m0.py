import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=150, image_size=128):
        super().__init__()

        # M0:
        # Conv -> ReLU -> MaxPool 를 3번 반복하는 가장 기본적인 CNN
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        # image_size에 따라 flatten 차원이 달라지므로 dummy tensor로 자동 계산
        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            feat = self.features(dummy)
            flat_dim = feat.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_m0(num_classes, image_size=128):
    return BaselineCNN(num_classes=num_classes, image_size=image_size)