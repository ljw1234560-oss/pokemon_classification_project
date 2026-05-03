import torch
import torch.nn as nn


class BaselineCNNWithBNDropoutGAPAugAdamWSchedulerLS(nn.Module):
    def __init__(self, num_classes=150, image_size=128, dropout_p=0.3):
        super().__init__()

        # M7:
        # 모델 구조는 M6와 동일
        # 차이는 학습 시 label smoothing을 사용하는 실험이라는 점
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_m7(num_classes, image_size=128, dropout_p=0.3):
    return BaselineCNNWithBNDropoutGAPAugAdamWSchedulerLS(
        num_classes=num_classes,
        image_size=image_size,
        dropout_p=dropout_p,
    )