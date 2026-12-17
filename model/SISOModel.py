import torch
import torch.nn as nn

from .resnet import resnet18


class SISOModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = resnet18()
        self.n_classes = n_classes
        self.fc = nn.Linear(1000, 128)
        self.classifier = nn.Linear(128, self.n_classes)

    def forward(self, input):
        y = self.backbone(input)
        y = self.fc(y)
        y = self.classifier(y)
        return y

    def predict(self, y):
        return torch.argmax(y, dim=1)
