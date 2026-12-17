"""ResNet-18 with optional VIB gates. Adapted from TorchVision (see THIRD_PARTY_NOTICES.md)."""

import torch
from torch import nn

from .ib_layers import InformationBottleneck


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride, gate):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU()
        self.ib1 = gate(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.ib2 = gate(planes)
        self.downsample = None
        if stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.ib1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ib2(out)
        return self.relu(out + identity)


class ResNet(nn.Module):
    def __init__(self, vib=False):
        super().__init__()
        gate = InformationBottleneck if vib else nn.Identity
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.ib1 = gate(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 1, gate)
        self.layer2 = self._make_layer(64, 128, 2, gate)
        self.layer3 = self._make_layer(128, 256, 2, gate)
        self.layer4 = self._make_layer(256, 512, 2, gate)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 1000)
        self.fc_ib = gate(1000)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _make_layer(inplanes, planes, stride, gate):
        return nn.Sequential(
            BasicBlock(inplanes, planes, stride, gate),
            BasicBlock(planes, planes, 1, gate),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.ib1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return self.fc_ib(x)


def resnet18(vib=False):
    return ResNet(vib)
