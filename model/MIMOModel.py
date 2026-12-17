import torch
import torch.nn as nn

from .ib_layers import InformationBottleneck
from .resnet import resnet18


class MIMOModel(nn.Module):
    def __init__(self, vib=False):
        super().__init__()
        self.vib = vib
        gate = InformationBottleneck if vib else nn.Identity
        self.backbone_img = resnet18(vib)
        self.backbone_spec = resnet18(vib)
        self.n_class_emotion = 8
        self.n_class_gender = 2
        self.fc1 = nn.Linear(2000, 1000)
        self.ib1 = gate(1000)
        self.fc2 = nn.Linear(1000, 128)
        self.ib2 = gate(128)
        self.classifier = nn.Linear(128, self.n_class_emotion + self.n_class_gender)

    def forward(self, input_img, input_spec):
        y1 = self.backbone_img(input_img)
        y2 = self.backbone_spec(input_spec)
        y = torch.cat((y1, y2), dim=1)
        y = self.fc1(y)
        y = self.ib1(y)
        y = self.fc2(y)
        y = self.ib2(y)
        y = self.classifier(y)
        if self.training and self.vib:
            kld = sum(m.kld for m in self.modules() if isinstance(m, InformationBottleneck))
            return y, kld
        return y

    def predict(self, y):
        # expect input size [batch_size, n_class_emotion + n_class_gender]
        emotion = torch.argmax(y[:, : self.n_class_emotion], dim=1)
        gender = torch.argmax(y[:, self.n_class_emotion :], dim=1)

        return emotion, gender
