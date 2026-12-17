"""Channel-wise variational information bottlenecks for convolutional and dense layers."""

import math

import torch
from torch import nn


class InformationBottleneck(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.post_z_mu = nn.Parameter(torch.empty(dim).normal_(1, 0.01))
        self.post_z_logD = nn.Parameter(torch.empty(dim).normal_(-9, 0.01))
        self.epsilon = 1e-8

    def get_mask_hard(self, threshold=0.0):
        log_alpha = self.post_z_logD - torch.log(self.post_z_mu.square() + self.epsilon)
        return log_alpha < threshold

    def forward(self, x):
        if self.training:
            noise = x.new_empty(x.shape[0], x.shape[1]).normal_()
            scale = self.post_z_mu + noise * (0.5 * self.post_z_logD).exp()
            ratio = self.post_z_mu.square() / (self.post_z_logD.exp() + self.epsilon)
            self.kld = 0.5 * torch.log1p(ratio).sum() * math.prod(x.shape[2:])
        else:
            scale = self.get_mask_hard()
        # A channel uses the same sample at every spatial position.
        return x * scale.view(-1, x.shape[1], *([1] * (x.ndim - 2)))
