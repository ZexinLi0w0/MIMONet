"""Fold batch normalization and remove channels selected by the trained VIB gates."""

import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

from .ib_layers import InformationBottleneck
from .resnet import BasicBlock


class RestoreChannels(nn.Module):
    """Put retained channels back at their original positions before a residual sum."""

    def __init__(self, keep, width):
        super().__init__()
        self.register_buffer("keep", keep, persistent=False)
        self.width = width

    def forward(self, x):
        if x.size(1) == self.width:
            return x
        out = x.new_zeros(x.size(0), self.width, *x.shape[2:])
        return out.index_copy_(1, self.keep, x)


class BiasOnly(nn.Module):
    """A convolution with no surviving input or output channels."""

    def __init__(self, bias, stride):
        super().__init__()
        self.bias = bias
        self.stride = stride

    def forward(self, x):
        h, w = x.shape[2:]
        s = self.stride
        return self.bias.view(1, -1, 1, 1).expand(x.size(0), -1, (h + s - 1) // s, (w + s - 1) // s)


def channel_indices(model, threshold=0.0):
    return {
        name: gate.get_mask_hard(threshold).nonzero().flatten().cpu()
        for name, gate in model.named_modules()
        if isinstance(gate, InformationBottleneck)
    }


def _slice(layer, outputs=None, inputs=None):
    if outputs is not None:
        layer.weight = nn.Parameter(layer.weight[outputs])
        layer.bias = nn.Parameter(layer.bias[outputs])
    if inputs is not None:
        layer.weight = nn.Parameter(layer.weight[:, inputs])
    if isinstance(layer, nn.Linear):
        layer.out_features, layer.in_features = layer.weight.shape
    else:
        layer.out_channels, layer.in_channels = layer.weight.shape[:2]
        if not layer.out_channels or not layer.in_channels:
            return BiasOnly(layer.bias, layer.stride[0])
    return layer


@torch.no_grad()
def prune(model, indices):
    """Compact a VIB model in place. Save indices alongside the new state dict."""
    if not model.vib:
        raise ValueError("Pruning requires a trained VIB model")
    model.eval()
    device = next(model.parameters()).device
    keep = {model.get_submodule(name): idx.to(device) for name, idx in indices.items()}
    img_width = model.backbone_img.fc.out_features
    fusion_inputs = torch.cat(
        (
            keep[model.backbone_img.fc_ib],
            keep[model.backbone_spec.fc_ib] + img_width,
        )
    )
    for net in (model.backbone_img, model.backbone_spec):
        stem = keep[net.ib1]
        width = net.conv1.out_channels
        net.conv1 = _slice(fuse_conv_bn_eval(net.conv1, net.bn1), stem)
        net.bn1 = nn.Identity()
        net.ib1 = RestoreChannels(stem, width)

        for block in [m for m in net.modules() if isinstance(m, BasicBlock)]:
            inner, outer = keep[block.ib1], keep[block.ib2]
            if not len(outer):
                inner = inner[:0]
            width = block.conv2.out_channels
            block.conv1 = _slice(fuse_conv_bn_eval(block.conv1, block.bn1), inner)
            block.conv2 = _slice(fuse_conv_bn_eval(block.conv2, block.bn2), outer, inner)
            block.bn1 = nn.Identity()
            block.bn2 = nn.Identity()
            block.ib1 = nn.Identity()
            block.ib2 = RestoreChannels(outer, width)
            if block.downsample is not None:
                block.downsample = fuse_conv_bn_eval(*block.downsample)
                block.downsample.bias.requires_grad_(True)

        net.fc = _slice(net.fc, keep[net.fc_ib])
        net.fc_ib = nn.Identity()

    model.fc1 = _slice(model.fc1, keep[model.ib1], fusion_inputs)
    model.fc2 = _slice(model.fc2, keep[model.ib2], keep[model.ib1])
    model.classifier = _slice(model.classifier, inputs=keep[model.ib2])
    model.ib1 = nn.Identity()
    model.ib2 = nn.Identity()
    model.vib = False
    return model.eval()
