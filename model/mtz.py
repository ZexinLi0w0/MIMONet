"""Multi-task zipping (MTZ) of the three matching ResNet shortcut projections."""

import torch
from torch import nn
from torch.nn import functional as F


class SharedProjection(nn.Module):
    """Use a common bank of 1x1 filters, then restore this branch's channel order."""

    def __init__(self, conv, shared, selected):
        super().__init__()
        self.shared = shared
        private = torch.ones(conv.out_channels, dtype=torch.bool, device=conv.weight.device)
        private[selected] = False
        self.weight = nn.Parameter(conv.weight[private])
        self.bias = nn.Parameter(conv.bias[private])
        order = torch.cat((selected, private.nonzero().flatten()))
        self.register_buffer("permutation", order.argsort())
        self.stride = conv.stride

    def forward(self, x):
        weight = torch.cat((self.shared.weight, self.weight))[self.permutation]
        bias = torch.cat((self.shared.bias, self.bias))[self.permutation]
        return F.conv2d(x, weight, bias, self.stride)


def _blocks(model, stage):
    return getattr(model.backbone_img, stage)[0], getattr(model.backbone_spec, stage)[0]


@torch.no_grad()
def input_hessians(model, stage, loader):
    """Accumulate per-image second moments without storing feature maps."""
    model.eval()
    device = next(model.parameters()).device
    a, b = _blocks(model, stage)
    channels = a.downsample.in_channels
    moments = torch.zeros(2, channels, channels, device=device)

    def collect(layer, inputs):
        x = inputs[0].flatten(2)
        branch = 0 if layer is a.downsample else 1
        moments[branch] += torch.bmm(x, x.transpose(1, 2)).sum(0) / x.size(2)

    hooks = [block.downsample.register_forward_pre_hook(collect) for block in (a, b)]
    count = 0
    try:
        for images, specs, _, _ in loader:
            model(images.to(device), specs.to(device))
            count += len(images)
    finally:
        for hook in hooks:
            hook.remove()
    return (moments / count).cpu().double()


def match_filters(weights_a, weights_b, hessians, count):
    """Greedily match disjoint filter pairs by their second-order merge cost."""
    a = weights_a.flatten(1).cpu().double()
    b = weights_b.flatten(1).cpu().double()
    inv_a, inv_b = torch.linalg.pinv(hessians, hermitian=True)
    h_hat = torch.linalg.pinv(inv_a + inv_b, hermitian=True)

    # Expand (a - b) H_hat (a - b)^T to avoid an out x out x in tensor.
    ah, bh = a @ h_hat, b @ h_hat
    cost = (ah * a).sum(1)[:, None] + (bh * b).sum(1) - 2 * (ah @ b.T)
    used_a, used_b = set(), set()
    pairs = []
    for flat_index in cost.flatten().argsort().tolist():
        i, j = divmod(flat_index, len(b))
        if i in used_a or j in used_b:
            continue
        pairs.append((i, j))
        used_a.add(i)
        used_b.add(j)
        if len(pairs) == count:
            break

    i, j = torch.tensor(pairs).T
    correction = (b[j] - a[i]) @ (inv_a @ h_hat).T
    merged = (a[i] + correction).to(weights_a)[:, :, None, None]
    return i, j, merged


@torch.no_grad()
def share_projections(model, stage, count, loader=None):
    """Merge a stage, or build its shared modules before restoring a checkpoint."""
    a, b = _blocks(model, stage)
    left, right = a.downsample, b.downsample
    if loader is not None:
        hessians = input_hessians(model, stage, loader)
        i, j, merged = match_filters(left.weight, right.weight, hessians, count)
    else:
        # The saved state contains the learned weights and both permutations.
        i = j = torch.arange(count)
        merged = left.weight[:count]
    i, j = i.to(left.weight.device), j.to(right.weight.device)
    shared = nn.Conv2d(left.in_channels, count, 1, device=left.weight.device)
    shared.weight.copy_(merged)
    shared.bias.copy_(left.bias[i])
    a.downsample = SharedProjection(left, shared, i)
    b.downsample = SharedProjection(right, shared, j)
