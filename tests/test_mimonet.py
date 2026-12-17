"""Data-free checks for the MIMONet training and compression pipeline."""

import tempfile
import unittest
from pathlib import Path

import torch

from main import load_checkpoint, save_checkpoint
from model import MIMOModel, SISOModel
from model.ib_layers import InformationBottleneck
from model.mtz import match_filters, share_projections
from model.prune import channel_indices, prune


class MIMONetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.inputs = (torch.randn(2, 3, 224, 224), torch.randn(2, 3, 64, 64))

    @torch.no_grad()
    def test_baselines(self):
        model = MIMOModel().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 25_509_442)
        logits = model(*self.inputs)
        self.assertEqual(logits.shape, (2, 10))
        emotion, gender = model.predict(logits)
        self.assertTrue(torch.equal(emotion, logits[:, :8].argmax(1)))
        self.assertTrue(torch.equal(gender, logits[:, 8:].argmax(1)))
        self.assertEqual(SISOModel(2).eval()(self.inputs[1]).shape, (2, 2))

    def test_vib_training(self):
        model = MIMOModel(vib=True)
        logits, kld = model(*self.inputs)
        self.assertGreater(kld.item(), 0)
        (logits.square().mean() + 1e-7 * kld).backward()
        gates = [m for m in model.modules() if isinstance(m, InformationBottleneck)]
        self.assertEqual(len(gates), 38)
        for gate in gates:
            self.assertTrue(torch.isfinite(gate.post_z_mu.grad).all())
            self.assertTrue(torch.isfinite(gate.post_z_logD.grad).all())

    def test_prune_merge_and_reload(self):
        model = MIMOModel(vib=True).eval()
        with torch.no_grad():
            for gate in model.modules():
                if isinstance(gate, InformationBottleneck):
                    gate.post_z_mu[::2] = 0
            # Exercise a fully pruned block and a second convolution with only bias.
            model.backbone_img.layer1[0].ib2.post_z_mu.zero_()
            model.backbone_spec.layer2[0].ib1.post_z_mu.zero_()
            model.backbone_spec.layer2[0].bn2.bias.fill_(0.3)
            expected = model(*self.inputs)
        indices = channel_indices(model)
        prune(model, indices)
        torch.testing.assert_close(model(*self.inputs), expected, atol=1e-6, rtol=1e-4)
        self.assertFalse(any(isinstance(m, InformationBottleneck) for m in model.modules()))

        count = 32
        before = sum(p.numel() for p in model.parameters())
        share_projections(model, "layer2", count, [(*self.inputs, None, None)])
        after = sum(p.numel() for p in model.parameters())
        self.assertEqual(before - after, count * (64 + 1))
        left = model.backbone_img.layer2[0].downsample
        right = model.backbone_spec.layer2[0].downsample
        self.assertIs(left.shared, right.shared)
        logits = model(*self.inputs)
        logits.sum().backward()
        self.assertTrue(torch.isfinite(left.shared.weight.grad).all())

        config = {"model": "merged", "indices": indices, "shared": {"layer2": count}}
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.pt"
            save_checkpoint(file, model, config)
            restored, _ = load_checkpoint(file)
        torch.testing.assert_close(restored.eval()(*self.inputs), logits, rtol=0, atol=0)
        self.assertIs(
            restored.backbone_img.layer2[0].downsample.shared,
            restored.backbone_spec.layer2[0].downsample.shared,
        )

    def test_filter_matching(self):
        a = torch.tensor([0.0, 10.0]).view(2, 1, 1, 1)
        b = torch.tensor([12.0, 1.0]).view(2, 1, 1, 1)
        hessians = torch.ones(2, 1, 1, dtype=torch.double)
        i, j, merged = match_filters(a, b, hessians, 2)
        self.assertEqual(i.tolist(), [0, 1])
        self.assertEqual(j.tolist(), [1, 0])
        torch.testing.assert_close(merged.flatten(), torch.tensor([0.5, 11.0]))
