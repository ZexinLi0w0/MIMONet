"""Train, compress and evaluate MIMONet."""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import AudioVisualDataset
from model import MIMOModel, SISOModel
from model.ib_layers import InformationBottleneck
from model.mtz import share_projections
from model.prune import channel_indices, prune


def build_model(config):
    kind = config["model"]
    if kind == "siso":
        return SISOModel(n_classes=8 if config["task"] == "emotion" else 2)
    model = MIMOModel(vib=kind != "mimo")
    if "indices" in config:
        prune(model, config["indices"])
    for stage, count in config.get("shared", {}).items():
        share_projections(model, stage, count)
    return model


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    model = build_model(config)
    model.load_state_dict(saved["state_dict"])
    return model, config


def save_checkpoint(path, model, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dict": model.state_dict()}, path)


def forward_batch(model, config, batch, device, alpha):
    images, specs, emotion, gender = (tensor.to(device) for tensor in batch)
    if config["model"] == "siso":
        source = images if config["source"] == "image" else specs
        target = emotion if config["task"] == "emotion" else gender
        logits = model(source)
        loss = F.cross_entropy(logits, target)
        return loss, {config["task"]: model.predict(logits) == target}

    output = model(images, specs)
    if model.training and model.vib:
        logits, kld = output
    else:
        logits = output
    loss = alpha * F.cross_entropy(logits[:, :8], emotion)
    loss += (1 - alpha) * F.cross_entropy(logits[:, 8:], gender)
    if model.training and model.vib:
        loss += config["kl_frac"] * kld

    pred_emotion, pred_gender = model.predict(logits)
    e, g = pred_emotion == emotion, pred_gender == gender
    return loss, {"emotion": e, "gender": g, "joint": e & g}


def train_epoch(model, config, loader, optimizer, args, steps=None):
    model.train()
    total_loss = samples = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        loss, _ = forward_batch(model, config, batch, args.device, args.alpha)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch[0])
        samples += len(batch[0])
        if steps is not None:
            steps -= 1
            if steps == 0:
                break
    return total_loss / samples


@torch.inference_mode()
def evaluate(model, config, loader, args):
    model.eval()
    total_loss = 0
    correct = {}
    for batch in loader:
        loss, scores = forward_batch(model, config, batch, args.device, args.alpha)
        total_loss += loss.item() * len(batch[0])
        for task, hits in scores.items():
            correct[task] = correct.get(task, 0) + hits.sum().item()
    n = len(loader.dataset)
    accuracy = {task: value / n for task, value in correct.items()}
    print(f"eval_loss={total_loss / n:.5f}", *(f"{key}={v:.2%}" for key, v in accuracy.items()))
    return accuracy


def train(model, config, train_loader, eval_loader, args):
    if config["model"] == "mimo_ib":
        gates = [
            p
            for m in model.modules()
            if isinstance(m, InformationBottleneck)
            for p in m.parameters()
        ]
        gate_params = set(gates)
        backbone = [p for p in model.parameters() if p not in gate_params]
        optimizer = torch.optim.Adam(
            [
                {"params": gates, "lr": args.ib_lr},
                {"params": backbone, "lr": args.lr or 1e-3},
            ],
            weight_decay=5e-5,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr or 1e-4)
        scheduler = None

    best = -1
    for epoch in range(args.epochs):
        loss = train_epoch(model, config, train_loader, optimizer, args)
        print(f"epoch={epoch + 1} train_loss={loss:.5f}", end=" ")
        accuracy = evaluate(model, config, eval_loader, args)
        score = accuracy[config.get("task", "emotion" if args.alpha else "gender")]
        if score > best:
            save_checkpoint(args.output, model, config)
            best = score
        if scheduler is not None:
            scheduler.step()


def merge(model, config, loader, args):
    config["shared"] = {}
    for index, stage in enumerate(("layer2", "layer3", "layer4"), start=1):
        width = getattr(model.backbone_img, stage)[0].downsample.out_channels
        count = int(width * args.degree)
        if not count:
            continue
        share_projections(model, stage, count, loader)
        config["shared"][stage] = count
        print(f"{stage} shared {count}/{width} filters")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr or 1e-4)
        steps = index * args.merge_steps
        while steps > 0:
            train_epoch(model, config, loader, optimizer, args, steps=steps)
            steps -= len(loader)
    if not config["shared"]:
        raise ValueError("Merge degree is too small to share any filters")
    config["model"] = "merged"


@torch.inference_mode()
def benchmark(model, config, args):
    model.eval()
    image = torch.randn(args.batch_size, 3, 224, 224, device=args.device)
    spec = torch.randn(args.batch_size, 3, 64, 64, device=args.device)
    inputs = (image, spec)
    if config["model"] == "siso":
        inputs = (image,) if config["source"] == "image" else (spec,)
    if args.fp16:
        model.half()
        inputs = tuple(x.half() for x in inputs)
    for _ in range(5):
        model(*inputs)
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    start = time.perf_counter()
    for _ in range(args.iterations):
        model(*inputs)
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    latency = (time.perf_counter() - start) / args.iterations
    print(f"{latency * 1000:.2f} ms/batch, {args.batch_size / latency:.2f} samples/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["train", "prune", "merge", "evaluate", "benchmark"], required=True
    )
    parser.add_argument(
        "--model",
        choices=["mimo", "mimo_ib", "siso"],
        help="Start a model or add VIB to a MIMO checkpoint",
    )
    parser.add_argument("--checkpoint", type=Path, help="Initialize from a saved checkpoint")
    parser.add_argument(
        "--output", type=Path, help="Destination checkpoint for training, pruning or merging"
    )
    parser.add_argument("--data", type=Path, help="Preprocessed dataset directory containing Core/")
    parser.add_argument("--dataset", choices=["ravdess", "cremad"], default="ravdess")
    parser.add_argument(
        "--fold", type=int, choices=range(5), default=3, help="RAVDESS validation fold"
    )
    parser.add_argument("--source", choices=["image", "spec"], default="image", help="SISO input")
    parser.add_argument(
        "--task", choices=["emotion", "gender"], default="emotion", help="SISO target"
    )
    parser.add_argument(
        "--device", type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--alpha", type=float, default=0.5, help="Emotion loss weight (gender receives 1-alpha)"
    )
    parser.add_argument(
        "--lr", type=float, help="Adam learning rate (default 1e-3 for VIB, otherwise 1e-4)"
    )
    parser.add_argument("--ib-lr", type=float, default=1e-3)
    parser.add_argument("--kl-frac", type=float, default=1e-7)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Prune gates with log alpha at or above this value",
    )
    parser.add_argument(
        "--degree", type=float, default=0.9, help="Fraction of projection filters to share"
    )
    parser.add_argument(
        "--merge-steps",
        type=int,
        default=100,
        help="Fine-tune for N, 2N, 3N batches after successive merges",
    )
    parser.add_argument(
        "--iterations", type=int, default=100, help="Timed batches in benchmark mode"
    )
    parser.add_argument("--fp16", action="store_true", help="Benchmark using half precision")
    args = parser.parse_args()
    if args.mode in ("train", "prune", "merge") and not args.output:
        parser.error("Specify --output to save the resulting checkpoint")
    if args.mode in ("train", "evaluate", "merge") and not args.data:
        parser.error("Specify --data with the preprocessed dataset directory")
    if args.mode in ("prune", "merge", "evaluate") and not args.checkpoint:
        parser.error(f"{args.mode} requires --checkpoint")
    if not 0 <= args.alpha <= 1 or not 0 < args.degree <= 1:
        parser.error("--alpha must be in [0,1] and --degree in (0,1]")
    if min(args.epochs, args.batch_size, args.iterations) < 1 or args.merge_steps < 0:
        parser.error("Use positive epochs, batch size and iterations, and nonnegative merge steps")

    if args.fp16 and args.mode != "benchmark":
        parser.error("--fp16 is supported in benchmark mode")
    if (args.lr is not None and args.lr <= 0) or args.ib_lr <= 0:
        parser.error("Learning rates must be positive")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)

    if args.checkpoint:
        model, config = load_checkpoint(args.checkpoint)
        if args.mode == "train" and args.model == "mimo_ib" and config["model"] == "mimo":
            vib = MIMOModel(vib=True)
            vib.load_state_dict(model.state_dict(), strict=False)
            model = vib
            config["model"] = "mimo_ib"
        elif args.model and args.model != config["model"]:
            parser.error("--model conflicts with the checkpoint")
    else:
        config = {"model": args.model or "mimo"}
        if config["model"] == "siso":
            config.update(source=args.source, task=args.task)
        model = build_model(config)
    model.to(args.device)
    print(
        f"{config['model']} on {args.device}, {sum(p.numel() for p in model.parameters()):,} parameters"
    )

    def data_loader(training):
        dataset = AudioVisualDataset(args.data, training, args.dataset, args.fold)
        return DataLoader(
            dataset, batch_size=args.batch_size, shuffle=training, num_workers=args.workers
        )

    if args.mode == "benchmark":
        benchmark(model, config, args)
    elif args.mode == "evaluate":
        evaluate(model, config, data_loader(False), args)
    elif args.mode == "train":
        if config["model"] == "mimo_ib":
            config["kl_frac"] = args.kl_frac
        train(model, config, data_loader(True), data_loader(False), args)
    else:
        if args.mode == "prune":
            if config["model"] != "mimo_ib":
                parser.error("Pruning requires a mimo_ib checkpoint")
            indices = channel_indices(model, args.threshold)
            model = prune(model, indices)
            config = {"model": "pruned", "indices": indices}
        else:
            if config["model"] != "pruned":
                parser.error("Merging requires a pruned checkpoint")
            merge(model, config, data_loader(True), args)
        save_checkpoint(args.output, model, config)
        print(
            f"Saved {config['model']} with {sum(p.numel() for p in model.parameters()):,} parameters"
        )


if __name__ == "__main__":
    main()
