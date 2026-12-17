# MIMONet

**MIMONet: Multi-Input Multi-Output On-Robot Deep Learning**

Accepted by *ACM Transactions on Embedded Computing Systems* (TECS) in 2026. An [earlier preprint](https://arxiv.org/abs/2307.11962) is available on arXiv.

This repository contains the PyTorch implementation of MIMONet. Two ResNet-18 encoders process a face crop and an audio spectrogram from the same time window. A shared classifier predicts the emotion and gender labels supplied by the dataset.

MIMONet compresses the network in two stages.

1. **Within each branch**, [variational information bottleneck (VIB)](https://proceedings.mlr.press/v80/dai18d.html) gates identify channels to remove. [Pruning](model/prune.py) folds batch normalization into convolutions and preserves channel positions at residual additions.
2. **Across branches**, [multi-task zipping (MTZ)](https://papers.nips.cc/paper_files/paper/2018/hash/ad8e88c0f76fa4fc8e5474384142a00a-Abstract.html) shares filters between corresponding shortcut projections. [The merge step](model/mtz.py) estimates second-order costs from training activations and fine-tunes after each merge.

## Quick start

Use Python 3.10 or newer with a compatible PyTorch build. The tests and benchmark run on CPU with random inputs. They require no dataset, pretrained weights or external services.

```bash
git clone https://github.com/ZexinLi0w0/MIMONet.git
cd MIMONet
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --mode benchmark --device cpu --batch-size 1 --iterations 10
```

The tests have been run with Python 3.10 / PyTorch 2.1.2 / NumPy 1.26.4 and Python 3.13 / PyTorch 2.15.0 / NumPy 2.5.5.

The uncompressed model has 25,509,442 parameters. To run a forward pass directly in Python, pass RGB images of shape `[N, 3, 224, 224]` and log-mel features of shape `[N, 3, 64, 64]`.

```python
import torch
from model import MIMOModel

model = MIMOModel().eval()
with torch.inference_mode():
    logits = model(torch.randn(1, 3, 224, 224), torch.randn(1, 3, 64, 64))
    emotion, gender = model.predict(logits)
```

## Prepare data

Datasets, derived features and model checkpoints are excluded from this repository. Obtain the clips from their original sources and follow each dataset's terms. Install the extra packages only if you are preprocessing raw clips.

```bash
python -m pip install -r requirements-preprocess.txt
```

### RAVDESS

Download the **Video Speech** archives for [RAVDESS](https://smartlaboratory.org/resources/speech-song-database-ravdess/) from [Zenodo](https://zenodo.org/records/1188976) and extract the actor folders under `data/ravdess/raw/`. Install FFmpeg and make sure `ffmpeg` is on your PATH. The script reads full audiovisual speech clips (`01-01-*.mp4`) and generates five actor-disjoint splits. The default is fold 3, which holds out actors 8, 17, 21, 23 and 24.

```bash
python preprocess.py --raw data/ravdess/raw --output data/ravdess
```

### CREMA-D

Use the [CREMA-D repository](https://github.com/CheyneyComputerScience/CREMA-D) with the actual media files under `AudioWAV/` and `VideoFlash/`, plus `VideoDemographics.csv`. The last 20% of sorted actor IDs form the evaluation split. Use `--dataset cremad --data data/cremad` for each command that reads data.

```bash
python preprocess.py --dataset cremad --raw data/CREMA-D --output data/cremad
```

Both pipelines pair a face crop with a 0.98-second audio window. The three feature channels are the normalized log-mel spectrogram and its first and second differences. The output directory contains `InputFaces/`, `InputSpectrograms/` and split CSVs in `Core/`. Paths in the CSVs are relative to `Core/`, so the whole directory can be moved.

The [loader](dataset.py) maps RAVDESS emotion IDs from 1–8 to 0–7. CREMA-D uses IDs 0–5 in the same eight-logit emotion head. The final two logits correspond to the dataset's binary gender labels.

## Train and compress

The following example uses RAVDESS. Each checkpoint stores its architecture and weights together. Adjust the batch size for your device. For a short pipeline check, use `--epochs 1` for each training step and `--merge-steps 1` when merging. Training selects CUDA when available and otherwise runs on CPU. Use `--device cpu` to override it.

```bash
# Train the two-branch baseline.
python main.py --mode train --model mimo --data data/ravdess \
  --epochs 2000 --batch-size 128 --lr 1e-4 --output checkpoints/mimo.pt

# Initialize from the baseline and learn channel gates.
python main.py --mode train --model mimo_ib --data data/ravdess \
  --checkpoint checkpoints/mimo.pt --epochs 400 --batch-size 128 \
  --lr 1e-3 --ib-lr 1e-3 --kl-frac 1e-7 --output checkpoints/vib.pt

# Remove masked channels and fuse batch normalization.
python main.py --mode prune --checkpoint checkpoints/vib.pt \
  --threshold 0 --output checkpoints/pruned.pt

# Share projection filters, then fine-tune the merged model.
python main.py --mode merge --data data/ravdess --degree 0.9 \
  --checkpoint checkpoints/pruned.pt --output checkpoints/merged.pt
python main.py --mode train --data data/ravdess --lr 1e-4 \
  --checkpoint checkpoints/merged.pt --output checkpoints/mimonet.pt
```

Training saves the checkpoint with the highest evaluation accuracy on emotion, or on gender when that is the only target. The default loss gives both tasks equal weight. Use `--alpha` to change the emotion weight. For a single-input, single-output baseline, train with `--model siso` and select an input (`--source image` or `--source spec`) and a target (`--task emotion` or `--task gender`).

## Evaluate and benchmark

```bash
python main.py --mode evaluate --data data/ravdess --checkpoint checkpoints/mimonet.pt
python main.py --mode benchmark --checkpoint checkpoints/mimonet.pt --batch-size 1 --iterations 100
```

Evaluation reports each task's accuracy and the fraction of pairs where both predictions are correct. The benchmark measures model execution on synthetic inputs after five warm-up batches, excluding file I/O and preprocessing. Use `--fp16` for half-precision benchmarking on supported devices. See `python main.py --help` for the full list of options.

## License

The code is available under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the ResNet backbone.

## Citation

If you use MIMONet in your research, please cite the preprint indexed by Google Scholar.

```bibtex
@article{li2023mimonet,
  title={Mimonet: Multi-input multi-output on-device deep learning},
  author={Li, Zexin and He, Xiaoxi and Li, Yufei and Yang, Wei and Thiele, Lothar and Liu, Cong},
  journal={arXiv preprint arXiv:2307.11962},
  year={2023}
}
```
