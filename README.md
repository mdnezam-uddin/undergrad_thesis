# undergrad_thesis

AdapTrack-RL is a reinforcement-learning tracker built on top of the OSTrack backbone.
This repository contains training code, evaluation scripts, and configuration files used
for the undergrad thesis project.

## Repository layout
- backbone/OSTrack: upstream tracker backbone (vendored)
- configs: experiment configs
- input, perception, reward, rl, training*: core source code
- got10k_official_eval.py: GOT-10k official evaluation entry point

## Setup
Create and activate your conda environment, then install dependencies:

```bash
conda create -n adaptrack python=3.8
conda activate adaptrack
pip install -r requirements.txt
```

If you use the OSTrack CUDA 11.3 environment file, see
backbone/OSTrack/ostrack_cuda113_env.yaml.

## Datasets
Place datasets under the data/ directory. Example structure:

```
data/
  got10k/
  laSOT/
  OTB100/
  trackingnet/
```

## Training
GOT-10k training:

```bash
python training/train.py --config configs/got10k_best_output_vfinal.yaml
```

TrackingNet fine-tuning:

```bash
python training_trackingnet/train.py --config configs/trackingnet/trackingnet_train.yaml --resume checkpoints/got10k/best.pth
```

OTB100 fine-tuning:

```bash
python training_otb100/train.py --config configs/otb100/otb100_v1.yaml --resume checkpoints/trackingnet/best.pth
```

## Evaluation
GOT-10k official evaluation:

```bash
python got10k_official_eval.py --config configs/got10k_best_output_vfinal.yaml --ckpt checkpoints/stable/official_eval/best.pth --data data/got10k --split val
```

## Notes
- Large assets (datasets, checkpoints, logs, outputs) are excluded from Git.
- OSTrack is included under backbone/OSTrack and retains its original license.
