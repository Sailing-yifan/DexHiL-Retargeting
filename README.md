# DexHiL-Retargeting

DexHiL-Retargeting is a dexterous-hand retargeting toolkit adapted from the
GeoRT codebase. GeoRT provides the original geometric retargeting method; this
repository keeps that attribution and documents the changes we made for
underactuated DexHand-style hands and thumb-aware two-stage training.

## Our Contributions

The main changes in this repository are:

- Underactuated hand support through configurable `mimic` joint rules.
- DexHand left/right URDF assets and configuration files.
- Finger-root keypoints for non-thumb fingers, used by the separated trainer.
- A two-stage trainer:
  1. train index, middle, ring, and little fingers;
  2. freeze those fingers and train the thumb.
- A unified runtime loader that supports both single-IK checkpoints and
  separated `ik_other` + `ik_thumb` checkpoints.
- Cleaned deployment examples for replay and Manus/ZMQ teleoperation.

## Attribution

This repository is derived from
[GeoRT](https://github.com/facebookresearch/GeoRT), the implementation of
"Geometric Retargeting: A Principled, Ultrafast Neural Hand Retargeting
Algorithm". The original GeoRT work is credited to UC Berkeley and Meta
Platforms, Inc. and affiliates. We thank the original authors for releasing the
code and keep the original copyright headers in derived source files.

## License

Because this repository contains code adapted from GeoRT, it keeps the original
CC BY-NC 4.0 license requirements. See [LICENSE](./LICENSE) and
[NOTICE](./NOTICE.md). In short, the license permits sharing and adaptation, but
requires credit to the original creators and does not allow commercial use.

## Installation

If you already have a Python environment with PyTorch installed:

```bash
pip install trimesh open3d sapien zmq
pip install -e .
```

Or create a fresh environment:

```bash
conda create --name dexhil_retargeting python=3.8
conda activate dexhil_retargeting
pip install -r requirements.txt
pip install -e .
```

## Project Layout

```text
dexhil_retargeting/
  config/                 Robot hand configs
  env/                    Hand kinematic model and viewer
  mocap/                  Replay, MediaPipe, and Manus examples
  trainer.py              Single-stage trainer
  trainer_separated.py    Two-stage non-thumb/thumb trainer
  export.py               Runtime checkpoint loader
assets/
  allegro_left/
  allegro_right/
  dexhand_left/
  dexhand_right/
```

Generated data, checkpoints, and local build outputs are intentionally ignored
by Git.

## Training

Single-stage training:

```bash
python ./dexhil_retargeting/trainer.py \
  -hand allegro_right \
  -human_data human_alex \
  -ckpt_tag dexhil_allegro
```

Two-stage DexHand training:

```bash
python ./dexhil_retargeting/trainer_separated.py \
  -hand dexhand_right \
  -human_data YOUR_DATASET \
  -ckpt_tag dexhand_sep \
  --other_epoch 500 \
  --thumb_epoch 500
```

For underactuated hands, add a `mimic` section to the hand config. The trainer
learns only independent joints, then expands coupled joints before neural FK and
deployment.

## Deployment

```python
import dexhil_retargeting as dexhil

model = dexhil.load_model("dexhand_sep")
qpos = model.forward(hand_keypoints)
```

Replay visualization:

```bash
python ./dexhil_retargeting/mocap/replay_evaluation.py \
  -hand dexhand_right \
  -ckpt_tag dexhand_sep \
  -data YOUR_DATASET
```

Separated checkpoints are loaded with the same `load_model` API. The loader
automatically detects whether a checkpoint directory contains `last.pth` or
`ik_other_last.pth` + `ik_thumb_last.pth`.

## Adding a New Hand

1. Put the URDF and meshes under `assets/YOUR_HAND_NAME/`.
2. Add `dexhil_retargeting/config/YOUR_HAND_NAME.json`.
3. Define `joint_order`, `fingertip_link`, and optional `mimic` rules.
4. For two-stage training, also define `fingerroot_link` for the non-thumb
   fingers.

You can visualize a hand config with:

```bash
python ./dexhil_retargeting/env/hand.py --hand YOUR_HAND_NAME
```
