# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import time
from pathlib import Path

import numpy as np
import torch

from dexhil_retargeting.model import GroupIKModel, IKModel
from dexhil_retargeting.utils.config_utils import (
    load_json,
    parse_config_joint_limit,
    parse_config_keypoint_info,
)
from dexhil_retargeting.utils.path import get_checkpoint_root


class DexHiLRetargetingModel:
    """
    Runtime wrapper for both checkpoint formats:
      - single IK checkpoints: last.pth / epoch_N.pth
      - separated IK checkpoints: ik_other_*.pth + ik_thumb_*.pth

    The network predicts active, independent joints in normalized [-1, 1]
    space. This wrapper maps them to real joint angles once, then expands any
    mimic joints in real-angle space.
    """

    def __init__(
        self,
        config_path,
        model_path=None,
        other_model_path=None,
        thumb_model_path=None,
        verbose=False,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.verbose = verbose

        self.config = load_json(config_path)
        self.joint_order = self.config["joint_order"]
        self.mimic_cfg = self.config.get("mimic", [])

        keypoint_info = parse_config_keypoint_info(self.config)
        self.human_ids = keypoint_info["human_id"]

        joint_lower_limit, joint_upper_limit = parse_config_joint_limit(self.config)
        self.joint_lower = np.asarray(joint_lower_limit, dtype=np.float32)
        self.joint_upper = np.asarray(joint_upper_limit, dtype=np.float32)

        self.independent_idx = self._compute_independent_idx()
        self.key_joints_full = self._compute_keypoint_joints_full()
        self.key_joints_active = self._compute_keypoint_joints_active()
        self.n_indep = len(self.independent_idx)

        self.separated = other_model_path is not None or thumb_model_path is not None
        if self.separated:
            if other_model_path is None or thumb_model_path is None:
                raise ValueError("Separated checkpoints require both other_model_path and thumb_model_path.")
            self.model_other = GroupIKModel(
                group_finger_ids=[1, 2, 3, 4],
                group_keypoint_joints=[
                    self.key_joints_active[1],
                    self.key_joints_active[2],
                    self.key_joints_active[3],
                    self.key_joints_active[4],
                ],
                dof_total=self.n_indep,
            ).to(self.device)
            self.model_thumb = GroupIKModel(
                group_finger_ids=[0],
                group_keypoint_joints=[self.key_joints_active[0]],
                dof_total=self.n_indep,
            ).to(self.device)
            self.model_other.load_state_dict(torch.load(other_model_path, map_location=self.device))
            self.model_thumb.load_state_dict(torch.load(thumb_model_path, map_location=self.device))
            self.model_other.eval()
            self.model_thumb.eval()
        else:
            if model_path is None:
                raise ValueError("Single IK checkpoints require model_path.")
            self.model = IKModel(keypoint_joints=self.key_joints_active).to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()

        self.indep_lower_t = torch.from_numpy(self.joint_lower[self.independent_idx]).to(self.device)
        self.indep_upper_t = torch.from_numpy(self.joint_upper[self.independent_idx]).to(self.device)

        name_to_idx = {name: i for i, name in enumerate(self.joint_order)}
        self._mimic_map = [
            (
                name_to_idx[item["parent"]],
                name_to_idx[item["child"]],
                float(item.get("mult", 1.0)),
                float(item.get("offset", 0.0)),
            )
            for item in (self.mimic_cfg or [])
        ]

    def _compute_independent_idx(self):
        child_names = {item["child"] for item in (self.config.get("mimic", []) or [])}
        return [i for i, name in enumerate(self.joint_order) if name not in child_names]

    def _compute_keypoint_joints_full(self):
        keypoint_joints = []
        for info in self.config["fingertip_link"]:
            keypoint_joints.append([self.joint_order.index(joint) for joint in info["joint"]])
        return keypoint_joints

    def _compute_keypoint_joints_active(self):
        full_to_active = {joint_id: i for i, joint_id in enumerate(self.independent_idx)}
        keypoint_joints = []
        for finger_joints in self.key_joints_full:
            keypoint_joints.append([full_to_active[j] for j in finger_joints if j in full_to_active])
        return keypoint_joints

    def _unnormalize_independent(self, q_norm):
        return 0.5 * (q_norm + 1.0) * (self.indep_upper_t - self.indep_lower_t) + self.indep_lower_t

    def _expand_real_with_mimic(self, q_indep_real):
        if q_indep_real.dim() == 1:
            q_indep_real = q_indep_real.unsqueeze(0)

        q_full = torch.zeros(
            q_indep_real.shape[0],
            len(self.joint_order),
            device=q_indep_real.device,
            dtype=q_indep_real.dtype,
        )
        q_full[:, self.independent_idx] = q_indep_real

        for parent, child, mult, offset in self._mimic_map:
            q_full[:, child] = mult * q_full[:, parent] + offset

        return q_full

    @torch.no_grad()
    def forward(self, keypoints):
        """
        Return real joint angles expanded with mimic rules, ordered as
        config["joint_order"].
        """
        if isinstance(keypoints, np.ndarray):
            kp = torch.from_numpy(keypoints[self.human_ids]).to(self.device).float()
        else:
            kp = keypoints[self.human_ids].to(self.device).float()
        kp = kp.unsqueeze(0)

        t0 = time.time()
        if self.separated:
            q_active_norm = self.model_other(kp) + self.model_thumb(kp)
        else:
            q_active_norm = self.model(kp)

        q_active_real = self._unnormalize_independent(q_active_norm)
        q_full_real = self._expand_real_with_mimic(q_active_real).squeeze(0)

        if self.verbose:
            print(f"Inference time: {time.time() - t0:.6f} seconds")

        return q_full_real.detach().cpu().numpy()


def _select_checkpoint_dir(checkpoint_root, tag):
    all_checkpoints = sorted(ck for ck in checkpoint_root.iterdir() if ck.is_dir())

    exact_matches = [ck for ck in all_checkpoints if ck.name == tag]
    suffix_matches = [ck for ck in all_checkpoints if ck.name.endswith(f"_{tag}") or ck.name.endswith(tag)]
    substring_matches = [ck for ck in all_checkpoints if tag in ck.name]

    if exact_matches:
        return exact_matches[-1]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(substring_matches) == 1:
        return substring_matches[0]
    if suffix_matches:
        return suffix_matches[-1]
    if substring_matches:
        return substring_matches[-1]

    raise FileNotFoundError(f"Cannot find checkpoint folder containing tag='{tag}' in {checkpoint_root}")


def load_model(tag="", epoch=0, verbose=False):
    """
    Load a DexHiL-Retargeting checkpoint by tag.

    The loader auto-detects whether the checkpoint uses a single IK model or
    the separated other-fingers/thumb format.
    """
    checkpoint_root = Path(get_checkpoint_root())
    root = _select_checkpoint_dir(checkpoint_root, tag)
    config_path = root / "config.json"

    if epoch > 0:
        single_path = root / f"epoch_{epoch}.pth"
        other_path = root / f"ik_other_epoch_{epoch}.pth"
        thumb_path = root / f"ik_thumb_epoch_{epoch}.pth"
    else:
        single_path = root / "last.pth"
        other_path = root / "ik_other_last.pth"
        thumb_path = root / "ik_thumb_last.pth"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")

    if other_path.exists() and thumb_path.exists():
        return DexHiLRetargetingModel(
            config_path=config_path,
            other_model_path=other_path,
            thumb_model_path=thumb_path,
            verbose=verbose,
        )

    if single_path.exists():
        return DexHiLRetargetingModel(
            config_path=config_path,
            model_path=single_path,
            verbose=verbose,
        )

    raise FileNotFoundError(
        f"Missing checkpoint weights in {root}. Expected either {single_path.name} "
        f"or {other_path.name} + {thumb_path.name}."
    )


if __name__ == "__main__":
    load_model(tag="allegro_last")
