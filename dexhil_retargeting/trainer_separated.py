# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from typing import List
import numpy as np
from torch.utils.data import DataLoader
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from dexhil_retargeting.utils.path import get_human_data
from dexhil_retargeting.utils.config_utils import get_config, save_json
from dexhil_retargeting.model import FKModel, IKModel, GroupIKModel
from dexhil_retargeting.env.hand import HandKinematicModel
from dexhil_retargeting.loss import chamfer_distance
from dexhil_retargeting.formatter import HandFormatter
from dexhil_retargeting.dataset import RobotKinematicsDataset, HumanTipRootDataset
from datetime import datetime
from tqdm import tqdm
import os
from pathlib import Path
import math

def merge_dict_list(dl):
    keys = dl[0].keys()

    result = {k: [] for k in keys}
    for data in dl:
        for k in keys:
            result[k].append(data[k])

    result = {k: np.array(v) for k, v in result.items()}
    return result

def format_loss(value):
    return f"{value:.4e}" if math.fabs(value) < 1e-3 else f"{value:.4f}"

def get_float_list_from_np(np_vector):
    float_list = np_vector.tolist()
    float_list = [float(x) for x in float_list]
    return float_list

def generate_current_timestring():
    """
        Utility Function. Generate a current timestring in the format 'YYYY-MM-DD_HH-MM-SS'.
    """
    return datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

class KinematicRetargetingLoss(nn.Module):
    """
    Kinematic retargeting cost from the paper:
        C(q_h, q_a) = 1/2 * sum_i s(d_i) || r_i(q_a) - f(d_i) r_hat_i(q_h) ||^2
                       + gamma * ||q_a||^2

    r_human: [B, N, 3]  vectors r_i(q_h)
    r_robot: [B, N, 3]  vectors r_i(q_a)
    q_a:     [B, J]     Allegro joint angles (normalized or not)
    """

    # Default hyper-parameters from the paper
    _EPS_D: float = 0.015   # epsilon
    _BETA: float = 1.6     # scaling factor beta
    _ETA1: float = 1e-4    # eta_1 (m)
    _ETA2: float = 3e-2    # eta_2 (m)
    _GAMMA: float = 2.5e-3 # regularization weight gamma

    def __init__(self, num_vectors: int, s1_indices: List[int], s2_indices: List[int]) -> None:
        super().__init__()

        print(f"Initializing KinematicRetargetingLoss with num_vectors={num_vectors}")

        base_s1 = torch.zeros(num_vectors, dtype=torch.bool)
        base_s2 = torch.zeros(num_vectors, dtype=torch.bool)

        if len(s1_indices) > 0:
            base_s1[torch.as_tensor(s1_indices, dtype=torch.long)] = True
        if len(s2_indices) > 0:
            base_s2[torch.as_tensor(s2_indices, dtype=torch.long)] = True

        self.register_buffer("base_s1_mask", base_s1, persistent=True)
        self.register_buffer("base_s2_mask", base_s2, persistent=True)

    def forward(self, r_human: torch.Tensor, r_robot: torch.Tensor, q_a: torch.Tensor) -> torch.Tensor:
        # print(f"r_human size: {r_human.size()}")
        # print(f"r_robot size: {r_robot.size()}")
        assert r_human.shape == r_robot.shape, \
            "r_human and r_robot must have the same shape [B, N, 3]"
        assert r_human.dim() == 3 and r_human.size(-1) == 3, \
            "r_human must be of shape [B, N, 3]"

        N = r_human.size(1)  # Getting the actual number of vectors
        # print(f"Actual N: {N}")

        # Ensure num_vectors matches the length of the masks
        assert N == self.base_s1_mask.numel(), \
            f"num_vectors N must match masks length, but got N={N} and masks length={self.base_s1_mask.numel()}"

        B, N, _ = r_human.shape
        device = r_human.device

        d = torch.norm(r_human, dim=-1)  # [B, N]
        r_hat = r_human / (d.unsqueeze(-1) + 1e-8)  # [B, N, 3]

        s1_mask = self.base_s1_mask.to(device).unsqueeze(0).expand(B, N)
        s2_mask = self.base_s2_mask.to(device).unsqueeze(0).expand(B, N)
        near = d <= self._EPS_D  # [B, N]

        s = torch.ones_like(d)  # [B, N]
        s = torch.where(near & s1_mask, torch.full_like(s, 200.0), s)
        s = torch.where(near & s2_mask, torch.full_like(s, 400.0), s)

        f = self._BETA * d  # [B, N]
        f = torch.where(near & s1_mask, torch.full_like(f, self._ETA1), f)
        f = torch.where(near & s2_mask, torch.full_like(f, self._ETA2), f)

        diff = r_robot - f.unsqueeze(-1) * r_hat  # [B, N, 3]
        sq_norm = (diff ** 2).sum(dim=-1)  # [B, N]
        task_term = 0.5 * (s * sq_norm).sum(dim=-1)  # [B]

        reg_term = self._GAMMA * (q_a ** 2).sum(dim=-1)  # [B]

        # ----- 7. Final loss ---------------------------------------------------
        loss = (task_term + reg_term).mean()
        # print(f"Loss: {loss.item()}")
        return loss

class DexHiLTrainer:
    def __init__(self, config):
        self.config = config
        self.hand = HandKinematicModel.build_from_config(self.config)

        mimic_map, independent_idx = self._build_mimic_maps()
        self._mimic_map = mimic_map
        self._independent_idx = independent_idx

    def get_robot_pointcloud(self, keypoint_info, suffix=""):
        '''
            Utility getter function. Return the robot fingertip point cloud.
        '''
        kinematics_dataset = self.get_robot_kinematics_dataset(keypoint_info=keypoint_info, suffix=suffix)
        return kinematics_dataset.export_robot_pointcloud(keypoint_info["link"])

    def get_robot_kinematics_dataset(self, keypoint_info=None, suffix=""):
        assert keypoint_info is not None

        dataset_path = self.get_robot_kinematics_dataset_path(postfix=True, suffix=suffix)
        if not os.path.exists(dataset_path):
            self.generate_robot_kinematics_dataset(
                n_total=100000,
                save=True,
                keypoint_info=keypoint_info,
                suffix=suffix
            )

        keypoint_names = keypoint_info["link"]
        return RobotKinematicsDataset(dataset_path, keypoint_names=keypoint_names)

    def get_robot_kinematics_dataset_path(self, postfix=False, suffix=""):
        data_name = self.config["name"]
        out = f"data/{data_name}{suffix}"
        if postfix:
            out += ".npz"
        return out

    def get_keypoint_info(self):
        keypoint_links = []
        keypoint_offsets = []
        keypoint_human_ids = []
        keypoint_joints_full = []

        joint_order = self.config["joint_order"]

        for info in self.config["fingertip_link"]:
            keypoint_links.append(info["link"])
            keypoint_offsets.append(info['center_offset'])
            keypoint_human_ids.append(info['human_hand_id'])

            per_finger_full = []
            for joint in info["joint"]:
                per_finger_full.append(joint_order.index(joint))
            keypoint_joints_full.append(per_finger_full)

        _, independent_idx = self._build_mimic_maps()
        # print("Independent Indices:", independent_idx)
        if independent_idx is None or len(independent_idx) == 0:
            independent_idx = list(range(len(joint_order)))
        full2reduced = {j: i for i, j in enumerate(independent_idx)}

        keypoint_joints_active = []
        for per_finger_full in keypoint_joints_full:
            per_finger_active = [full2reduced[j] for j in per_finger_full if j in full2reduced]
            keypoint_joints_active.append(per_finger_active)

        # print("Keypoint Joints Full:", keypoint_joints_full)
        # print("Keypoint Joints Active:", keypoint_joints_active)

        out = {
            "link": keypoint_links,
            "offset": keypoint_offsets,
            "joint": keypoint_joints_full,
            "joint_active": keypoint_joints_active,
            "human_id": keypoint_human_ids,
            "independent_idx": independent_idx,
        }
        return out

    def get_fingerroot_info(self):
        """Keypoint info for 4 finger roots from config['fingerroot_link']."""
        keypoint_links = []
        keypoint_offsets = []
        keypoint_human_ids = []
        keypoint_joints_full = []

        joint_order = self.config["joint_order"]

        for info in self.config["fingerroot_link"]:
            keypoint_links.append(info["link"])
            keypoint_offsets.append(info["center_offset"])
            keypoint_human_ids.append(info["human_hand_id"])

            per_full = []
            for joint in info["joint"]:
                per_full.append(joint_order.index(joint))
            keypoint_joints_full.append(per_full)

        out = {
            "link": keypoint_links,
            "offset": keypoint_offsets,
            "joint": keypoint_joints_full,
            "human_id": keypoint_human_ids,
        }
        return out


    def get_stage_keypoint_info(self, stage: str):
        """
        stage == 'other': FK outputs [4 tips] + [4 roots]
        order: index_tip, middle_tip, ring_tip, little_tip, index_root, middle_root, ring_root, little_root
        stage == 'thumb': FK outputs [1 tip]
        order: thumb_tip
        """
        tip = self.get_keypoint_info()       # 5 tips (thumb,index,middle,ring,little)
        root = self.get_fingerroot_info()    # 4 roots (index,middle,ring,little)

        if stage == "other":
            # tips indices in fingertip_link: 1..4
            tip_links = [tip["link"][1], tip["link"][2], tip["link"][3], tip["link"][4]]
            tip_offsets = [tip["offset"][1], tip["offset"][2], tip["offset"][3], tip["offset"][4]]
            tip_joints = [tip["joint"][1], tip["joint"][2], tip["joint"][3], tip["joint"][4]]

            # roots already 4 in your config order: index_root, middle_root, ring_root, little_root
            return {
                "link": tip_links + root["link"],
                "offset": tip_offsets + root["offset"],
                "joint": tip_joints + root["joint"],
            }

        if stage == "thumb":
            return {
                "link": [tip["link"][0]],
                "offset": [tip["offset"][0]],
                "joint": [tip["joint"][0]],
            }

        raise ValueError(f"Unknown stage: {stage}")

    def _build_mimic_maps(self):
        hand = self.hand

        if not hasattr(hand, "_mimic_map") or not hasattr(hand, "_independent_idx"):
            hand._build_mimic_maps(hand.config["joint_order"])
        return hand._mimic_map, hand._independent_idx

    def _expand_with_mimic_user_order(self, qpos_user):
        return self.hand._expand_with_mimic_user_order(qpos_user)

    def _expand_norm_with_mimic(self, j_act_norm: torch.Tensor) -> torch.Tensor:
        """
        Expand normalized independent joints to the full normalized joint vector.
        The operation applies only the linear mimic rules; it does not unnormalize
        or clamp to real joint limits.
        """
        device = j_act_norm.device
        dtype  = j_act_norm.dtype
        B      = j_act_norm.size(0)
        joint_order = self.config["joint_order"]
        n_total = len(joint_order)

        q_norm_full = torch.zeros(B, n_total, device=device, dtype=dtype)
        indep_idx_t = torch.as_tensor(self._independent_idx, device=device, dtype=torch.long)  # [13]
        q_norm_full.index_copy_(1, indep_idx_t, j_act_norm)  # -> q[:, independent_idx] = j_act_norm

        for rule in self.config.get("mimic", []):
            child  = rule["child"]
            parent = rule["parent"]
            mult   = float(rule.get("mult", 1.0))
            offset = float(rule.get("offset", 0.0))
            child_i  = joint_order.index(child)
            parent_i = joint_order.index(parent)
            q_norm_full[:, child_i] = q_norm_full[:, parent_i] * mult + offset

        return q_norm_full

    def generate_robot_kinematics_dataset(self, n_total=100000, save=True, keypoint_info=None, suffix=""):
        assert keypoint_info is not None

        self.hand.initialize_keypoint(
            keypoint_link_names=keypoint_info["link"],
            keypoint_offsets=keypoint_info["offset"]
        )

        joint_range_low, joint_range_high = self.hand.get_joint_limit()
        joint_range_low = np.array(joint_range_low, dtype=float)
        joint_range_high = np.array(joint_range_high, dtype=float)

        mimic_map, independent_idx = self._build_mimic_maps()
        has_mimic = len(mimic_map) > 0
        if has_mimic:
            indep_lower = getattr(self.hand, "_indep_lower", joint_range_low[independent_idx])
            indep_upper = getattr(self.hand, "_indep_upper", joint_range_high[independent_idx])

        all_data_qpos, all_data_keypoint = [], []
        for _ in tqdm(range(n_total)):
            if has_mimic:
                q_indep = np.random.uniform(0.0, 1.0, len(independent_idx)) * (indep_upper - indep_lower) + indep_lower
                qpos = self._expand_with_mimic_user_order(q_indep)
            else:
                qpos = np.random.uniform(0.0, 1.0, len(joint_range_low)) * (joint_range_high - joint_range_low) + joint_range_low

            keypoint = self.hand.keypoint_from_qpos(qpos)
            all_data_qpos.append(qpos)
            all_data_keypoint.append(keypoint)

        all_data_keypoint = merge_dict_list(all_data_keypoint)
        dataset = {"qpos": np.asarray(all_data_qpos, dtype=float), "keypoint": all_data_keypoint}

        if save:
            os.makedirs("data", exist_ok=True)
            # IMPORTANT: save without ".npz" (np.savez will append it)
            np.savez(self.get_robot_kinematics_dataset_path(postfix=False, suffix=suffix), **dataset)

        return dataset

            # Helper to build r_i(q) vectors from fingertip positions
    def build_retarget_vectors(self, fingertips: torch.Tensor) -> torch.Tensor:
        """
        Build r_i vectors used in kinematic retargeting.

        fingertips: [B, n_finger, 3]
            order: 0-thumb, 1-index, 2-middle, 3-ring, 4-pinky
        returns: [B, 7, 3]
        """
        thumb  = fingertips[:, 0, :]  # [B, 3]
        index  = fingertips[:, 1, :]
        middle = fingertips[:, 2, :]
        ring   = fingertips[:, 3, :]
        pinky  = fingertips[:, 4, :]

        vecs = []

        # S1: vectors from thumb to other fingers
        vecs.append(thumb - index)    # thumb -> index
        vecs.append(thumb - middle)   # thumb -> middle
        vecs.append(thumb - ring)     # thumb -> ring
        vecs.append(thumb - pinky)    # thumb -> pinky

        # S2: vectors between primary fingers
        vecs.append(middle - index)   # index -> middle
        # vecs.append(ring - index)    # middle -> ring
        vecs.append(ring - middle)
        vecs.append(ring - pinky)     # ring -> pinky
        # vecs.append(index - pinky)

        return torch.stack(vecs, dim=1)  # [B, 7, 3]

    def get_fk_checkpoint_path(self, suffix=""):
        name = self.config["name"]
        os.makedirs("checkpoint", exist_ok=True)
        return f"checkpoint/fk_model_{name}{suffix}.pth"

    def get_robot_neural_fk_model(self, force_train=False, keypoint_info=None, suffix=""):
        # Normalizer.
        joint_lower_limit, joint_upper_limit = self.hand.get_joint_limit()
        qpos_normalizer = HandFormatter(joint_lower_limit, joint_upper_limit)

        assert keypoint_info is not None
        fk_model = FKModel(keypoint_joints=keypoint_info["joint"]).cuda()

        fk_checkpoint_path = self.get_fk_checkpoint_path(suffix=suffix)
        if os.path.exists(fk_checkpoint_path) and not force_train:
            fk_model.load_state_dict(torch.load(fk_checkpoint_path))
        else:
            print(f"Train Neural FK from Scratch (suffix={suffix})")
            fk_dataset = self.get_robot_kinematics_dataset(keypoint_info=keypoint_info, suffix=suffix)
            print("[FK DATASET PATH]", self.get_robot_kinematics_dataset_path(postfix=True, suffix=suffix))
            fk_dataloader = DataLoader(fk_dataset, batch_size=256, shuffle=True)
            fk_optim = optim.Adam(fk_model.parameters(), lr=5e-4)
            criterion_fk = nn.MSELoss()

            for epoch in range(300):
                all_fk_error = 0.0
                for batch_idx, batch in enumerate(fk_dataloader):
                    keypoint = batch["keypoint"].cuda().float()   # [B, N_keypoints, 3]
                    qpos = batch["qpos"].cuda().float()
                    qpos = qpos_normalizer.normalize_torch(qpos)

                    pred = fk_model(qpos)
                    fk_optim.zero_grad()
                    loss = criterion_fk(pred, keypoint)
                    loss.backward()
                    fk_optim.step()
                    all_fk_error += loss.item()

                print(f"FK Epoch {epoch} | Loss {all_fk_error / (batch_idx + 1):.6f}")

            torch.save(fk_model.state_dict(), fk_checkpoint_path)

        fk_model.eval()
        return fk_model

    def train(self, human_data_path, **kwargs):
        """
        Two-stage training:
        Stage 1: train the four non-thumb fingers with a tip-root vector loss.
        Stage 2: freeze those fingers and train the thumb with the full retargeting loss.
        """
        os.makedirs("./checkpoint", exist_ok=True)

        # -----------------------------
        # 0) Keypoint info
        # -----------------------------
        info_tip = self.get_keypoint_info()          # 5 fingertips (thumb,index,middle,ring,little)
        info_root = self.get_fingerroot_info()       # 4 finger roots (index_root,middle_root,ring_root,little_root)

        joint_active = info_tip["joint_active"]      # 5 lists in indep index space
        independent_idx = info_tip["independent_idx"]
        n_indep = len(independent_idx)

        # -----------------------------
        # 1) FK models
        #   fk_other: 4 tips + 4 roots
        #   fk_all  : 5 tips (for thumb stage full loss)
        # -----------------------------
        kp_other = self.get_stage_keypoint_info("other")   # 8 keypoints: 4 tips + 4 roots
        fk_other = self.get_robot_neural_fk_model(force_train=False, keypoint_info=kp_other, suffix="_other")

        # Full fingertip FK used by the thumb-stage retargeting loss.
        fk_all = self.get_robot_neural_fk_model(force_train=False, keypoint_info=info_tip, suffix="_all")

        # -----------------------------
        # 2) IK models (separated)
        #   finger ids: 0=thumb, 1=index, 2=middle, 3=ring, 4=little
        # -----------------------------
        ik_other = GroupIKModel(
            group_finger_ids=[1, 2, 3, 4],
            group_keypoint_joints=[joint_active[1], joint_active[2], joint_active[3], joint_active[4]],
            dof_total=n_indep
        ).cuda()

        ik_thumb = GroupIKModel(
            group_finger_ids=[0],
            group_keypoint_joints=[joint_active[0]],
            dof_total=n_indep
        ).cuda()

        opt_other = optim.AdamW(ik_other.parameters(), lr=1e-4)
        opt_thumb = optim.AdamW(ik_thumb.parameters(), lr=1e-4)

        # -----------------------------
        # 3) Workspace and loss weights
        # -----------------------------
        exp_tag = kwargs.get("tag", "")
        n_epoch = kwargs.get("epoch", 500)
        n_epoch_other = kwargs.get("other_epoch") or n_epoch
        n_epoch_thumb = kwargs.get("thumb_epoch") or n_epoch
        hand_model_name = self.config["name"]

        w_chamfer = kwargs.get("w_chamfer", 80.0)
        w_curvature = kwargs.get("w_curvature", 0.1)
        w_collision = kwargs.get("w_collision", 0.0)   # not used in your current loss
        w_pinch = kwargs.get("w_pinch", 1.0)
        w_retarget = kwargs.get("w_retarget", 1.0)

        print(f"w_chamfer: {w_chamfer}, w_curvature: {w_curvature}, w_collision: {w_collision}, w_pinch: {w_pinch}, w_retarget: {w_retarget}")

        save_dir = f"./checkpoint/{hand_model_name}_{generate_current_timestring()}"
        if exp_tag != "":
            save_dir += f"_{exp_tag}"
        last_save_dir = f"./checkpoint/{hand_model_name}_last"
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(last_save_dir, exist_ok=True)

        # Save config with joint limits for deployment.
        joint_lower_limit, joint_upper_limit = self.hand.get_joint_limit()
        export_config = self.config.copy()
        export_config["joint"] = {
            "lower": get_float_list_from_np(joint_lower_limit),
            "upper": get_float_list_from_np(joint_upper_limit)
        }
        save_json(export_config, Path(save_dir) / "config.json")
        save_json(export_config, Path(last_save_dir) / "config.json")

        # -----------------------------
        # 4) Robot pointcloud (only needed for Stage-2 original chamfer loss)
        # -----------------------------
        robot_keypoint_names = info_tip["link"]   # 5 fingertips
        n_keypoints = len(robot_keypoint_names)
        robot_points = self.get_robot_pointcloud(keypoint_info=info_tip, suffix="_all")

        # -----------------------------
        # 5) Loss functions
        #   Stage-1: 4-finger tip-root vector loss (reuse your KinematicRetargetingLoss form)
        #   Stage-2: fingertip retargeting loss.
        # -----------------------------
        # Stage-1 vector loss: N=4 (index/middle/ring/little), treat all as S1
        other_vec_loss_fn = KinematicRetargetingLoss(
            num_vectors=4,
            s1_indices=[0, 1, 2, 3],
            s2_indices=[]
        ).cuda()
        # Make it "tip-root vector" friendly: target length ~= human vector length
        other_vec_loss_fn._BETA = 1.0
        other_vec_loss_fn._GAMMA = 0.0
        # Stage-2 loss among fingertips.
        num_vectors = 7
        s1_indices = [0, 1, 2, 3]
        s2_indices = [4, 5, 6]
        kinematic_loss_fn = KinematicRetargetingLoss(
            num_vectors=num_vectors,
            s1_indices=s1_indices,
            s2_indices=s2_indices,
        ).cuda()

        # -----------------------------
        # 6) Human dataset: aligned tips5 + roots4 per frame
        # -----------------------------
        tip_ids_5 = info_tip["human_id"]
        root_ids_4 = info_root["human_id"]

        print(f"Loading human data from: {human_data_path}")
        raw = np.load(human_data_path)
        print("Human raw shape:", raw.shape)

        human_dataset = HumanTipRootDataset(raw, tip_ids_5=tip_ids_5, root_ids_4=root_ids_4, n=20000)
        point_dataloader = DataLoader(human_dataset, batch_size=2048, shuffle=True, num_workers=0, drop_last=True)

        # -----------------------------
        # 7) Helpers
        # -----------------------------
        def compose_j_act_for_thumb(tips5_tensor):
            j_other = ik_other(tips5_tensor).detach()
            j_thumb = ik_thumb(tips5_tensor)
            return j_other + j_thumb

        def save_other_checkpoint(epoch):
            torch.save(ik_other.state_dict(), Path(save_dir) / f"ik_other_epoch_{epoch}.pth")
            torch.save(ik_other.state_dict(), Path(save_dir) / "ik_other_last.pth")
            torch.save(ik_other.state_dict(), Path(last_save_dir) / f"ik_other_epoch_{epoch}.pth")
            torch.save(ik_other.state_dict(), Path(last_save_dir) / "ik_other_last.pth")

        def save_thumb_checkpoint(epoch):
            torch.save(ik_thumb.state_dict(), Path(save_dir) / f"ik_thumb_epoch_{epoch}.pth")
            torch.save(ik_thumb.state_dict(), Path(save_dir) / "ik_thumb_last.pth")
            torch.save(ik_thumb.state_dict(), Path(last_save_dir) / f"ik_thumb_epoch_{epoch}.pth")
            torch.save(ik_thumb.state_dict(), Path(last_save_dir) / "ik_thumb_last.pth")

        # -----------------------------
        # 8) Stage 1: train non-thumb fingers
        # -----------------------------
        print(f"Stage 1/2: training non-thumb fingers for {n_epoch_other} epochs")
        ik_other.train()
        ik_thumb.eval()

        for epoch in range(n_epoch_other):
            for batch_idx, batch in enumerate(point_dataloader):
                tips5 = batch["tips5"].cuda()
                roots4 = batch["roots4"].cuda()
                opt_other.zero_grad(set_to_none=True)

                j_act_other = ik_other(tips5)
                q_full_other = self._expand_norm_with_mimic(j_act_other)

                out_other = fk_other(q_full_other)
                tip_other_robot = out_other[:, 0:4, :]
                root_other_robot = out_other[:, 4:8, :]

                tip_other_human = tips5[:, 1:5, :]
                root_other_human = roots4

                v_h = tip_other_human - root_other_human
                v_r = tip_other_robot - root_other_robot
                loss_other = other_vec_loss_fn(v_h, v_r, q_full_other)

                loss_other.backward()
                opt_other.step()

                if batch_idx % 50 == 0:
                    print(
                        f"Stage other | Epoch {epoch} | "
                        f"OtherVec: {format_loss(loss_other.item())}"
                    )

            save_other_checkpoint(epoch)

        # -----------------------------
        # 9) Stage 2: freeze non-thumb fingers and train thumb
        # -----------------------------
        print(f"Stage 2/2: training thumb for {n_epoch_thumb} epochs")
        ik_other.eval()
        for param in ik_other.parameters():
            param.requires_grad_(False)
        ik_thumb.train()

        for epoch in range(n_epoch_thumb):
            for batch_idx, batch in enumerate(point_dataloader):
                tips5 = batch["tips5"].cuda()
                opt_thumb.zero_grad(set_to_none=True)

                point = tips5
                joint_active_thumb = compose_j_act_for_thumb(point)
                joint_full = self._expand_norm_with_mimic(joint_active_thumb)
                embedded_point = fk_all(joint_full)
                fingertip_human = point
                fingertip_robot = embedded_point

                r_human = self.build_retarget_vectors(fingertip_human)
                r_robot = self.build_retarget_vectors(fingertip_robot)
                kinematic_loss = kinematic_loss_fn(r_human, r_robot, joint_full)

                n_finger = point.size(1)
                pinch_loss = 0
                for i in range(n_finger):
                    for j in range(i + 1, n_finger):
                        distance = point[:, i, ...] - point[:, j, ...]
                        mask = (torch.norm(distance, dim=-1) < 0.015).float()
                        e_distance = ((embedded_point[:, i, ...] - embedded_point[:, j, ...]) ** 2).sum(dim=-1)
                        pinch_loss += (mask * e_distance).mean() / (mask.sum() + 1e-7) * point.size(0)

                direction = F.normalize(torch.randn_like(point), dim=-1, p=2)
                scale = 0.002
                delta1 = direction * scale
                point_delta_1p = point + delta1
                point_delta_1n = point - delta1

                embedded_point_p = fk_all(self._expand_norm_with_mimic(compose_j_act_for_thumb(point_delta_1p)))
                embedded_point_n = fk_all(self._expand_norm_with_mimic(compose_j_act_for_thumb(point_delta_1n)))
                curvature_loss = ((embedded_point_p + embedded_point_n - 2 * embedded_point) ** 2).mean()

                selected_idx = np.random.randint(0, robot_points.shape[1], 2048)
                target = torch.from_numpy(robot_points[:, selected_idx, :]).permute(1, 0, 2).float().cuda()

                chamfer_loss = 0
                for i in range(n_keypoints):
                    chamfer_loss += chamfer_distance(
                        embedded_point[:, i, :].unsqueeze(0),
                        target[:, i, :].unsqueeze(0)
                    )

                direction = F.normalize(torch.randn_like(point), dim=-1, p=2)
                scale = 0.001 + torch.rand(point.size(0)).cuda().unsqueeze(-1).unsqueeze(-1) * 0.01
                point_delta = point + direction * scale

                embedded_point_delta = fk_all(self._expand_norm_with_mimic(compose_j_act_for_thumb(point_delta)))

                d1 = (point_delta - point).reshape(-1, 3)
                d2 = (embedded_point_delta - embedded_point).reshape(-1, 3)
                direction_loss = -(
                    (F.normalize(d1, dim=-1, p=2, eps=1e-5) * F.normalize(d2, dim=-1, p=2, eps=1e-5)).sum(-1)
                ).mean()

                loss_thumb = direction_loss + \
                            chamfer_loss * w_chamfer + \
                            curvature_loss * w_curvature + \
                            kinematic_loss * w_retarget + \
                            pinch_loss * w_pinch

                loss_thumb.backward()
                opt_thumb.step()

                if batch_idx % 50 == 0:
                    print(
                        f"Stage thumb | Epoch {epoch} | "
                        f"Direction: {format_loss(direction_loss.item())} | "
                        f"Chamfer: {format_loss(chamfer_loss.item())} | "
                        f"Curvature: {format_loss(curvature_loss.item())} | "
                        f"Pinch: {format_loss(pinch_loss.item())} | "
                        f"Kinematic: {format_loss(kinematic_loss.item())}"
                    )

            save_other_checkpoint(epoch)
            save_thumb_checkpoint(epoch)

        return


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-hand', type=str, default='allegro')
    parser.add_argument('-human_data', type=str, default='human')
    parser.add_argument('-ckpt_tag', type=str, default='')

    parser.add_argument('--epoch', type=int, default=500)
    parser.add_argument('--other_epoch', type=int, default=None)
    parser.add_argument('--thumb_epoch', type=int, default=None)
    parser.add_argument('--w_chamfer', type=float, default=80.0)
    parser.add_argument('--w_curvature', type=float, default=0.1)
    parser.add_argument('--w_collision', type=float, default=0.0)
    parser.add_argument('--w_pinch', type=float, default=10.0)
    parser.add_argument('--w_retarget', type=float, default=1.0)
    args = parser.parse_args()

    config = get_config(args.hand)
    trainer = DexHiLTrainer(config)

    human_data_path = get_human_data(args.human_data)
    print("Training with human data:", human_data_path.as_posix())

    trainer.train(
        human_data_path,
        tag=args.ckpt_tag,
        epoch=args.epoch,
        other_epoch=args.other_epoch if args.other_epoch is not None else args.epoch,
        thumb_epoch=args.thumb_epoch if args.thumb_epoch is not None else args.epoch,
        w_chamfer=args.w_chamfer,
        w_curvature=args.w_curvature,
        w_collision=args.w_collision,
        w_pinch=args.w_pinch,
        w_retarget=args.w_retarget)
