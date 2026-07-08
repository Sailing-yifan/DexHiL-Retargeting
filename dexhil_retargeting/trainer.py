# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from typing import List
import numpy as np
import sapien.core as sapien
from torch.utils.data import DataLoader
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from dexhil_retargeting.utils.hand_utils import get_entity_by_name, get_active_joints, get_active_joint_indices
from dexhil_retargeting.utils.path import get_human_data
from dexhil_retargeting.utils.config_utils import get_config, save_json
from dexhil_retargeting.model import FKModel, IKModel
from dexhil_retargeting.env.hand import HandKinematicModel
from dexhil_retargeting.loss import chamfer_distance
from dexhil_retargeting.formatter import HandFormatter
from dexhil_retargeting.dataset import RobotKinematicsDataset, MultiPointDataset
from datetime import datetime
from tqdm import tqdm
import os
from pathlib import Path
import math

import open3d as o3d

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

        # ----- 1. d_i and r_hat_i(q_h) ----------------------------------------
        d = torch.norm(r_human, dim=-1)  # [B, N]
        r_hat = r_human / (d.unsqueeze(-1) + 1e-8)  # [B, N, 3]

        # ----- 2. Broadcast S1 / S2 masks to batch dimension -------------------
        s1_mask = self.base_s1_mask.to(device).unsqueeze(0).expand(B, N)
        s2_mask = self.base_s2_mask.to(device).unsqueeze(0).expand(B, N)
        near = d <= self._EPS_D  # [B, N]

        # ----- 3. Switching weights s(d_i) ------------------------------------
        s = torch.ones_like(d)  # [B, N]
        s = torch.where(near & s1_mask, torch.full_like(s, 200.0), s)
        s = torch.where(near & s2_mask, torch.full_like(s, 400.0), s)

        # ----- 4. Distancing function f(d_i) ----------------------------------
        f = self._BETA * d  # [B, N]
        f = torch.where(near & s1_mask, torch.full_like(f, self._ETA1), f)
        f = torch.where(near & s2_mask, torch.full_like(f, self._ETA2), f)

        # ----- 5. Task-space term ---------------------------------------------
        diff = r_robot - f.unsqueeze(-1) * r_hat  # [B, N, 3]
        sq_norm = (diff ** 2).sum(dim=-1)  # [B, N]
        task_term = 0.5 * (s * sq_norm).sum(dim=-1)  # [B]

        # ----- 6. Regularization term gamma ||q_a||^2 -------------------------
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

    def get_robot_pointcloud(self, keypoint_names):
        '''
            Utility getter function. Return the robot fingertip point cloud.
        '''
        kinematics_dataset = self.get_robot_kinematics_dataset()
        return kinematics_dataset.export_robot_pointcloud(keypoint_names)

    def get_robot_kinematics_dataset(self):
        '''
            Utility getter function. Return the robot kinematics dataset
        '''
        dataset_path = self.get_robot_kinematics_dataset_path(postfix=True)
        if not os.path.exists(dataset_path):
            dataset = self.generate_robot_kinematics_dataset(n_total=100000, save=True)
            dataset_path = self.get_robot_kinematics_dataset_path(postfix=True)

        keypoint_names = self.get_keypoint_info()["link"]

        kinematics_dataset = RobotKinematicsDataset(dataset_path, keypoint_names=keypoint_names)
        return kinematics_dataset

    def get_robot_kinematics_dataset_path(self, postfix=False):
        '''
            Utility getter function. Return the path to the robot kinematics dataset.
        '''
        data_name = self.config["name"]

        out = f"data/{data_name}"
        if postfix:
            out += '.npz'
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

    def generate_robot_kinematics_dataset(self, n_total=100000, save=True):
        info = self.get_keypoint_info()
        self.hand.initialize_keypoint(keypoint_link_names=info["link"], keypoint_offsets=info["offset"])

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
                # print(f"q_indep shape: {q_indep.shape}")
                qpos = self._expand_with_mimic_user_order(q_indep)
                # print(f"qpos shape after mimic expansion: {qpos.shape}")
            else:
                qpos = np.random.uniform(0.0, 1.0, len(joint_range_low)) * (joint_range_high - joint_range_low) + joint_range_low

            keypoint = self.hand.keypoint_from_qpos(qpos)
            all_data_qpos.append(qpos)
            all_data_keypoint.append(keypoint)

        all_data_keypoint = merge_dict_list(all_data_keypoint)
        dataset = {"qpos": np.asarray(all_data_qpos, dtype=float), "keypoint": all_data_keypoint}

        if save:
            os.makedirs("data", exist_ok=True)
            np.savez(self.get_robot_kinematics_dataset_path(), **dataset)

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

    def get_fk_checkpoint_path(self):
        name = self.config["name"]
        os.makedirs("checkpoint", exist_ok=True)
        return f"checkpoint/fk_model_{name}.pth"

    def get_robot_neural_fk_model(self, force_train=False):
        '''
            This function will return a forward kinematics model.
            If the fk model does not exist, this function will train one first.
        '''

        # Normalizer.
        joint_lower_limit, joint_upper_limit = self.hand.get_joint_limit()
        qpos_normalizer = HandFormatter(joint_lower_limit, joint_upper_limit)

        # Model.
        # print(self.get_keypoint_info()["joint"])
        fk_model = FKModel(keypoint_joints=self.get_keypoint_info()["joint"]).cuda()

        # If the model exists, load it.
        fk_checkpoint_path = self.get_fk_checkpoint_path()
        if os.path.exists(fk_checkpoint_path) and not force_train:
            fk_model.load_state_dict(torch.load(fk_checkpoint_path))

        else:
            # If the model does not exist, train it.
            print("Train Neural Forward Kinematics (FK) from Scratch")

            fk_dataset = self.get_robot_kinematics_dataset()
            fk_dataloader = DataLoader(fk_dataset, batch_size=256, shuffle=True)
            fk_optim = optim.Adam(fk_model.parameters(), lr=5e-4)

            criterion_fk = nn.MSELoss()
            for epoch in range(300):
                all_fk_error = 0
                for batch_idx, batch in enumerate(fk_dataloader):
                    keypoint = batch["keypoint"].cuda().float()
                    qpos = batch["qpos"].cuda().float()
                    qpos = qpos_normalizer.normalize_torch(qpos)
                    predicted_keypoint = fk_model(qpos)
                    fk_optim.zero_grad()
                    loss = criterion_fk(predicted_keypoint, keypoint)
                    loss.backward()
                    fk_optim.step()

                    all_fk_error += loss.item()

                avg_fk_error = all_fk_error / (batch_idx + 1)
                print(f"Neural FK Training Epoch: {epoch}; Training Loss: {avg_fk_error}")

            torch.save(fk_model.state_dict(), fk_checkpoint_path)

        fk_model.eval()
        return fk_model

    def train(self, human_data_path, **kwargs):
        '''
            This is the main trainer.
        '''
        info = self.get_keypoint_info()
        joint_full = info["joint"]
        joint_active = info["joint_active"]
        independent_idx = info["independent_idx"]

        fk_model = self.get_robot_neural_fk_model()
        ik_model = IKModel(keypoint_joints=joint_active).cuda()
        os.makedirs("./checkpoint", exist_ok=True)

        ik_optim = optim.AdamW(ik_model.parameters(), lr=1e-4)

        # Workspace.
        exp_tag = kwargs.get("tag", "")
        n_epoch = kwargs.get("epoch",500)
        hand_model_name = self.config["name"]

        w_chamfer = kwargs.get("w_chamfer", 80.0)
        w_curvature = kwargs.get("w_curvature", 0.1)
        w_collision = kwargs.get("w_collision", 0.0)
        w_pinch = kwargs.get("w_pinch", 1.0)
        w_retarget = kwargs.get("w_retarget", 1.0)

        print(f"w_chamfer: {w_chamfer}, w_curvature: {w_curvature}, w_collision: {w_collision}, w_pinch: {w_pinch}, w_retarget: {w_retarget}")

        save_dir = f"./checkpoint/{hand_model_name}_{generate_current_timestring()}"
        if exp_tag != '':
            save_dir += f'_{exp_tag}'
        last_save_dir = f"./checkpoint/{hand_model_name}_last"

        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(last_save_dir, exist_ok=True)

        # Save the config including robot joint info to the checkpoint directory.
        joint_lower_limit, joint_upper_limit = self.hand.get_joint_limit()

        export_config = self.config.copy()
        export_config["joint"] = {
            "lower": get_float_list_from_np(joint_lower_limit),
            "upper": get_float_list_from_np(joint_upper_limit)
        }

        save_json(export_config, Path(save_dir) / "config.json")
        save_json(export_config, Path(last_save_dir) / "config.json")

        # Dataset.
        robot_keypoint_names = info['link']
        n_keypoints = len(robot_keypoint_names)

        robot_points = self.get_robot_pointcloud(robot_keypoint_names)

        assert n_keypoints >= 4, "Need at least thumb + index + middle + ring"
        # num_vectors = 6
        # s1_indices = [0, 1, 2]  # S1: primary (index/middle/ring) -> thumb
        # s2_indices = [3, 4, 5]  # S2: between primary fingers

        num_vectors = 7
        s1_indices = [0, 1, 2, 3]  # S1: primary (index/middle/ring) -> thumb
        s2_indices = [4, 5, 6]  # S2: between primary fingers

        kinematic_loss_fn = KinematicRetargetingLoss(
            num_vectors=num_vectors,
            s1_indices=s1_indices,
            s2_indices=s2_indices,
        ).cuda()

        human_finger_idxes = info["human_id"]
        for robot_keypoint_name, human_id in zip(robot_keypoint_names, human_finger_idxes):
            print(f"Robot Keypoint {robot_keypoint_name}: Human Id: {human_id}")
        print(f"Loading human data from: {human_data_path}")
        human_points = np.load(human_data_path)
        # print("Human points shape:", human_points.shape)
        human_points = np.array([human_points[:, idx, :3] for idx in human_finger_idxes]) # [N_finger, N, 3]
        if kwargs.get("visualize_data", False):
            visualize_finger_pointclouds(human_points)
        point_dataset_human = MultiPointDataset.from_points(
            human_points,
            n=20000,
            visualize=kwargs.get("visualize_data", False),
            verbose=kwargs.get("verbose", False),
        )
        point_dataloader = DataLoader(point_dataset_human, batch_size=2048, shuffle=True)

        mimic_map, independent_idx = self._build_mimic_maps()

        # Training / Optimization
        for epoch in range(n_epoch):
            for batch_idx, batch in enumerate(point_dataloader):
                direction_loss = 0

                point = batch.cuda() # [B, N, 3]
                # print(f"point shape: {point.shape}")

                joint_active = ik_model(point) # [B, DOF]
                # print(f"joint:{joint_active}")
                # print(f"Joint shape after ik_model: {joint_active.shape}")

                joint_full = self._expand_norm_with_mimic(joint_active)
                # print(f"joint_full:{joint_full}")
                # print(f"joint_full shape after expand_with_mimic_user_order: {joint_full.shape}")

                embedded_point = fk_model(joint_full) # [B, N, 3]
                fingertip_human = point       # [B, n_finger, 3]
                fingertip_robot = embedded_point

                # Build r_i(q_h) and r_i(q_a) from fingertip positions
                r_human = self.build_retarget_vectors(fingertip_human)   # [B, 6, 3]
                r_robot = self.build_retarget_vectors(fingertip_robot)   # [B, 6, 3]

                kinematic_loss = kinematic_loss_fn(r_human, r_robot, joint_full)
                # print(f"embedded_point:{embedded_point}")
                # print(f"joint.shape: {embedded_point.shape}")
                # [Pinch Loss]
                # We find it sufficient to only consider thumb-X pinch. Note that idx 0 is thumb.
                n_finger = point.size(1)
                pinch_loss = 0

                for i in range(n_finger):
                    for j in range(i + 1, n_finger):
                        distance = point[:, i, ...] - point[:, j, ...]
                        mask = (torch.norm(distance, dim=-1) < 0.015).float()
                        e_distance = ((embedded_point[:, i, ...] - embedded_point[:, j, ...]) ** 2).sum(dim=-1)
                        pinch_loss += (mask * e_distance).mean() / (mask.sum() + 1e-7) * point.size(0)

                # [Curvature loss] -- Ensuring flatness.
                direction = F.normalize(torch.randn_like(point), dim=-1, p=2)
                scale = 0.002
                delta1 = direction * scale
                point_delta_1p = point + delta1
                point_delta_1n = point - delta1

                embedded_point_p = fk_model(self._expand_norm_with_mimic(ik_model(point_delta_1p)))
                embedded_point_n = fk_model(self._expand_norm_with_mimic(ik_model(point_delta_1n)))
                curvature_loss = ((embedded_point_p + embedded_point_n - 2 * embedded_point) ** 2).mean()

                # [Chamfer loss]
                selected_idx = np.random.randint(0, robot_points.shape[1], 2048)
                target = torch.from_numpy(robot_points[:, selected_idx, :]).permute(1, 0, 2).float().cuda()

                chamfer_loss = 0
                for i in range(n_keypoints):
                    chamfer_loss += chamfer_distance(embedded_point[:, i, :].unsqueeze(0), target[:, i, :].unsqueeze(0))

                # [Direction Loss]
                direction = F.normalize(torch.randn_like(point), dim=-1, p=2)
                scale = 0.001 + torch.rand(point.size(0)).cuda().unsqueeze(-1).unsqueeze(-1) * 0.01
                point_delta = point + direction * scale

                embedded_point_delta = fk_model(self._expand_norm_with_mimic(ik_model(point_delta)))

                d1 = (point_delta - point).reshape(-1, 3)
                d2 = (embedded_point_delta - embedded_point).reshape(-1, 3)
                direction_loss = -(((F.normalize(d1, dim=-1, p=2, eps=1e-5) * F.normalize(d2, dim=-1, p=2, eps=1e-5)).sum(-1))).mean()

                # [Collision loss]
                # if classifier is not None:
                #     real_labels = torch.ones(joint.size(0), dtype=torch.long).to(joint.device)
                #     # Discriminator's output for generated data
                #     safe_logits = classifier(joint)
                #     criterion = nn.CrossEntropyLoss()
                #     # Generator loss is the cross-entropy loss between the fake outputs and the label 1 (real)
                #     collision_loss = criterion(safe_logits, real_labels)

                # collision Loss integration pending.
                collision_loss = torch.tensor([0.0]).cuda()

                loss = direction_loss + \
                       chamfer_loss * w_chamfer + \
                       curvature_loss * w_curvature + \
                       collision_loss * w_collision + \
                       kinematic_loss * w_retarget + \
                       pinch_loss * w_pinch

                ik_optim.zero_grad()
                loss.backward()
                ik_optim.step()

                if batch_idx % 50 == 0:
                    print(
                        f"Epoch {epoch} | Losses"
                        f" - Direction: {format_loss(direction_loss.item())}"
                        f" - Chamfer: {format_loss(chamfer_loss.item())}"
                        f" - Curvature: {format_loss(curvature_loss.item())}"
                        f" - Collision: {format_loss(collision_loss.item())}"
                        f" - Pinch: {format_loss(pinch_loss.item())}"
                        f" - Kinematic: {format_loss(kinematic_loss.item())}"
                    )


            # Saving the checkpoint.
            torch.save(ik_model.state_dict(), Path(save_dir) / f"epoch_{epoch}.pth")
            torch.save(ik_model.state_dict(), Path(save_dir) / f"last.pth")

            # This is just for dev phase convenience and can be removed.
            torch.save(ik_model.state_dict(), Path(last_save_dir) / f"epoch_{epoch}.pth")
            torch.save(ik_model.state_dict(), Path(last_save_dir) / f"last.pth")

        return

def visualize_finger_pointclouds(human_points):
    """
    Visualize the point clouds of each finger.

    Parameters:
    - human_points: numpy array with shape [num_fingers, num_samples, 3]
    """
    num_fingers = human_points.shape[0]

    for finger_id in range(num_fingers):
        # Get the point cloud for the current finger
        finger_points = human_points[finger_id]
        print(f"Finger {finger_id} original points: {finger_points.shape[0]}")
        # print(f"Finger {finger_id} points: {finger_points[:10]}")
        # Create an Open3D point cloud object
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(finger_points)

        # Visualize the point cloud
        print(f"Visualizing finger {finger_id + 1}...")
        o3d.visualization.draw_geometries([pcd], window_name=f"Finger {finger_id + 1} Point Cloud")

def visualize_small_finger_pointcloud(human_points, finger_id=4):
    """
    Visualize the point cloud of the small finger (finger 4).

    Parameters:
    - human_points: numpy array with shape [num_fingers, num_samples, 3]
    - finger_id: ID of the finger to visualize (default is 4 for small finger)
    """
    # Get the point cloud for the small finger
    finger_points = human_points[finger_id]
    print(f"Finger {finger_id} original points: {finger_points.shape[0]}")
    print(f"Finger {finger_id} points (first 10): {finger_points[:10]}")  # Display first 10 points for inspection

    # Calculate min and max values for X, Y, Z coordinates
    x_min, x_max = finger_points[:, 0].min(), finger_points[:, 0].max()
    y_min, y_max = finger_points[:, 1].min(), finger_points[:, 1].max()
    z_min, z_max = finger_points[:, 2].min(), finger_points[:, 2].max()

    # Print the min and max values
    print(f"Finger {finger_id} min and max values:")
    print(f"X: min = {x_min}, max = {x_max}")
    print(f"Y: min = {y_min}, max = {y_max}")
    print(f"Z: min = {z_min}, max = {z_max}")

    # Create an Open3D point cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(finger_points)

    # Set point size for better visibility
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd)
    opt = vis.get_render_option()
    opt.point_size = 5  # Adjust this value to make the points more visible

    # Visualize the point cloud for small finger
    print(f"Visualizing small finger (finger {finger_id})...")
    vis.run()
    vis.destroy_window()



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-hand', type=str, default='allegro')
    parser.add_argument('-human_data', type=str, default='human')
    parser.add_argument('-ckpt_tag', type=str, default='')

    parser.add_argument('--w_chamfer', type=float, default=80.0)
    parser.add_argument('--w_curvature', type=float, default=0.1)
    parser.add_argument('--w_collision', type=float, default=0.0)
    parser.add_argument('--w_pinch', type=float, default=1.0)
    parser.add_argument('--w_retarget', type=float, default=10.0)
    args = parser.parse_args()

    config = get_config(args.hand)
    trainer = DexHiLTrainer(config)

    human_data_path = get_human_data(args.human_data)
    print("Training with human data:", human_data_path.as_posix())

    trainer.train(
        human_data_path,
        tag=args.ckpt_tag,
        w_chamfer=args.w_chamfer,
        w_curvature=args.w_curvature,
        w_collision=args.w_collision,
        w_pinch=args.w_pinch,
        w_retarget=args.w_retarget)
