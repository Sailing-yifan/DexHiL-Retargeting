# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn

def get_finger_fk(n_joint=4, hidden=128):
    return nn.Sequential(
        nn.Linear(n_joint, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),
        nn.Linear(hidden, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),
        nn.Linear(hidden, 3)
    )

def get_finger_ik(n_joint=4):
    """
    Helper to build r_i(q) vectors for kinematic retargeting.

    n_joint: number of joints for each finger.

    Returns a network that performs IK for a single finger.
    """
    hidden = 128
    return nn.Sequential(
        nn.Linear(3, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),

        nn.Linear(hidden, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),

        nn.Linear(hidden, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),

        nn.Linear(hidden, hidden),
        nn.LeakyReLU(),
        nn.BatchNorm1d(hidden),

        nn.Linear(hidden, n_joint),
        nn.Tanh()
    )


class FKModel(nn.Module):
    def __init__(self, keypoint_joints):
        # keypoint_joints: a list of list.
        # keypoint[i] is the indices of joints that drive the i-th keypoint.
        # Example: For allegro, [[0,1,2,3],[4,5,6,7],[8,9,10,11],[12,13,14,15]]

        super().__init__()
        num_fingers = len(keypoint_joints)

        self.nets = []
        self.n_total_joint = 0

        for joint in keypoint_joints:
            net = get_finger_fk(n_joint=len(joint))
            self.nets.append(net)
            self.n_total_joint += len(joint)

        self.nets = nn.ModuleList(self.nets)

        self.keypoint_joints = keypoint_joints

    def forward(self, joint):
        # x: [B, DOF], joint values. normalized to [-1, 1].
        # out:   [B, N, 3], sequence of keypoint.
        keypoints = []
        for i, net in enumerate(self.nets):
            joint_ids = self.keypoint_joints[i]
            keypoint = net(joint[:, joint_ids])
            keypoints.append(keypoint)

        return torch.stack(keypoints, dim=1)


class IKModel(nn.Module):
    def __init__(self, keypoint_joints):
        """
        keypoint_joints: a list of list. keypoint[i] is the indices of joints that drive the i-th keypoint.
        Example: [[0,1,2,3], [4,5,6,7], [8,9,10,11], [12,13,14,15]]
        """
        super().__init__()
        self.n_total_joint = 0
        self.nets = []

        # Build one IK network per finger.
        for joint in keypoint_joints:
            net = get_finger_ik(n_joint=len(joint))
            self.nets.append(net)
            self.n_total_joint += len(joint)

        self.nets = nn.ModuleList(self.nets)
        self.keypoint_joints = keypoint_joints

    def forward(self, x):
        """
        x:   [B, N, 3], sequence of keypoints.
        out: [B, DOF], joint values. normalized to [-1, 1].
        """
        batch_size = x.size(0)
        n_points = x.size(1)
        out = torch.zeros((batch_size, self.n_total_joint)).to(x.device)

        # Run each finger-specific IK network.
        for i in range(n_points):
            joint = self.nets[i](x[:, i])
            out[:, self.keypoint_joints[i]] = joint

        return out

class GroupIKModel(nn.Module):
    """IK model for a subset of fingers that writes into a shared DOF vector."""

    def __init__(self, group_finger_ids, group_keypoint_joints, dof_total):
        super().__init__()
        assert len(group_finger_ids) == len(group_keypoint_joints)

        self.group_finger_ids = list(group_finger_ids)
        self.group_keypoint_joints = [list(j) for j in group_keypoint_joints]
        self.dof_total = int(dof_total)

        self.nets = nn.ModuleList([
            get_finger_ik(n_joint=len(joint_ids))
            for joint_ids in self.group_keypoint_joints
        ])

    def forward(self, x):
        B = x.size(0)
        out = torch.zeros((B, self.dof_total), device=x.device, dtype=x.dtype)

        for local_i, (finger_i, joint_ids) in enumerate(zip(self.group_finger_ids, self.group_keypoint_joints)):
            pred = self.nets[local_i](x[:, finger_i, :])      # [B, len(joint_ids)]
            out[:, joint_ids] = pred

        return out
