# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import sapien.core as sapien
from sapien.utils import Viewer
from torch.utils.data import DataLoader
import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from dexhil_retargeting.utils.config_utils import get_config, save_json
from dexhil_retargeting.utils.hand_utils import get_entity_by_name, get_active_joints, get_active_joint_indices
from datetime import datetime
from tqdm import tqdm

import os
from pathlib import Path
import math

class HandKinematicModel:
    def __init__(self,
                 scene=None,
                 render=False,
                 hand=None,
                 hand_urdf='',
                 n_hand_dof=20,
                 base_link='base_link',
                 joint_names=[],
                 verbose=False,
                 # Ideally, these two guys (PD controller args) shouldn't be here.
                 # -- There should be a controller class. I leave them here for code simplicity (maybe truth: or because I am lazy).
                 # If you see your hand model doing something weird (in the simulation viewer below), tune them.
                 kp=10.0,
                 kd=500):

        self.engine = None
        self.verbose = verbose
        renderer = None
        if scene is None:
            engine = sapien.Engine()

            if render:
                renderer = sapien.SapienRenderer()
                engine.set_renderer(renderer)
                if self.verbose:
                    print("Render mode enabled.")
            scene_config = sapien.SceneConfig()
            scene_config.default_dynamic_friction = 1.0
            scene_config.default_static_friction = 1.0
            scene_config.default_restitution = 0.00
            scene_config.contact_offset = 0.02
            scene_config.enable_pcm = False
            scene_config.solver_iterations = 25
            scene_config.solver_velocity_iterations = 1
            scene = engine.create_scene(scene_config)
            self.engine = engine

        self.scene = scene
        self.renderer = renderer

        if hand is not None:
            self.hand = hand

        else:
            loader = scene.create_urdf_loader()
            self.hand = loader.load(hand_urdf)
            self.hand.set_root_pose(sapien.Pose([0, 0, 0.35], [0.695, 0, -0.718, 0]))

        self.pmodel = self.hand.create_pinocchio_model()

        # Setup hand base link.
        self.base_link = get_entity_by_name(self.hand.get_links(), base_link)
        self.base_link_idx = self.hand.get_links().index(self.base_link)

        # Setup hand dofs.
        self.all_joints = get_active_joints(self.hand, joint_names)
        all_limits = [joint.get_limits() for joint in self.all_joints]

        self.joint_names = joint_names
        self.user_idx_to_sim_idx = get_active_joint_indices(self.hand, joint_names)
        if self.verbose:
            print("User-to-sim joint order:", self.user_idx_to_sim_idx)
        self.sim_idx_to_user_idx = [self.user_idx_to_sim_idx.index(i) for i in range(len(self.user_idx_to_sim_idx))]
        if self.verbose:
            print("Sim-to-user joint order:", self.sim_idx_to_user_idx)

        self.joint_lower_limit = np.array([l[0][0] for l in all_limits])  # this is in user specified "joint_name" order
        self.joint_upper_limit = np.array([l[0][1] for l in all_limits])  # this is in user specified "joint_name" order
        if self.verbose:
            print(self.joint_lower_limit, self.joint_upper_limit)

        init_qpos = self.convert_user_order_to_sim_order((self.joint_lower_limit + self.joint_upper_limit) / 2)
        self.hand.set_qpos(init_qpos)
        self.hand.set_qvel(0.0 * init_qpos)
        self.qpos_target = init_qpos

        for i, joint in enumerate(self.all_joints):
            if self.verbose:
                print(i, self.joint_names[i], joint, self.joint_lower_limit[i], self.joint_upper_limit[i])
            joint.set_drive_property(kp, kd, force_limit=100000)

        if not hasattr(self, "config"):
            self.config = {}
        # _build_mimic_maps tolerates configs without mimic entries.
        self.config.setdefault("joint_order", self.joint_names)

    def __del__(self):
        if hasattr(self, "engine"):
            del self.engine
        if hasattr(self, "scene"):
            del self.scene

    def get_n_dof(self):
        '''
            number of dof.
        '''
        return len(self.joint_lower_limit)

    def get_joint_limit(self):
        '''
            Get the hand joint limit.
        '''
        return self.joint_lower_limit, self.joint_upper_limit

    def initialize_keypoint(self, keypoint_link_names, keypoint_offsets):
        '''
            Setup keypoints to track.
        '''
        keypoint_links = [get_entity_by_name(self.hand.get_links(), link) for link in keypoint_link_names]
        if self.verbose:
            print("Keypoint links:", keypoint_links)

        keypoint_links_id_dict = {link_name: (self.hand.get_links().index(keypoint_links[i]), i) for i, link_name in enumerate(keypoint_link_names)}
        self.keypoint_links = keypoint_links
        self.keypoint_links_id_dict = keypoint_links_id_dict
        self.keypoint_offsets = np.array(keypoint_offsets)

    def convert_user_order_to_sim_order(self, qpos):
        return qpos[self.sim_idx_to_user_idx]

    def _build_mimic_maps(self, config_joint_order):
        name_to_idx = {n: i for i, n in enumerate(config_joint_order)}
        mimic_cfg = (self.config or {}).get("mimic", [])

        mimic_map = {}            # child_idx -> (parent_idx, mult, off)
        parent_to_children = {}   # parent_idx -> list of (child_idx, mult, off)
        for item in (mimic_cfg or []):
            c = name_to_idx[item["child"]]
            p = name_to_idx[item["parent"]]
            mult = float(item.get("mult", 1.0))
            off  = float(item.get("offset", 0.0))
            mimic_map[c] = (p, mult, off)
            parent_to_children.setdefault(p, []).append((c, mult, off))

        independent_idx = [i for i in range(len(config_joint_order)) if i not in mimic_map]
        self._mimic_map = mimic_map
        self._independent_idx = independent_idx
        self._has_mimic = len(mimic_map) > 0

        jl, ju = self.joint_lower_limit, self.joint_upper_limit
        indep_lower = jl[independent_idx].copy()
        indep_upper = ju[independent_idx].copy()

        for k, p in enumerate(independent_idx):
            lo_p, hi_p = jl[p], ju[p]
            if p in parent_to_children:
                for (c, mult, off) in parent_to_children[p]:
                    lo_c, hi_c = jl[c], ju[c]
                    if mult == 0.0:
                        # Child is fixed at offset; the parent keeps its own limits.
                        pass
                    else:
                        # Infer the feasible parent interval from the child limits.
                        a = (lo_c - off) / mult
                        b = (hi_c - off) / mult
                        lo_mapped = min(a, b)
                        hi_mapped = max(a, b)
                        lo_p = max(lo_p, lo_mapped)
                        hi_p = min(hi_p, hi_mapped)
            indep_lower[k] = lo_p
            indep_upper[k] = hi_p

        # Avoid empty intervals at numerical boundaries.
        eps = 1e-8
        indep_upper = np.maximum(indep_upper, indep_lower + eps)

        self._indep_lower = indep_lower
        self._indep_upper = indep_upper

    def _expand_with_mimic_user_order(self, qpos_user):
        qpos_user = np.asarray(qpos_user, dtype=float)
        dof = len(self.joint_lower_limit)

        if len(qpos_user) == dof:

            q = qpos_user.copy()
            if self._has_mimic:
                indep = self._independent_idx
                q[indep] = np.clip(q[indep], self._indep_lower, self._indep_upper)

            for child, (parent, mult, off) in self._mimic_map.items():
                q[child] = q[parent] * mult + off
        elif self._has_mimic and len(qpos_user) == len(self._independent_idx):
            q = np.zeros(dof, dtype=float)
            indep = self._independent_idx
            vals = np.clip(qpos_user, self._indep_lower, self._indep_upper)
            for v, i in zip(vals, indep):
                q[i] = float(v)
            for child, (parent, mult, off) in self._mimic_map.items():
                q[child] = q[parent] * mult + off
        else:
            raise ValueError(
                f"qpos length mismatch: got {len(qpos_user)}, "
                f"expected {dof} (full) or {len(self._independent_idx)} (independent)"
            )

        eps = 1e-9
        for child, (parent, mult, off) in self._mimic_map.items():
            lc, uc = self.joint_lower_limit[child], self.joint_upper_limit[child]
            if q[child] < lc - eps: q[child] = lc
            if q[child] > uc + eps: q[child] = uc

        for child, (parent, mult, off) in self._mimic_map.items():
            lhs = q[child]
            rhs = q[parent] * mult + off
            if not np.isclose(lhs, rhs, atol=1e-7, rtol=0.0):
                raise RuntimeError(
                    f"[MIMIC BROKEN after expand] child {child}: {lhs} vs parent {parent}: {rhs} (mult={mult}, off={off})"
                )
        return q

    def keypoint_from_qpos(self, qpos, ret_vec=False):
        # qpos_user_full = self._expand_with_mimic_user_order(qpos)
        qpos_sim = self.convert_user_order_to_sim_order(qpos)
        self.pmodel.compute_forward_kinematics(qpos_sim)
        base_pose = self.pmodel.get_link_pose(self.base_link_idx)

        result = {}
        vec_result = []
        for m, (link_idx, i) in self.keypoint_links_id_dict.items():
            pose = self.pmodel.get_link_pose(link_idx)
            new_pose = sapien.Pose(
                p=pose.p + (pose.to_transformation_matrix()[:3, :3] @ self.keypoint_offsets[i].reshape(3, 1)).reshape(-1),
                q=pose.q
            )
            x = (base_pose.inv() * new_pose).p
            vec_result.append(x)
            result[m] = x

        if ret_vec:
            return np.array(vec_result)
        return result

    @staticmethod
    def build_from_config(config, **kwargs):
        render = kwargs.get("render", False)
        urdf_path = config["urdf_path"]
        base_link = config["base_link"]
        joint_order = config["joint_order"]

        model = HandKinematicModel(
            hand_urdf=urdf_path,
            render=render,
            n_hand_dof=len(joint_order),
            base_link=base_link,
            joint_names=joint_order,
            verbose=kwargs.get("verbose", False),
        )
        # Store the config before building mimic indices.
        model.config = config
        model._build_mimic_maps(joint_order)
        return model

    def get_viewer_env(self):
        return HandViewerEnv(self)

    def get_scene(self):
        return self.scene

    def get_renderer(self):
        return self.renderer

    def set_qpos_target(self, qpos):
        qpos_user_full = self._expand_with_mimic_user_order(np.asarray(qpos, dtype=float))
        qpos_sim = self.convert_user_order_to_sim_order(qpos_user_full)
        self.qpos_target = qpos_sim
        if self.verbose:
            print(qpos_sim)
        for i in range(len(qpos_sim)):
            self.all_joints[i].set_drive_target(self.qpos_target[i])

class HandViewerEnv:
    def __init__(self, model):
        scene = model.get_scene()
        scene.set_timestep(1 / 100.0)
        scene.set_ambient_light([0.5, 0.5, 0.5])
        scene.add_directional_light([0, 1, -1], [0.5, 0.5, 0.5], shadow=True)
        scene.add_ground(altitude=0)

        viewer = Viewer(model.get_renderer())
        viewer.set_scene(scene)
        viewer.window.set_camera_position([0.1550926,-0.1623763, 0.7064089])
        viewer.window.set_camera_rotation([0.8716827, 0.3260138, 0.12817779, 0.3427167])
        viewer.window.set_camera_parameters(near=0.05, far=100, fovy=1)

        self.model = model
        self.scene = scene
        self.viewer = viewer

    def update(self):
        self.scene.step()
        self.scene.update_render()
        self.viewer.render()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hand', type=str, default='allegro')
    args = parser.parse_args()

    config = get_config(args.hand)
    model = HandKinematicModel.build_from_config(config, render=True)
    viewer_env = model.get_viewer_env()

    n_dof = model.get_n_dof()
    dof_lower, dof_upper = model.get_joint_limit()

    def get_sampling_bounds(m):
        if getattr(m, "_has_mimic", False):
            indep = m._independent_idx
            # Prefer the tightened feasible bounds computed from mimic rules.
            lo = getattr(m, "_indep_lower", None)
            hi = getattr(m, "_indep_upper", None)
            if lo is None or hi is None:
                lo = m.joint_lower_limit[indep]
                hi = m.joint_upper_limit[indep]
            return indep, lo, hi
        else:
            full_idx = list(range(n_dof))
            return full_idx, dof_lower, dof_upper

    steps = 0
    while True:
        viewer_env.update()

        steps += 1
        if steps % 30 == 0:
            indep_idx, lo, hi = get_sampling_bounds(model)
            q_indep = np.random.uniform(0.0, 1.0, len(indep_idx)) * (hi - lo) + lo

            q_user_full = model._expand_with_mimic_user_order(q_indep)
            q_sim = model.convert_user_order_to_sim_order(q_user_full)

            model.hand.set_qpos(q_sim)
