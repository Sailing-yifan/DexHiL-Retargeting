# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import numpy as np
import open3d as o3d
# Some helpers are adapted from Sapien and ManiSkill utilities.

# This API is used in collision classifier training.
# -- pending updates.
def check_contact(scene,
                  actors1,
                  actors2,
                  impulse_threshold=1e-10):

    actor_set1 = set(actors1)
    actor_set2 = set(actors2)
    for contact in scene.get_contacts():
        contact_actors = {contact.actor0, contact.actor1}
        if len(actor_set1 & contact_actors) > 0 and len(
                actor_set2 & contact_actors) > 0:
            impulse = [point.impulse for point in contact.points]
            if np.sum(np.abs(impulse)) < impulse_threshold:

                continue
            return True
    return False

def get_active_joint_indices(
    articulation, joint_names
):
    all_joint_names = [x.name for x in articulation.get_active_joints()]
    joint_indices = [all_joint_names.index(x) for x in joint_names]
    return joint_indices

def get_active_joints(articulation, joint_names):
    joints = articulation.get_active_joints()
    joint_indices = get_active_joint_indices(articulation, joint_names)
    return [joints[idx] for idx in joint_indices]

def get_entity_by_name(entities, name: str, is_unique=True):
    matched_entities = [x for x in entities if x.get_name() == name]
    if len(matched_entities) > 1:
        if not is_unique:
            return matched_entities
        else:
            raise RuntimeError(f"Multiple entities with the same name {name}.")
    elif len(matched_entities) == 1:
        return matched_entities[0]
    else:
        return None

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
