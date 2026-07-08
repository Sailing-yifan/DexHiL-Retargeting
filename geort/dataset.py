import numpy as np
import open3d as o3d
from torch.utils.data import Dataset
import torch


class HumanTipRootDataset(Dataset):
    """
    Return aligned human points per frame:
      - tips5:  [5,3]  (thumb + index + middle + ring + little)
      - roots4: [4,3]  (index_root + middle_root + ring_root + little_root)
    """
    def __init__(self, raw_np, tip_ids_5, root_ids_4, n=20000, resample_resolution=0.001):
        assert raw_np.ndim >= 3, "human np must be [T, K, >=3]"
        self.tip_ids = list(tip_ids_5)
        self.root_ids = list(root_ids_4)

        tips5 = raw_np[:, self.tip_ids, :3].astype(np.float32)
        roots4 = raw_np[:, self.root_ids, :3].astype(np.float32)

        # Keep tip/root pairs aligned by resampling on a shared anchor cloud.
        aligned = np.concatenate([tips5, roots4], axis=1)
        anchor_points = aligned.mean(axis=1)
        down_idx = voxel_downsample_indices(anchor_points, voxel_size=resample_resolution)

        tips5 = tips5[down_idx]
        roots4 = roots4[down_idx]
        anchor_points = anchor_points[down_idx]

        if anchor_points.shape[0] == 0:
            raise ValueError("HumanTipRootDataset received no valid points after downsampling.")

        target_size = int(n)
        if anchor_points.shape[0] > target_size:
            sample_idx = np.random.choice(anchor_points.shape[0], size=target_size, replace=False)
            tips5 = tips5[sample_idx]
            roots4 = roots4[sample_idx]
        elif anchor_points.shape[0] < target_size:
            upsampled_anchor = upsample_array(anchor_points, K=target_size)
            nearest_idx = nearest_neighbor_indices(anchor_points, upsampled_anchor)
            tips5 = tips5[nearest_idx]
            roots4 = roots4[nearest_idx]

        self.tips5 = tips5.astype(np.float32)
        self.roots4 = roots4.astype(np.float32)

    def __len__(self):
        return self.tips5.shape[0]

    def __getitem__(self, i):
        return {
            "tips5": torch.from_numpy(self.tips5[i]),
            "roots4": torch.from_numpy(self.roots4[i]),
        }


def voxel_downsample_indices(points, voxel_size):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"voxel_downsample_indices expects [N, 3], got {points.shape}")
    if points.shape[0] == 0 or voxel_size is None or voxel_size <= 0:
        return np.arange(points.shape[0], dtype=np.int64)

    voxel_coords = np.floor(points / float(voxel_size)).astype(np.int64)
    _, first_idx = np.unique(voxel_coords, axis=0, return_index=True)
    return np.sort(first_idx.astype(np.int64))


def nearest_neighbor_indices(reference_points, query_points):
    reference_points = np.asarray(reference_points, dtype=np.float64)
    query_points = np.asarray(query_points, dtype=np.float64)
    if reference_points.ndim != 2 or reference_points.shape[1] != 3:
        raise ValueError(f"nearest_neighbor_indices expects reference_points [N, 3], got {reference_points.shape}")
    if query_points.ndim != 2 or query_points.shape[1] != 3:
        raise ValueError(f"nearest_neighbor_indices expects query_points [M, 3], got {query_points.shape}")
    if reference_points.shape[0] == 0:
        raise ValueError("reference_points must not be empty")

    ref_pcd = o3d.geometry.PointCloud()
    ref_pcd.points = o3d.utility.Vector3dVector(reference_points)
    kdtree = o3d.geometry.KDTreeFlann(ref_pcd)

    nn_idx = np.zeros(query_points.shape[0], dtype=np.int64)
    for i, point in enumerate(query_points):
        _, idx, _ = kdtree.search_knn_vector_3d(point, 1)
        nn_idx[i] = int(idx[0])
    return nn_idx

def upsample_array(x, K=50000):
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        raise ValueError("upsample_array requires at least one point.")
    if K <= n:
        return x[:K].astype(np.float32)

    SEED = 0
    KNN_K = 12
    SPARSE_Q = 0.70
    MAX_ITERS = 300000

    rng = np.random.default_rng(SEED)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(x)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    k_query = min(n, KNN_K + 1)
    neigh_idx_list = []
    neigh_dist_list = []
    kth_dist = np.zeros(n, dtype=np.float64)

    for i in range(n):
        _, idx, d2 = kdtree.search_knn_vector_3d(pcd.points[i], k_query)
        idx = np.asarray(idx, dtype=np.int64)
        d2 = np.asarray(d2, dtype=np.float64)

        idx = idx[1:]
        d = np.sqrt(d2[1:]) if d2.size > 1 else np.zeros((0,), dtype=np.float64)

        neigh_idx_list.append(idx)
        neigh_dist_list.append(d)
        kth_dist[i] = d[-1] if d.size > 0 else 0.0

    eps = 1e-9
    if np.all(kth_dist <= eps):
        need = K - n
        idx = rng.integers(0, n, size=need)
        out = np.concatenate([x, x[idx]], axis=0)
        return out[:K].astype(np.float32)

    step = float(np.percentile(kth_dist, 50) * 0.5)
    step = max(step, float(np.percentile(kth_dist, 10)))
    pair_max = float(np.percentile(kth_dist, 95) * 1.5)
    pair_max = max(pair_max, step * 2.0)

    thr = np.quantile(kth_dist, SPARSE_Q)
    candidates = np.where(kth_dist >= thr)[0]
    if candidates.size == 0:
        candidates = np.arange(n)

    w = kth_dist[candidates].copy()
    w = w / (w.sum() + 1e-12)

    need = K - n
    new_points = []
    it = 0

    while need > 0 and it < MAX_ITERS:
        it += 1
        i = int(rng.choice(candidates, p=w))

        nbr_idx = neigh_idx_list[i]
        nbr_dist = neigh_dist_list[i]
        if nbr_idx.size == 0:
            continue

        mask = (nbr_dist > step) & (nbr_dist <= pair_max)
        if not np.any(mask):
            continue

        cand_j = nbr_idx[mask]
        cand_d = nbr_dist[mask]

        top = np.argsort(-cand_d)[: min(3, cand_d.size)]
        pick = int(rng.choice(top))
        j = int(cand_j[pick])
        dist = float(cand_d[pick])

        m = int(np.ceil(dist / step) - 1)
        if m <= 0:
            continue
        m = min(m, need)

        p1, p2 = x[i], x[j]
        t = np.linspace(0.0, 1.0, m + 2, dtype=np.float64)[1:-1][:, None]
        pts = p1 + (p2 - p1) * t

        new_points.append(pts)
        need -= pts.shape[0]

    if len(new_points) > 0:
        new_points = np.concatenate(new_points, axis=0)
    else:
        new_points = np.zeros((0, 3), dtype=np.float64)

    if new_points.shape[0] < (K - n):
        remain = (K - n) - new_points.shape[0]
        ww = kth_dist.copy()
        ww = ww / (ww.sum() + 1e-12)
        idx = rng.choice(n, size=remain, replace=True, p=ww)
        fill = x[idx]
        new_points = np.concatenate([new_points, fill], axis=0)

    out = np.concatenate([x, new_points], axis=0)[:K]
    return out.astype(np.float32)

class MultiPointDataset:
    def __init__(self, points, verbose=False):
        self.points = np.array(points)  # [Num_Fingers, Num_Samples, 3]
        if verbose:
            print(f"MultiPointDataset points shape: {self.points.shape}")

    @staticmethod
    def from_points(points, n, resample_to=50000, resample_resolution=0.001,
                    visualize=False, verbose=False):
        """
        This is the actual initialization function.
        """
        num_fingers = points.shape[0]
        if verbose:
            print(f"Number of fingers: {num_fingers}")
        all_points = []

        # Resampling to reduce spatial imbalance.
        for finger_id in range(num_fingers):
            if verbose:
                print(f"Original points for finger {finger_id}: {points[finger_id].shape[0]}")
                print(f"Processing finger {finger_id + 1}/{num_fingers}")

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[finger_id])

            downpcd = pcd.voxel_down_sample(voxel_size=resample_resolution)
            resampled_points = np.asarray(downpcd.points)

            if verbose:
                print(f"Downsampled points for finger {finger_id}: {resampled_points.shape}")
            if resampled_points.shape[0] < 2:
                raise ValueError(
                    f"Resampled points for finger {finger_id} have too few points: {resampled_points.shape[0]}"
                )

            if visualize:
                o3d.visualization.draw_geometries(
                    [downpcd],
                    window_name=f"Finger {finger_id} downsampled"
                )

            upsampled_points = upsample_array(resampled_points, K=resample_to)
            if verbose:
                print(f"Upsampled points for finger {finger_id}: {upsampled_points.shape[0]}")

            if visualize:
                upsampled_pcd = o3d.geometry.PointCloud()
                upsampled_pcd.points = o3d.utility.Vector3dVector(upsampled_points)

                o3d.visualization.draw_geometries(
                    [upsampled_pcd],
                    window_name=f"Finger {finger_id} upsampled"
                )

            all_points.append(upsampled_points)

        return MultiPointDataset(np.array(all_points).astype(np.float32), verbose=verbose)


    def __len__(self):
        return self.points.shape[1]

    def __getitem__(self, idx):
        return self.points[:, idx]



class RobotKinematicsDataset:
    def __init__(self, qpos_keypoint_file, keypoint_names, verbose=False):
        np_array = np.load(qpos_keypoint_file,  allow_pickle=True)

        self.qpos = np_array["qpos"]
        self.keypoints = np_array["keypoint"].item()
        self.keypoint_names = keypoint_names
        if verbose:
            print(f"Loaded npz file: {qpos_keypoint_file}")
            print(f"Keys in npz file: {np_array.keys()}")
            print("Keypoint names:", self.keypoint_names)
            print(f"qpos shape: {self.qpos.shape}")
            print(f"Number of keypoints: {len(self.keypoints)}")
        self.n = len(self.qpos)
        return

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        keypoint_data = []
        for name in self.keypoint_names:
            keypoint_data.append(self.keypoints[name][idx][:3])

        return {"qpos": self.qpos[idx].astype(np.float32), "keypoint": np.array(keypoint_data).astype(np.float32)}

    def export_robot_pointcloud(self, keypoint_names):
        all_keypoint_data = []
        for keypoint_name in keypoint_names:
            all_keypoint_data.append(self.keypoints[keypoint_name])
        return np.array(all_keypoint_data)


if __name__ == '__main__':
    dataset = RobotKinematicsDataset("../data/allegro_native.npz", ["link_3.0_tip", "link_3.0_tip"])
    print(dataset[0])
