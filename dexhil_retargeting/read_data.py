
import argparse
import numpy as np

def load_npz_safely(path):
    """Return qpos, keypoint dictionary, and the raw npz key list."""
    z = np.load(path, allow_pickle=True)
    files = list(z.files)

    qpos = None
    if "qpos" in files:
        qpos = z["qpos"]
        if getattr(qpos, "dtype", None) == object:
            qpos = np.stack(qpos, axis=0)

    keypoint = None
    if "keypoint" in files:
        arr = z["keypoint"]
        if isinstance(arr, np.ndarray) and arr.ndim == 0:
            keypoint = arr.item()  # {kp_name: (N,3)}
        else:
            raise ValueError("Unexpected 'keypoint' format in npz.")
    else:
        other_keys = [k for k in files if k != "qpos"]
        if len(other_keys) > 0:
            keypoint = {k: z[k] for k in other_keys}

    return qpos, keypoint, files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Path to an npz file.")
    parser.add_argument("--k", type=int, default=2, help="Number of samples to print.")
    args = parser.parse_args()

    np.set_printoptions(suppress=True, precision=6, linewidth=160)

    qpos, keypoint, files = load_npz_safely(args.path)
    print("Keys:", files)

    if qpos is not None:
        print(f"\n[qpos] shape: {qpos.shape}")
        K = min(args.k, len(qpos))
        for i in range(K):
            print(f"  qpos[{i}] = {qpos[i].tolist()}")
    else:
        print("\n[qpos] not found")

    if keypoint is not None and isinstance(keypoint, dict):
        print(f"\n[keypoint] names: {list(keypoint.keys())}")
        for name, arr in keypoint.items():
            arr = np.asarray(arr)
            print(f"  {name}: shape {arr.shape}")
            K = min(args.k, len(arr))
            for i in range(K):
                if arr.ndim == 2 and arr.shape[1] == 3:
                    x, y, z = arr[i]
                    print(f"    {name}[{i}] = [{x:.6f}, {y:.6f}, {z:.6f}]")
                else:
                    print(f"    {name}[{i}] = {arr[i]}")
    else:
        print("\n[keypoint] not found or has an unexpected format")

if __name__ == "__main__":
    main()
