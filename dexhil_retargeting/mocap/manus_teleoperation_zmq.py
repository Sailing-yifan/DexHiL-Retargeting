
import threading
import numpy as np
import zmq
import time
import argparse
import json
from dexhil_retargeting.env.hand import HandKinematicModel
from loop_rate_limiters import RateLimiter
from pyzlg_dexhand import RightDexHand, ControlMode
from dexhil_retargeting import get_config, load_model

DEBUG_PRINT = True

# ----- shared buffer between ZMQ thread and main thread -----
shared_data = {
    "latest": None
}
shared_lock = threading.Lock()

def send_commands_to_dexhand(qpos, hand=None):
    """Send retargeted joint positions to the dexterous hand."""
    if hand is None:
        return

    joint_indices = {
        "th_dip": 2, "th_mcp": 1, "th_rot": 0,
        "ff_dip": 6, "ff_mcp": 5, "ff_spr": 4,
        "mf_dip": 10, "mf_mcp": 9, "rf_dip": 14,
        "rf_mcp": 13, "lf_dip": 18, "lf_mcp": 17
    }

    enabled_fingers = {
        "thumb": True, "index": True, "middle": True, "ring": True,
        "little": True, "spread": True
    }

    finger_groups = {
        "thumb": ["th_rot", "th_mcp", "th_dip"],
        "index": ["ff_mcp", "ff_dip"], "middle": ["mf_mcp", "mf_dip"],
        "ring": ["rf_mcp", "rf_dip"], "little": ["lf_mcp", "lf_dip"],
        "spread": ["ff_spr"]
    }

    # print("Preparing to send the following joint commands:")
    cmd_args = {}
    for finger, joints in finger_groups.items():
        if not enabled_fingers[finger]:
            continue
        for hw_joint in joints:
            if hw_joint in joint_indices and joint_indices[hw_joint] < len(qpos):
                cmd_args[hw_joint] = float(np.rad2deg(qpos[joint_indices[hw_joint]]))

    if cmd_args:
        try:
            hand.move_joints(**cmd_args, control_mode=ControlMode.CASCADED_PID)
            # print("Command sent successfully")
        except Exception as e:
            print(f"Command sending failed: {e}")


class GloveDataProcessor:
    """pure numpy processor, no torch here"""
    def __init__(self, glove_id):
        self.glove_id = glove_id
        # fixed rotation matrix
        self.frame_mesh_restore_rot_mat = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1]
        ])

    def mirror_coordinates(self, positions):
        positions[:, 0] *= -1.0
        return positions

    def process_glove_msg(self, data):
        nodes = data.get("nodes", [])
        arr = np.array([node["pos"] for node in nodes], dtype=np.float32)
        arr = self.mirror_coordinates(arr)
        arr = arr @ self.frame_mesh_restore_rot_mat.T
        return arr


class GloveSubscriber:
    """Subscriber using ZMQ"""
    def __init__(self, glove_indexes, zmq_addr="tcp://127.0.0.1:5556"):
        self.processors = {}
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.connect(zmq_addr)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._data_lock = threading.Lock()
        self.zmq_thread = threading.Thread(target=self.zmq_loop, daemon=True)
        self.zmq_thread.start()

    def zmq_loop(self):
        while True:
            try:
                raw_msg = self.socket.recv()
                data = json.loads(raw_msg.decode("utf-8"))
                glove_id = int(data.get("glove_id", 0))

                if glove_id not in self.processors:
                    print(f"[ZMQ] New glove id: {glove_id}")
                    self.processors[glove_id] = GloveDataProcessor(glove_id)

                processor = self.processors[glove_id]
                arr = processor.process_glove_msg(data)

                with shared_lock:
                    shared_data["latest"] = arr
            except Exception as e:
                print(f"[ZMQ Error] {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-hand', type=str, default='dexhand')
    parser.add_argument('-ckpt_tag', type=str, default='deploy_dexhand')
    parser.add_argument('-epoch', type=int, default=0)
    parser.add_argument('-data', type=str, default='czx')

    args = parser.parse_args()

    print(f"[Main] Loading model tag: {args.ckpt_tag}, epoch: {args.epoch}")
    model = load_model(tag=args.ckpt_tag, epoch=args.epoch)

    # 2) setup sim
    config = get_config(args.hand)
    hand = HandKinematicModel.build_from_config(config, render=True)
    #viewer_env = hand.get_viewer_env()

    # 3) start ZMQ
    glove_indexes = [0, 1]
    zmq_addr = "tcp://127.0.0.1:5556"
    glove_subscriber = GloveSubscriber(glove_indexes, zmq_addr=zmq_addr)

    # Init Real Hand
    try:
        real_hand = RightDexHand()
        real_hand.init()
        print("Dexterous hand initialized.")
    except Exception as e:
        print(f"Dexterous hand initialization failed: {e}")
        real_hand = None

    rate = RateLimiter(frequency=120.0, warn=False)

    while True:
        #viewer_env.update()
        with shared_lock:
            latest = shared_data["latest"]
            shared_data["latest"] = None

        if latest is not None:
            start_t = time.time()

            # Forward model
            qpos = model.forward(latest)

            # Print info
            # print("QPOS:", qpos)
            infer_t = time.time() - start_t
            # print(f"[MAIN] model forward time: {infer_t:.6f}s")

            # Control Real Hand
            if real_hand is not None:
                real_hand.clear_errors()
                send_commands_to_dexhand(qpos, real_hand)
                try:
                    feedback = real_hand.get_feedback()
                    # print(f"ff_spr angle: {feedback.joints['ff_spr'].angle}")
                except:
                    pass

            # Apply to Sim
            #hand.hand.set_qpos(qpos)

        rate.sleep()

if __name__ == "__main__":
    main()
