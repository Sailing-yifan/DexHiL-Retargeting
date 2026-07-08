# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from dexhil_retargeting.mocap.replay_mocap import ReplayMocap
from dexhil_retargeting.env.hand import HandKinematicModel
from dexhil_retargeting import load_model, get_config
import argparse
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-hand', type=str, default='allegro')
    parser.add_argument('-ckpt_tag', type=str, default='alex')
    parser.add_argument('-data', type=str, default='human')
    parser.add_argument('-epoch', type=int, default=0)
    parser.add_argument('--verbose', action='store_true')

    args = parser.parse_args()

    # DexHiL Retargeting model.
    model = load_model(args.ckpt_tag, epoch=args.epoch, verbose=args.verbose)

    # Motion Capture.
    mocap = ReplayMocap(args.data)

    # Robot Simulation.
    config = get_config(args.hand)
    hand = HandKinematicModel.build_from_config(config, render=True)
    viewer_env = hand.get_viewer_env()

    # Run!
    while True:

        viewer_env.update()

        result = mocap.get()

        if result['status'] == 'recording' and result["result"] is not None:
            start_time = time.time()
            qpos = model.forward(result["result"])
            hand.set_qpos_target(qpos)
            if args.verbose:
                print(f"model time: {time.time() - start_time:.6f} seconds")

        if result['status'] == 'quit':
            break

if __name__ == '__main__':
    main()
