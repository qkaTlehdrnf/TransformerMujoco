#!/usr/bin/env python
"""Check what a trained policy does: how often it stands, and a GIF of one episode.

    MUJOCO_GL=egl python explore_eval.py --env XiaoTianStand-v0 --curiosity \
        --policy log/XiaoTianStand-v0/sac_curious/policy.pth --gif stand.gif

Pass the same --algo / --curiosity / --hidden options used for training.
Use --policy random to measure a random-action baseline.
"""
import argparse
import sys

import gym
import numpy as np
import torch as tc
from tianshou.data import Batch

import tianshou_test as tt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--gif", default=None)
    p.add_argument("--gif-episode", type=int, default=0, help="which episode to record")
    args, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    targs = tt.get_args()

    env = gym.make("custom_env:" + targs.env)
    renderer = None
    if args.gif:
        import mujoco
        renderer = mujoco.Renderer(env.unwrapped.model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 1.2, 120, -20
    policy = None
    if args.policy != "random":
        policy = tt.make_policy(targs, env, "cpu")
        if targs.curiosity:
            policy = tt.add_curiosity(targs, policy, env, "cpu")
        policy.load_state_dict(tc.load(args.policy, map_location="cpu"))
        policy.eval()

    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=1000 + ep)
        u = env.unwrapped
        start_h, start_up, heights, standing = u.torso_height, u.upright, [], []
        done = False
        while not done:
            if policy is None:
                act = env.action_space.sample()
            else:
                act = policy(Batch(obs=obs[None], info={})).act
                act = policy.map_action(tc.as_tensor(act).detach().numpy())[0]
            obs, _, term, trunc, info = env.step(act)
            heights.append(info["torso_height"])
            standing.append(info["standing"])
            if renderer is not None and ep == args.gif_episode and len(heights) % 4 == 0:
                cam.lookat[:] = u.data.body("part_1").xipos  # follow the torso
                renderer.update_scene(u.data, cam)
                frames.append(renderer.render())
            done = term or trunc
        print(f"episode {ep}: start height {start_h:.3f} m, max {max(heights):.3f} m, "
              f"final {heights[-1]:.3f} m, upright {start_up:+.2f} -> {u.upright:+.2f}, "
              f"standing {100 * np.mean(standing):.0f}% of steps")

    if args.gif and frames:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=40, loop=0)
        print("saved", args.gif)


if __name__ == "__main__":
    main()
