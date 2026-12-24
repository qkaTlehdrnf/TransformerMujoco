"""Compare foal agents: from N random fallen starts, how often and how fast each stands up.

    python foal_eval.py name=path.pth [name=path.pth ...] [--episodes 8]

"Stood" = upright > 0.9 and torso above 80% of the target height, held for 1 s.
"""
import argparse

import gym
import numpy as np
import torch as tc
from tianshou.data import Batch, to_numpy

import custom_env  # noqa: F401
from foal_train import build, load


def run(policy, env, seed):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    t_stand, hmax = None, 0.0
    for k in range(500):
        with tc.no_grad():
            act = to_numpy(policy(Batch(obs=obs[None], info={})).act)
        obs, r, term, trunc, info = env.step(policy.map_action(act)[0])
        hmax = max(hmax, info["height"])
        if t_stand is None and info["stood_steps"] >= 50:
            t_stand = (k - 49) * u.dt
    return t_stand, hmax, info["up"], info["height"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("agents", nargs="+")
    p.add_argument("--episodes", type=int, default=8)
    args = p.parse_args()
    for spec in args.agents:
        name, path = spec.split("=", 1)
        env = gym.make("custom_env:XiaoTianFoal-v0")
        ns = argparse.Namespace(hidden=[256, 256], lr=3e-4, curiosity=0.0)
        policy = build(ns, env)
        load(policy, path)
        policy.eval()
        res = [run(policy, env, 100 + i) for i in range(args.episodes)]
        ok = [r[0] for r in res if r[0] is not None]
        print(f"{name:10s} stood {len(ok)}/{len(res)}"
              f"  time {np.mean(ok) if ok else float('nan'):4.1f} s"
              f"  max height {np.mean([r[1] for r in res]) * 100:4.1f} cm"
              f"  final upright {np.mean([r[2] for r in res]):5.2f}"
              f"  final height {np.mean([r[3] for r in res]) * 100:4.1f} cm", flush=True)


if __name__ == "__main__":
    main()
