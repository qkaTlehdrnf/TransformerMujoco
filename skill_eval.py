"""What did each discovered skill turn into? Describe every skill of a skill checkpoint.

    python skill_eval.py name=ckpt.pth ... [--episodes 4] [--env-kw n_skills=4,...]

For each skill z the robot starts limp (the same random falls for every skill),
runs z alone for 10 s, and the second half is measured:

    height   torso height (m)         up     torso up-axis: 1 belly down, -1 on its back
    top      highest point (m)        speed  planar speed (m/s)
    spin     body rotation (rad/s)    W      mechanical power
    crawl / walk / roll   the morph env's form scores, used here only as labels
    disc     how often the skill discriminator names z from the state (for METRA
             checkpoints: how often phi's largest coordinate is z, a rough guide)

These labels never enter training: they only say what the skills look like.
"""
import argparse
from argparse import Namespace

import gym
import numpy as np
import torch as tc
from tianshou.data import Batch, to_numpy

import custom_env  # noqa: F401
from foal_train import build, load
from morph_train import parse_env_kw
from skills import SkillDiscriminatorPolicy


def run(policy, env, z, seed, steps=500):
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    u.set_skill(z)
    obs = u._get_obs()
    rows, hits = [], []
    for t in range(steps):
        with tc.no_grad():
            a = policy.map_action(to_numpy(policy(Batch(obs=obs[None], info={})).act))[0]
        obs, _, _, _, info = env.step(a)
        if t >= steps // 2:
            f = u.form_scores()
            rows.append([u.torso_pos[2], u.upright, u.robot_top(), info["speed"],
                         np.linalg.norm(u.data.qvel[3:6]), u._power, *f])
            if isinstance(policy, SkillDiscriminatorPolicy):
                hits.append(policy.predict(obs[None])[0].argmax() == z)
    return np.mean(rows, 0), (np.mean(hits) if hits else np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--env-kw", default="")
    p.add_argument("--skill-weight", type=float, default=1.0)
    p.add_argument("--curiosity", type=float, default=0.3)
    args = p.parse_args()
    for item in args.ckpts:
        name, path = item.split("=", 1) if "=" in item else (item, item)
        state = tc.load(path, map_location="cpu", weights_only=False)
        n = state["skills"]["disc"]["4.weight"].shape[0] if "skills" in state else 4
        kw = parse_env_kw(args.env_kw)
        kw["n_skills"] = n
        if "skills" in state and state["skills"]["disc"]["0.weight"].shape[1] == 4:
            kw["skill_feat"] = "pose"
        env = gym.make("custom_env:XiaoTianSkill-v0", **kw)
        metra = "skills" in state and "log_lam" in state["skills"]
        policy = build(Namespace(hidden=[256, 256], lr=3e-4, skill_weight=args.skill_weight,
                                 skill_method="metra" if metra else "diayn",
                                 curiosity=args.curiosity if "ae" in state else 0.0,
                                 curiosity_end=0.05, curiosity_decay=300_000), env)
        load(policy, path)
        policy.eval()
        print(f"== {name} ({n} skills)")
        print("skill height   up   top  speed  spin    W  crawl walk roll  disc")
        for z in range(n):
            res = [run(policy, env, z, 200 + e) for e in range(args.episodes)]
            m = np.mean([r[0] for r in res], 0)
            disc = np.nanmean([r[1] for r in res])
            print(f"  {z}   {m[0]:.3f} {m[1]:+.2f} {m[2]:.3f} {m[3]:.2f}  {m[4]:.2f} {m[5]:4.0f}"
                  f"  {m[6]:.2f} {m[7]:.2f} {m[8]:.2f}  {disc:.2f}", flush=True)


if __name__ == "__main__":
    main()
