"""Train one "foal" agent (stage 1: stand up), optionally with autoencoder curiosity.

Several agents with different rewards/designs are run side by side and compared
with foal_eval.py. Examples:

    python foal_train.py --tag hint_only --env-kw hint=up
    python foal_train.py --tag cur_up    --env-kw hint=up   --curiosity 1.0
    python foal_train.py --tag cur_pose  --env-kw hint=pose --curiosity 1.0
    python foal_train.py --tag cur_low   --env-kw hint=up   --curiosity 0.3

--curiosity W: novelty bonus weight W at the start, decaying linearly to
--curiosity-end over --curiosity-decay gradient updates (curiosity.py). The
autoencoder sees the robot's posture: gravity direction, body velocities,
height and joint angles (the first 30 observation entries).
"""
import argparse
import os
from argparse import Namespace

import gym
import tianshou as ts
import torch as tc
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

import custom_env  # noqa: F401  (registers the envs)
from curiosity import AutoencoderCuriosityPolicy
from skills import SkillDiscriminatorPolicy, SkillMetraPolicy
from custom_env.XiaoTianMorph import OBS_INDEX
from morph_train import load_policy_state, parse_env_kw, policy_state
from tianshou_test import make_policy


def inner(policy):
    while isinstance(policy, (AutoencoderCuriosityPolicy, SkillDiscriminatorPolicy)):
        policy = policy.policy
    return policy


def curious(policy):
    if isinstance(policy, SkillDiscriminatorPolicy):
        policy = policy.policy
    return policy


def save(policy, path):
    state = {"sac": policy_state(inner(policy))}
    if isinstance(policy, SkillDiscriminatorPolicy):
        state["skills"] = policy.extra_state()
    top, policy = policy, curious(policy)
    if isinstance(policy, AutoencoderCuriosityPolicy):
        state["ae"] = policy.ae.state_dict()
        state["ae_meta"] = dict(mean=policy.norm.mean, var=policy.norm.var, count=policy.norm.count,
                                err_mean=policy.err_mean, n_updates=policy.n_updates)
    tc.save(state, path)
    policy = top


def load(policy, path):
    state = tc.load(path, map_location="cpu", weights_only=False)   # holds numpy arrays
    tmp = path + ".sac"
    tc.save(state["sac"], tmp)
    load_policy_state(inner(policy), tmp)
    os.remove(tmp)
    if "skills" in state and isinstance(policy, SkillDiscriminatorPolicy):
        policy.load_extra_state(state["skills"])
    policy = curious(policy)
    if "ae" in state and isinstance(policy, AutoencoderCuriosityPolicy):
        policy.ae.load_state_dict(state["ae"])
        meta = state["ae_meta"]
        policy.norm.mean, policy.norm.var, policy.norm.count = meta["mean"], meta["var"], meta["count"]
        policy.err_mean, policy.n_updates = meta["err_mean"], meta["n_updates"]


def build(args, env):
    policy = make_policy(Namespace(algo="sac", hidden=args.hidden, lr=args.lr), env, "cpu")
    if args.curiosity > 0:
        policy = AutoencoderCuriosityPolicy(
            policy, obs_slice=(0, OBS_INDEX["q"].stop), obs_dim=env.observation_space.shape[0],
            start_weight=args.curiosity, end_weight=args.curiosity_end,
            decay_updates=args.curiosity_decay)
    n_skills = getattr(env.unwrapped, "n_skills", 0)
    if getattr(args, "skill_weight", 0) > 0 and n_skills:
        from custom_env.XiaoTianSkill import SKILL_FEATURES
        cls = SkillMetraPolicy if getattr(args, "skill_method", "diayn") == "metra" else SkillDiscriminatorPolicy
        feats = getattr(env.unwrapped, "skill_features", SKILL_FEATURES)
        policy = cls(policy, n_skills, feats, weight=args.skill_weight)
    return policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--env-kw", default="")
    p.add_argument("--env-id", default="custom_env:XiaoTianFoal-v0")
    p.add_argument("--skill-weight", type=float, default=0.0,
                   help="DIAYN skill bonus weight (skill envs such as XiaoTianSkill-v0)")
    p.add_argument("--skill-method", choices=["diayn", "metra"], default="diayn",
                   help="diayn: skills that look different; metra: skills that reach far-apart states")
    p.add_argument("--curiosity", type=float, default=0.0)
    p.add_argument("--curiosity-end", type=float, default=0.05)
    p.add_argument("--curiosity-decay", type=int, default=300_000)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--step-per-epoch", type=int, default=5000)
    p.add_argument("--train-envs", type=int, default=4)
    p.add_argument("--test-envs", type=int, default=4)
    p.add_argument("--hidden", type=int, nargs="*", default=[256, 256])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--start-timesteps", type=int, default=10_000)
    p.add_argument("--buffer-size", type=int, default=300_000,
                   help="replay size; 4 runs x 1M transitions overflow the 15 GB box")
    p.add_argument("--resume", default=None)
    p.add_argument("--save-buffer-every", type=int, default=0,
                   help="save the replay buffer to <logdir>/foal/<tag>/buffer every N epochs "
                        "and reload it on --resume (an empty buffer after a resume costs hours)")
    p.add_argument("--logdir", default="log")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    kw = parse_env_kw(args.env_kw)
    make = lambda: gym.make(args.env_id, **kw)
    env = make()
    policy = build(args, env)
    if args.resume:
        load(policy, args.resume)
    train_envs = ts.env.DummyVectorEnv([make for _ in range(args.train_envs)])
    test_envs = ts.env.DummyVectorEnv([make for _ in range(args.test_envs)])
    train_envs.seed(args.seed)
    test_envs.seed(args.seed + 1)
    buffer = ts.data.VectorReplayBuffer(args.buffer_size, len(train_envs))
    train_c = ts.data.Collector(policy, train_envs, buffer, exploration_noise=True)
    test_c = ts.data.Collector(policy, test_envs)
    log_path = os.path.join(args.logdir, "foal", args.tag)   # same layout for skill runs
    os.makedirs(log_path, exist_ok=True)
    buf_path = os.path.join(log_path, "buffer")
    if args.resume and args.save_buffer_every and os.path.exists(os.path.join(buf_path, "state.json")):
        from morph_train import load_buffer
        print("loaded", load_buffer(buffer, buf_path), "transitions from", buf_path)
    else:
        train_c.collect(n_step=args.start_timesteps, random=not args.resume)

    def checkpoint(epoch, env_step, grad_step):
        save(policy, os.path.join(log_path, "latest.pth"))
        if args.save_buffer_every and epoch % args.save_buffer_every == 0:
            from morph_train import save_buffer
            save_buffer(train_c.buffer, buf_path)
    result = ts.trainer.offpolicy_trainer(
        policy, train_c, test_c, max_epoch=args.epochs, step_per_epoch=args.step_per_epoch,
        step_per_collect=args.train_envs, update_per_step=1.0, episode_per_test=args.test_envs,
        batch_size=256, logger=TensorboardLogger(SummaryWriter(log_path)),
        save_best_fn=lambda pol: save(pol, os.path.join(log_path, "policy.pth")),
        save_checkpoint_fn=checkpoint)
    print(result)


if __name__ == "__main__":
    main()
