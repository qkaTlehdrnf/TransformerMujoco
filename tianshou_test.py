#!/usr/bin/env python
"""Train DDPG or SAC on the XiaoTian MuJoCo environment with Tianshou.

Examples:
    python tianshou_test.py --algo sac
    # self-driven learning: autoencoder curiosity + small stand-up reward
    python tianshou_test.py --algo sac --env XiaoTianStand-v0 --curiosity
    python tianshou_test.py --algo ddpg --epochs 50
    python tianshou_test.py --algo sac --watch log/sac/policy.pth   # replay a saved policy

Tested with gym 0.26.2, tianshou 0.4.11 and mujoco 2.3.x. The local edits to
tianshou's base.py / ddpg.py described in secret.md are no longer needed:
those were working around the hand-written actor/critic networks, which are
replaced here by tianshou's own Actor, ActorProb and Critic.
"""
import argparse
import os

import gym
import numpy as np
import torch as tc
import tianshou as ts
from tianshou.exploration import GaussianNoise
from tianshou.utils import TensorboardLogger
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import Actor, ActorProb, Critic
from torch.utils.tensorboard import SummaryWriter



def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ddpg", "sac"], default="sac")
    p.add_argument("--env", default="XiaoTian-v0",
                   help="XiaoTian-v0 (forward walking), XiaoTianStand-v0, "
                        "XiaoTianWalk-v0 or XiaoTianCurious-v0")
    p.add_argument("--curiosity", action="store_true",
                   help="add the autoencoder novelty bonus (curiosity.py)")
    p.add_argument("--ae-latent", type=int, default=8)
    p.add_argument("--ae-start-weight", type=float, default=1.0)
    p.add_argument("--ae-end-weight", type=float, default=0.1)
    p.add_argument("--ae-decay-updates", type=int, default=300_000)
    p.add_argument("--ae-full-obs", action="store_true",
                   help="feed the autoencoder the whole observation instead of "
                        "only the posture (height, orientation, joint angles)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--step-per-epoch", type=int, default=5000)
    p.add_argument("--train-envs", type=int, default=10)
    p.add_argument("--test-envs", type=int, default=10)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--hidden", type=int, nargs="*", default=[256, 256])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--start-timesteps", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="log")
    p.add_argument("--watch", default=None, help="path of a saved policy to replay")
    p.add_argument("--resume", default=None,
                   help="start from the weights of a saved policy (replay buffer starts empty)")
    return p.parse_args()


def get_device():
    if tc.cuda.is_available():
        return "cuda"
    if getattr(tc.backends, "mps", None) and tc.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_policy(args, env, device):
    state_shape = env.observation_space.shape
    action_shape = env.action_space.shape
    # With action_space given, tianshou rescales the policy output from [-1, 1]
    # to the env's real torque range, so the networks work in [-1, 1].
    max_action = 1.0

    def critic():
        net = Net(state_shape, action_shape, hidden_sizes=args.hidden,
                  concat=True, device=device)
        c = Critic(net, device=device).to(device)
        return c, tc.optim.Adam(c.parameters(), lr=args.lr)

    if args.algo == "ddpg":
        net_a = Net(state_shape, hidden_sizes=args.hidden, device=device)
        actor = Actor(net_a, action_shape, max_action=max_action, device=device).to(device)
        actor_optim = tc.optim.Adam(actor.parameters(), lr=args.lr)
        critic1, critic1_optim = critic()
        policy = ts.policy.DDPGPolicy(
            actor, actor_optim, critic1, critic1_optim,
            tau=0.005, gamma=0.99,
            exploration_noise=GaussianNoise(sigma=0.1),
            estimation_step=1, action_space=env.action_space,
        )
        return policy

    # SAC needs a stochastic actor that outputs (mu, sigma).
    net_a = Net(state_shape, hidden_sizes=args.hidden, device=device)
    actor = ActorProb(net_a, action_shape, max_action=max_action, device=device,
                      unbounded=True, conditioned_sigma=True).to(device)
    actor_optim = tc.optim.Adam(actor.parameters(), lr=args.lr)
    critic1, critic1_optim = critic()
    critic2, critic2_optim = critic()
    # Automatic entropy tuning.
    target_entropy = -np.prod(action_shape)
    log_alpha = tc.zeros(1, requires_grad=True, device=device)
    alpha_optim = tc.optim.Adam([log_alpha], lr=args.lr)
    policy = ts.policy.SACPolicy(
        actor, actor_optim, critic1, critic1_optim, critic2, critic2_optim,
        tau=0.005, gamma=0.99, alpha=(target_entropy, log_alpha, alpha_optim),
        estimation_step=1, action_space=env.action_space,
    )
    return policy


def add_curiosity(args, policy, env, device):
    from curiosity import AutoencoderCuriosityPolicy
    model = env.unwrapped.model
    obs_dim = env.observation_space.shape[0]
    # posture = qpos without x/y: height, quaternion, joint angles
    obs_slice = (0, model.nq - 2) if not args.ae_full_obs else None
    return AutoencoderCuriosityPolicy(
        policy, obs_slice=obs_slice, obs_dim=obs_dim, latent=args.ae_latent,
        start_weight=args.ae_start_weight, end_weight=args.ae_end_weight,
        decay_updates=args.ae_decay_updates, device=device,
    )


def main():
    args = get_args()
    device = get_device()
    print("device:", device)

    ENV_ID = "custom_env:" + args.env
    env = gym.make(ENV_ID)
    print("obs", env.observation_space.shape, "act", env.action_space.shape,
          "act range", env.action_space.low[0], env.action_space.high[0])

    np.random.seed(args.seed)
    tc.manual_seed(args.seed)
    policy = make_policy(args, env, device)
    if args.curiosity:
        policy = add_curiosity(args, policy, env, device)

    if args.resume:
        policy.load_state_dict(tc.load(args.resume, map_location=device))
        print("resumed from", args.resume)

    if args.watch:
        policy.load_state_dict(tc.load(args.watch, map_location=device))
        policy.eval()
        watch_env = ts.env.DummyVectorEnv([lambda: gym.make(ENV_ID, render_mode="human")])
        result = ts.data.Collector(policy, watch_env).collect(n_episode=1)
        print("reward", result["rew"], "length", result["len"])
        return

    train_envs = ts.env.DummyVectorEnv([lambda: gym.make(ENV_ID) for _ in range(args.train_envs)])
    test_envs = ts.env.DummyVectorEnv([lambda: gym.make(ENV_ID) for _ in range(args.test_envs)])
    train_envs.seed(args.seed)
    test_envs.seed(args.seed + 1)

    buffer = ts.data.VectorReplayBuffer(args.buffer_size, len(train_envs))
    train_collector = ts.data.Collector(policy, train_envs, buffer, exploration_noise=True)
    test_collector = ts.data.Collector(policy, test_envs)
    # Fill the buffer with random actions first.
    train_collector.collect(n_step=args.start_timesteps, random=True)

    log_path = os.path.join(args.logdir, args.env, args.algo + ("_curious" if args.curiosity else ""))
    os.makedirs(log_path, exist_ok=True)
    logger = TensorboardLogger(SummaryWriter(log_path))

    def save_best_fn(pol):
        tc.save(pol.state_dict(), os.path.join(log_path, "policy.pth"))

    result = ts.trainer.offpolicy_trainer(
        policy, train_collector, test_collector,
        max_epoch=args.epochs, step_per_epoch=args.step_per_epoch,
        step_per_collect=args.train_envs, update_per_step=1,
        episode_per_test=args.test_envs, batch_size=args.batch_size,
        stop_fn=(None if env.spec.reward_threshold is None
                 else lambda mean_rewards: mean_rewards >= env.spec.reward_threshold),
        save_best_fn=save_best_fn, logger=logger,
        # also keep the latest policy: with curiosity, test reward alone does not
        # show whether the robot is still learning.
        save_checkpoint_fn=lambda epoch, env_step, grad_step: tc.save(
            policy.state_dict(), os.path.join(log_path, "latest.pth")),
    )
    print(result)
    print("best policy saved to", os.path.join(log_path, "policy.pth"))


if __name__ == "__main__":
    main()
