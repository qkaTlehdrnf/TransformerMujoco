#!/usr/bin/env python
"""Hierarchical learning for a robot that changes form to cross varied terrain.

    high level  (DQN, every 0.5 s):  terrain scan, posture, goal  ->  form to use
                                      {crawl, walk, roll}
    low level   (SAC, 50 Hz):        posture + commanded form + goal + terrain
                                      ->  20 joint targets

Stage 1, low level: the commanded form is random and changes now and then.
The reward pays for moving towards the goal *while in the commanded form*, plus a
small bonus for being in it, minus mechanical power. So the one policy learns a
gait for each form and how to transform from any form into any other.

Stage 2, high level: the low-level policy is frozen. On mixed courses (flat,
rough, step, tunnel) a selector picks the form; it is paid for progress minus
energy, with a small cost per switch. Nothing tells it which form fits which
terrain: it finds out that the ring is cheap on flat ground, that only the flat
crawl fits under a tunnel, and so on.

Examples (run from the repository root):
    python morph_train.py low  --epochs 200                 # stage 1
    python morph_train.py low  --mode roll --epochs 50      # one form only (specialist)
    python morph_train.py high --low crawl=c.pth,walk=w.pth,roll=r.pth   # specialists
    python morph_train.py check-low --low log/morph/low/policy.pth --gif forms.gif
    python morph_train.py high --low log/morph/low/policy.pth
    python morph_train.py eval --low log/morph/low/policy.pth \
        --high log/morph/high/policy.pth --gif course.gif
"""
import argparse
import os
from argparse import Namespace

import gym
import numpy as np
import torch as tc
import tianshou as ts
from tianshou.data import Batch
from tianshou.utils import TensorboardLogger
from tianshou.utils.net.common import Net
from torch.utils.tensorboard import SummaryWriter

import custom_env  # noqa: F401  (registers the envs)
from custom_env.XiaoTianMorph import MODES, OBS_INDEX, XiaoTianMorphEnv
from tianshou_test import make_policy


# ---------------------------------------------------------------- high level
class MorphHighLevelEnv(gym.Env):
    """Picks a form every `decision_steps` low-level steps; the frozen low-level
    policy moves the joints in between."""

    def __init__(self, low_policy, decision_steps=25, switch_cost=0.2,
                 progress_weight=10.0, energy_weight=0.01, goal_bonus=10.0,
                 env_id="XiaoTianMorphCourse-v0", record=None, **env_kwargs):
        self.env = gym.make("custom_env:" + env_id, **env_kwargs)
        self.u: XiaoTianMorphEnv = self.env.unwrapped
        self.low = low_policy
        self.k = decision_steps
        self.w = dict(switch=switch_cost, progress=progress_weight,
                      energy=energy_weight, goal=goal_bonus)
        self.record = record  # callable(env) called every low-level step, for GIFs
        self.action_space = gym.spaces.Discrete(len(MODES))
        n = self._hl_obs(np.zeros(self.env.observation_space.shape)).shape
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, n, np.float64)
        self.log = []

    @staticmethod
    def _hl_obs(obs):
        # everything except joint angles, joint speeds and the last action
        # (the high level decides from the body attitude, current shape, goal and
        # the terrain scan)
        return np.concatenate([obs[OBS_INDEX["body"]], obs[OBS_INDEX["goal"].start:]])

    def reset(self, seed=None, options=None):
        self._obs, info = self.env.reset(seed=seed)
        self.log = []
        return self._hl_obs(self._obs), info

    def step(self, action):
        u, w = self.u, self.w
        switched = int(action) != u.mode
        u.set_mode(int(action))
        self._obs[OBS_INDEX["mode"]] = np.eye(len(MODES))[u.mode]   # refresh the one-hot
        reward = -w["switch"] * switched
        terminated = truncated = False
        for _ in range(self.k):
            low = self.low[u.mode] if isinstance(self.low, dict) else self.low
            with tc.no_grad():
                act = low(Batch(obs=self._obs[None], info={})).act
            act = low.map_action(ts.data.to_numpy(act))[0]
            self._obs, _, terminated, truncated, info = self.env.step(act)
            reward += (w["progress"] * info["progress"] * u.dt
                       - w["energy"] * info["power"] * u.dt
                       + (w["goal"] if info["reached"] else 0.0))
            self.log.append((info["terrain"], u.mode, info["forms"], info["x"]))
            if self.record:
                self.record(u)
            if terminated or truncated:
                break
        return self._hl_obs(self._obs), reward, terminated, truncated, info


# ---------------------------------------------------------------- checkpoints
# Neither SAC's entropy temperature (log_alpha) nor the Adam optimiser states are
# part of the module state_dict. Resuming without them restarts at alpha=1 with
# fresh Adam moments, and both wiped out trained specialists within one or two
# epochs (critic loss 3 -> 8000). They are stored next to the weights; for
# older checkpoints, --init-alpha and --lr-warmup soften the restart.
def _optimizers(policy):
    return {k: v for k, v in vars(policy).items() if isinstance(v, tc.optim.Optimizer)}


def policy_state(policy):
    state = policy.state_dict()
    if getattr(policy, "_is_auto_alpha", False):
        state["_log_alpha"] = policy._log_alpha.detach().clone()
    state["_optim"] = {k: o.state_dict() for k, o in _optimizers(policy).items()}
    return state


def load_policy_state(policy, path, map_location="cpu", init_alpha=None):
    """Returns True when the checkpoint carried optimiser states."""
    state = tc.load(path, map_location=map_location)
    log_alpha = state.pop("_log_alpha", None)
    optim = state.pop("_optim", None)
    policy.load_state_dict(state)
    if log_alpha is None and init_alpha is not None:
        log_alpha = tc.tensor([float(np.log(init_alpha))])
    if log_alpha is not None and getattr(policy, "_is_auto_alpha", False):
        with tc.no_grad():
            policy._log_alpha.copy_(log_alpha.reshape(policy._log_alpha.shape))
        policy._alpha = policy._log_alpha.detach().exp()
    if optim:
        for k, o in _optimizers(policy).items():
            if k in optim:
                o.load_state_dict(optim[k])
    return bool(optim)


def save_buffer(buf, path):
    """Saves a VectorReplayBuffer's arrays (one .npy per key, info dropped) and its
    pointers to the directory `path`, replacing it atomically."""
    import json, shutil
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for k, v in buf._meta.items():
        if isinstance(v, np.ndarray):
            np.save(os.path.join(tmp, k + ".npy"), v)
    state = {"last_index": buf.last_index.tolist(), "lengths": buf._lengths.tolist(),
             "subs": [[int(b._index), int(b._size), int(b.last_index[0])] for b in buf.buffers]}
    with open(os.path.join(tmp, "state.json"), "w") as f:
        json.dump(state, f)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def load_buffer(buf, path):
    import json
    with open(os.path.join(path, "state.json")) as f:
        state = json.load(f)
    assert len(state["subs"]) == buf.buffer_num, "saved buffer has another number of envs"
    arrays = {f[:-4]: np.load(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".npy")}
    assert len(arrays["obs"]) == buf.maxsize, "saved buffer has another size"
    buf.set_batch(Batch(**arrays))
    buf.last_index = np.array(state["last_index"])
    buf._lengths = np.array(state["lengths"])
    for b, (index, size, last) in zip(buf.buffers, state["subs"]):
        b._index, b._size, b.last_index = index, size, np.array([last])
    return len(buf)


def lr_warmup_fn(policy, lr, steps, actor_freeze=0):
    """train_fn that ramps every optimiser's lr from lr/100 to lr over `steps` env steps.
    With actor_freeze, the actor and temperature stay fixed for that many env steps
    while the critics fit the new replay buffer; the ramp starts after it."""
    def fn(epoch, env_step):
        scale = min(1.0, 0.01 + max(0, env_step - actor_freeze) / max(steps, 1))
        for k, o in _optimizers(policy).items():
            frozen = env_step < actor_freeze and k in ("actor_optim", "_alpha_optim")
            for g in o.param_groups:
                g["lr"] = 0.0 if frozen else lr * (1.0 if env_step < actor_freeze else scale)
    return fn


def load_low_policy(path, device="cpu", hidden=(256, 256)):
    """One policy for every form (`path.pth`), or one specialist per form:
    `crawl=a.pth,walk=b.pth,roll=c.pth` -> {mode index: policy}."""
    if "=" in path:
        out = {}
        for item in path.split(","):
            mode, p = item.split("=", 1)
            out[MODES.index(mode)] = load_low_policy(p, device, hidden)
        missing = set(range(len(MODES))) - set(out)
        assert not missing, f"no low-level policy for {[MODES[i] for i in missing]}"
        return out
    env = gym.make("custom_env:XiaoTianMorph-v0")
    pol = make_policy(Namespace(algo="sac", hidden=list(hidden), lr=1e-3), env, device)
    load_policy_state(pol, path, map_location=device)
    pol.eval()
    return pol


def make_high_policy(env, args, device="cpu"):
    net = Net(env.observation_space.shape, env.action_space.n,
              hidden_sizes=args.hidden, device=device)
    optim = tc.optim.Adam(net.parameters(), lr=args.lr)
    return ts.policy.DQNPolicy(net, optim, discount_factor=0.95, estimation_step=3,
                               target_update_freq=500)


# ---------------------------------------------------------------- stages
def parse_env_kw(text):
    """'a=1,b=0.5' -> {'a': 1.0, 'b': 0.5} (extra XiaoTianMorphEnv arguments)"""
    out = {}
    for item in filter(None, (text or "").split(",")):
        k, v = item.split("=")
        try:
            out[k.strip()] = float(v)
        except ValueError:   # a path, e.g. roll_pose=...npy
            out[k.strip()] = v.strip()
    return out


def train_low(args):
    kwargs = {"mode": args.mode} if args.mode else {}
    kwargs.update(parse_env_kw(args.env_kw))
    make = lambda: gym.make("custom_env:XiaoTianMorph-v0", **kwargs)
    env = make()
    policy = make_policy(args, env, "cpu")
    kw = {}
    if args.resume:
        has_optim = load_policy_state(policy, args.resume, init_alpha=args.init_alpha)
        if not has_optim and (args.lr_warmup or args.actor_freeze):
            kw["train_fn"] = lr_warmup_fn(policy, args.lr, args.lr_warmup, args.actor_freeze)
    train_envs = ts.env.DummyVectorEnv([make for _ in range(args.train_envs)])
    test_envs = ts.env.DummyVectorEnv([make for _ in range(args.test_envs)])
    train_envs.seed(args.seed)
    test_envs.seed(args.seed + 1)
    buffer = ts.data.VectorReplayBuffer(args.buffer_size, len(train_envs))
    train_c = ts.data.Collector(policy, train_envs, buffer, exploration_noise=True)
    test_c = ts.data.Collector(policy, test_envs)
    log_path = os.path.join(args.logdir, "morph", "low" + (f"_{args.mode}" if args.mode else "")
                            + (f"_{args.tag}" if args.tag else ""))
    buf_path = os.path.join(log_path, "buffer")
    if args.resume and args.save_buffer_every and os.path.exists(os.path.join(buf_path, "state.json")):
        # an empty replay buffer after a resume made the critics diverge; reuse the old one
        print("loaded", load_buffer(buffer, buf_path), "transitions from", buf_path)
    else:
        # a resumed policy fills the (empty) buffer with its own actions
        train_c.collect(n_step=args.start_timesteps, random=not args.resume)
    if args.save_buffer_every:
        kw["buffer_path"] = buf_path
    return _run(policy, train_c, test_c, log_path, args, update_per_step=1.0, **kw)


def train_high(args):
    low = load_low_policy(args.low)
    make = lambda: MorphHighLevelEnv(low, decision_steps=args.decision_steps)
    env = make()
    policy = make_high_policy(env, args)
    if args.resume:
        load_policy_state(policy, args.resume)
    policy.set_eps(0.2)
    train_envs = ts.env.DummyVectorEnv([make for _ in range(args.train_envs)])
    test_envs = ts.env.DummyVectorEnv([make for _ in range(args.test_envs)])
    train_envs.seed(args.seed)
    test_envs.seed(args.seed + 1)
    buffer = ts.data.VectorReplayBuffer(100_000, len(train_envs))
    train_c = ts.data.Collector(policy, train_envs, buffer, exploration_noise=True)
    test_c = ts.data.Collector(policy, test_envs)
    train_c.collect(n_step=args.start_timesteps, random=True)
    log_path = os.path.join(args.logdir, "morph", "high")
    return _run(policy, train_c, test_c, log_path, args, update_per_step=0.5,
                train_fn=lambda epoch, step: policy.set_eps(max(0.05, 0.2 - 0.15 * epoch / args.epochs)),
                test_fn=lambda epoch, step: policy.set_eps(0.0))


def _run(policy, train_c, test_c, log_path, args, update_per_step, buffer_path=None, **kw):
    os.makedirs(log_path, exist_ok=True)

    def checkpoint(epoch, env_step, grad_step):
        tc.save(policy_state(policy), os.path.join(log_path, "latest.pth"))
        if buffer_path and epoch % args.save_buffer_every == 0:
            save_buffer(train_c.buffer, buffer_path)
    logger = TensorboardLogger(SummaryWriter(log_path))
    save = lambda pol: tc.save(policy_state(pol), os.path.join(log_path, "policy.pth"))
    result = ts.trainer.offpolicy_trainer(
        policy, train_c, test_c, max_epoch=args.epochs, step_per_epoch=args.step_per_epoch,
        step_per_collect=args.train_envs, update_per_step=update_per_step,
        episode_per_test=args.test_envs, batch_size=args.batch_size,
        save_best_fn=save, logger=logger,
        save_checkpoint_fn=checkpoint,
        **kw)
    print(result)
    print("saved to", log_path)


def evaluate(args):
    """Run courses, report which form was used on which terrain, optionally a GIF."""
    import mujoco
    low = load_low_policy(args.low)
    frames, renderer, cam = [], None, None

    def record(u):
        nonlocal renderer, cam
        if not args.gif or len(frames) > 900:
            return
        if renderer is None:
            renderer = mujoco.Renderer(u.model, 360, 480)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(u.model, cam)
            cam.distance, cam.azimuth, cam.elevation = 1.6, 110, -20
        if u.data.time * 50 % 2 < 1:  # every other control step
            cam.lookat[:] = u.torso_pos
            renderer.update_scene(u.data, cam)
            frames.append(renderer.render().copy())

    env = MorphHighLevelEnv(low, decision_steps=args.decision_steps, record=record)
    if args.high:
        high = make_high_policy(env, args)
        load_policy_state(high, args.high)
        high.eval()
        choose = lambda o: int(high(Batch(obs=o[None], info={})).act[0])
    elif args.fixed_mode:
        choose = lambda o: MODES.index(args.fixed_mode)
    else:  # hand-written rule, as a baseline for the learned selector
        choose = rule_based_mode

    counts, reached = {}, 0
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        print("course:", [(t, round(a, 2)) for t, a, _ in env.u.course])
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(choose(obs))
            done = term or trunc
        reached += bool(info["reached"])
        for terrain, mode, forms, x in env.log:
            c = counts.setdefault(terrain, np.zeros(len(MODES)))
            c[mode] += 1
        print(f"episode {ep}: reached={info['reached']} x={info['x']:.2f} m")
    print(f"reached the goal in {reached}/{args.episodes} courses")
    for terrain, c in counts.items():
        share = ", ".join(f"{m} {v / c.sum():.0%}" for m, v in zip(MODES, c))
        print(f"  {terrain:6s}: {share}")
    if args.gif and frames:
        import imageio
        imageio.mimsave(args.gif, frames, duration=0.04)
        print("saved", args.gif)


def check_low(args):
    """Low level alone on flat ground: speed towards the goal, time in the commanded
    form and power, for each commanded form (and a GIF with a form change)."""
    import mujoco
    low = load_low_policy(args.low)
    env = gym.make("custom_env:XiaoTianMorph-v0", terrains=("flat",), segments=(0, 0),
                   mode_switch_prob=0.0)
    u = env.unwrapped
    def act(o):
        pol = low[u.mode] if isinstance(low, dict) else low
        return pol.map_action(ts.data.to_numpy(pol(Batch(obs=o[None], info={})).act))[0]
    for mode in MODES:
        speed, form, power = [], [], []
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            u.set_mode(MODES.index(mode))
            obs = u._get_obs()
            for t in range(250):
                with tc.no_grad():
                    obs, r, term, trunc, info = env.step(act(obs))
                if t >= 100:   # after 2 s, to leave time for the transformation
                    speed.append(info["progress"])
                    form.append(info["in_form"])
                    power.append(info["power"])
                if term or trunc:
                    break
        print(f"{mode:5s}: speed to goal {np.mean(speed):+.3f} m/s, "
              f"in form {np.mean(form):.2f}, power {np.mean(power):.1f} W")
    if args.gif:
        import imageio
        r = mujoco.Renderer(u.model, 360, 480)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(u.model, cam)
        cam.distance, cam.azimuth, cam.elevation = 1.4, 110, -20
        frames = []
        obs, _ = env.reset(seed=args.seed)
        for i, mode in enumerate(["roll", "crawl", "walk", "roll"]):
            u.set_mode(MODES.index(mode))
            obs = u._get_obs()
            for t in range(200):
                with tc.no_grad():
                    obs, *_ = env.step(act(obs))
                if t % 2 == 0:
                    cam.lookat[:] = u.torso_pos
                    r.update_scene(u.data, cam)
                    frames.append(r.render().copy())
        imageio.mimsave(args.gif, frames, duration=0.04)
        print("saved", args.gif)


def rule_based_mode(hl_obs):
    """Baseline selector from the terrain scan alone: tunnel -> crawl,
    step or bumps ahead -> walk, otherwise roll."""
    n = len(hl_obs)
    scan = hl_obs[n - 54:]
    heights, clear = scan[:27], scan[27:]
    ahead = slice(9, 27)   # scan rows from 0 m to 0.6 m ahead
    if clear[ahead].min() < 0.2:
        return MODES.index("crawl")
    if np.ptp(heights[ahead]) > 0.02:
        return MODES.index("walk")
    return MODES.index("roll")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["low", "high", "eval", "check-low"])
    p.add_argument("--mode", choices=MODES, default=None, help="low: train one form only")
    p.add_argument("--low", help="low-level policy (.pth), or one per form: "
                                 "crawl=a.pth,walk=b.pth,roll=c.pth")
    p.add_argument("--high", help="high-level policy (.pth), eval only")
    p.add_argument("--fixed-mode", choices=MODES, help="eval: always use this form")
    p.add_argument("--decision-steps", type=int, default=25)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--step-per-epoch", type=int, default=5000)
    p.add_argument("--train-envs", type=int, default=8)
    p.add_argument("--test-envs", type=int, default=4)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--hidden", type=int, nargs="*", default=[256, 256])
    p.add_argument("--lr", type=float, default=3e-4)  # 1e-3 made the critics diverge
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--start-timesteps", type=int, default=10_000)
    p.add_argument("--resume", default=None)
    p.add_argument("--env-kw", default="", help="low: extra env arguments, e.g. "
                   "'progress_clip=1.5,form_weight=0.05,energy_ref_speed=0.4'")
    p.add_argument("--tag", default="", help="low: suffix for the run directory")
    p.add_argument("--init-alpha", type=float, default=None,
                   help="SAC temperature for --resume from a checkpoint saved without one")
    p.add_argument("--lr-warmup", type=int, default=0,
                   help="env steps of lr warm-up when --resume has no optimiser states")
    p.add_argument("--save-buffer-every", type=int, default=0,
                   help="low level: save the replay buffer to <logdir>/.../buffer every N epochs "
                        "and reload it on --resume")
    p.add_argument("--actor-freeze", type=int, default=0,
                   help="with --resume from such a checkpoint: env steps to train only the critics")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--gif", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="log")
    p.add_argument("--algo", default="sac", help=argparse.SUPPRESS)
    return p.parse_args()


if __name__ == "__main__":
    a = get_args()
    {"low": train_low, "high": train_high, "eval": evaluate, "check-low": check_low}[a.stage](a)
