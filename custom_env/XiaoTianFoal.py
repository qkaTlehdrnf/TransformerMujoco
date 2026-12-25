"""Foal stage 1: learn to stand up from a random fallen state.

Built on the morph env (same model, PD servos, observations), but:

* every episode starts limp on the floor: the resting pose with large random joint
  offsets, often on its side or upside down, dropped and left to settle;
* actions are joint offsets (± action_scale rad) around the resting posture, so
  the policy can reach almost any joint angle, not one fixed gait;
* the reward is a short "hint" of which way to get up plus small costs:
    hint="up":   turn belly-down (torso up-axis) and lift the torso from 9 cm towards target_height
    hint="pose": the same, plus closeness of the joints to the standing keyframe
  Curiosity (curiosity.py) is added by the trainer (foal_train.py), not here.
* stage 2 (walking): w_walk > 0 adds the speed towards the goal (a point 20 m away
  in a random direction relative to the body), paid only while the robot is up on
  its legs (upright > 0.7, torso above 70% of target_height), so crawling or
  rolling on the belly earns nothing. stand_start is the share of episodes that
  begin already standing (the standing keyframe), so walking gets practice time
  instead of every episode being spent getting up. handoff_start is the share that
  begin from a recorded state where a stand-up policy had just stood up
  (handoff_states, an .npz of qpos/qvel), so a walking policy learns to set off
  from the postures the stand-up policy hands it, not only from the keyframe.
  helper_policy (a foal_train checkpoint) with helper_prob: from a fallen start,
  that stand-up policy runs first, inside reset, until it is up (upright > 0.9,
  torso above 20 cm) or helper_steps pass; the learner takes over from wherever it
  got to, so it trains on exactly the handover states it will meet.
  turn_prob: per-step chance that the goal jumps to a new random direction, so the
  walker learns to turn sharply on command (needed for steering around obstacles).

The servos default to the realistic setting found on 2026-12-23: steel robot
(7 kg), convex-piece collisions, 3 N m / 60 rpm servos, and a stiffer position
loop (kp 40) because with kp 12 the robot cannot even hold the standing pose.
"""
import mujoco
import numpy as np

from custom_env.XiaoTianMorph import XiaoTianMorphEnv

STAND_HEIGHT = 0.25   # m, torso COM; the standing keyframe is at 0.27
REST_HEIGHT = 0.09    # m, torso COM lying on the belly


class XiaoTianFoalEnv(XiaoTianMorphEnv):
    def __init__(self, hint="up", target_height=STAND_HEIGHT, joint_noise=0.8,
                 fallen_prob=0.5, w_up=1.0, w_height=2.0, w_pose=1.0,
                 model="real", servo_stall=3.0, servo_wmax=6.3, kp=40.0, kd=1.3,
                 action_scale=1.5, w_walk=0.0, walk_clip=0.8, stand_start=0.0,
                 handoff_start=0.0, handoff_states="foal_stood_states.npz",
                 helper_policy=None, helper_prob=0.0, helper_steps=300, turn_prob=0.0, **kwargs):
        self._turn_prob = turn_prob
        self._hint, self._target_h = hint, target_height
        self._joint_noise, self._fallen_prob = joint_noise, fallen_prob
        self._wf = dict(up=w_up, height=w_height, pose=w_pose, walk=w_walk)
        self._walk_clip, self._stand_start = walk_clip, stand_start
        self._handoff_start, self._handoff = handoff_start, None
        self._helper_path, self._helper_prob, self._helper_steps = helper_policy, helper_prob, helper_steps
        self._helper = None
        if handoff_start > 0:
            import os
            f = np.load(os.path.join(os.path.dirname(__file__), "assets", handoff_states))
            self._handoff = (f["qpos"], f["qvel"])
        if w_walk > 0:
            kwargs.setdefault("course_length", 20.0)
        kwargs.setdefault("energy_weight", 0.002)
        super().__init__(mode="walk", terrains=("flat",), segments=(0, 0), start_forms=("rest",),
                         residual=True, action_scale=action_scale, posture_tau=1e9,
                         model=model, servo_stall=servo_stall, servo_wmax=servo_wmax,
                         kp=kp, kd=kd, **kwargs)
        self._stand_q = self._key["stand"][7:].copy()
        self.stood_steps = 0

    def reset_model(self):
        super().reset_model()   # builds the (flat) course and the goal far away
        rng, m, d = self.np_random, self.model, self.data
        if self._handoff is not None and rng.uniform() < self._handoff_start:
            return self._handoff_reset(rng)
        standing = rng.uniform() < self._stand_start
        qpos = self._key["stand" if standing else "home"].copy()
        noise = 0.05 if standing else self._joint_noise
        qpos[7:] = np.clip(qpos[7:] + rng.uniform(-1, 1, 20) * noise, self._jlo, self._jhi)
        yaw = rng.uniform(-np.pi, np.pi)
        qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if not standing and rng.uniform() < self._fallen_prob:   # on its back or on its side
            tilt = rng.choice([np.pi, np.pi / 2, -np.pi / 2]) + rng.uniform(-0.3, 0.3)
            axis = rng.choice([0, 1])
            q = np.array([np.cos(tilt / 2), 0, 0, 0]); q[1 + axis] = np.sin(tilt / 2)
            out = np.empty(4)
            mujoco.mju_mulQuat(out, qpos[3:7].copy(), q)
            qpos[3:7] = out
        self.set_state(qpos, np.zeros(m.nv))
        # rotations turn about the free joint's origin, which is far from the body:
        # lift the robot so its lowest point starts 3 cm above the floor
        robot = (m.geom_bodyid >= 1) & (m.geom_bodyid <= 21) & (m.geom_contype > 0)
        low = (d.geom_xpos[robot, 2] - m.geom_rbound[robot]).min()
        if not standing:   # the standing keyframe already has its feet on the floor
            qpos[2] += 0.03 - low
            self.set_state(qpos, np.zeros(m.nv))
        if not standing:   # a standing start is handed straight to the policy
            for _ in range(800):   # drop limp and settle
                d.ctrl[:] = 0
                mujoco.mj_step(m, d)
        qpos = d.qpos.copy()
        qpos[:2] -= self.torso_pos[:2]
        self.set_state(qpos, d.qvel * 0)
        self._posture = self._key["home"][7:].copy()
        self._prev_action = np.zeros(21)
        self._dist = self._goal_dist()
        self.stood_steps = 0
        if not standing and self._helper_path and rng.uniform() < self._helper_prob:
            self._run_helper()
        return self._get_obs()

    def _run_helper(self):
        if self._helper is None:   # loaded lazily: foal_train imports this package
            import argparse
            import gym
            from foal_train import build, load
            spaces = gym.make("custom_env:XiaoTianFoal-v0")
            self._helper = build(argparse.Namespace(hidden=[256, 256], lr=3e-4, curiosity=0.0), spaces)
            load(self._helper, self._helper_path)
            self._helper.eval()
        import torch as tc
        from tianshou.data import Batch, to_numpy
        obs = self._get_obs()
        for _ in range(self._helper_steps):
            with tc.no_grad():
                a = self._helper.map_action(to_numpy(self._helper(Batch(obs=obs[None], info={})).act))[0]
            obs, _, _, _, info = XiaoTianFoalEnv.step(self, a)
            if info["up"] > 0.9 and info["height"] > 0.2:
                break
        qpos = self.data.qpos.copy()   # recentre so the goal distance starts fresh
        qpos[:2] -= self.torso_pos[:2]
        self.set_state(qpos, self.data.qvel.copy())
        self._dist = self._goal_dist()
        self.stood_steps = 0

    def _handoff_reset(self, rng):
        qs, vs = self._handoff
        j = rng.integers(len(qs))
        qpos, qvel = qs[j].copy(), vs[j].copy()
        yaw = rng.uniform(-np.pi, np.pi)   # random heading relative to the goal
        out = np.empty(4)
        mujoco.mju_mulQuat(out, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), qpos[3:7].copy())
        qpos[3:7] = out
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        qvel[:2], qvel[3:5] = rot @ qvel[:2], rot @ qvel[3:5]
        self.set_state(qpos, qvel)
        qpos[:2] -= self.torso_pos[:2]
        self.set_state(qpos, qvel)
        self._posture = self._key["home"][7:].copy()
        self._prev_action = np.zeros(21)
        self._dist = self._goal_dist()
        self.stood_steps = 0
        return self._get_obs()

    def step(self, action):
        action = np.clip(action, -1, 1)
        prev = self._prev_action.copy()
        if self._turn_prob and self.np_random.uniform() < self._turn_prob:   # new direction to walk in
            a = self.np_random.uniform(-np.pi, np.pi)
            self.goal = self.torso_pos[:2] + self._course_length * np.array([np.cos(a), np.sin(a)])
            self._dist = self._goal_dist()
        obs, _, _, _, info = super().step(action)
        up, h = self.upright, float(self.torso_pos[2])
        # 0 while lying on the belly; up to w_up for righting, w_height for lifting the torso
        lift = np.clip((h - REST_HEIGHT) / (self._target_h - REST_HEIGHT), 0, 1) * max(up, 0.0)
        r_hint = self._wf["up"] * (up - 1) / 2 + self._wf["height"] * lift
        if self._hint == "pose":
            err = np.mean((self.data.qpos[7:] - self._stand_q) ** 2)
            r_hint += self._wf["pose"] * np.exp(-err / 0.1) * max(up, 0.0)
        if self._wf["walk"] > 0:
            speed = info["progress"]   # m/s towards the goal, from the morph env
            on_legs = up > 0.7 and h > 0.7 * self._target_h
            r_hint += self._wf["walk"] * np.clip(speed, -self._walk_clip, self._walk_clip) * on_legs
            info["speed"] = speed
        r_energy = -self._w["energy"] * self._power
        r_smooth = -self._w["smooth"] * np.mean((action - prev) ** 2)
        stood = up > 0.9 and h > 0.8 * self._target_h
        self.stood_steps = self.stood_steps + 1 if stood else 0
        info.update(up=up, height=h, stood=stood, stood_steps=self.stood_steps, r_hint=r_hint)
        return obs, r_hint + r_energy + r_smooth, False, False, info
