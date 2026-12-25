#!/usr/bin/env python
"""See, plan, walk: reach the goal through random obstacles using the head camera.

    camera (10 Hz)  ->  Eyes: depth image -> obstacle map, green glow -> goal position
    planner (10 Hz) ->  Navigator: distance-to-goal field over that map, then pick the
                        walking direction whose predicted track is shortest and safe
    walker (50 Hz)  ->  the reinforcement-learned walking policy (foal_train.py)

Nothing here reads the simulator's obstacle list; that is only used for scoring
(share of runs that arrive, touches, path length against the true shortest path).

    python vision_nav.py eval --walker walker.pth --seeds 0:24            # with vision
    python vision_nav.py eval --walker walker.pth --seeds 0:24 --blind    # straight ahead
"""
import argparse
import json
import shutil
import tempfile

import gym
import numpy as np
import torch as tc
from scipy import ndimage
from skimage.graph import MCP_Geometric
from tianshou.data import Batch, to_numpy

import custom_env  # noqa: F401
from custom_env.XiaoTianMorph import OBS_INDEX
from custom_env.XiaoTianVision import CAM_FOVY, CAM_H, CAM_W, CAM_YAW, HALF, ROBOT_RADIUS, wrap

CELL = 0.05
SPAN = HALF + 0.5                    # the map covers a little more than the yard
N = int(round(2 * SPAN / CELL))
SEE_EVERY = 5                        # control steps between images (10 Hz)


class Eyes:
    """Turns images into a map: log-odds of "occupied" per 5 cm cell, and the goal."""

    def __init__(self):
        self.logodds = np.zeros((N, N), np.float32)
        self.goal, self.goal_weight = None, 0.0
        self.goal_far = False    # only its direction is known, it is out of depth range
        f = 0.5 * CAM_H / np.tan(np.radians(CAM_FOVY) / 2)
        u, v = np.meshgrid(np.arange(CAM_W) + 0.5 - CAM_W / 2, np.arange(CAM_H) + 0.5 - CAM_H / 2)
        self.rays = np.stack([u / f, -v / f, -np.ones_like(u)], -1)   # camera looks along -z

    @staticmethod
    def cell(xy):
        return np.clip(((np.asarray(xy) + SPAN) / CELL).astype(int), 0, N - 1)

    def look(self, frame, body_xy):
        depth, pos = frame["depth"], frame["pos"]
        ok = np.isfinite(depth) & (depth > 0.05)
        pts = np.where(ok[..., None], depth[..., None], 0) * self.rays @ frame["rot"].T + pos
        rng = np.linalg.norm(pts[..., :2] - pos[:2], axis=-1)
        green = self._green(frame["rgb"])
        self._find_goal(pts, ok & green & (pts[..., 2] > 0.12))
        if self.goal is None or self.goal_far:
            self._goal_bearing(green & ~ok, frame)
        # obstacles: between ankle height and just above the robot, not its own legs
        own = np.linalg.norm(pts[..., :2] - body_xy, axis=-1) < 0.42
        solid = ok & ~green & ~own & (pts[..., 2] > 0.07) & (pts[..., 2] < 0.6) & (rng < 4.5)
        # free space: along every image column, up to the nearest solid point
        near = np.where(solid, rng, np.inf).min(0)
        floor = np.where(ok & (np.abs(pts[..., 2]) < 0.07), rng, 0).max(0)
        reach = np.minimum(np.minimum(near - 0.1, floor), 4.0)
        mid = self.rays[CAM_H // 2] @ frame["rot"].T
        ang = np.arctan2(mid[:, 1], mid[:, 0])
        r = np.arange(0.1, 4.0, CELL * 0.8)
        keep = r[:, None] < reach[None]
        free = pos[:2] + r[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], -1)
        fc = np.unique(self.cell(free[keep]), axis=0)
        self.logodds[fc[:, 0], fc[:, 1]] -= 0.25
        cells, count = np.unique(self.cell(pts[..., :2][solid]), axis=0, return_counts=True)
        cells = cells[count >= 2]
        self.logodds[cells[:, 0], cells[:, 1]] += 0.9
        np.clip(self.logodds, -2.5, 4.0, out=self.logodds)

    @staticmethod
    def _green(rgb):
        r, g, b = (rgb[..., i].astype(int) for i in range(3))
        return (g > 90) & (g > 2.4 * r) & (g > 1.5 * b)   # pure glow, not a blend of neon edges

    def _find_goal(self, pts, mask):
        if mask.sum() < 3:
            return
        p = np.median(pts[mask][:, :2], axis=0)
        w = 1.0 / (0.05 + np.linalg.norm(p - pts[mask][:, :2], axis=1).mean())
        if self.goal is None or self.goal_far or np.linalg.norm(p - self.goal) > 0.8:
            self.goal, self.goal_weight, self.goal_far = p, w, False
        else:   # running average that keeps following (odometry drifts)
            self.goal_weight = min(self.goal_weight + w, 6 * w)
            self.goal = self.goal + (p - self.goal) * w / self.goal_weight

    def _goal_bearing(self, mask, frame):
        if mask.sum() < 2:
            return
        d = np.median(self.rays[mask], axis=0) @ frame["rot"].T
        if d[2] < -0.02 * np.linalg.norm(d):   # below the horizon: a reflection, not the beacon
            return
        self.goal = np.clip(frame["pos"][:2] + 6.5 * d[:2] / np.linalg.norm(d[:2]), -SPAN + .1, SPAN - .1)
        self.goal_far = True

    @property
    def occupied(self):
        return self.logodds > 0.8


class Navigator:
    """Chooses the walking direction from the map."""
    # Directions relative to the heading. Measured on the walking policy: up to
    # about 55 deg it arcs smoothly; beyond that it turns almost on the spot but now
    # and then stalls, so sharp turns cost extra and are kept for tight places.
    OFFSETS = np.radians([-85, -70, -58, -45, -34, -24, -16, -8, 0, 8, 16, 24, 34, 45, 55, 72])
    LIMITS = np.radians([-88, 74])
    SHARP = 0.25 * (np.abs(OFFSETS) > np.radians(60))
    SAFE = ROBOT_RADIUS + 0.03
    SPEED, TURN_TAU, HORIZON, DT = 0.8, 0.55, 2.0, 0.1

    def __init__(self):
        self.eyes = Eyes()
        self.bias, self.cmd, self.path = 0.0, None, None
        self._last_xy = self._last_heading = None
        self.turned, self._explore = 0.0, None

    def _frontier(self, here, dist):
        if self._explore is not None and np.linalg.norm(self._explore - here) > 0.7:
            return self._explore
        lo = self.eyes.logodds
        edge = (lo < -0.4) & ndimage.binary_dilation(np.abs(lo) < 0.2, iterations=2) & (dist > 0.5)
        ij = np.argwhere(edge)
        if not len(ij):
            return None
        xy = -SPAN + CELL * (ij + 0.5)
        far = np.linalg.norm(xy - here, axis=1)
        # a big unseen area behind the edge, not too far away
        unseen = ndimage.uniform_filter((np.abs(lo) < 0.2).astype(float), 31)[ij[:, 0], ij[:, 1]]
        self._explore = xy[np.argmax(unseen - 0.12 * np.abs(far - 2.0) - 1.0 * (far < 1.2))]
        return self._explore

    def _fields(self):
        dist = ndimage.distance_transform_edt(~self.eyes.occupied) * CELL
        # cost per metre: blocked when the body would touch, dearer when close
        cost = 1.0 + 5.0 * np.clip((self.SAFE + 0.2 - dist) / 0.2, 0, 1) ** 2
        cost[dist < self.SAFE] = 60.0   # finite, so a robot that got too close can still leave
        cost[self.eyes.occupied] = 500.0
        cost[np.abs(self.eyes.logodds) < 0.2] *= 1.08   # slightly prefer ground already seen
        return dist, cost

    def decide(self, x, y, heading):
        """Returns the world direction to walk in (in the robot's own odometry frame)."""
        here = np.array([x, y])
        if self._last_xy is not None and self.cmd is not None:
            move = here - self._last_xy
            if np.linalg.norm(move) > 0.05 and abs(wrap(self.cmd - heading)) < 0.35:
                err = wrap(np.arctan2(move[1], move[0]) - self.cmd)   # the gait veers a little
                self.bias = float(np.clip(self.bias + 0.08 * (err - self.bias), -0.35, 0.35))
        self._last_xy = here
        dist, cost = self._fields()
        goal, looking = self.eyes.goal, False
        if goal is None:
            self.turned += abs(wrap(heading - self._last_heading)) if self._last_heading is not None else 0
            if self.turned > 2 * np.pi:   # looked all around: go where the map is still empty
                goal = self._frontier(here, dist)
        self._last_heading = heading
        if goal is None:   # not seen yet: spin to the right, its tightest turn, and look around
            looking = True
            field = None
        else:
            mcp = MCP_Geometric(cost)
            field, _ = mcp.find_costs([tuple(Eyes.cell(goal))])
            field = field * CELL
            self.path = -SPAN + CELL * (np.array(mcp.traceback(tuple(Eyes.cell(here)))[::-1]) + 0.5)
        # predicted tracks: the heading swings to the commanded direction, then straight on
        t = np.arange(self.DT, self.HORIZON + 1e-6, self.DT)
        dirs = heading + self.OFFSETS
        th = dirs[:, None] - self.OFFSETS[:, None] * np.exp(-t[None] / self.TURN_TAU)
        v = self.SPEED * np.clip(np.cos(np.abs(th - dirs[:, None])), 0.15, 1)
        tr = here + np.cumsum(np.stack([np.cos(th), np.sin(th)], -1) * v[..., None], 1) * self.DT
        d = self._sample(dist, tr)
        hit = d < self.SAFE
        soon = np.exp(-t / 0.8)
        danger = (hit * soon * (1 + 8 * np.clip(self.SAFE - d, 0, .3))).sum(1)
        if looking:
            score = 0.5 * np.abs(self.OFFSETS + np.radians(70)) + 1.0 * danger
        else:
            f = self._sample(field, tr)
            walked = np.cumsum(v, 1) * self.DT
            reach = np.linalg.norm(tr - goal, axis=-1) < 0.25
            total = f + walked
            total = np.where(np.cumsum(reach, 1) > 0, np.inf, total)
            # cost-to-go at the end of the track, or at the goal if the track gets there
            end = np.where(reach.any(1), np.min(np.where(reach, walked, np.inf), 1), total[:, -1])
            mid = total[:, len(t) // 2]
            mid = np.where(np.isfinite(mid), mid, end)
            score = 0.5 * end + 0.5 * mid + 1.0 * danger + 0.12 * np.abs(self.OFFSETS) + self.SHARP
        if self.cmd is not None:   # do not dither between two equally good sides
            score = score + 0.08 * np.abs(wrap(dirs - self.cmd))
        self.cmd = float(wrap(dirs[int(np.argmin(score))]))
        return heading + float(np.clip(wrap(self.cmd - self.bias - heading), *self.LIMITS))

    def way_out(self, x, y, heading):
        """Offset from the heading that leads away from whatever is closest."""
        dist = ndimage.distance_transform_edt(~self.eyes.occupied) * CELL
        off = np.radians(np.arange(-55, 56, 11))
        tip = np.array([x, y]) + 0.35 * np.stack([np.cos(heading + off), np.sin(heading + off)], -1)
        return float(off[np.argmax(self._sample(dist, tip) - 0.05 * np.abs(off))])

    @staticmethod
    def _sample(field, pts):
        c = Eyes.cell(pts)
        return field[c[..., 0], c[..., 1]]


class Walker:
    def __init__(self, path, env):
        from foal_train import build, load
        self.policy = build(argparse.Namespace(hidden=[256, 256], lr=3e-4, curiosity=0.0), env)
        with tempfile.TemporaryDirectory() as d:   # load() writes a scratch file next to the weights
            load(self.policy, shutil.copy(path, d))
        self.policy.eval()

    def __call__(self, obs):
        with tc.no_grad():
            return self.policy.map_action(to_numpy(self.policy(Batch(obs=obs[None], info={})).act))[0]


def make_env(**kw):
    return gym.make("custom_env:XiaoTianVision-v0", disable_env_checker=True, **kw)


def run(env, walker, seed, blind=False, seconds=40, on_step=None, stander=None):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    nav, track, info = Navigator(), [u.torso_pos[:2].copy()], {}
    seen_at, getting_up, falls = None, False, 0
    tries, free_until, escape = 0, 0, None
    for k in range(int(seconds / u.dt)):
        if blind:      # baseline: told where the goal is, but sees no obstacles
            direction = np.arctan2(*(u.goal_xy - u.torso_pos[:2])[::-1])
        elif k % SEE_EVERY == 0:
            x, y, heading = u.believed_pose()
            frame = u.see()
            nav.eyes.look(frame, np.array([x, y]))
            direction = nav.decide(x, y, heading) - u._odo_yaw_err   # body-relative command
            if seen_at is None and nav.eyes.goal is not None:
                seen_at = k * u.dt
        u.command(direction)
        g = u._yaw_frame().T @ np.array([np.cos(direction), np.sin(direction)])
        obs[OBS_INDEX["goal"]] = (*g, 3.0)
        # legs caught in a standstill: push off towards open ground or let the stand-up policy
        # shuffle the feet for a moment, in turn
        if k >= free_until and k > 75 and np.linalg.norm(track[-1] - track[-75]) < 0.12:
            tries, free_until = tries + 1, k + (60 if tries % 2 else 40)
        unstick = k < free_until and not getting_up
        if unstick and tries % 2:
            if k % 25 == 0 or escape is None:
                escape = nav.way_out(*u.believed_pose()) if not blind else 0.0
            obs[OBS_INDEX["goal"]] = (np.cos(CAM_YAW + escape), np.sin(CAM_YAW + escape), 3.0)
        # fallen: the stand-up policy takes over until the robot is on its legs again
        if u.upright < 0.3 and stander is not None and not getting_up:
            getting_up, falls = True, falls + 1
        elif getting_up and u.upright > 0.9 and u.torso_pos[2] > 0.19:
            getting_up = False
        policy = stander if stander and (getting_up or unstick and tries % 2 == 0) else walker
        obs, _, done, _, info = env.step(policy(obs))
        track.append(u.torso_pos[:2].copy())
        if on_step:
            on_step(k, u, nav, track, info)
        if done or (stander is None and info["up"] < 0):
            break
    track = np.array(track)
    walked = float(np.linalg.norm(np.diff(track[::10], axis=0), axis=1).sum())
    return dict(seed=seed, arrived=bool(info["arrived"]), unstuck=tries, falls=falls if stander else int(info["up"] < 0), hits=int(info["hits"]),
                time=round((k + 1) * u.dt, 1), walked=round(walked, 2), shortest=round(u.shortest, 2),
                goal_dist=round(info["goal_dist"], 2), seen_at=seen_at, n=len(u.obstacles))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["eval"])
    p.add_argument("--walker", required=True)
    p.add_argument("--stander", help="stand-up policy used after a fall")
    p.add_argument("--seeds", default="0:8")
    p.add_argument("--blind", action="store_true")
    args = p.parse_args()
    tc.set_num_threads(1)
    env = make_env()
    walker = Walker(args.walker, env)
    stander = Walker(args.stander, env) if args.stander else None
    for s in range(*map(int, args.seeds.split(":"))):
        print(json.dumps(run(env, walker, s, args.blind, stander=stander)), flush=True)


if __name__ == "__main__":
    main()
